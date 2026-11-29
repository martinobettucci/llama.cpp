"""Distil the D1A adapter onto a quantized Gemma backbone: the student is D1A's own torch model whose backbone weights are
the dequantized GGUF tensors, the teacher is the original D1A on BF16 (reference.py outputs).

distill.py check  GGUF OUT                     prove the GGUF -> HF tensor mapping (use the BF16 GGUF: every tensor equal)
distill.py train  GGUF TEACHER CASES DEV_REF DEV_CASES OUT [--evals N] [--lr X] [--accum N] [--max-tokens N]

Only the LoRA factors train; the backbone, its per-layer table and the pointer head stay fixed. Loss: KL(teacher || student)
over each question's options at the head's own temperature. Checkpoints are scored on the development split only; the best
one is written as adapter_model.safetensors with the original D1A key names.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "engine/gguf-py"))
sys.path.insert(0, str(ROOT / "engine/scripts/dual-mode"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGMLQuantizationType as Type  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from d1a.backends.checkpoint import Checkpoint, LoadOptions  # noqa: E402
from d1a.core.api import SystemOneRequest, to_record  # noqa: E402
from d1a.core.encoding import SERVE_MAX_BRANCH, SERVE_MAX_STATE  # noqa: E402
from reference_placement import place_on_cuda_with_host_ple  # noqa: E402

PLAIN = (Type.F32, Type.F16, Type.BF16)


def load_model():
    ck = Checkpoint(str(ROOT / "models/d1a"))
    ck.meta.base = str(ROOT / "models/gemma")
    ck.meta.base_revision = None
    return ck.load("cpu", LoadOptions(merge=False, backend="torch", attn="sdpa"))


def hf_name(param_name):
    """DecisionModel parameter -> HF checkpoint name of the base weight, or None for LoRA and head parameters."""
    if ".lora_" in param_name or param_name.startswith("head."):
        return None
    name = param_name.removeprefix("lm.").removeprefix("base_model.model.").replace(".base_layer.", ".")
    return "model." + name


def replace_backbone(model, gguf_path, check=False):
    reader = GGUFReader(gguf_path)
    tensors = {t.name: t for t in reader.tensors}
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA4, model.lm.config.num_hidden_layers)
    done, report, unmapped = set(), [], []
    with torch.no_grad():
        for pname, param in model.named_parameters():
            name = hf_name(pname)
            if name is None or param.dim() != 2:
                continue
            gname = tmap.get_name(name, try_suffixes=(".weight",))
            if gname is None or gname not in tensors:
                unmapped.append(pname)
                continue
            t = tensors[gname]
            if t.tensor_type in PLAIN and not check:
                continue
            rows = param.shape[0]
            if len(t.data) != rows:
                raise ValueError(f"{gname}: {len(t.data)} GGUF rows for parameter shape {tuple(param.shape)}")
            # Row chunks: the per-layer table alone is 9.4 GB in fp32, so a whole-tensor copy would double host RAM.
            max_abs, err2, ref2 = 0.0, 0.0, 0.0
            for r0 in range(0, rows, 8192):
                w = dequantize(t.data[r0:r0 + 8192], t.tensor_type)
                w = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).reshape(-1, param.shape[1]).to(param.device)
                if check:
                    ref = param[r0:r0 + 8192].detach().float()
                    max_abs = max(max_abs, float((w - ref).abs().max()))
                    err2 += float(((w - ref).double() ** 2).sum())
                    ref2 += float((ref.double() ** 2).sum())
                else:
                    param[r0:r0 + 8192].copy_(w.to(param.dtype))
            if check:
                report.append(dict(tensor=gname, type=t.tensor_type.name, max_abs=max_abs,
                                   rel_l2=math.sqrt(err2 / max(ref2, 1e-300))))
            done.add(gname)
    # The proof: every 2-D backbone parameter of the student received its GGUF tensor. GGUF tensors the HF model does
    # not hold (for example K/V of KV-sharing layers) are never read by the student and are only listed.
    unused = sorted(n for n, t in tensors.items() if t.tensor_type not in PLAIN and n not in done)
    return done, unmapped, report, unused


def target_vector(answer, question):
    keys = question["keys"]
    if answer["type"] != question["type"]:
        raise ValueError("teacher answer type differs")
    if answer["type"] == "noul":
        p = answer["noul"]
        probs = [p if k == "true" else 1 - p for k in keys]
    else:
        if set(answer["probabilities"]) != set(keys):
            raise ValueError("teacher option keys differ")
        probs = [answer["probabilities"][k] for k in keys]
    if any(not 0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-5:
        raise ValueError("invalid teacher probabilities")
    return probs


def json_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def prepare(tok, model, cases_path, teacher_path, max_tokens):
    teacher = {}
    for r in json_rows(teacher_path):
        if r["case_id"] in teacher:
            raise ValueError(f"duplicate teacher case {r['case_id']}")
        teacher[r["case_id"]] = (r["response"]["answers"], np.asarray(r["input_ids"], dtype=np.int32))
    items = []
    for case in json_rows(cases_path):
        answers, teacher_ids = teacher.pop(case["id"])
        rec, meta = to_record(SystemOneRequest.model_validate(case["request"]))
        enc = model.encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
        if not np.array_equal(enc["ids"], teacher_ids):
            raise ValueError(f"teacher and student token IDs differ for {case['id']}")
        if len(enc["ids"]) > max_tokens:
            raise ValueError(f"{case['id']} has {len(enc['ids'])} tokens, exceeding {max_tokens}")
        if set(answers) != {q["id"] for q in meta}:
            raise ValueError(f"teacher questions differ for {case['id']}")
        targets = [torch.tensor(target_vector(answers[q["id"]], q), dtype=torch.float32) for q in meta]
        items.append((case["id"], enc, targets))
    if teacher or not items:
        raise ValueError("expected matching nonempty case and teacher files")
    return items


def kl(logits, target):
    t = target.to(logits.device).clamp_min(1e-12)
    t = t / t.sum()
    return (t * (t.log() - F.log_softmax(logits.float(), -1))).sum()


def score(model, items):
    model.eval()
    kls, agree = [], []
    with torch.no_grad():
        for _, enc, targets in items:
            for z, t in zip(model.forward(enc), targets, strict=True):
                kls.append(float(kl(z, t)))
                agree.append(int(z.argmax().item() == int(t.argmax())))
    return dict(mean_kl=float(np.mean(kls)), agreement=float(np.mean(agree)), n=len(kls))


def accumulate_batch(model, batch, opt, note):
    # A backward OOM can leave partial gradients. Replay the surviving cases from zero.
    remaining = list(batch)
    while remaining:
        opt.zero_grad(set_to_none=True)
        losses = []
        for index, (cid, enc, targets) in enumerate(remaining):
            try:
                logits = model.forward(enc)
                loss = sum(kl(z, t) for z, t in zip(logits, targets, strict=True)) / len(targets)
                (loss / len(remaining)).backward()
                losses.append(loss.detach().item())
                del logits, loss
            except torch.cuda.OutOfMemoryError:
                note(event="oom", case=cid, tokens=len(enc["ids"]))
                break
        else:
            return losses
        # Clear tensor references after the exception traceback has been released.
        logits = loss = None
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        del remaining[index]
    return []


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".lora_" in n}


def adapter_key(name):
    name = name.replace(".default", "").removesuffix(".weight")
    return name[name.index("layers."):]


def restore_trainable_adapter(model):
    # The serving loader casts the whole LM to BF16. Restore the distributed F32 factors before AdamW owns them.
    original = load_file(str(ROOT / "models/d1a/adapter_model.safetensors"))
    weights = {adapter_key(k): v for k, v in original.items()}
    restored = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and (".lora_A." in name or ".lora_B." in name):
                src = weights.pop(adapter_key(name))
                if src.shape != module.weight.shape or src.dtype != torch.float32:
                    raise ValueError(f"unexpected source adapter tensor for {name}")
                module.float()
                module.weight.copy_(src)
                restored += 1
    if weights or restored != len(original):
        raise ValueError("incomplete F32 adapter restoration")
    return restored


def export(state, out):
    original = load_file(str(ROOT / "models/d1a/adapter_model.safetensors"))
    trained = {adapter_key(n): v for n, v in state.items()}
    new = {}
    for k, v in original.items():
        tk = adapter_key(k)
        if tk not in trained:
            raise KeyError(f"no trained tensor for {k}")
        if trained[tk].shape != v.shape:
            raise ValueError(f"shape mismatch for {k}")
        new[k] = trained[tk].to(v.dtype).contiguous()
    if len(new) != len(trained):
        raise ValueError("trained and original adapters hold different tensors")
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "adapter_model.safetensors.part"
    save_file(new, str(pending))
    pending.replace(out / "adapter_model.safetensors")
    for name in ("adapter_config.json",):
        (out / name).write_text((ROOT / "models/d1a" / name).read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "train"])
    p.add_argument("gguf", type=Path)
    p.add_argument("rest", nargs="*")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--evals", type=int, default=4, help="development scores across one epoch")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if min(a.accum, a.max_tokens, a.evals) < 1 or not 0 < a.lr < math.inf:
        p.error("accum, max-tokens, evals and lr must be positive")
    tok, model = load_model()
    place_on_cuda_with_host_ple(model)
    model.device = "cuda"
    if a.mode == "check":
        out = Path(a.rest[0])
        done, unmapped, report, unused = replace_backbone(model, a.gguf, check=True)
        worst = max(r["max_abs"] for r in report)
        out.write_text(json.dumps(dict(gguf=str(a.gguf), mapped=len(done), unmapped_parameters=unmapped, max_abs=worst,
                                       gguf_tensors_not_in_model=unused, tensors=report), indent=2) + "\n")
        print(f"mapped {len(done)} tensors, unmapped parameters {unmapped}, max |diff| {worst}, unused GGUF {len(unused)}")
        sys.exit(0 if not unmapped and worst == 0.0 else 1)
    teacher, cases, dev_ref, dev_cases, out = a.rest
    out = Path(out)
    out.mkdir()
    done, unmapped, _, unused = replace_backbone(model, a.gguf)
    if unmapped:
        raise ValueError(f"backbone parameters without a GGUF tensor: {unmapped}")
    restored = restore_trainable_adapter(model)
    for n, prm in model.named_parameters():
        prm.requires_grad_(".lora_" in n)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    inner = model.lm.get_base_model() if hasattr(model.lm, "get_base_model") else model.lm
    inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    train = prepare(tok, model, cases, teacher, a.max_tokens)
    dev = prepare(tok, model, dev_cases, dev_ref, 1 << 30)
    log = (out / "log.jsonl").open("w")
    def note(**row):
        row["time"] = time.time()
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
    note(event="start", gguf=str(a.gguf), replaced=len(done), gguf_tensors_not_in_model=unused, train=len(train), dev=len(dev), lr=a.lr, accum=a.accum,
         max_tokens=a.max_tokens, adapter_tensors_f32=restored, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
         cuda_bytes=torch.cuda.memory_allocated(), device=torch.cuda.get_device_name())
    best = dict(step=0, **score(model, dev))
    export(lora_state(model), out / "adapter")
    note(event="dev", step=0, **{k: v for k, v in best.items() if k != "step"})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    random.Random(a.seed).shuffle(train)
    steps = math.ceil(len(train) / a.accum)
    marks = {round(steps * (i + 1) / a.evals) for i in range(a.evals)}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    step, running = 0, []
    def train_mode():
        # PointerHead divides by the calibrated temperature only in eval mode; the teacher's probabilities are tempered,
        # so the head must stay in eval mode for the loss to compare like with like (it has no dropout).
        model.train()
        model.head.eval()
    with torch.no_grad():
        for cid, enc, targets in dev[:20]:
            train_mode()
            probe = [z.float().softmax(-1) for z in model.forward(enc)]
            model.eval()
            for actual, logits, target in zip(probe, model.forward(enc), targets, strict=True):
                if actual.shape != target.shape:
                    raise ValueError(f"option count differs for {cid}")
                torch.testing.assert_close(actual, logits.float().softmax(-1), rtol=1e-5, atol=1e-6)
    note(event="mode_check", cases=len(dev[:20]))
    train_mode()
    used = 0
    for batch_no, start in enumerate(range(0, len(train), a.accum), 1):
        losses = accumulate_batch(model, train[start:start + a.accum], opt, note)
        if losses:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            used += len(losses)
            running.extend(losses)
            if step % 10 == 0 or batch_no == steps:
                note(event="train", step=step, used=used, loss=float(np.mean(running)), lr=sched.get_last_lr()[0],
                     peak_cuda_bytes=torch.cuda.max_memory_allocated())
                running = []
        if batch_no in marks:
            row = score(model, dev)
            note(event="dev", step=step, **row)
            if row["mean_kl"] < best["mean_kl"]:
                best = dict(step=step, **row)
                export(lora_state(model), out / "adapter")
                note(event="checkpoint_saved", **best)
            train_mode()
    note(event="coverage", planned=len(train), used=used, skipped_oom=len(train) - used, updates=step)
    if used == 0:
        raise ValueError("no training case completed")
    note(event="selected", **best)
    if best["step"] == 0:
        note(event="no_improvement")
    selection = out / "selected.json.part"
    selection.write_text(json.dumps(best, indent=2) + "\n")
    selection.replace(out / "selected.json")


if __name__ == "__main__":
    main()
