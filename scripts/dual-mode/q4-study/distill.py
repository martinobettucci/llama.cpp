"""Distil the D1A adapter onto a quantized Gemma backbone: the student is D1A's own torch model whose backbone weights are
the dequantized GGUF tensors, the teacher is the original D1A on BF16 (reference.py outputs).

distill.py check  GGUF OUT                     prove the GGUF -> HF tensor mapping (use the BF16 GGUF: every tensor equal)
distill.py train  GGUF TEACHER CASES DEV_REF DEV_CASES OUT [--steps-per-eval N] [--lr X] [--accum N] [--max-tokens N]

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


def target_vector(answer, keys):
    if answer["type"] == "noul":
        p = answer["noul"]
        return [p if k == "true" else 1 - p for k in keys]
    return [answer["probabilities"][k] for k in keys]


def prepare(tok, model, cases_path, teacher_path, max_tokens):
    teacher = {}
    for line in Path(teacher_path).read_text().splitlines():
        r = json.loads(line)
        teacher[r["case_id"]] = r["response"]["answers"]
    items = []
    for line in Path(cases_path).read_text().splitlines():
        case = json.loads(line)
        if case["id"] not in teacher:
            continue
        rec, meta = to_record(SystemOneRequest.model_validate(case["request"]))
        enc = model.encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
        if len(enc["ids"]) > max_tokens:
            continue
        targets = [torch.tensor(target_vector(teacher[case["id"]][q["id"]], q["keys"]), dtype=torch.float32) for q in meta]
        items.append((case["id"], enc, targets))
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
            for z, t in zip(model.forward(enc), targets):
                kls.append(float(kl(z, t)))
                agree.append(int(z.argmax().item() == int(t.argmax())))
    return dict(mean_kl=float(np.mean(kls)), agreement=float(np.mean(agree)), n=len(kls))


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".lora_" in n}


def export(model, state, out):
    original = load_file(str(ROOT / "models/d1a/adapter_model.safetensors"))
    def key(name):  # layers.N.mlp.up_proj.lora_A
        name = name.replace(".default", "").removesuffix(".weight")
        return name[name.index("layers."):]
    trained = {key(n): v for n, v in state.items()}
    new = {}
    for k, v in original.items():
        tk = key(k)
        if tk not in trained:
            raise KeyError(f"no trained tensor for {k}")
        if trained[tk].shape != v.shape:
            raise ValueError(f"shape mismatch for {k}")
        new[k] = trained[tk].to(v.dtype).contiguous()
    if len(new) != len(trained):
        raise ValueError("trained and original adapters hold different tensors")
    out.mkdir(parents=True, exist_ok=True)
    save_file(new, str(out / "adapter_model.safetensors"))
    for name in ("adapter_config.json",):
        (out / name).write_text((ROOT / "models/d1a" / name).read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "train"])
    p.add_argument("gguf", type=Path)
    p.add_argument("rest", nargs="*")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--evals", type=int, default=4, help="development scores across one epoch")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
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
         max_tokens=a.max_tokens, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
         cuda_bytes=torch.cuda.memory_allocated())
    best = dict(step=0, **score(model, dev))
    best_state = lora_state(model)
    note(event="dev", step=0, **{k: v for k, v in best.items() if k != "step"})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    random.Random(a.seed).shuffle(train)
    steps = len(train) // a.accum
    marks = {round(steps * (i + 1) / a.evals) for i in range(a.evals)}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    step, running = 0, []
    def train_mode():
        # PointerHead divides by the calibrated temperature only in eval mode; the teacher's probabilities are tempered,
        # so the head must stay in eval mode for the loss to compare like with like (it has no dropout).
        model.train()
        model.head.eval()
    train_mode()
    with torch.no_grad():   # guard: the training forward must give the evaluated distribution before any update
        probe = [float(kl(z, t)) for _, enc, targets in dev[:20] for z, t in zip(model.forward(enc), targets)]
    model.eval()
    reference = score(model, dev[:20])["mean_kl"]
    train_mode()
    note(event="mode_check", train_mode_kl=float(np.mean(probe)), eval_mode_kl=reference)
    if abs(np.mean(probe) - reference) > 1e-5 + 1e-3 * reference:
        raise ValueError("train-mode and eval-mode outputs differ")
    for i, (cid, enc, targets) in enumerate(train[: steps * a.accum]):
        try:
            loss = sum(kl(z, t) for z, t in zip(model.forward(enc), targets)) / len(targets)
            (loss / a.accum).backward()
            running.append(float(loss))
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            note(event="oom", case=cid, tokens=len(enc["ids"]))
            continue
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                note(event="train", step=step, loss=float(np.mean(running)), lr=sched.get_last_lr()[0],
                     peak_cuda_bytes=torch.cuda.max_memory_allocated())
                running = []
            if step in marks:
                row = score(model, dev)
                note(event="dev", step=step, **row)
                if row["mean_kl"] < best["mean_kl"]:
                    best, best_state = dict(step=step, **row), lora_state(model)
                train_mode()
    note(event="selected", **best)
    if best["step"] == 0:
        note(event="no_improvement")
    export(model, best_state, out / "adapter")
    (out / "selected.json").write_text(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main()
