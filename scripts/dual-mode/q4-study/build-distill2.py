"""Build a distillation prompt pool weighted towards long inputs, disjoint from the frozen s1-bench test and development.

Run from the workspace root: python -I engine/scripts/dual-mode/q4-study/build-distill2.py NEW_DIRECTORY

The first pool (benchmarks/s1-bench/distill.jsonl) came only from short Kev development suites: median 119 tokens, 4.4 % above
1536, no Strands and no JevBench, while the test has median 230, 16.2 % above 1536 and 36 % Strands. This pool draws from
every unused source, then fills length bins whose quotas give long inputs more weight than the test has. A case is refused
when its state, its group or its parent group (long-state wrappers of a shorter row) is in test, development or the
earlier evaluation sets, and each state is used once.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path.cwd()
OUT = Path(sys.argv[1])
SEED = "gemma-s1-distill-02"
MAX_TOKENS = 6000
MAX_OPTIONS = 64
REF = ROOT / "reference"
FROZEN = [ROOT / "benchmarks/s1-bench/test.jsonl", ROOT / "benchmarks/s1-bench/development.jsonl",
          ROOT / "benchmarks/cuda-sync-9fa7a33/cases.jsonl", ROOT / "benchmarks/weight-space/development.jsonl",
          ROOT / "benchmarks/weight-space/final.jsonl"]
# Token bins [low, high) and their case quotas: 20 % short, 30 % medium, 30 % long, 20 % very long.
BINS = [(0, 256, 1200), (256, 1024, 1800), (1024, 2048, 1800), (2048, MAX_TOKENS + 1, 1200)]
STRANDS = ["adequacy_gen", "flips_v20", "generated_v16", "generated_v18", "generated_v18_eval"]
KEV = [(s, "train") for s in ("decision-v1", "decision-v2", "devtools-v1", "transfer-v1", "transfer-v2")] + \
      [(s, "calibration") for s in ("decision-v1", "decision-v2", "public-pool-v4", "public-pool-v5", "public-pool-v6",
                                    "transfer-v1", "transfer-v2")] + \
      [(s, "test") for s in ("decision-v1", "public-pool-v4", "public-pool-v5", "transfer-v1")] + \
      [(s, "development") for s in ("decision-v1", "decision-v2", "devtools-v1", "documents-v1", "hard-v1", "public-pool-v4",
                                    "public-pool-v5", "public-pool-v6", "transfer-v1", "transfer-v2",
                                    "round4/longstate-v1", "round5/longstate-v2")] + \
      [(s, "train_control") for s in ("round4/longstate-v1", "round5/longstate-v2")]

tok = Tokenizer.from_file(str(ROOT / "models/gemma/tokenizer.json"))
inputs = {}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def text(obj):
    return obj if isinstance(obj, str) else canonical(obj)


def state_key(state):
    return digest(" ".join(text(state).casefold().split()))


def rows(path):
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def n_tokens(state, question):
    crit = question.get("criteria")
    parts = [text(state), text(question.get("instructions") or "")]
    if isinstance(crit, dict):
        parts += [f"{k}: {text(v) if v is not None else ''}" for k, v in crit.items()]
    elif isinstance(crit, list):
        parts += [text(v) for v in crit]
    return sum(len(tok.encode(p, add_special_tokens=False).ids) for p in parts) + 4 * (len(crit or []) + 2)


def make(ident, suite, state, question, target, group=None, parent=None):
    question = {k: question[k] for k in ("type", "instructions", "criteria") if k in question}
    crit = question.get("criteria")
    if question["type"] == "noul":
        if target not in ("yes", "no"):
            return None
    elif question["type"] == "choice":
        if not isinstance(crit, dict) or target not in crit:
            return None
    elif not isinstance(crit, list) or not 0 <= int(target) < len(crit):
        return None
    if len(crit or []) > MAX_OPTIONS:
        return None
    n = n_tokens(state, question)
    if n > MAX_TOKENS:
        return None
    return dict(id=ident, suite=suite, kind=question["type"], target=str(target), group=group or ident, parent=parent,
                tokens=n, request=dict(state=state, questions={"q": question}))


seen_states, seen_groups = set(), set()
for path in FROZEN:
    for r in rows(path):
        seen_states.add(state_key(r["request"]["state"]))
        if r.get("group"):
            seen_groups.add(r["group"])
        if r.get("suite") == "kev-v7-test":
            i = int(r["id"].split("/")[1].split("-")[0])
            seen_groups.add(rows(REF / "kev/evals/v7/decision-v7/test.jsonl")[i]["_meta"]["group_id"])
frozen_states, frozen_groups = len(seen_states), len(seen_groups)


def take(case):
    if case is None:
        return False
    key = state_key(case["request"]["state"])
    if key in seen_states or case["group"] in seen_groups or (case["parent"] and case["parent"] in seen_groups):
        return False
    seen_states.add(key)
    seen_groups.add(case["group"])
    return True


def strands(name):
    for i, r in enumerate(rows(REF / f"strands-decider/data/synthetic/{name}.jsonl")):
        opts = [tuple(o) for o in r["options"]]
        crit = dict(opts)
        if len(crit) != len(opts):
            continue
        key = opts[int(r["label"])][0]
        if r["kind"] == "noul":
            if set(crit) != {"true", "false"}:
                continue
            q, target = {"type": "noul", "instructions": r["instructions"], "criteria": crit}, "yes" if key == "true" else "no"
        else:
            q, target = {"type": "choice", "instructions": r["instructions"], "criteria": crit}, key
        yield f"strands-{name}", make(f"strands-{name}/{i}", f"strands-{name}", r["state"], q, target)


def kev(suite, split):
    path = REF / f"kev/evals/{suite}/{split}.jsonl"
    for i, r in enumerate(rows(path)):
        meta = r["_meta"]
        for name, q in r["questions"].items():
            label = q.get("label")
            if q["type"] == "noul":
                label = "yes" if label is True else "no" if label is False else None
            if label is None:
                continue
            yield f"kev-{suite}", make(f"kev-{suite}/{split}/{i}/{name}", f"kev-{q['type']}", r["state"], q, str(label),
                                       meta["group_id"], meta.get("parent_id"))


def jev():
    for r in rows(REF / "jevbench/datasets/public/original.jsonl"):
        yield "jevbench-original", make(f"jevbench-original/{r['id']}", "jevbench-original", r["state"], r["question"],
                                        str(r["expected"]), r.get("group") or None)


streams = [*(c for n in STRANDS for c in strands(n)), *(c for s, sp in KEV for c in kev(s, sp)), *jev()]
by_bin = defaultdict(lambda: defaultdict(list))
for source, case in streams:
    if case is None:
        continue
    b = next(i for i, (lo, hi, _) in enumerate(BINS) if lo <= case["tokens"] < hi)
    by_bin[b][source].append(case)
chosen, shortfall = [], {}
for b, (lo, hi, quota) in enumerate(BINS):
    order = [sorted(v, key=lambda c: digest(SEED + c["id"])) for _, v in sorted(by_bin[b].items())]
    count = 0
    for batch in zip_longest(*order):
        for c in batch:
            if count < quota and c is not None and take(c):
                chosen.append(c)
                count += 1
        if count >= quota:
            break
    if count < quota:
        shortfall[f"{lo}-{hi}"] = quota - count

OUT.mkdir()
with (OUT / "distill.jsonl").open("w") as f:
    for c in chosen:
        f.write(json.dumps({k: v for k, v in c.items() if k not in ("tokens", "parent")}, ensure_ascii=False) + "\n")
lengths = sorted(c["tokens"] for c in chosen)
manifest = dict(seed=SEED, max_tokens=MAX_TOKENS, bins=[dict(low=lo, high=hi, quota=q) for lo, hi, q in BINS],
                shortfall=shortfall, cases=len(chosen), frozen_states=frozen_states, frozen_groups=frozen_groups,
                median_tokens=lengths[len(lengths) // 2], share_over_1536=sum(n > 1536 for n in lengths) / len(lengths),
                by_suite=dict(sorted(Counter(c["suite"] for c in chosen).items())),
                by_kind=dict(Counter(c["kind"] for c in chosen)),
                by_bin={f"{lo}-{hi}": sum(lo <= c["tokens"] < hi for c in chosen) for lo, hi, _ in BINS},
                sha256=hashlib.sha256((OUT / "distill.jsonl").read_bytes()).hexdigest(), inputs=inputs)
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: v for k, v in manifest.items() if k != "inputs"}, indent=2))
