"""Freeze a System One benchmark (test, development) and a disjoint distillation prompt pool.

Run from the workspace root: python -I engine/scripts/dual-mode/q4-study/build.py NEW_DIRECTORY
"""
import hashlib
import json
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path.cwd()
OUT = Path(sys.argv[1])
SEED = "gemma-s1-bench-01"
MAX_TOKENS = 6000
MAX_OPTIONS = 64
REF = ROOT / "reference"
EXCLUDE = [ROOT / "benchmarks/cuda-sync-9fa7a33/cases.jsonl",
           ROOT / "benchmarks/weight-space/development.jsonl", ROOT / "benchmarks/weight-space/final.jsonl"]
KEV_SUITES = ["hard-v1", "documents-v1", "devtools-v1", "transfer-v2", "public-pool-v6", "decision-v2"]
KEV_TEST_QUOTA = {"choice": 450, "noul": 250, "score": 100}
KEV_DEV_QUOTA = {"choice": 150, "noul": 70, "score": 30}
STRANDS = ["adequacy_gen_eval", "flips_v20_eval", "generated_v16_eval"]
STRANDS_DEV_PER_FILE = 50
DISTILL_QUOTA = {"choice": 2400, "noul": 1200, "score": 400}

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


def make(ident, suite, state, question, target, group=None):
    question = {k: question[k] for k in ("type", "instructions", "criteria") if k in question}
    crit = question.get("criteria")
    if question["type"] == "noul":
        assert target in ("yes", "no"), (ident, target)
    elif question["type"] == "choice":
        assert isinstance(crit, dict) and target in crit, (ident, target)
    else:
        assert isinstance(crit, list) and 0 <= int(target) < len(crit), (ident, target)
    if len(crit or []) > MAX_OPTIONS or n_tokens(state, question) > MAX_TOKENS:
        return None
    return dict(id=ident, suite=suite, kind=question["type"], target=str(target), group=group or ident,
                request=dict(state=state, questions={"q": question}))


seen_states, seen_groups = set(), set()
for path in EXCLUDE:
    for r in rows(path):
        seen_states.add(state_key(r["request"]["state"]))
        if r.get("group"):
            seen_groups.add(r["group"])
        if r.get("suite") == "kev-v7-test":
            i = int(r["id"].split("/")[1].split("-")[0])
            seen_groups.add(rows(REF / "kev/evals/v7/decision-v7/test.jsonl")[i]["_meta"]["group_id"])


def take(case):
    """Accept a case once per state and group, across every split."""
    if case is None:
        return False
    key = state_key(case["request"]["state"])
    if key in seen_states or case["group"] in seen_groups:
        return False
    seen_states.add(key)
    seen_groups.add(case["group"])
    return True


def jev(name):
    for r in rows(REF / f"jevbench/datasets/public/{name}.jsonl"):
        q = r["question"]
        yield make(f"jevbench-{name}/{r['id']}", f"jevbench-{name}", r["state"], q, str(r["expected"]), r.get("group") or None)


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
        yield make(f"strands-{name}/{i}", f"strands-{name}", r["state"], q, target)


def kev(split, suites):
    for suite in suites:
        for i, r in enumerate(rows(REF / f"kev/evals/{suite}/{split}.jsonl")):
            meta = r["_meta"]
            for name, q in r["questions"].items():
                label = q["label"]
                if q["type"] == "noul":
                    label = "yes" if label is True else "no" if label is False else None
                    if label is None:
                        continue
                yield f"{suite}/{meta['source']}", make(f"kev-{suite}/{split}/{i}/{name}", f"kev-{q['type']}",
                                                         r["state"], q, str(label), meta["group_id"])


def balanced(stream, quotas, strict=True):
    """Round-robin over sources in hash order, filling a per-type quota."""
    buckets = defaultdict(lambda: defaultdict(list))
    for source, case in stream:
        if case is not None:
            buckets[case["kind"]][source].append(case)
    chosen = []
    for kind, quota in quotas.items():
        streams = [sorted(v, key=lambda c: digest(SEED + c["id"])) for _, v in sorted(buckets[kind].items())]
        count = 0
        for batch in zip_longest(*streams):
            for c in batch:
                if count < quota and c is not None and take(c):
                    chosen.append(c)
                    count += 1
        if strict and count != quota:
            raise ValueError((kind, count, quota))
    return chosen


test, dev = [], []
for name in ("easy", "hard"):
    test += [c for c in jev(name) if take(c)]
for name in STRANDS:
    cases = sorted((c for c in strands(name) if c), key=lambda c: digest(SEED + c["id"]))
    kept = [c for c in cases if take(c)]
    dev += kept[:STRANDS_DEV_PER_FILE]
    test += kept[STRANDS_DEV_PER_FILE:]
test += balanced(kev("test", KEV_SUITES), KEV_TEST_QUOTA)
dev += balanced(kev("development", KEV_SUITES), KEV_DEV_QUOTA)
others = sorted(p.parent.name for p in (REF / "kev/evals").glob("*/development.jsonl")
                if p.stat().st_size and p.parent.name not in ("smoke-v1",))
distill = balanced(kev("development", others), DISTILL_QUOTA, strict=False)

OUT.mkdir()
manifest = dict(seed=SEED, max_tokens=MAX_TOKENS, max_options=MAX_OPTIONS, excluded=[str(p.relative_to(ROOT)) for p in EXCLUDE],
                inputs=inputs, splits={})
for name, cases in (("test", test), ("development", dev), ("distill", distill)):
    cases.sort(key=lambda c: digest(SEED + c["id"]))
    body = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    (OUT / f"{name}.jsonl").write_text(body)
    counts = defaultdict(int)
    for c in cases:
        counts[c["suite"]] += 1
    manifest["splits"][name] = dict(n=len(cases), sha256=digest(body), by_suite=dict(sorted(counts.items())))
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: (v["n"], v["by_suite"]) for k, v in manifest["splits"].items()}, indent=1))
