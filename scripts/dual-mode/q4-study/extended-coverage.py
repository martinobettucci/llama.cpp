"""Prepare or summarize the reserved regression, Kev and pinned MMLU-Pro suites."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path("benchmarks")
EXTERNAL = Path("reference/kev/evals/external/ekzhang-mmlupro-v1")
LEGACY = {"historical": ROOT / "cuda-sync-m1/cases.jsonl", "reserved-kev": ROOT / "weight-space/final.jsonl"}
BLOCK = [ROOT / p for p in ("s1-bench/development.jsonl", "s1-bench/test.jsonl", "weight-space/development.jsonl",
                             "q4v2-distill2/distill.jsonl")]


def rows(path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


def state_key(state):
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return " ".join(text.casefold().split())


def prepare(out):
    seen, groups = set(), set()
    for path in BLOCK:
        for row in rows(path):
            seen.add(state_key(row["request"]["state"]))
            if row.get("group"):
                groups.add(row["group"])
    blocked_states, blocked_groups = seen.copy(), groups.copy()
    cases, overlaps = [], Counter()
    for suite, path in LEGACY.items():
        for row in rows(path):
            key = state_key(row["request"]["state"])
            if key in blocked_states or row.get("group") in blocked_groups:
                overlaps[suite] += 1
            seen.add(key)
            if row.get("group"):
                groups.add(row["group"])
            cases.append(dict(row, suite=suite, scenario=row.get("source") or row["suite"]))
    mmlu = EXTERNAL / "records.jsonl"
    sample = json.loads((EXTERNAL / "sample.json").read_text())
    indices = []
    for row in rows(mmlu):
        meta = row["_meta"]
        assert meta["split"] == "test"
        indices.append(meta["row"])
        key, group = state_key(row["state"]), meta["group_id"]
        if key in seen or group in groups:
            overlaps["external-mmlupro"] += 1
            continue
        seen.add(key)
        groups.add(group)
        q, = row["questions"].values()
        assert q["type"] == "choice" and q["label"] in q["criteria"]
        question = {k: q[k] for k in ("type", "instructions", "criteria")}
        cases.append(dict(id=meta["id"], suite="external-mmlupro", scenario=meta["category"], target=q["label"],
                          group=group, request=dict(state=row["state"], questions={"q": question})))
    assert indices == sample["indices"] and len(indices) == 1000
    assert len({r["id"] for r in cases}) == len(cases)
    out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases)
    (out / "cases.jsonl").write_text(body)
    manifest = dict(suites=Counter(r["suite"] for r in cases), scenarios=Counter(r["scenario"] for r in cases),
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*BLOCK, *LEGACY.values(), mmlu, EXTERNAL / "sample.json"]},
                    cases_sha256=hashlib.sha256(body.encode()).hexdigest(), external_revision=sample["revision"],
                    external_input=len(indices), overlaps_with_prior_sets=dict(overlaps))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(out):
    cases = {r["id"]: r for r in rows(out / "cases.jsonl")}
    predictions = {}
    for model in ("BF16", "M1-corrected", "M1-token-Q5_K"):
        hits = {}
        for row in rows(out / model / "results.jsonl"):
            if "case_id" not in row:
                continue
            ident = row["case_id"]
            a = row["response"]["answers"]["q"]
            if a["type"] == "noul":
                p = {"yes": a["noul"], "no": 1 - a["noul"]}
            else:
                p = a["probabilities"]
            assert ident not in hits and cases[ident]["target"] in p
            hits[ident] = max(p, key=p.get) == cases[ident]["target"]
        assert hits.keys() == cases.keys()
        predictions[model] = hits
    counts = defaultdict(Counter)
    for ident, c in cases.items():
        for label in (c["suite"], c["suite"] + "/" + c["scenario"]):
            n = counts[label]
            n["n"] += 1
            for model, hits in predictions.items():
                n[model] += hits[ident]
    (out / "accuracy.json").write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "summarize"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "prepare" else summarize)(args.output)
