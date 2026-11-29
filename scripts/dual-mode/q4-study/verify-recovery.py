"""Verify the November Q4 study from source rows and full probability vectors. Run from workspace root."""
import argparse
from collections import Counter
from functools import cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BENCH = Path("benchmarks/s1-bench")
RESULTS = Path("benchmarks/s1-results")
REF = Path("reference")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def unique(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {key}")
    return result


@cache
def source(path):
    return lines(path)


@cache
def jev(suite):
    return unique(source(REF / "jevbench/datasets/public" / f"{suite}.jsonl"), "id")


def verify_source(case):
    suite, *parts = case["id"].split("/")
    if suite.startswith("jevbench-"):
        row = jev(suite.removeprefix("jevbench-"))["/".join(parts)]
        question, target = row["question"], row["expected"]
    elif suite.startswith("strands-"):
        name = suite.removeprefix("strands-")
        row = source(REF / f"strands-decider/data/synthetic/{name}.jsonl")[int(parts[0])]
        keys = [key for key, _ in row["options"]]
        target = keys[row["label"]]
        question = dict(type=row["kind"], instructions=row["instructions"], criteria=dict(row["options"]))
        if row["kind"] == "noul":
            target = {"true": "yes", "false": "no"}[target]
    else:
        split, index, qid = parts
        row = source(REF / "kev/evals" / suite.removeprefix("kev-") / f"{split}.jsonl")[int(index)]
        question = row["questions"][qid]
        target = question["label"]
        if question["type"] == "noul":
            if type(target) is not bool:
                raise ValueError(case["id"])
            target = "yes" if target else "no"
    fields = {k: question[k] for k in ("type", "instructions", "criteria") if k in question}
    actual = case["request"]
    if (json.dumps(actual["state"]) != json.dumps(row["state"]) or actual["questions"] != {"q": fields}
            or str(target) != case["target"] or case["kind"] != question["type"]):
        raise ValueError(f"source mismatch: {case['id']}")
    if isinstance(fields.get("criteria"), dict) and list(fields["criteria"]) != list(actual["questions"]["q"]["criteria"]):
        raise ValueError(f"source option order mismatch: {case['id']}")


def outputs(path, ids):
    rows = unique([r for r in lines(path) if "case_id" in r], "case_id")
    if rows.keys() != ids:
        raise ValueError(f"case coverage differs in {path}")
    answer = {}
    for key, row in rows.items():
        a = row["response"]["answers"]["q"]
        p = a["noul"] if a["type"] == "noul" else None
        dist = a["probabilities"] if p is None else {"yes": p, "no": 1-p}
        if (row["response"]["usage"]["output_tokens"] != 0 or abs(sum(dist.values()) - 1) > 1e-5
                or not all(math.isfinite(x) and 0 <= x <= 1 for x in dist.values())):
            raise ValueError(f"invalid prediction for {key} in {path}")
        answer[key] = dist
    return answer


def measure(rows, teacher, cases):
    hits, agreement, divergence = [], [], []
    for key, case in cases.items():
        p, q = rows[key], teacher[key]
        if p.keys() != q.keys() or case["target"] not in p:
            raise ValueError(key)
        win = max(p, key=p.get)
        hits.append(win == case["target"])
        agreement.append(win == max(q, key=q.get))
        divergence.append(sum(v * math.log(v / max(p[k], 1e-12)) for k, v in q.items() if v > 0))
    return dict(n=len(hits), correct=sum(hits), agree=sum(agreement), mean_kl=float(np.mean(divergence)),
                p99_kl=float(np.percentile(divergence, 99)))


def paired_change(rows, baseline, teacher, cases):
    differences = []
    for k, c in cases.items():
        p, b, t = rows[k], baseline[k], teacher[k]
        hit = int(max(p, key=p.get) == c["target"]) - int(max(b, key=b.get) == c["target"])
        kl_delta = sum(v * math.log(max(b[j], 1e-12) / max(p[j], 1e-12)) for j, v in t.items() if v > 0)
        differences.append((hit, kl_delta))
    data = np.asarray(differences)
    rng = np.random.default_rng(7)
    # Paired question-level intervals, in blocks to bound host allocation.
    means = np.concatenate([data[rng.integers(0, len(data), (100, len(data)))].mean(1) for _ in range(40)])
    bounds = np.percentile(means, [2.5, 97.5], axis=0)
    return dict(won=int((data[:, 0] > 0).sum()), lost=int((data[:, 0] < 0).sum()),
                accuracy_difference=float(data[:,0].mean()), accuracy_ci95=bounds[:,0].tolist(),
                mean_kl_difference=float(data[:,1].mean()), mean_kl_ci95=bounds[:,1].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="root of the four recovery replays")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--distilled", type=Path)
    args = parser.parse_args()
    report = {}
    manifest = read(BENCH / "manifest.json")
    for split in ("development", "test"):
        path = BENCH / f"{split}.jsonl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cases = unique(lines(path), "id")
        expected = manifest["splits"][split]
        if digest != expected["sha256"] or len(cases) != expected["n"]:
            raise ValueError(f"frozen split changed: {split}")
        for case in cases.values():
            verify_source(case)
        ref = outputs(RESULTS / f"reference-{split}.jsonl", cases.keys())
        variants = {}
        report[split] = dict(sha256=digest, source_verified=len(cases), kinds=dict(Counter(c["kind"] for c in cases.values())),
                             reference=measure(ref, ref, cases), variants=variants)
        for directory in sorted(RESULTS.iterdir()):
            recorded = directory / split / "results.jsonl"
            if not recorded.is_file():
                continue
            old = outputs(recorded, cases.keys())
            stats = measure(old, ref, cases)
            variants[directory.name] = stats
            fresh = args.directory / directory.name
            if split == "test" and directory.name in ("Q4_K_M", "Q4_WSP", "M1", "M1+DISTILLED"):
                replay = outputs(fresh / "results.jsonl", cases.keys())
                stats["identical_vectors"] = sum(old[k] == replay[k] for k in cases)
                stats["replay"] = measure(replay, ref, cases)
                stats["device"] = read(fresh / "run.json")["device"]
                stats["max_probability_delta"] = max(abs(v - replay[k][a]) for k, p in old.items() for a,v in p.items())
        baseline = outputs(RESULTS / "M1" / split / "results.jsonl", cases.keys())
        for name, path in (("M1-token-Q5_K", args.candidate), ("M1+F32-distilled", args.distilled)):
            if path is None:
                continue
            current = outputs(path / split / "results.jsonl", cases.keys())
            variants[name] = measure(current, ref, cases)
            variants[name]["vs_M1"] = paired_change(current, baseline, ref, cases)
            if name == "M1+F32-distilled":
                archived = outputs(RESULTS / "M1+DISTILLED" / split / "results.jsonl", cases.keys())
                variants[name]["vs_archived_distillation"] = paired_change(current, archived, ref, cases)
        if args.candidate:
            g = read(args.candidate / f"generation-{split}/summary.json")
            report[split]["generation"] = {name: g["models"][name] for name in ("M1", "M1-token-Q5_K")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
