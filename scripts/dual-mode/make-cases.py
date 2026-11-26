"""Build a deterministic JSONL evaluation set from three pinned source checkouts."""
import argparse
import json
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("references", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
cases = []


def add(source, row, state, question, target):
    cases.append({"id": f"{source}/{row}", "suite": source, "target": str(target),
                  "request": {"state": state, "questions": {"q": question}}})


def records(path):
    with (args.references / path).open() as f:
        for i, line in enumerate(f):
            yield i, json.loads(line)


for i, row in records("jevbench/datasets/public/original.jsonl"):
    add("jevbench-original", row["id"], row["state"], row["question"], row["expected"])

counts = Counter()
for i, row in records("kev/evals/v7/decision-v7/test.jsonl"):
    for name, source in row["questions"].items():
        q = source["type"]
        if counts[q] < 8 and len(source.get("criteria") or {}) <= 10 and len(str(row["state"])) <= 3000:
            question = {k: source[k] for k in ("type", "instructions", "criteria") if k in source}
            label = source["label"]
            if q == "noul":
                label = "yes" if label in (True, "true", "yes", 1) else "no"
            add("kev-v7-test", f"{i}-{name}", row["state"], question, label)
            counts[q] += 1

for i, row in records("strands-decider/data/synthetic/generated_v18_eval.jsonl"):
    if counts["strands"] < 12 and row["kind"] == "choice" and len(row["state"]) <= 6000:
        criteria = dict(row["options"])
        if len(criteria) != len(row["options"]):
            continue
        question = {"type": "choice", "instructions": row["instructions"], "criteria": criteria}
        add("strands-v18-generated", i, row["state"], question, list(criteria)[row["label"]])
        counts["strands"] += 1
args.output.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
