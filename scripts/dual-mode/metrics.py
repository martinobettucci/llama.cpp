"""Score each suite independently, requiring one complete response per case."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np


def load_outputs(path):
    by_id = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "case_id" in row:
            if row["case_id"] in by_id:
                raise ValueError("duplicate case " + row["case_id"])
            by_id[row["case_id"]] = row
    return by_id


def distribution(row):
    answers = row["response"]["answers"]
    answer = answers["q"]
    # Both pinned Strands references account for one output token per typed answer.
    strands = row.get("runtime") in ("strands-v1", "strands-v2")
    expected_tokens = len(answers) if strands else 0
    if row["response"]["usage"]["output_tokens"] != expected_tokens:
        raise ValueError("unexpected output token accounting for " + row["case_id"])
    if answer["type"] == "noul":
        p = {"yes": answer["noul"], "no": 1 - answer["noul"]}
    else:
        p = answer["probabilities"]
        if row.get("runtime") == "classone" and answer["type"] == "score":
            # The published ClassOne response numbers ordinal levels starting at one.
            if set(p) != {str(i) for i in range(1, len(p) + 1)}:
                raise ValueError("unexpected ClassOne rubric levels")
            p = {str(int(key) - 1): value for key, value in p.items()}
    # The Strands API rounds each public probability to four decimal places.
    # Normalize those rounded values for distribution metrics after checking the rounding bound.
    total = sum(p.values())
    tolerance = len(p) * 0.00005 + 1e-12 if strands else 1e-5
    if not p or any(not 0 <= v <= 1 for v in p.values()) or abs(total - 1) > tolerance:
        raise ValueError("invalid distribution")
    return {k: v / total for k, v in p.items()} if strands else p


def summarize(cases, rows, reference, boundary_margin):
    hits, conf, brier, nll, elapsed = [], [], [], [], []
    agreement, kl, delta, ref_hits = [], [], [], []
    margins, flips, ref_brier = [], [], []
    for case in cases:
        identifier, target = case["id"], case["target"]
        row = rows[identifier]
        p = distribution(row)
        winner = max(p, key=p.get)
        hits.append(winner == target)
        conf.append(p[winner])
        brier.append(sum((v - (k == target))**2 for k, v in p.items()))
        nll.append(-math.log(max(p[target], 1e-300)))
        elapsed.append(row["seconds"])
        if reference:
            ref = distribution(reference[identifier])
            if row["response"]["answers"]["q"]["type"] != reference[identifier]["response"]["answers"]["q"]["type"] or p.keys() != ref.keys():
                raise ValueError("mismatched labels for " + identifier)
            best = max(ref, key=ref.get)
            agreement.append(winner == best)
            ordered = sorted(ref.values(), reverse=True)
            margin = ordered[0] - (ordered[1] if len(ordered) > 1 else 0.)
            margins.append(margin)
            ref_brier.append(sum((v - (k == target))**2 for k, v in ref.items()))
            if best != winner:
                flips.append(dict(case_id=identifier, target=target, reference=best, native=winner,
                                  reference_margin=margin, native_probabilities=p, reference_probabilities=ref))
            ref_hits.append(best == target)
            kl.append(sum(v * math.log(v / max(1e-300, p[k])) for k, v in ref.items() if v > 0))
            delta.append(max(abs(ref[k]-p[k]) for k in p))
    bins = np.minimum(9, (np.array(conf) * 10).astype(int))
    ece = sum(abs(sum(hits[i]-conf[i] for i in np.flatnonzero(bins == k))) for k in range(10))/len(hits)
    result = dict(n=len(hits), accuracy=np.mean(hits), brier=np.mean(brier), nll=np.mean(nll), ece=ece,
                  seconds_p50_p95_p99=np.percentile(elapsed, [50, 95, 99]).tolist(),
                  decisions_per_second=len(hits)/sum(elapsed),
                  output_tokens=sum(rows[c["id"]]["response"]["usage"]["output_tokens"] for c in cases))
    if reference:
        outside = np.array(margins) > boundary_margin
        result.update(reference_accuracy=np.mean(ref_hits), reference_brier=np.mean(ref_brier),
                      boundary_margin=boundary_margin, outside_boundary_n=int(outside.sum()),
                      outside_boundary_agreement=float(np.mean(np.array(agreement)[outside])) if outside.any() else None,
                      near_boundary_n=int((~outside).sum()), argmax_flips=flips, agreement=np.mean(agreement), kl_reference_to_cpp=np.mean(kl),
                      max_probability_error=max(delta), accuracy_delta=np.mean(hits)-np.mean(ref_hits))
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cases", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--reference", type=Path)
parser.add_argument("--boundary-margin", type=float, default=.05,
                    help="a case is outside the boundary when the top two reference probabilities differ by more than this value")
args = parser.parse_args()
if not 0 <= args.boundary_margin <= 1:
    parser.error("--boundary-margin must be in [0,1]")
groups = defaultdict(list)
rows = load_outputs(args.results)
reference = load_outputs(args.reference) if args.reference else None
cases = [json.loads(line) for line in args.cases.read_text().splitlines()]
ids = {case["id"] for case in cases}
if len(ids) != len(cases) or ids != rows.keys() or (reference is not None and ids != reference.keys()):
    raise ValueError("case IDs must match exactly across all inputs")
for case in cases:
    groups[case["suite"]].append(case)
print(json.dumps({name: summarize(items, rows, reference, args.boundary_margin) for name, items in groups.items()}, indent=2))
