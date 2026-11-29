"""Aggregate s1-bench results: report.py RESULTS_DIR SPLIT OUT_PREFIX [--gen GEN_SUMMARY.json] [--sizes SIZES.json]

Per variant: accuracy against labels, agreement with the original D1A on BF16 (argmax), mean KL(reference || native),
Brier, ECE, max |dp|, and paired bootstrap 95% intervals of accuracy and agreement differences against Q8_0 and Q4_K_M.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import ast  # noqa: E402

# metrics.py parses arguments at import time: take only its two parsing functions, unchanged.
_src = (Path.cwd() / "engine/scripts/dual-mode/metrics.py").read_text()
_tree = ast.parse(_src)
_tree.body = [n for n in _tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) or
              (isinstance(n, ast.FunctionDef) and n.name in ("distribution", "load_outputs"))]
_ns = {}
exec(compile(_tree, "metrics.py", "exec"), _ns)
distribution, load_outputs = _ns["distribution"], _ns["load_outputs"]

p = argparse.ArgumentParser()
p.add_argument("results", type=Path)
p.add_argument("split")
p.add_argument("out")
p.add_argument("--gen", type=Path)
p.add_argument("--sizes", type=Path)
a = p.parse_args()
cases = [json.loads(l) for l in Path(f"benchmarks/s1-bench/{a.split}.jsonl").read_text().splitlines()]
ref = load_outputs(a.results / f"reference-{a.split}.jsonl")
gen = json.loads(a.gen.read_text())["models"] if a.gen else {}
sizes = json.loads(a.sizes.read_text()) if a.sizes else None
ids = {c["id"] for c in cases}
if not cases or len(ids) != len(cases) or ids != ref.keys():
    raise ValueError("invalid split or reference coverage")


def vectors(rows):
    if rows.keys() != ids:
        raise ValueError("native result IDs differ from frozen cases")
    out = defaultdict(list)
    for c in cases:
        nat, rp = distribution(rows[c["id"]]), distribution(ref[c["id"]])
        keys = sorted(rp)
        if set(nat) != set(keys) or c["target"] not in nat:
            raise ValueError(f"option mismatch in {c['id']}")
        win, rwin = max(nat, key=nat.get), max(rp, key=rp.get)
        out["correct"].append(win == c["target"])
        out["ref_correct"].append(rwin == c["target"])
        out["agree"].append(win == rwin)
        out["kl"].append(sum(rp[k] * (math.log(max(rp[k], 1e-12)) - math.log(max(nat[k], 1e-12))) for k in keys))
        out["dp"].append(max(abs(nat[k] - rp[k]) for k in keys))
        out["brier"].append(sum((nat[k] - (k == c["target"])) ** 2 for k in keys))
        out["conf"].append(nat[win])
        out["suite"].append(c["suite"])
    return {k: np.array(v) for k, v in out.items()}


def ece(conf, correct, bins=10):
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[idx == b].mean() - correct[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def paired(x, y, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    d = x.astype(float) - y.astype(float)
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


variants = {}
for d in sorted(a.results.iterdir()):
    f = d / a.split / "results.jsonl"
    if f.exists():
        variants[d.name] = vectors(load_outputs(f))
anchor = next(iter(variants.values()))
summary = dict(split=a.split, n=len(cases), reference_accuracy=float(anchor["ref_correct"].mean()), variants={})
for name, v in variants.items():
    row = dict(accuracy=float(v["correct"].mean()), agreement=float(v["agree"].mean()), mean_kl=float(v["kl"].mean()),
               kl_p99=float(np.percentile(v["kl"], 99)), max_dp=float(v["dp"].max()), brier=float(v["brier"].mean()),
               ece=ece(v["conf"], v["correct"]))
    for base in ("Q8_0", "Q4_K_M"):
        if base in variants and base != name:
            row[f"accuracy_vs_{base}"] = paired(v["correct"], variants[base]["correct"])
            row[f"agreement_vs_{base}"] = paired(v["agree"], variants[base]["agree"])
    row["by_suite"] = {s: dict(n=int((v["suite"] == s).sum()), accuracy=float(v["correct"][v["suite"] == s].mean()),
                               agreement=float(v["agree"][v["suite"] == s].mean()), mean_kl=float(v["kl"][v["suite"] == s].mean()))
                       for s in sorted(set(v["suite"]))}
    backbone = name.split("+")[0]  # a distilled bundle chats with its backbone, D1A off
    if backbone in gen:
        row["generation"] = {k: gen[backbone].get(k) for k in ("mean_kl", "kl_p99", "top_token_percent", "perplexity", "bytes")}
    summary["variants"][name] = row
if a.split == "development" and sizes and a.gen:
    # Apply the recorded selection rule to backbone candidates using development only.
    by_name = {filename.removeprefix("gemma-Q4-").removesuffix(".gguf"): entry
               for filename, entry in sizes["variants"].items()}
    if not by_name or sizes["budget"] != gen["Q4_K_M"]["bytes"]:
        raise ValueError("invalid candidate inventory or stock size budget")
    candidates = {}
    for name in sorted(by_name.keys() | {"Q4_K_M", "Q4_WSP"}):
        chat = gen[name]
        size = chat["bytes"]
        if name in by_name and (size != by_name[name]["bytes"] or chat["sha256"] != by_name[name]["sha256"]):
            raise ValueError(f"size or digest mismatch for {name}")
        decision_digest = json.loads((a.results / name / a.split / "run.json").read_text())["backbone_sha256"]
        if decision_digest != chat["sha256"]:
            raise ValueError(f"chat and decision measurements used different weights for {name}")
        if size <= sizes["budget"] and chat["mean_kl"] <= gen["Q4_K_M"]["mean_kl"]:
            candidates[name] = summary["variants"][name]["mean_kl"]
    summary["backbone_selection"] = dict(eligible=candidates, selected=min(candidates, key=candidates.get),
                                         budget_bytes=sizes["budget"], max_chat_kl=gen["Q4_K_M"]["mean_kl"])
Path(a.out + ".json").write_text(json.dumps(summary, indent=2) + "\n")

lines = [f"Split `{a.split}`, {len(cases)} questions. Reference: original D1A on BF16 (Torch), "
         f"{100 * summary['reference_accuracy']:.2f}% correct.", "",
         "| Variant | Correct | Agree with D1A-BF16 | Mean KL | Brier | ECE | Δ correct vs Q8_0 [95% CI] | Δ agree vs Q8_0 [95% CI] | Chat KL | Same top token |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
num = lambda x, f, unit="": "base" if x is None else f"{x:{f}}{unit}"
fmt = lambda t: f"{100 * t[0]:+.2f} [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]" if t else "-"
for name, r in summary["variants"].items():
    g = r.get("generation") or {}
    lines.append(f"| {name} | {100 * r['accuracy']:.2f}% | {100 * r['agreement']:.2f}% | {r['mean_kl']:.4f} | {r['brier']:.4f} | "
                 f"{100 * r['ece']:.2f}% | {fmt(r.get('accuracy_vs_Q8_0'))} | {fmt(r.get('agreement_vs_Q8_0'))} | "
                 f"{num(g.get('mean_kl'), '.4f')} | {num(g.get('top_token_percent'), '.2f', '%')} |")
suites = sorted({s for r in summary["variants"].values() for s in r["by_suite"]})
lines += ["", "Correct answers by suite:", "", "| Variant | " + " | ".join(f"{s} ({anchor['suite'].tolist().count(s)})" for s in suites) + " |",
          "|---|" + "---:|" * len(suites)]
for name, r in summary["variants"].items():
    lines.append(f"| {name} | " + " | ".join(f"{100 * r['by_suite'][s]['accuracy']:.1f}%" for s in suites) + " |")
Path(a.out + ".md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
