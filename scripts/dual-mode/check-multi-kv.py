"""Separate CUDA batch-shape effects from cross-route KV effects in multiquestion decisions."""
import argparse
import json
from pathlib import Path
import runpy
import socket

here = Path(__file__).resolve().parent
kv = runpy.run_path(str(here / "check-kv.py"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("bundle", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--size", choices=("E2B", "E4B"), required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
baseline = json.loads((here.parents[1] / "examples/dual-mode/request.json").read_text())
chat, decision, change = kv["request_sequence"](baseline)
group = dict(baseline, state=decision["state"], return_cache_stats=True)
changed = dict(group, questions={**group["questions"], **change["questions"]})
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
results = {}
failures = []


def diff(row, control):
    if row["answer"] != control["answer"] or row["scores"].keys() != control["scores"].keys():
        raise ValueError("changed discrete choice or option labels")
    return max(abs(p - control["scores"][k]) for k, p in row["scores"].items())


for ubatch in (1, 128):
    cmd = [str(here / "serve-resident.sh"), str(args.binary.resolve()), str(args.bundle.resolve()),
           "--size", args.size, "--port", str(port), "-np", "4", "-c", "8192", "-b", "256", "-ub", str(ubatch)]
    rows = {}
    with kv["http"]["running_server"](cmd, base, args.output / f"batch-{ubatch}.log"):
        for mode in ("cold", "isolated", "interleaved"):
            for name, payload in (("initial", group), ("changed", changed), ("repeat", changed)):
                if name == "changed" and mode == "interleaved":
                    kv["observe"](base, kv["CHAT"], dict(chat, cache_salt=mode))
                row = kv["observe"](base, kv["DECIDE"], dict(payload, cache_prompt=mode != "cold", cache_salt=mode))
                rows[f"{mode}/{name}"] = row
                if mode == "cold" and row["cached"] or mode != "cold" and not row["cached"]:
                    failures.append(f"{ubatch}/{mode}/{name}: invalid cache counts")
    deltas = {}
    for name in ("initial", "changed", "repeat"):
        cold, isolated, mixed = (rows[f"{mode}/{name}"] for mode in ("cold", "isolated", "interleaved"))
        error = diff(mixed, cold)
        switch = diff(mixed, isolated)
        deltas[name] = dict(cold_abs=error, isolated_cold_abs=diff(isolated, cold), switch_abs=switch)
        if ubatch == 1 and error > .001:
            failures.append(f"{name}: grouped and independent forwards differ by {error} with a single-token microbatch")
        if switch > .001 or error > deltas[name]["isolated_cold_abs"] + .001:
            failures.append(f"{ubatch}/{name}: interleaving introduced extra drift")
    results[ubatch] = dict(deltas=deltas, rows=rows)
    (args.output / "summary.json").write_text(json.dumps(dict(measurements=results, failures=failures), indent=2) + "\n")
if failures:
    raise ValueError(failures)
