"""Measure marginal cache memory at equal context, model, requests and CUDA placement."""
import argparse
import json
from pathlib import Path
import re
import runpy
import socket

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("--size", required=True, choices=["E2B", "E4B"])
parser.add_argument("bundle", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
here = Path(__file__).resolve().parent
kv = runpy.run_path(str(here/"check-kv.py"))
request = json.loads((here.parents[1]/"examples/dual-mode/request.json").read_text())
chat, decision, changed = kv["request_sequence"](request)
args.output.mkdir(parents=True, exist_ok=False)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
measurements = []
for ram_mib in (0, 512):
    command = [str(here/"serve-resident.sh"), str(args.binary.resolve()),
               str(args.bundle.resolve()), "--size", args.size, "--port", str(port), "-np", "1", "-c", "4096",
               "-b", "256", "-ub", "128", "--cache-ram", str(ram_mib), "--log-verbosity", "4"]
    log = args.output/f"ram-{ram_mib}.log"
    with kv["http"]["running_server"](command, base, log) as proc:
        rows = [dict(stage="loaded", **kv["load"]["sample"](proc.pid))]
        for name, route, payload in (("chat_only", kv["CHAT"], chat), ("switch_decision", kv["DECIDE"], decision),
                                     ("return_chat", kv["CHAT"], chat), ("changed_question", kv["DECIDE"], changed)):
            observed = kv["observe"](base, route, payload)
            rows.append(dict(stage=name, input=observed["input"], cached=observed["cached"],
                             processed=observed["processed"], **kv["load"]["sample"](proc.pid)))
        want_hit = bool(ram_mib)
        if any(bool(r["cached"]) != want_hit for r in rows[-2:]):
            raise ValueError(f"unexpected hits at budget {ram_mib}: {rows[-2:]}")
    text = log.read_text()
    snapshots = [float(x) for x in re.findall(r"cache state: \d+ prompts, ([\d.]+) MiB", text)]
    serialized = [float(x) for x in re.findall(r"saving prompt with length \d+, total state size = ([\d.]+) MiB", text)]
    measurements.append(dict(budget_mib=ram_mib, rows=rows, host_snapshot_mib=snapshots,
                             live_sequence_serialized_mib=serialized, command=command))
(args.output/"summary.json").write_text(json.dumps(measurements, indent=2) + "\n")
