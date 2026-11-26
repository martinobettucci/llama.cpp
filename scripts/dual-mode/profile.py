"""Sample Linux PSS for one or more real processes during a synchronized workload."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

FIELDS = ("Rss", "Pss", "Pss_Anon", "Pss_File", "Private_Clean", "Private_Dirty", "Shared_Clean", "Shared_Dirty", "SwapPss")


def sample(processes):
    samples = []
    for proc in processes:
        try:
            lines = Path(f"/proc/{proc.pid}/smaps_rollup").read_text().splitlines()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields = {key: 1024 * int(rest.split()[0]) for line in lines if ":" in line
                  for key, rest in [line.split(":", 1)] if key in FIELDS}
        if fields:
            samples.append(fields)
    if len(samples) != len(processes):
        return None
    return {key: sum(p.get(key, 0) for p in samples) for key in FIELDS}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workload", type=Path, help="JSON list of commands, each an argv array")
parser.add_argument("output", type=Path)
args = parser.parse_args()
commands = json.loads(args.workload.read_text())
if not commands or not all(isinstance(c, list) and c and all(isinstance(s, str) for s in c) for c in commands):
    raise ValueError("expected at least one argv array")
started = time.monotonic()
processes = []
logs = []
peak = {}
synchronized = None
try:
    with tempfile.TemporaryDirectory() as directory:
        gates = [Path(directory) / str(i) for i in range(len(commands))]
        for command, gate in zip(commands, gates):
            logs.append(args.output.with_suffix(f".{gate.name}.log").open("w"))
            processes.append(subprocess.Popen(command, env=dict(os.environ, DUAL_MODE_MEMORY_GATE=str(gate)),
                                              stdout=logs[-1], stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in processes):
            current = sample(processes)
            if current and current["Pss"] > peak.get("Pss", 0):
                peak = current
            if synchronized is None and all(g.with_suffix(".ready").exists() for g in gates):
                synchronized = current
                for gate in gates:
                    gate.touch()
            if any(p.returncode not in (None, 0) or (p.returncode is not None and synchronized is None) for p in processes):
                raise RuntimeError("workload failed; inspect the process log")
            time.sleep(.1)
        if not synchronized or any(p.wait() for p in processes):
            raise RuntimeError("incomplete synchronized workload")
finally:
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
    for log in logs:
        log.close()
args.output.write_text(json.dumps(dict(commands=commands, seconds=time.monotonic()-started,
                                      synchronized_resident_bytes=synchronized,
                                      peak_sample_by_total_pss_bytes=peak), indent=2) + "\n")
