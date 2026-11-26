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


def gpu_bytes(processes):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"], text=True)
    pids = {proc.pid for proc in processes}
    return sum(int(used) * 1024**2 for line in output.splitlines()
               for pid, used in [line.split(",")] if int(pid) in pids)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workload", type=Path, help="JSON list of commands, each an argv array")
parser.add_argument("output", type=Path)
parser.add_argument("--nvidia", action="store_true", help="sample NVIDIA process VRAM once per second and at the warm gate")
args = parser.parse_args()
commands = json.loads(args.workload.read_text())
if not commands or not all(isinstance(c, list) and c and all(isinstance(s, str) for s in c) for c in commands):
    raise ValueError("expected at least one argv array")
started = time.monotonic()
processes = []
logs = []
peak = {}
synchronized = None
gpu = {}
next_gpu_sample = 0
try:
    with tempfile.TemporaryDirectory() as directory:
        gates = [Path(directory) / str(i) for i in range(len(commands))]
        for command, gate in zip(commands, gates):
            logs.append(args.output.with_suffix(f".{gate.name}.log").open("w"))
            processes.append(subprocess.Popen(command, env=dict(os.environ, DUAL_MODE_MEMORY_GATE=str(gate)),
                                              stdout=logs[-1], stderr=subprocess.STDOUT))
        while True:
            statuses = [p.poll() for p in processes]
            if any(s is not None and (s != 0 or synchronized is None) for s in statuses):
                raise RuntimeError("workload failed before completing the gate; inspect the process log")
            if all(s is not None for s in statuses):
                break
            if synchronized is None and time.monotonic() - started > 600:
                raise TimeoutError("workload did not reach the warm gate within ten minutes")
            current = sample(processes)
            if current and current["Pss"] > peak.get("Pss", 0):
                peak = current
            ready = synchronized is None and all(g.with_suffix(".ready").exists() for g in gates)
            if args.nvidia and (ready or time.monotonic() >= next_gpu_sample):
                used = gpu_bytes(processes)
                gpu["peak_sample_bytes"] = max(used, gpu.get("peak_sample_bytes", 0))
                if ready:
                    if used == 0:
                        raise RuntimeError("no NVIDIA compute allocation for warmed workload")
                    gpu["warm_bytes"] = used
                next_gpu_sample = time.monotonic() + 1
            if ready and current:
                synchronized = current
                for gate in gates:
                    gate.touch()
            time.sleep(.1)
        if not synchronized or any(p.wait() for p in processes):
            raise RuntimeError("incomplete synchronized workload")
finally:
    for proc in processes:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for log in logs:
        log.close()
args.output.write_text(json.dumps(dict(commands=commands, seconds=time.monotonic()-started,
                                      nvidia_process_memory=gpu,
                                      synchronized_resident_bytes=synchronized,
                                      peak_sample_by_total_pss_bytes=peak), indent=2) + "\n")
