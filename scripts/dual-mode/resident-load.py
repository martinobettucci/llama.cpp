"""Measure synchronized HTTP bursts against one resident dual-mode CUDA process."""
import argparse
import concurrent.futures
import http.client
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOCK = time.monotonic
CASES = ["Le client a été facturé deux fois et demande un remboursement.",
         "Le client veut uniquement changer son adresse, sans demander de remboursement."]
QUESTION = {"q": {"type": "noul", "instructions": "Le client demande-t-il un remboursement ?"}}
CHATS = ["Explain why the sky appears blue, in English.", "Explain how a bicycle stays upright, in English."]


def get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def invoke(port, kind, case, barrier=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    row = dict(kind=kind, case=case)
    if kind == "llm":
        route = "/v1/chat/completions"
        payload = dict(model="gemma", messages=[dict(role="user", content=CHATS[case])],
                       temperature=0, seed=42, max_tokens=32, ignore_eos=True, cache_prompt=False,
                       stream=True, stream_options=dict(include_usage=True))
    else:
        route = "/v1/systemone"
        payload = dict(state=CASES[case], questions=QUESTION)
    body = json.dumps(payload).encode()
    try:
        conn.connect()
        if barrier:
            barrier.wait(timeout=20)
        row["start"] = CLOCK()
        conn.request("POST", route, body, {"Content-Type": "application/json"})
        reply = conn.getresponse()
        row["http"] = reply.status
        if reply.status != 200:
            raise ValueError(reply.read(800).decode())
        if kind == "decision":
            data = json.load(reply)
            row.update(prob=data["answers"]["q"]["noul"], tokens=data["usage"]["output_tokens"])
            if row["tokens"] != 0 or not 0 <= row["prob"] <= 1:
                raise ValueError("invalid decision")
        else:
            done = False
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                value = line.partition(b":")[2].strip()
                if value == b"[DONE]":
                    done = True
                    break
                event = json.loads(value)
                if any(c["delta"].get("content") for c in event["choices"]) and "ttft_ms" not in row:
                    row["ttft_ms"] = (CLOCK() - row["start"]) * 1000
                if event.get("usage"):
                    row["tokens"] = event["usage"]["completion_tokens"]
            if not done or row.get("tokens") != 32 or "ttft_ms" not in row:
                raise ValueError("incomplete 32-token stream")
    except Exception as exc:
        row["error"] = repr(exc)
        if barrier and "start" not in row:
            barrier.abort()
    finally:
        row["end"] = CLOCK()
        conn.close()
    return row


def sample(pid):
    query = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                     "--format=csv,noheader,nounits"], text=True)
    vram = [int(mib) for line in query.splitlines() for p, mib in [line.split(",")] if int(p) == pid]
    if len(vram) != 1:
        raise RuntimeError(f"expected one GPU allocation for server PID {pid}")
    pss = Path(f"/proc/{pid}/smaps_rollup").read_text()
    return dict(at=CLOCK(), pid=pid, vram_mib=vram[0], pss_kib=int(re.search(r"^Pss:\s+(\d+)", pss, re.M)[1]))


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    return dict(n=len(values), p50=round(statistics.median(values), 2),
                p95=round(values[math.ceil(.95 * len(values)) - 1], 2))


def summary(rows, waves, peaks):
    good = [r for r in rows if "error" not in r]
    return dict(requests=len(rows), errors=len(rows) - len(good),
                req_s=round(len(good) / sum(waves), 2), peak_slots=max(peaks),
                llm_ms=quantiles([(r["end"]-r["start"])*1000 for r in good if r["kind"]=="llm"]),
                decision_ms=quantiles([(r["end"]-r["start"])*1000 for r in good if r["kind"]=="decision"]),
                ttft_ms=quantiles([r["ttft_ms"] for r in good if r["kind"]=="llm"]))


def slot_peak(lines):
    active = set()
    peak = 0
    for line in lines:
        if match := re.search(r"slot (?:launch_slot_| +release): id\s+(\d+)", line):
            if " | processing task," in line:
                active.add(match[1])
            elif " | stop processing:" in line:
                active.discard(match[1])
            peak = max(peak, len(active))
    return peak


def measure(proc, port, args, report):
    for _ in range(900):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        try:
            get(port, "/health")
            break
        except (OSError, RuntimeError):
            time.sleep(.2)
    else:
        raise TimeoutError("server readiness")
    report["startup_s"] = CLOCK() - report["spawn"]
    props = get(port, "/props")
    report.update(pid=proc.pid, weights=props["decision_weights"], slots=props["total_slots"])
    weights = report["weights"]
    assert min(weights["head_arena_bytes"], weights["adapter_buffer_bytes"]) > 0
    assert report["slots"] == 64
    report["control"] = controls = [invoke(port, kind, i) for i in range(2) for kind in ("decision", "llm")]
    if any("error" in r for r in controls):
        raise ValueError(controls)
    expected = {r["case"]: r["prob"] for r in controls if r["kind"] == "decision"}
    assert expected[0] > .5 > expected[1], expected
    report["before_idle"] = sample(proc.pid)
    time.sleep(args.idle_seconds)
    report["after_idle"] = sample(proc.pid)
    report["post_idle"] = invoke(port, "decision", 0)
    if abs(report["post_idle"]["prob"] - expected[0]) > .001:
        raise ValueError(report["post_idle"])
    cells = {}
    report["cells"] = cells
    schedule = [(n, q) for n in (2, 4, 8, 16, 32, 64) for q in range(1, 5)]
    rand = random.Random(7141)
    with (args.output/"requests.jsonl").open("w") as raw, (args.output/"server.log").open() as log:
        log.seek(0, 2)
        for n, q in schedule:
            rows, waves, peaks = [], [], []
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                for repeat in range(args.waves):
                    llms = ((repeat+1)*n*q)//4 - (repeat*n*q)//4
                    kinds = ["llm"]*llms + ["decision"]*(n-llms)
                    rand.shuffle(kinds)
                    barrier = threading.Barrier(n)
                    jobs = [pool.submit(invoke, port, k, (i+repeat)%2, barrier) for i,k in enumerate(kinds)]
                    batch = [j.result() for j in jobs]
                    for r in batch:
                        r.update(clients=n, llm_quarters=q, wave=repeat)
                        if r["kind"]=="decision" and "error" not in r and abs(r["prob"]-expected[r["case"]]) > .001:
                            r["error"] = "decision probability differs from isolated control by more than 0.001"
                        raw.write(json.dumps(r)+"\n")
                    raw.flush()
                    starts = [r["start"] for r in batch if "start" in r]
                    waves.append(max(r["end"] for r in batch)-min(starts) if starts else 20)
                    rows.extend(batch)
                    peaks.append(slot_peak(log.readlines()))
            cell = summary(rows, waves, peaks)
            cell["memory"] = sample(proc.pid)
            cells[f"{n}/{q}"] = cell
            print(n, q, cell, flush=True)
            (args.output/"results.json").write_text(json.dumps(report, indent=2)+"\n")
    report["end_weights"] = get(port, "/props")["decision_weights"]
    report["model_loads"] = (args.output/"server.log").read_text().count("load_model: loading model")
    if report["model_loads"] != 1 or weights != report["end_weights"]:
        raise RuntimeError("resident model or decision allocations changed")
    if any(cell["errors"] for cell in cells.values()):
        raise ValueError("request failures in matrix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--idle-seconds", type=int, default=15)
    parser.add_argument("--gpu-ple", action="store_true",
                        help="place the per-layer token embedding table on CUDA0")
    args = parser.parse_args()
    if args.waves < 2 or args.waves % 2:
        parser.error("use an even number of waves >= 2 for exact two-client mixtures")
    args.output.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(HERE/"serve-resident.sh"), str(args.binary.resolve()), str(args.bundle.resolve()), "--port", str(port)]
    if args.gpu_ple:
        cmd.extend(["-ot", r"^per_layer_token_embd\.weight$=CUDA0"])
    report = dict(command=cmd, spawn=CLOCK(), waves=args.waves, idle_seconds=args.idle_seconds,
                  gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], text=True).strip())
    report["model"] = str(Path(os.environ.get("DUAL_MODE_MODEL", args.bundle/"gemma-4-E2B-it-Q4_M1.gguf")).resolve())
    report["decision_config"] = str(Path(os.environ.get("DUAL_MODE_CONFIG", args.bundle/"decision-config.json")).resolve())
    with (args.output/"server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            measure(proc, port, args, report)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            report["exit"] = proc.returncode
            (args.output/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
