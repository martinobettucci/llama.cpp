"""Measure interleaved chat and decision prefix reuse on the real local HTTP routes."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import runpy
import secrets
import socket
import tempfile
import time

HERE = Path(__file__).resolve().parent
http = runpy.run_path(str(HERE / "check-http.py"))
load = runpy.run_path(str(HERE / "resident-load.py"))
CHAT = "/v1/chat/completions"
DECIDE = "/v1/systemone"


def observe(base, route, body, headers=None):
    start = time.monotonic()
    reply = http["call"](base, route, body, headers)
    elapsed = (time.monotonic() - start) * 1000
    usage = reply["usage"]
    timing = {}
    if route == CHAT:
        tokens = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        processed = reply["timings"]["prompt_n"]
        choice = reply["choices"][0]
        answer = choice["message"]["content"]
        scores = {str(i): row["logprob"] for i, row in enumerate(choice["logprobs"]["content"])}
        timing = {key: reply["timings"][key] for key in
                  ("prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second")}
    else:
        tokens = usage["input_tokens"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        processed = usage["input_tokens_details"]["processed_tokens"]
        answer = {}
        scores = {}
        for q, response in reply["answers"].items():
            if response["type"] == "noul":
                answer[q] = response["noul"] >= 0.5
            else:
                levels = response["probabilities"]
                answer[q] = response.get("choice", max(levels, key=levels.get))
            probs = response["probabilities"] if "probabilities" in response else {"true": response["noul"]}
            scores.update({f"{q}/{key}": value for key, value in probs.items()})
    if tokens != cached + processed or processed <= 0:
        raise ValueError(f"inconsistent scheduler counts {tokens=} {cached=} {processed=}")
    return dict(input=tokens, cached=cached, processed=processed, ms=elapsed, answer=answer, scores=scores, **timing)


def request_sequence(request):
    # The prefix contains different token positions, making a stale suffix observable.
    state = " ".join(f"The ledger records batch {i} as paid." for i in range(24))
    chat = dict(http["chat_request"](), messages=[dict(role="user", content=state + " Summarize in one word.")],
                logprobs=True, max_tokens=4)
    d1 = dict(request, state=state + " " + request["state"], return_cache_stats=True,
              questions={"service": request["questions"]["service"]})
    d2 = dict(d1, questions={"paid": dict(type="noul", instructions="Is batch 8 marked as unpaid?")})
    return chat, d1, d2


def verify(base, proc, args, out, calibration=None):
    template = json.loads((HERE.parents[1] / "examples/dual-mode/request.json").read_text())
    chat, d1, d2 = request_sequence(template)
    controls = {}
    samples = defaultdict(list)
    peak = {}
    with (out / "requests.jsonl").open("x", buffering=1) as rows:
        def request(name, route, payload, salt, mode, expected_hit=None):
            opts = dict(payload)
            if salt:
                opts["cache_salt"] = salt
            if mode == "cold":
                opts["cache_prompt"] = False
            row = observe(base, route, opts)
            memory = load["sample"](proc.pid)
            for key in ("vram_mib", "pss_kib"):
                peak[key] = max(peak.get(key, 0), memory[key])
            row.update(name=name, route=route, mode=mode, salt=salt, **memory)
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            if expected_hit is not None and bool(row["cached"]) != expected_hit:
                raise ValueError(f"{name} expected hit={expected_hit}, observed {row}")
            samples[mode + "/" + name].append(row["ms"])
            if mode == "cold":
                if row["cached"]:
                    raise ValueError(f"{name} cold control reused {row['cached']} tokens")
                controls[name] = row
            else:
                ref = controls[name]
                if row["answer"] != ref["answer"] or row["scores"].keys() != ref["scores"].keys():
                    raise ValueError(f"{name} changed the answer or readout positions")
                reference_rows = [ref] + [group[name] for group in (calibration or [])]
                for control in reference_rows:
                    if control["answer"] != row["answer"] or control["scores"].keys() != row["scores"].keys():
                        raise ValueError(f"{name} calibration control changed the answer or readout positions")
                # Compare to cold-only CUDA runs with different physical batch shapes. The
                # same quantized prompt can select different matrix kernels for a short tail.
                delta = max(max(0., min(c["scores"][k] for c in reference_rows) - v,
                                v - max(c["scores"][k] for c in reference_rows))
                            for k, v in row["scores"].items())
                tolerance = args.logprob_atol if route == CHAT else args.prob_atol
                if delta > tolerance:
                    raise ValueError(f"{name} cold/warm difference {delta} > {tolerance}")
            return row

        for trial in range(args.repetitions):
            for mode in (("cold",) if calibration is None else ("cold", "warm")):
                warm = mode == "warm"
                salt = "" if trial == 0 and warm else f"{trial}/{mode}"
                a = request("chat", CHAT, chat, salt, mode, False)
                request("decision", DECIDE, d1, salt, mode, False)
                extended = dict(chat, messages=chat["messages"] + [
                    dict(role="assistant", content=a["answer"]), dict(role="user", content="Which batch was first?")])
                request("continued_chat", CHAT, extended, salt, mode, warm)
                request("modified_decision", DECIDE, d2, salt, mode, warm)
                request("exact_decision", DECIDE, d2, salt, mode, warm)
                request("exact_chat", CHAT, extended, salt, mode, warm)
                request("second_client", CHAT, extended, salt + "/client2", mode, False)
                request("first_client", CHAT, extended, salt, mode, warm)
                partial = dict(chat, messages=[dict(role="user", content=chat["messages"][0]["content"].replace(
                    "batch 12", "batch X", 1))])
                request("partial_chat", CHAT, partial, salt, mode, warm)
    return dict(latency_ms={name: load["quantiles"](rows) for name, rows in samples.items()},
                peak_observed=peak, cold_controls=controls)


def check_eviction(base, cmd, chat, output):
    # Use one slot and a one-entry-sized RAM budget derived from a measured snapshot.
    log = output / "probe.log"
    with http["running_server"]([*cmd, "-np", "1", "--cache-ram", "512", "--log-verbosity", "4"], base, log):
        for salt in ("size-a", "size-b"):
            observe(base, CHAT, dict(chat, cache_salt=salt))
    matches = re.findall(r"cache state: 1 prompts, ([\d.]+) MiB", log.read_text())
    if not matches:
        raise ValueError("could not measure a RAM cache entry")
    budget = max(1, math.ceil(max(map(float, matches))))
    log = output / "eviction.log"
    with http["running_server"]([*cmd, "-np", "1", "--cache-ram", str(budget)], base, log):
        rows = [observe(base, CHAT, dict(chat, cache_salt=s)) for s in ("a", "b", "c", "a")]
    if any(r["cached"] for r in rows) or "removing oldest entry" not in log.read_text():
        raise ValueError("oldest prefix was not evicted under measured pressure")
    if any(r["answer"] != rows[0]["answer"] for r in rows[1:]):
        raise ValueError("changed output after eviction")
    return dict(budget_mib=budget, rows=rows)


def check_principals(base, cmd, chat, decision, output):
    owners = [secrets.token_hex(20) for _ in range(2)]
    results = {}
    with tempfile.NamedTemporaryFile("w") as keys:
        keys.write("\n".join(owners) + "\n")
        keys.flush()
        with http["running_server"]([*cmd, "--api-key-file", keys.name], base, output / "principals.log"):
            for route, payload in ((CHAT, chat), (DECIDE, decision)):
                rows = []
                for owner in (0, 1, 0):
                    headers = {"Authorization": "Bearer " + owners[owner]}
                    rows.append(observe(base, route, payload, headers))
                if [bool(r["cached"]) for r in rows] != [False, False, True]:
                    raise ValueError(f"cache crossed authenticated principals on {route}")
                results[route] = rows
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", choices=["E2B", "E4B"], required=True)
    parser.add_argument("--repetitions", type=int, default=24)
    parser.add_argument("--logprob-atol", type=float, default=0.03)
    parser.add_argument("--prob-atol", type=float, default=0.001)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--eviction", action="store_true")
    parser.add_argument("--check-principals", action="store_true")
    parser.add_argument("--calibrate", action="store_true", help="measure cold-only CUDA microbatch variation first")
    args = parser.parse_args()
    if args.repetitions < 1 or args.slots < 1 or args.cache_mib < 0:
        parser.error("invalid workload size")
    args.output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(HERE / "serve-resident.sh"), str(args.binary.resolve()), str(args.bundle.resolve()),
           "--size", args.size, "--port", str(port), "-c", "4096", "-np", str(args.slots),
           "-b", "256", "-ub", "128", "--cache-ram", str(args.cache_mib), "--slots"]
    calibration = []
    if args.calibrate:
        for ubatch in (1, 8):
            directory = args.output / f"cold-ubatch-{ubatch}"
            directory.mkdir()
            with http["running_server"]([*cmd, "-ub", str(ubatch)], base, directory / "server.log") as proc:
                opts = argparse.Namespace(**vars(args))
                opts.repetitions = 1
                control = verify(base, proc, opts, directory)
                calibration.append(control["cold_controls"])
    with http["running_server"](cmd, base, args.output / "server.log") as proc:
        result = verify(base, proc, args, args.output, calibration)
        if args.slots > 1:
            template = json.loads((HERE.parents[1] / "examples/dual-mode/request.json").read_text())
            result["overlap"] = http["check_stream_overlap"](base, template)
    template = json.loads((HERE.parents[1] / "examples/dual-mode/request.json").read_text())
    chat, decision, _ = request_sequence(template)
    if args.eviction:
        directory = args.output / "one-slot"
        directory.mkdir()
        with http["running_server"]([*cmd, "-np", "1"], base, directory / "server.log") as proc:
            opts = argparse.Namespace(**vars(args))
            opts.repetitions = 1
            result["one_slot"] = verify(base, proc, opts, directory, calibration)
        result["eviction"] = check_eviction(base, cmd, chat, args.output)
    if args.check_principals:
        result["principals"] = check_principals(base, cmd, chat, decision, args.output)
    (args.output / "summary.json").write_text(json.dumps(dict(command=cmd, **result), indent=2) + "\n")


if __name__ == "__main__":
    main()
