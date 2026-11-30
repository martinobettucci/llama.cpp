"""Measure cross-route reuse for a long, real development document and a late edit."""
import argparse
import json
from pathlib import Path
import runpy
import socket

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
parser.add_argument("--size", required=True, choices=["E2B", "E4B"])
parser.add_argument("bundle", type=Path)
parser.add_argument("cases", type=Path, help="development JSONL with string states")
parser.add_argument("output", type=Path)
parser.add_argument("--max-state-tokens", type=int, default=6000, help="benchmark state-token limit")
args = parser.parse_args()
scripts = Path(__file__).resolve().parent
helpers = runpy.run_path(str(scripts / "check-kv.py"))
observe, http = helpers["observe"], helpers["http"]
chat_route, decision_route = helpers["CHAT"], helpers["DECIDE"]
args.output.mkdir(parents=True, exist_ok=False)
rows = [json.loads(s) for s in args.cases.read_text().splitlines()]
documents = sorted((r for r in rows if isinstance(r["request"]["state"], str)), key=lambda r: len(r["request"]["state"]))
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
cmd = [str(scripts / "serve-resident.sh"), str(args.binary.resolve()), str(args.bundle.resolve()),
       "--size", args.size, "--port", str(port), "-np", "2", "-c", "16384", "-b", "256", "-ub", "128"]
with http["running_server"](cmd, base, args.output/"server.log") as proc, (args.output/"results.jsonl").open("x", buffering=1) as report:
    # Use the longest state within the documented benchmark cap. The prompt and tail
    # use the same tokenizer as the server; character length only orders candidates.
    candidates = []
    for case in documents:
        ids = http["call"](base, "/tokenize", dict(content=case["request"]["state"], add_special=False))["tokens"]
        if len(ids) <= args.max_state_tokens:
            candidates.append((len(ids), case))
    if not candidates or max(n for n, _ in candidates) <= 512:
        raise ValueError("a document longer than the 512-token window and within the requested limit is required")
    length, case = max(candidates, key=lambda item: item[0])
    state = case["request"]["state"]
    chat = dict(http["chat_request"](), messages=[dict(role="user", content=state + "\nGive a short title.")],
                logprobs=True, max_tokens=1)
    d1 = dict(case["request"], return_cache_stats=True)
    changed = dict(d1, questions={"q": dict(type="noul", instructions="Is this a recipe for a cake?")})
    partial = dict(changed, state=state[:len(state) * 3 // 4] + " Record replaced after review.")
    opts = [("chat", chat_route, chat), ("initial", decision_route, d1),
            ("continued_chat", chat_route, dict(chat, messages=chat["messages"] + [
                dict(role="assistant", content="Document"), dict(role="user", content="Summarize again.")])),
            ("new_question", decision_route, changed), ("late_edit", decision_route, partial)]
    cold = {}
    isolated = {}
    failures = []
    for mode in ("cold", "isolated-chat", "isolated-decision", "interleaved"):
        for name, route, payload in opts:
            if mode == "isolated-chat" and route != chat_route or mode == "isolated-decision" and route != decision_route:
                continue
            row = observe(base, route, dict(payload, cache_salt=mode, cache_prompt=(mode != "cold")))
            record = dict(mode=mode, name=name, case_id=case["id"], state_tokens=length, **row, **helpers["load"]["sample"](proc.pid))
            if mode == "cold":
                if row["cached"]:
                    failures.append(f"{name}: cold control reused tokens")
                cold[name] = row
            elif mode.startswith("isolated"):
                isolated[name] = row
            else:
                ref = cold[name]
                ordinary = isolated[name]
                record["cold_max_abs"] = max(abs(v - ref["scores"][k]) for k, v in row["scores"].items())
                record["isolated_cold_max_abs"] = max(abs(v - ref["scores"][k]) for k, v in ordinary["scores"].items())
                record["switch_max_abs"] = max(abs(v - ordinary["scores"][k]) for k, v in row["scores"].items())
                if name in ("continued_chat", "new_question", "late_edit") and row["cached"] <= 512:
                    failures.append(f"{name}: only {row['cached']} tokens reused beyond the sliding window")
                if row["answer"] != ref["answer"] or row["answer"] != ordinary["answer"]:
                    failures.append(f"{name}: changed answer")
                if row["cached"] == ordinary["cached"] and record["switch_max_abs"] > 1e-5:
                    failures.append(f"{name}: mode switch changed a matched warm computation")
                tolerance = .03 if route == chat_route else .001
                if record["cold_max_abs"] > record["isolated_cold_max_abs"] + tolerance:
                    failures.append(f"{name}: excess drift relative to ordinary cache reuse")
            report.write(json.dumps(record) + "\n")
    (args.output/"summary.json").write_text(json.dumps(dict(failures=failures, state_tokens=length, case=case["id"]), indent=2) + "\n")
    if failures:
        raise ValueError(failures)
