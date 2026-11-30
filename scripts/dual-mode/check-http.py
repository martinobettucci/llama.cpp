"""Exercise both API families over loopback on one local CUDA server."""
import argparse
from contextlib import contextmanager
import json
import math
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def call(base, route, payload=None, headers=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(base + route, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def decision_error(base, payload, status):
    try:
        call(base, "/v1/systemone", payload)
    except HTTPError as error:
        with error:
            details = json.load(error)["error"]
            if error.code != status or not details.get("message"):
                raise
            return dict(status=error.code, type=details["type"])
    raise ValueError("unexpected successful response to invalid decision request")


def counters(base):
    keys = {"llamacpp:n_decode_total", "llamacpp:tokens_predicted_total"}
    with urlopen(base + "/metrics", timeout=10) as response:
        pairs = [line.split() for line in response.read().decode().splitlines()]
    return {name: int(float(value)) for pair in pairs if len(pair) == 2
            for name, value in [pair] if name in keys}


def check_stream_overlap(base, request):
    prompt = {"model": "gemma", "prompt": "Count from 1 to 500, one number per line.\n1\n2\n",
              "max_tokens": 192, "temperature": 0, "seed": 42, "ignore_eos": True, "cache_prompt": False}
    control = call(base, "/v1/completions", prompt)["choices"][0]["text"]
    decision = {"state": request["state"], "questions": {"remboursement": request["questions"]["remboursement"]}}
    expected = call(base, "/v1/systemone", decision)["answers"]["remboursement"]["noul"]
    req = Request(base + "/v1/completions", data=json.dumps(dict(prompt, stream=True)).encode(),
                  headers={"Content-Type": "application/json"})
    fragments = []
    overlap = None
    done = False
    with urlopen(req, timeout=60) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            fragment = json.loads(data)["choices"][0]["text"]
            fragments.append(fragment)
            if overlap is not None or not fragment:
                continue
            active = [s for s in call(base, "/slots") if s["is_processing"]]
            if len(active) != 1:
                raise ValueError("expected a single active generation at the first stream fragment")
            slot = active[0]
            start = time.monotonic()
            actual = call(base, "/v1/systemone", decision)
            elapsed = time.monotonic() - start
            after = next(s for s in call(base, "/slots") if s["id"] == slot["id"])
            if not after["is_processing"] or after["id_task"] != slot["id_task"]:
                raise ValueError(f"decision finished after the generation slot was released ({elapsed:.3f}s)")
            probability = actual["answers"]["remboursement"]["noul"]
            if abs(probability - expected) > 0.001 or actual["usage"]["output_tokens"] != 0:
                raise ValueError("decision during streaming differs from the isolated control")
            overlap = dict(stream_task=slot["id_task"], slot=slot["id"], decision_seconds=elapsed,
                           tokens_before=slot["next_token"][0]["n_decoded"],
                           tokens_after=after["next_token"][0]["n_decoded"],
                           noul=probability, control_noul=expected, decision_output_tokens=0)
    if overlap is None or not done or "".join(fragments) != control:
        raise ValueError("stream did not finish with the isolated control's text")
    return overlap


def chat_request():
    return {"model": "gemma", "messages": [{"role": "user", "content": "Say hello in English."}],
            "max_tokens": 16, "temperature": 0, "seed": 42}


def check(base, request, use_sdk):
    models = call(base, "/v1/models")
    if "gemma" not in [row["id"] for row in models["data"]]:
        raise ValueError("missing model alias")
    chat = chat_request()
    before = call(base, "/v1/chat/completions", chat)["choices"][0]["message"]["content"]
    weights = call(base, "/props")["decision_weights"]
    if weights["architecture"] != "d1a-pointer-v1" or min(weights["adapter_buffer_bytes"], weights["head_arena_bytes"]) <= 0:
        raise ValueError("missing D1A weight allocations from /props")
    start = counters(base)
    decision = call(base, "/v1/systemone", request)
    end = counters(base)
    passes = end["llamacpp:n_decode_total"] - start["llamacpp:n_decode_total"]
    generated = end["llamacpp:tokens_predicted_total"] - start["llamacpp:tokens_predicted_total"]
    if passes < 1 or generated != 0:
        raise ValueError(f"unexpected scheduler counters for decision: {passes} calls, {generated} generated tokens")
    answers = decision["answers"]
    if (decision["usage"]["output_tokens"] != 0 or set(answers) != set(request["questions"])
            or answers["service"]["choice"] != "facturation" or not 0.5 < answers["remboursement"]["noul"] <= 1):
        raise ValueError(f"unexpected decision: {decision}")
    for key in ("service", "priorité"):
        p = answers[key]["probabilities"]
        if not all(0 <= v <= 1 for v in p.values()) or not math.isclose(sum(p.values()), 1, abs_tol=1e-6):
            raise ValueError(f"invalid probabilities for {key}")
    after = call(base, "/v1/chat/completions", chat)["choices"][0]["message"]["content"]
    completion = call(base, "/v1/completions", {"model": "gemma", "prompt": "One two", "max_tokens": 5,
                                               "temperature": 0})["choices"][0]["text"]
    if not before or before != after or not completion:
        raise ValueError("missing completion or changed deterministic chat")
    invalid = {
        "empty_questions": {},
        "unknown_type": {"q": {"type": "unknown", "instructions": "Select a value"}},
        "invalid_score_levels": {"q": {"type": "score", "instructions": "Rate the issue", "criteria": 4}},
        "too_many_options": {"q": {"type": "choice", "instructions": "Choose one",
                                   "criteria": {str(i): f"Option {i}" for i in range(256)}}},
    }
    rejected = {name: decision_error(base, {"state": "Example", "questions": questions}, 400)
                for name, questions in invalid.items()}
    if call(base, "/v1/systemone", request)["answers"] != answers:
        raise ValueError("a valid decision changed after invalid requests")
    results = dict(models=models, decision_weights=weights, chat_before=before, decision=decision, chat_after=after, completion=completion,
                   decision_decode_calls=passes, decision_generated_tokens=generated, rejected=rejected)
    if use_sdk:
        from d1a_client import Client
        client = Client(base, model="gemma")
        reply = client.decide(request["state"], request["questions"])
        if reply["answers"] != answers or reply["usage"]["output_tokens"] != 0:
            raise ValueError("D1A SDK response differs from the HTTP control")
        results["d1a_sdk"] = reply
    return results


@contextmanager
def running_server(cmd, base, log_path):
    with log_path.open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}")
                try:
                    if call(base, "/health").get("status") == "ok":
                        break
                except URLError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError("server readiness")
            yield server
            if server.poll() is not None:
                raise RuntimeError("server exited during checks")
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--d1a-sdk", action="store_true", help="also check the original D1A Python client on PYTHONPATH")
    parser.add_argument("--stream-concurrency", action="store_true", help="check progress of decisions during generation")
    parser.add_argument("--llm-only", action="store_true", help="also restart the same binary without decision weights")
    args = parser.parse_args()
    args.output.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    common = [str(args.binary.resolve()), "-m", str(args.model), "--alias", "gemma", "--host", "127.0.0.1",
           "--port", str(port), "--metrics", "--device", "CUDA0", "-ngl", "99", "-c", "2048", "-np", "2",
           "-b", "256", "-ub", "128", "-t", "2", "--threads-batch", "2", "--jinja", "--reasoning", "off"]
    cmd = [*common, "--decision-adapter",
           str(args.bundle / "adapter-f32.gguf"), "--decision-head", str(args.bundle / "head-f32.gguf"),
           "--decision-config", str(args.bundle / "decision-config.json")]
    request = Path(__file__).resolve().parents[2] / "examples/dual-mode/request.json"
    if args.stream_concurrency:
        cmd.append("--slots")
    payload = json.loads(request.read_text())
    with running_server(cmd, base, args.output / "server.log"):
        result = check(base, payload, args.d1a_sdk)
        if args.stream_concurrency:
            result["stream_overlap"] = check_stream_overlap(base, payload)
    if args.llm_only:
        with running_server(common, base, args.output / "llm-only.log"):
            chat = call(base, "/v1/chat/completions", chat_request())["choices"][0]["message"]["content"]
            if chat != result["chat_before"] or "decision_weights" in call(base, "/props"):
                raise ValueError("LLM-only mode changed chat or reported decision weights")
            error = decision_error(base, payload, 501)
            if error["type"] != "not_supported_error":
                raise ValueError("wrong LLM-only decision capability response")
            result["llm_only"] = dict(command=common, chat=chat, decision_error=error)
    (args.output / "results.json").write_text(json.dumps(dict(command=cmd, **result), indent=2) + "\n")


if __name__ == "__main__":
    main()
