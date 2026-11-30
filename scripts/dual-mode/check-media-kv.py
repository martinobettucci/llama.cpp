"""Check media identity and prefix reuse in a dual-mode loopback server."""
import argparse
import json
from pathlib import Path
import runpy
import socket

HERE = Path(__file__).resolve().parent
kv = runpy.run_path(str(HERE / "check-kv.py"))
http = kv["http"]
observe = kv["observe"]
CHAT, DECIDE = kv["CHAT"], kv["DECIDE"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("clips", type=Path, help="cases from make-media-cases.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", required=True, choices=["E2B", "E4B"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [str(HERE / "serve-resident.sh"), str(args.binary.resolve()), str(args.bundle.resolve()),
           "--size", args.size, "--mmproj", str(args.bundle/"mmproj-F16.gguf"),
           "--port", str(port), "-np", "2", "-c", "8192", "-b", "512", "-ub", "512"]
    image_cases = HERE.parents[1] / "tests/dual-mode-image-cases.jsonl"
    cases = [json.loads(l) for p in (image_cases, args.clips) for l in p.read_text().splitlines()]
    suites = {name: [r for r in cases if r["id"] in (name + "/red", name + "/blue")] for name in ("image-color", "audio", "video")}
    with http["running_server"](cmd, base, args.output/"server.log") as proc, (args.output/"requests.jsonl").open("x", buffering=1) as log:
        def record(name, route, opts, **extra):
            row = observe(base, route, dict(opts, **extra))
            log.write(json.dumps(dict(name=name, **row, **kv["load"]["sample"](proc.pid))) + "\n")
            return row

        for suite, rows in suites.items():
            if len(rows) != 2:
                raise ValueError(f"missing paired {suite} fixtures")
            sources = [dict(r["request"], return_cache_stats=True) for r in rows]
            controls = [record(suite + "/cold", DECIDE, b, cache_prompt=False, cache_salt=suite + "/cold") for b in sources]
            warm = [record(suite + "/initial", DECIDE, sources[0], cache_salt=suite)]
            chat = dict(http["chat_request"](), logprobs=True, max_tokens=4, cache_salt=suite)
            if suite == "image-color":
                chat["messages"] = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": sources[0]["images"][0]}},
                    {"type": "text", "text": "Name the color in one word."}]}]
            cold_chat = record(suite + "/chat-cold", CHAT, chat, cache_prompt=False, cache_salt=suite + "/chat-cold")
            record(suite + "/chat", CHAT, chat)
            repeated = record(suite + "/repeated", DECIDE, sources[0], cache_salt=suite)
            switched = record(suite + "/changed-media", DECIDE, sources[1], cache_salt=suite)
            hot_chat = record(suite + "/chat-repeat", CHAT, chat)
            if repeated["cached"] <= switched["cached"] or repeated["cached"] == 0:
                raise ValueError(f"identical and changed media have invalid KV counts in {suite}")
            if not hot_chat["cached"] or hot_chat["answer"] != cold_chat["answer"]:
                raise ValueError(f"chat cache did not survive media decision in {suite}")
            for measured, cold in zip([warm[0], repeated, switched], [controls[0], *controls]):
                if measured["answer"] != cold["answer"] or measured["scores"].keys() != cold["scores"].keys():
                    raise ValueError(f"media decision changed on {suite}")
                if max(abs(v - cold["scores"][k]) for k, v in measured["scores"].items()) > .01:
                    raise ValueError(f"media decision probability drift exceeds one percentage point on {suite}")
    (args.output/"summary.json").write_text(json.dumps(dict(command=cmd, media=list(suites)), indent=2) + "\n")


if __name__ == "__main__":
    main()
