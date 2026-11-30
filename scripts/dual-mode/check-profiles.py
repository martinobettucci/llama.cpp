"""Verify mutually exclusive local E2B and E4B lifetimes and reject cross-size bundles."""
import argparse
import json
from pathlib import Path
import runpy
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
http = runpy.run_path(str(HERE / "check-http.py"))
load = runpy.run_path(str(HERE / "resident-load.py"))


def gpu_pids():
    data = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    return {int(line.strip()) for line in data.splitlines() if line.strip().isdigit()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("binary", "e2b", "e4b", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    report = dict(profiles=[], rejected={})
    common = ["--host", "127.0.0.1", "--port", str(port)]
    for index, (size, bundle) in enumerate((("E2B", args.e2b), ("E4B", args.e4b), ("E2B", args.e2b))):
        cmd = [str(HERE / "serve-resident.sh"), str(args.binary.resolve()), str(bundle.resolve()), "--size", size, *common]
        with http["running_server"](cmd, base, args.output / f"{index}-{size}.log") as proc:
            prompt = http["chat_request"]()
            replies = [http["call"](base, "/v1/chat/completions", prompt) for _ in range(2)]
            hits = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in replies]
            if hits[0] or not hits[1]:
                raise ValueError(f"{size} initial cache or repeated prefix is invalid: {hits}")
            report["profiles"].append(dict(size=size, hits=hits, memory=load["sample"](proc.pid),
                                           weights=http["call"](base, "/props")["decision_weights"]))
        deadline = time.monotonic() + 15
        while proc.pid in gpu_pids():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{size} CUDA allocation survived shutdown")
            time.sleep(.1)
    model = "gemma-4-E4B-it-Q4_K_M.gguf"
    for label, model_path, adapter, head, config, projector, error in [
        ("adapter", args.e4b/model, args.e2b, args.e4b, args.e4b, None, "fingerprint mismatch"),
        ("head", args.e4b/model, args.e4b, args.e2b, args.e4b, None, "fingerprint mismatch"),
        ("backbone", args.e2b/"gemma-Q4_K_M-refit.gguf", args.e4b, args.e4b, args.e4b, None, "backbone SHA-256"),
        ("configuration", args.e4b/model, args.e4b, args.e4b, args.e2b, None, "fingerprint mismatch"),
        ("projector", args.e4b/model, args.e4b, args.e4b, args.e4b, args.e2b/"mmproj-F16.gguf", "projector SHA-256"),
    ]:
        cmd = [args.binary.resolve(), "-m", model_path, "--decision-adapter", adapter/"adapter-f32.gguf",
               "--decision-head", head/"head-f32.gguf", "--decision-config", config/"decision-config.json", *common]
        if projector:
            cmd += ["--mmproj", projector]
        log = args.output / f"reject-{label}.log"
        with log.open("w") as stream:
            test = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
        if test.returncode == 0 or error not in log.read_text():
            raise ValueError(f"wrong outcome for mixed {label}: inspect {log}")
        report["rejected"][label] = dict(exit_code=test.returncode, diagnostic=error)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
