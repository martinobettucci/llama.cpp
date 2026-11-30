"""Run the real dual-mode evaluator and save its command, device identity, hash and per-suite metrics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def evaluate(args, output):
    binary = args.binary.resolve()
    device_lines = subprocess.check_output([binary, "--list-devices"], text=True).splitlines()
    layers = "0"
    selected = "CPU"
    extra = []
    if args.device != "CPU":
        selected = next((line.strip() for line in device_lines if line.strip().startswith(args.device + ":")), None)
        if not selected:
            raise ValueError(f"{args.device} unavailable; device inventory: {device_lines}")
        if any(s in selected.lower() for s in ("llvmpipe", "lavapipe", "swiftshader", "software")):
            raise ValueError(f"{selected} is a software device")
        layers = "99"
        extra = ["--device", args.device]
    batch, ubatch = ("512", "512") if args.mmproj else ("256", "128")
    if args.mmproj:
        extra.extend(["--mmproj", args.mmproj])
    for lora in args.lora:
        extra.extend(["--lora", lora])
    if args.cold:
        extra.extend(["--no-cache-prompt", "--cache-ram", "0"])
    cmd = [binary, "--cases", args.cases, "-m", args.backbone, "--decision-adapter", args.decision / "adapter-f32.gguf",
           "--decision-head", args.decision / "head-f32.gguf", "--decision-config", args.config or args.decision / "decision-config.json",
           "-c", str(args.ctx), "-np", "2", "-b", batch, "-ub", ubatch, "-t", str(args.threads),
           "--threads-batch", str(args.threads), "-ngl", layers, "--no-warmup", *extra]
    command = [str(s) for s in cmd]
    results = output / "results.jsonl"
    with (output / "stderr.log").open("w") as err, results.open("w") as out:
        subprocess.run(command, check=True, stdout=out, stderr=err)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    memory = next(r["backend_memory"] for r in rows if r.get("phase") == "after_load")
    if args.device != "CPU" and not any(r["backend"] == args.device and r["model_bytes"] > 0 for r in memory):
        raise ValueError("requested hardware has no backbone allocation")
    fingerprints = next(r for r in rows if "logits_sha256_after" in r)
    if fingerprints["logits_sha256_before"] != fingerprints["logits_sha256_after"]:
        raise ValueError("logits changed after mode switches")
    stats = [sys.executable, HERE / "metrics.py", args.cases, results]
    if args.reference:
        stats.extend(["--reference", args.reference])
    with (output / "metrics.json").open("w") as stream:
        subprocess.run(stats, check=True, stdout=stream)
    spec = json.loads((args.config or args.decision / "decision-config.json").read_text())
    digest = next(d for d, n in spec["backbone_sha256"].items() if n == args.backbone.name)
    (output / "run.json").write_text(json.dumps(dict(command=command, device=selected, backbone_sha256=digest,
                                                      backend_memory=memory), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("backbone", type=Path)
    parser.add_argument("decision", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--cold", action="store_true", help="evaluate independent cases without prior prompt reuse")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--mmproj", type=Path, help="shared Gemma projector for media evaluation")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--ctx", type=int, default=8192, help="total context of the two slots")
    parser.add_argument("--lora", type=Path, action="append", default=[],
                        help="additional adapter for chat requests; decisions run the D1A adapter alone")
    parser.add_argument("--device", required=True, help="CPU or an identifier from the binary's --list-devices output")
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("use a new output directory and a positive thread count")
    # Failed runs retain the actual process log and partial results for diagnosis.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        try:
            evaluate(args, stage)
        except Exception:
            if (stage / "stderr.log").exists():
                stage.rename(args.output.with_name(args.output.name + ".failed-" + Path(temp).name))
            raise
        stage.rename(args.output)
