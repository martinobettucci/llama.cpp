"""Measure A-F serially at BF16, including the original D1A runtime and a warmed two-process control."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("upstream", type=Path)
parser.add_argument("hybrid", type=Path)
parser.add_argument("models", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--reference-python", required=True, type=Path)
parser.add_argument("--gpu-layers", type=int, required=True)
parser.add_argument("--scenario", choices=list("ABCDEF"), required=True)
args = parser.parse_args()
if args.gpu_layers < 1:
    parser.error("CUDA memory experiments require positive --gpu-layers")
args.output.mkdir(exist_ok=True)
result = args.output / (args.scenario + ".json")
if result.exists():
    parser.error(f"{result} already exists")
scripts = Path(__file__).resolve().parent
base = args.models / "gemma"
bundle = args.models / "d1a"
common = ["-m", base / "gemma-4-E2B-it-BF16.gguf", "-c", "2048", "-np", "2", "-b", "256",
          "-ub", "128", "-t", "2", "--threads-batch", "2", "--device", "CUDA0", "-ngl",
          str(args.gpu_layers), "--no-warmup"]
decision = ["--decision-adapter", bundle / "adapter-f32.gguf", "--decision-head", bundle / "head-f32.gguf",
            "--decision-config", bundle / "decision-config.json"]
generator = [args.upstream.resolve(), "--profile-mode", "generative", *common]
reference = [args.reference_python, scripts / "reference.py", base, bundle, args.cases, "--device", "cuda", "--cpu-ple"]
scenarios = {"A": [generator], "B": [reference], "C": [generator, reference]}
for name, mode in [("D", "generative"), ("E", "decision"), ("F", "mixed")]:
    scenarios[name] = [[args.hybrid.resolve(), "--profile-mode", mode, *common, *decision]]
with tempfile.TemporaryDirectory() as directory:
    workload = Path(directory) / "commands.json"
    workload.write_text(json.dumps([[str(s) for s in cmd] for cmd in scenarios[args.scenario]]))
    subprocess.run([sys.executable, scripts / "profile-memory.py", workload, result, "--nvidia"], check=True)
