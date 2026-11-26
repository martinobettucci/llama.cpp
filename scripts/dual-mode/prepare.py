"""Fetch and convert a pinned Gemma/D1A bundle into a local directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
D1A = "0b96589e3140efe5467a2a9d28eb3f3db262209c"
QUANTS = "0314792d7f1f7e229411f620751375812bb9faf2"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--quant", choices=["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"], default="Q4_K_M")
parser.add_argument("--mmproj", action="store_true", help="also fetch the pinned Gemma F16 vision and audio projector")
args = parser.parse_args()
base = args.output / "gemma"
decision = args.output / "d1a"
base.mkdir(parents=True, exist_ok=True)
decision.mkdir(parents=True, exist_ok=True)
for repo, rev, dest, names in [
    ("google/gemma-4-E2B-it", BASE, base, ["config.json"]),
    ("JohnP1/d1a-e2b-it", D1A, decision, ["adapter_config.json", "adapter_model.safetensors",
                                          "d1a_config.json", "head.safetensors", "README.md", "provenance.json"]),
    ("unsloth/gemma-4-E2B-it-GGUF", QUANTS, base, [f"gemma-4-E2B-it-{args.quant}.gguf"] + (["mmproj-F16.gguf"] if args.mmproj else []))
]:
    for name in names:
        hf_hub_download(repo, name, revision=rev, local_dir=dest)
subprocess.run([sys.executable, ROOT / "convert_lora_to_gguf.py", "--base", base, "--outtype", "f32",
                "--outfile", decision / "adapter-f32.gguf", decision], check=True)
subprocess.run([sys.executable, HERE / "convert-head.py", decision, decision / "head-f32.gguf"], check=True)
spec = json.loads((HERE / "decision-config.json").read_text())
quant_name = f"gemma-4-E2B-it-{args.quant}.gguf"
quant_digest = next(digest for digest, name in spec["backbone_sha256"].items() if name == quant_name)
artifacts = [(base / quant_name, quant_digest), (decision / "adapter-f32.gguf", spec["adapter_sha256"]),
             (decision / "head-f32.gguf", spec["head_sha256"])]
if args.mmproj:
    artifacts.append((base / "mmproj-F16.gguf", next(d for d, name in spec["projector_sha256"].items() if name == "mmproj-F16.gguf")))
for path, expected in artifacts:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected conversion fingerprint for {path}")
shutil.copyfile(HERE / "decision-config.json", decision / "decision-config.json")
