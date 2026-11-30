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
GGUF_REVISIONS = {"E2B": "0314792d7f1f7e229411f620751375812bb9faf2",
                  "E4B": "bfc15c382204943c3a8fff0c750b94ae2364d7a3"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--size", choices=["E2B", "E4B"], default="E2B")
parser.add_argument("--quant", choices=["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"], default="Q4_K_M")
parser.add_argument("--mmproj", action="store_true", help="also fetch the pinned Gemma F16 vision and audio projector")
args = parser.parse_args()
spec_file = HERE / ("decision-config.json" if args.size == "E2B" else "decision-config-e4b.json")
spec = json.loads(spec_file.read_text())
quant_name = f"gemma-4-{args.size}-it-{args.quant}.gguf"
allowed = {name: digest for digest, name in spec["backbone_sha256"].items()}
if quant_name not in allowed:
    parser.error(f"{quant_name} is absent from {spec_file.name}")
quant_digest = allowed[quant_name]
base = args.output / "gemma"
decision = args.output / "d1a"
base.mkdir(parents=True, exist_ok=True)
decision.mkdir(parents=True, exist_ok=True)
tokenizer_hashes = spec.get("source_tokenizers_sha256", {})
tokenizers = ["tokenizer.json"] if tokenizer_hashes else []
for repo, rev, dest, names in [
    (spec["base_model"], spec["base_revision"], base, ["config.json", *tokenizers]),
    (spec["decision_model"], spec["decision_revision"], decision, ["adapter_config.json", "adapter_model.safetensors",
                                          "d1a_config.json", "head.safetensors", "README.md", "provenance.json", *tokenizers]),
    (f"unsloth/gemma-4-{args.size}-it-GGUF", GGUF_REVISIONS[args.size], base, [quant_name] + (["mmproj-F16.gguf"] if args.mmproj else []))
]:
    for name in names:
        hf_hub_download(repo, name, revision=rev, local_dir=dest)
        if name == "tokenizer.json":
            with (dest / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != tokenizer_hashes[repo]:
                    raise ValueError(f"unexpected tokenizer in {repo}@{rev}")
subprocess.run([sys.executable, ROOT / "convert_lora_to_gguf.py", "--base", base, "--outtype", "f32",
                "--outfile", decision / "adapter-f32.gguf", decision], check=True)
subprocess.run([sys.executable, HERE / "convert-head.py", decision, decision / "head-f32.gguf"], check=True)
artifacts = [(base / quant_name, quant_digest), (decision / "adapter-f32.gguf", spec["adapter_sha256"]),
             (decision / "head-f32.gguf", spec["head_sha256"])]
if args.mmproj:
    artifacts.append((base / "mmproj-F16.gguf", next(d for d, name in spec["projector_sha256"].items() if name == "mmproj-F16.gguf")))
for path, expected in artifacts:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected conversion fingerprint for {path}")
shutil.copyfile(spec_file, decision / "decision-config.json")
