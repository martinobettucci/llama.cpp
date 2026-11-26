"""Assemble a local Hugging Face release directory from a committed fork and verified weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
UPSTREAM = "2d8a32502909ca065c41c4cf5f2fb1c427c047fc"


def git(*args):
    return subprocess.check_output(["git", "-C", ENGINE, *args], text=True).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assemble(workspace, stage, quant, with_mmproj):
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("commit the intended fork source before packaging")
    subprocess.run(["git", "-C", ENGINE, "merge-base", "--is-ancestor", UPSTREAM, "HEAD"], check=True)
    spec_path = HERE / "decision-config.json"
    spec = json.loads(spec_path.read_text())
    base = workspace / "models/gemma" / f"gemma-4-E2B-it-{quant}.gguf"
    decision = workspace / "models/d1a"
    base_sha = next(s for s, n in spec["backbone_sha256"].items() if n == base.name)
    artifacts = [(base, base_sha), (decision / "adapter-f32.gguf", spec["adapter_sha256"]),
                 (decision / "head-f32.gguf", spec["head_sha256"])]
    media_note = ""
    if with_mmproj:
        for sha, name in spec["projector_sha256"].items():
            artifacts.append((base.parent / name, sha))
        media_note = "For image input, add `--mmproj mmproj-F16.gguf` to the server command. Both routes share this Gemma projector."
    for src, expected in artifacts:
        target = stage / src.name
        shutil.copyfile(src, target)
        if digest(target) != expected:
            raise ValueError(f"invalid release weight: {src.name}")
    shutil.copyfile(spec_path, stage / spec_path.name)
    commit = git("rev-parse", "HEAD")
    subprocess.run(["git", "-C", ENGINE, "archive", "--format=tar.gz", "--prefix=engine/",
                    "-o", stage / "inference-source.tar.gz", commit], check=True)
    for src, filename in ((ENGINE / "LICENSE", "LICENSE.llama.cpp"),
                          (workspace / "reference/d1a/LICENSE", "LICENSE.weights"),
                          (workspace / "reference/d1a/NOTICE", "NOTICE.D1A"),
                          (workspace / "models/d1a/provenance.json", "D1A-provenance.json")):
        shutil.copyfile(src, stage / filename)
    (stage / "README.md").write_text(f"""---
library_name: llama.cpp
license: apache-2.0
base_model:
  - google/gemma-4-E2B-it
  - JohnP1/d1a-e2b-it
tags:
  - gguf
  - decision-making
---

# Gemma 4 E2B-it dual-mode inference

This distribution pairs Google's Gemma 4 E2B-it for chat with John Soliva's D1A v0.6 LoRA and pointer head for typed decisions. A single llama.cpp process holds the shared backbone. The text decision API supports choice, score and yes/no probabilities. Decisions use prefill and produce zero output tokens.

## Build and run

Download the backbone, adapter and head GGUF files, the decision configuration and the source archive into one directory. On Linux with CMake and a C++17 compiler, run the following commands there.

```sh
tar -xzf inference-source.tar.gz
engine/scripts/dual-mode/build.sh
engine/build-dual/bin/llama-server -m {base.name} --alias gemma \\
  --decision-adapter adapter-f32.gguf --decision-head head-f32.gguf \\
  --decision-config decision-config.json -c 8192 -np 2 -b 256 -ub 128
```

{media_note}

Send chat requests to `/v1/chat/completions`. The decision example uses the state and three typed questions in the source distribution.

```sh
curl -sS -H 'Content-Type: application/json' --data-binary @engine/examples/dual-mode/request.json http://127.0.0.1:8080/v1/systemone
```

## Credits and versions

The backbone and D1A weight files carry Apache 2.0 licenses. This package uses Unsloth's {quant} conversion of Google's backbone and converts the original D1A adapter and head to F32 GGUF. The inference engine derives from llama.cpp and carries its MIT license and bundled third-party notices. The source archive includes the architecture, test instructions and limitations in `engine/docs/dual-mode`.

| Component | Revision |
|---|---|
| [Google Gemma](https://huggingface.co/google/gemma-4-E2B-it) | {spec['base_revision']} |
| [Unsloth GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) | 0314792d7f1f7e229411f620751375812bb9faf2 |
| [D1A weights](https://huggingface.co/JohnP1/d1a-e2b-it) | 0b96589e3140efe5467a2a9d28eb3f3db262209c |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | {UPSTREAM} |
| Packaged fork | {commit} |
""")
    hashes = {f.name: digest(f) for f in sorted(stage.iterdir())}
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quant", default="Q4_K_M", choices=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "BF16"])
    parser.add_argument("--mmproj", action="store_true", help="include the pinned F16 Gemma projector")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("select a new output directory")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "payload"
        stage.mkdir()
        assemble(args.workspace.resolve(), stage, args.quant, args.mmproj)
        os.rename(stage, output)
