"""Assemble a local Hugging Face release directory from a committed fork and verified weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
UPSTREAM = "9fa7a33cbbba2400eeb773a475038bc49e4dbe16"
QUANTS = ["Q4_M1", "Q4_WSP", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "BF16"]


def backbone_name(quant):
    # Q4_WSP: Q4_K_M with block scales refitted to BF16 by refit-q4.py
    return "gemma-Q4_K_M-refit.gguf" if quant == "Q4_WSP" else f"gemma-4-E2B-it-{quant}.gguf"


def backbone_note(quant):
    if quant == "Q4_M1":
        return ("a Q4_K_M-sized requantization of Google's BF16 backbone with Unsloth's importance matrix and the tensor types "
                "of `engine/scripts/dual-mode/q4-m1.types` (per-layer table Q3_K, attention Q8_0, FFN Q6_K), built by "
                "`engine/scripts/dual-mode/make-q4-m1.sh`")
    if quant == "Q4_WSP":
        return ("a copy of Unsloth's Q4_K_M conversion of Google's backbone whose Q4_K block scales were refitted "
                "to the BF16 weights by `engine/scripts/dual-mode/refit-q4.py`, with integer codes and file size unchanged")
    return f"Unsloth's {quant} conversion of Google's backbone"


def git(*args):
    return subprocess.check_output(["git", "-C", ENGINE, *args], text=True).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add_qualification(directory, stage, quant, backbone_sha):
    run = json.loads((directory / quant / "run.json").read_text())
    report = json.loads((directory / "summary.json").read_text())
    if run["backbone_sha256"] != backbone_sha:
        raise ValueError(f"the RTX qualification must match the {quant} distribution")
    if not (directory / "finished").is_file():
        raise ValueError("incomplete or failed RTX qualification")
    measured_default = report.get("default_backbone", "Q8_0")
    if quant != measured_default and quant != "Q8_0":
        raise ValueError(f"qualification covers Q8_0 and {measured_default}, not {quant}")
    calculated = subprocess.check_output([sys.executable, HERE / "qualification-results.py", directory,
                                          "--default-backbone", measured_default])
    # The first WSP qualification used WSP-prefixed names for the same measured fields.
    if "q4_wsp_backbone_buffer_bytes" in report:
        report["default_backbone_buffer_bytes"] = report.pop("q4_wsp_backbone_buffer_bytes")
        report["default_acceptance"] = {k.removeprefix("q4_wsp_"): v for k, v in report["default_acceptance"].items()}
    if json.loads(calculated) != report:
        raise ValueError("stored qualification summary differs from its underlying measurements")
    case_digest = digest(directory / "cases.jsonl")
    if case_digest != json.loads((HERE / "reference-sources.json").read_text())["cases_sha256"]:
        raise ValueError("qualification used a different benchmark corpus")
    for source, target in (("summary.json", "qualification.json"),
                           (f"{quant}/metrics.json", "decision-metrics.json"), ("chat/metrics.json", "chat-metrics.json")):
        shutil.copyfile(directory / source, stage / target)
    return ("## NVIDIA validation\n\n"
            f"The native {quant} evaluation used {run['device']}. Recreate the 108 public requests with "
            "`engine/scripts/dual-mode/make-cases.py` from the revisions in `reference-sources.json` "
            f"in the same scripts directory. The SHA-256 of the JSONL input is `{case_digest}`. "
            f"`decision-metrics.json` contains the per-suite {quant} decision results. "
            "`chat-metrics.json` compares warm generation on Q8_0 between the upstream and hybrid engines. "
            "See `qualification.json` for the "
            "precision comparisons, measured host and device memory and numerical acceptance checks.")


def assemble(workspace, stage, quant, with_mmproj, qualification=None, also=(), notes=None):
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("commit the intended fork source before packaging")
    subprocess.run(["git", "-C", ENGINE, "merge-base", "--is-ancestor", UPSTREAM, "HEAD"], check=True)
    spec_path = HERE / "decision-config.json"
    spec = json.loads(spec_path.read_text())
    sha_of = {n: s for s, n in spec["backbone_sha256"].items()}
    base = workspace / "models/gemma" / backbone_name(quant)
    decision = workspace / "models/d1a"
    base_sha = sha_of[base.name]
    artifacts = [(base, base_sha), (decision / "adapter-f32.gguf", spec["adapter_sha256"]),
                 (decision / "head-f32.gguf", spec["head_sha256"])]
    alternatives = [q for q in dict.fromkeys(("Q4_WSP", "Q4_K_M", *also)) if q != quant]
    for alt in alternatives:
        name = backbone_name(alt)
        artifacts.append((base.parent / name, sha_of[name]))
    media_note = ""
    if with_mmproj:
        for sha, name in spec["projector_sha256"].items():
            artifacts.append((base.parent / name, sha))
        media_note = "For image, audio and video input, add `--mmproj mmproj-F16.gguf` to the server command. Both routes share this Gemma projector."
    for src, expected in artifacts:
        target = stage / src.name
        shutil.copyfile(src, target)
        if digest(target) != expected:
            raise ValueError(f"invalid release weight: {src.name}")
    shutil.copyfile(spec_path, stage / spec_path.name)
    validation = add_qualification(qualification, stage, quant, base_sha) if qualification else ""
    variants = ""
    if alternatives:
        rows = "".join(f"| {q} | `{backbone_name(q)}` |\n" for q in alternatives)
        variants = ("The same adapter, head and `decision-config.json` also accept these backbones. "
                    "Pass the file name to `-m` in place of the default.\n\n"
                    f"| Variant | Backbone for `-m` |\n|---|---|\n| **{quant} (default)** | `{base.name}` |\n{rows}")
    extra = notes.read_text().strip() + "\n" if notes else ""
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

Place the distributed files in one directory. On Linux with an NVIDIA GPU, a compatible driver, a CUDA toolkit, CMake and a C++17 compiler, run the following commands there. The native server uses the CUDA libraries directly.

```sh
sha256sum --check SHA256SUMS
tar -xzf inference-source.tar.gz
engine/scripts/dual-mode/build.sh -DGGML_CUDA=ON
engine/build-dual/bin/llama-server --list-devices
engine/build-dual/bin/llama-server -m {base.name} --alias gemma --host 127.0.0.1 --device CUDA0 -ngl 99 \\
  --decision-adapter adapter-f32.gguf --decision-head head-f32.gguf \\
  --decision-config decision-config.json -c 8192 -np 2 -b 256 -ub 128
```

{media_note}

{variants}
For a CPU build, use `engine/scripts/dual-mode/build.sh` and start the server with `-ngl 0` in place of the CUDA device and offload flags.

Send chat requests to `/v1/chat/completions`. The decision example uses the state and three typed questions in the source distribution.

```sh
curl -sS -H 'Content-Type: application/json' --data-binary @engine/examples/dual-mode/request.json http://127.0.0.1:8080/v1/systemone
```

{extra}
{validation}

## Credits and versions

The backbone and D1A weight files carry Apache 2.0 licenses. The default backbone is {backbone_note(quant)}. The package converts the original D1A adapter and head to F32 GGUF. The inference engine derives from llama.cpp and carries its MIT license and bundled third-party notices. The source archive includes the architecture, test instructions and limitations in `engine/docs/dual-mode`.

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
    parser.add_argument("--quant", default="Q4_WSP", choices=QUANTS, help="default backbone of the bundle")
    parser.add_argument("--also", nargs="*", default=["Q4_M1", "Q8_0"], choices=QUANTS, help="alternative backbones to include")
    parser.add_argument("--mmproj", action="store_true", help="include the pinned F16 Gemma projector")
    parser.add_argument("--qualification", type=Path, help="attach a completed NVIDIA qualification of the default backbone")
    parser.add_argument("--notes", type=Path, help="Markdown section added to the model card before the validation")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("select a new output directory")
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "payload"
        stage.mkdir()
        assemble(args.workspace.resolve(), stage, args.quant, args.mmproj, args.qualification, args.also, args.notes)
        os.rename(stage, output)
