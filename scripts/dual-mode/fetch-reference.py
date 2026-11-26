"""Fetch pinned D1A, evaluation sources and the exact full BF16 reference checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from huggingface_hub import hf_hub_download


def snapshot(directory, repo, commit):
    if not directory.exists():
        directory.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", directory], check=True)
        subprocess.run(["git", "-C", directory, "fetch", "--depth", "1", "https://github.com/" + repo, commit], check=True)
        subprocess.run(["git", "-C", directory, "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True).strip()
    if actual != commit or subprocess.check_output(["git", "-C", directory, "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError(f"source checkout differs from {repo} at {commit}: {directory}")


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as stream:
        if entry["algorithm"] == "sha256":
            digest = hashlib.file_digest(stream, "sha256")
        else:
            digest = hashlib.sha1(f"blob {entry['size']}\0".encode() + stream.read())
    return digest.hexdigest() == entry["digest"]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("--weights-only", action="store_true")
args = parser.parse_args()
lock = json.loads(Path(__file__).with_name("reference-sources.json").read_bytes())
if not args.weights_only:
    for name, source in lock["sources"].items():
        snapshot(args.workspace/"reference"/name, source["repo"], source["commit"])
base = args.workspace/"models/gemma"
hf = lock["hf_reference"]
for name, entry in hf["files"].items():
    path = base/name
    if verified(path, entry):
        continue
    if path.exists():
        raise ValueError(f"existing reference member has a different fingerprint: {path}")
    hf_hub_download(hf["repo"], name, revision=hf["revision"], local_dir=base)
    if not verified(path, entry):
        raise ValueError(f"invalid reference member: {name}")
