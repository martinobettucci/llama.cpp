"""Fetch pinned D1A, evaluation sources and the exact full BF16 reference checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from huggingface_hub import hf_hub_download


def snapshot(directory, repo, commit):
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            checkout = Path(tmp) / "checkout"
            subprocess.run(["git", "init", "-q", checkout], check=True)
            subprocess.run(["git", "-C", checkout, "fetch", "--depth", "1",
                            "https://github.com/" + repo, commit], check=True)
            subprocess.run(["git", "-C", checkout, "checkout", "--detach", commit], check=True)
            try:
                checkout.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    if not (directory / ".git").exists():
        # This workspace also accepts a source archive extracted at the pinned commit.
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "source.tar.gz"
            subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", archive,
                            f"https://codeload.github.com/{repo}/tar.gz/{commit}"], check=True)
            with tarfile.open(archive) as contents:
                checked = set()
                for member in contents:
                    if not member.isfile():
                        continue
                    relative = Path(*Path(member.name).parts[1:])
                    path = directory / relative
                    if (not path.is_file() or path.stat().st_size != member.size
                            or path.read_bytes() != contents.extractfile(member).read()):
                        raise ValueError(f"{path} differs from {repo}@{commit}")
                    checked.add(relative)
                unexpected = [p for p in directory.rglob("*.py") if p.relative_to(directory) not in checked
                              and not any(x.startswith(".") for x in p.relative_to(directory).parts)]
                if unexpected or not checked:
                    raise ValueError(f"unverified source files in {directory}: {unexpected[:4]}")
                print(f"verified {len(checked)} source files in {repo}@{commit}", flush=True)
        return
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
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--weights-only", action="store_true")
selection.add_argument("--candidate-sources", action="store_true",
                       help="fetch or verify only the additional readers used in the candidate study")
args = parser.parse_args()
lock = json.loads(Path(__file__).with_name("reference-sources.json").read_bytes())
if not args.weights_only:
    group = "candidate_sources" if args.candidate_sources else "sources"
    for name, source in lock[group].items():
        snapshot(args.workspace/"reference"/name, source["repo"], source["commit"])
if args.candidate_sources:
    raise SystemExit(0)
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
