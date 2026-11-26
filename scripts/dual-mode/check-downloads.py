"""Verify completed local Hugging Face downloads and promote matching .part files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote


def verify(path, entry):
    size = entry["size"]
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != size:
            raise ValueError(f"wrong file size: {path}")
        if entry.get("lfs"):
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            expected = entry["lfs"]["sha256"]
        else:
            blob = hashlib.sha1(f"blob {size}\0".encode())
            digest = hashlib.file_digest(stream, lambda: blob).hexdigest()
            expected = entry["blobId"]
    if digest != expected:
        raise ValueError(f"fingerprint mismatch: {path}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("--repo", help="limit verification to one Hub repository ID")
parser.add_argument("--manifest", type=Path, help="use a specific pinned Hub manifest instead of scanning audit/hub")
parser.add_argument("--fetch-weights", action="store_true", help="resume safetensors files from one pinned audit manifest")
parser.add_argument("--fetch-file", action="append", default=[], help="also fetch a named file from the pinned manifest")
args = parser.parse_args()
if (args.fetch_weights or args.fetch_file) and not (args.repo or args.manifest):
    parser.error("fetching files requires --repo or --manifest")
root = args.workspace.resolve()
paths = {"unsloth--gemma-4-E2B-it-GGUF": "gemma", "google--gemma-4-E2B-it-training": "gemma", "google--gemma-4-E2B": "pretrained",
         "JohnP1--d1a-e2b-it": "d1a", "ninhnv--chon-1.0-e2b": "chon"}
matched = False
manifests = [args.manifest] if args.manifest else sorted((root / "audit/hub").glob("*.json"))
for manifest in manifests:
    dest = root / "models" / paths.get(manifest.stem, "audit/" + manifest.stem)
    model = json.loads(manifest.read_text())
    if args.repo and args.repo != model["id"]:
        continue
    matched = True
    missing = set(args.fetch_file) - {obj["rfilename"] for obj in model["siblings"]}
    if missing:
        parser.error(f"missing from pinned manifest: {sorted(missing)}")
    for obj in model["siblings"]:
        filename = Path(obj["rfilename"])
        if filename.is_absolute() or ".." in filename.parts or not filename.name:
            raise ValueError(f"invalid repository path in {manifest}: {filename}")
        path = dest / filename
        partial = path.with_name(path.name+".part")
        fetch = (args.fetch_weights and path.suffix == ".safetensors") or obj["rfilename"] in args.fetch_file
        if fetch:
            if path.is_file():
                verify(path, obj)
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            if not partial.exists() or partial.stat().st_size < obj["size"]:
                url = f"https://huggingface.co/{model['id']}/resolve/{model['sha']}/{quote(obj['rfilename'])}"
                print(f"fetch {model['sha']} {path.relative_to(root)}", flush=True)
                subprocess.run(["curl", "-fLsS", "--retry", "3", "--continue-at", "-", "--output", partial, url], check=True)
        try:
            size = partial.stat().st_size
        except FileNotFoundError:
            continue
        if size != obj["size"]:
            if size > obj["size"]:
                raise ValueError(f"oversized download {partial}")
            if fetch:
                raise ValueError(f"incomplete download {partial}: {size} of {obj['size']} bytes")
            print(f"{path.relative_to(root)} {size/obj['size']:.1%}")
            continue
        try:
            verify(partial, obj)
            # Creating the final name atomically also handles a concurrent verifier.
            os.link(partial, path)
        except FileNotFoundError:
            verify(path, obj)
        except FileExistsError:
            # A ranged transfer may have already published the complete snapshot.
            verify(path, obj)
        partial.unlink(missing_ok=True)
        print(f"verified {path.relative_to(root)}")
if not matched:
    parser.error("no matching Hub manifest in the workspace")
