"""Verify completed local Hugging Face downloads and promote matching .part files."""
import argparse
import hashlib
import json
import os
from pathlib import Path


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
args = parser.parse_args()
root = args.workspace.resolve()
paths = {"unsloth--gemma-4-E2B-it-GGUF": "gemma", "google--gemma-4-E2B-it-training": "gemma", "google--gemma-4-E2B": "pretrained",
         "JohnP1--d1a-e2b-it": "d1a", "ninhnv--chon-1.0-e2b": "chon"}
for manifest in sorted((root / "audit/hub").glob("*.json")):
    dest = root / "models" / paths.get(manifest.stem, "audit/" + manifest.stem)
    model = json.loads(manifest.read_text())
    if args.repo and args.repo != model["id"]:
        continue
    for obj in model["siblings"]:
        path = dest / obj["rfilename"]
        partial = path.with_name(path.name+".part")
        try:
            size = partial.stat().st_size
        except FileNotFoundError:
            continue
        if size != obj["size"]:
            if size > obj["size"]:
                raise ValueError(f"oversized download {partial}")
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
