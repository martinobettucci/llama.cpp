"""Verify completed local Hugging Face downloads and promote matching .part files."""
import argparse
import hashlib
import json
from pathlib import Path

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
        if not partial.is_file():
            continue
        size = partial.stat().st_size
        if size != obj["size"]:
            if size > obj["size"]:
                raise ValueError(f"oversized download {partial}")
            print(f"{path.relative_to(root)} {size/obj['size']:.1%}")
            continue
        with partial.open("rb") as stream:
            if obj.get("lfs"):
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
                expected = obj["lfs"]["sha256"]
            else:
                actual = hashlib.sha1(f"blob {size}\0".encode()+stream.read()).hexdigest()
                expected = obj["blobId"]
        if actual != expected or path.exists():
            raise ValueError(f"fingerprint mismatch or destination exists: {partial}")
        partial.rename(path)
        print(f"verified {path.relative_to(root)}")
