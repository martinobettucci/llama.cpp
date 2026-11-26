"""Inventory tensors in a small, fingerprint-verified PyTorch head checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def inspect(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"head fingerprint mismatch for {path.name}")
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    rows = []

    def visit(name, item):
        if isinstance(item, torch.Tensor):
            item = item.detach().contiguous()
            raw = item.reshape(-1).view(torch.uint8).numpy()
            rows.append(dict(name=name, dtype=str(item.dtype), shape=list(item.shape), bytes=raw.nbytes,
                             parameters=item.numel(), sha256=hashlib.sha256(memoryview(raw)).hexdigest()))
        elif isinstance(item, dict):
            for key, value in item.items():
                visit(f"{name}.{key}" if name else str(key), value)
        elif isinstance(item, (tuple, list)):
            for i, value in enumerate(item):
                visit(f"{name}.{i}", value)
        elif not isinstance(item, (str, int, float, bool, type(None))):
            raise ValueError(f"unsupported head entry at {name}: {type(item)}")

    visit("", checkpoint)
    if not rows:
        raise ValueError("no tensors found")
    return dict(filename=path.name, file_sha256=digest, file_bytes=path.stat().st_size,
                tensor_bytes=sum(r["bytes"] for r in rows), parameters=sum(r["parameters"] for r in rows),
                tensors=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lock = json.loads(args.manifest.read_text())
    entry = next(s for s in lock["siblings"] if s["rfilename"] == args.checkpoint.name)
    report = inspect(args.checkpoint, entry["lfs"]["sha256"])
    report.update(repo=lock["id"], revision=lock["sha"])
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
