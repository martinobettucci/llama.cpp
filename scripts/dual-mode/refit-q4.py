"""Refit a common gain per Q4_K block, comparing the stored FP16 results to BF16."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Type
from gguf.quants import Q4_K, dequantize


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refit(source, reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copyfile(source, dest)
    edited = GGUFReader(dest, mode="r+")
    teacher = {t.name: t for t in GGUFReader(reference).tensors}
    stats = []
    for tensor in edited.tensors:
        if tensor.tensor_type != Type.Q4_K:
            continue
        target = teacher[tensor.name]
        if not np.array_equal(target.shape, tensor.shape) or target.tensor_type not in (Type.BF16, Type.F16, Type.F32):
            raise ValueError(f"incompatible teacher for {tensor.name}")
        blocks = tensor.data.reshape(-1, 144)
        teacher_blocks = target.data.reshape(len(blocks), -1)
        changed, before, after = 0, 0., 0.
        for start in range(0, len(blocks), 2048):
            chunk = blocks[start:start + 2048]
            y = dequantize(teacher_blocks[start:start + len(chunk)], target.tensor_type).reshape(-1, 256)
            x = Q4_K.dequantize_blocks(chunk)
            energy = np.einsum("ij,ij->i", x, x)
            dot = np.einsum("ij,ij->i", x, y)
            gain = np.divide(dot, energy, where=energy > 0, out=np.ones_like(dot))
            proposal = chunk.copy()
            scales = proposal[:, :4].view("<f2")
            scales[:] = scales.astype(np.float32) * np.maximum(gain[:, None], 0.)
            delta = x - y
            initial = np.einsum("ij,ij->i", delta, delta, dtype=np.float64)
            delta = Q4_K.dequantize_blocks(proposal) - y
            final = np.einsum("ij,ij->i", delta, delta, dtype=np.float64)
            take = final < initial
            chunk[take, :4] = proposal[take, :4]
            changed += int(take.sum())
            before += initial.sum()
            after += np.where(take, final, initial).sum()
        stats.append(dict(tensor=tensor.name, blocks=len(blocks), changed=changed, sse_before=before, sse_after=after))
    edited.data.flush()
    if not stats or not any(row["changed"] for row in stats) or source.stat().st_size != dest.stat().st_size:
        raise ValueError("invalid refit")
    return dict(original=digest(source), bf16=digest(reference), edited=digest(dest), bytes=dest.stat().st_size, tensors=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "reference", "dest", "manifest"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    result = refit(args.source, args.reference, args.dest)
    with args.manifest.open("x") as out:
        json.dump(result, out, indent=2)
