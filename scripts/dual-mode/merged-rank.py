"""Measure achieved low-rank reconstruction errors on merged Gemma decoder projections on CUDA."""
import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open
import torch


TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"}
RANKS = (16, 48, 64)


def projections(keys):
    names = {}
    for key in keys:
        name = key.removeprefix("model.language_model.")
        if name.startswith("layers.") and name.endswith(".weight") and name.split(".")[-2] in TARGETS:
            if name in names:
                raise ValueError(f"ambiguous decoder projection {name}")
            names[name] = key
    return names


def measure(delta):
    norm = torch.linalg.vector_norm(delta).item()
    if not math.isfinite(norm):
        raise ValueError("nonfinite weight difference")
    if norm == 0:
        return 0.0, {r: 0.0 for r in RANKS}
    # Measure the reconstructed matrix directly. The randomized factors give an
    # achievable residual, not a lower bound on the optimal residual.
    u, s, v = torch.svd_lowrank(delta, q=min(80, *delta.shape), niter=4)
    residual = {}
    for rank in RANKS:
        approx = (u[:, :rank] * s[:rank]) @ v[:, :rank].T
        residual[rank] = torch.linalg.vector_norm(delta - approx).item()
    return norm, residual


def compare(base, merged, allow_missing):
    device = torch.cuda.get_device_name()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    rows = []
    totals = {r: 0.0 for r in RANKS}
    energy = 0.0
    with safe_open(base, framework="pt") as a, safe_open(merged, framework="pt") as b:
        original = projections(a.keys())
        candidate = projections(b.keys())
        missing = sorted(original.keys() - candidate.keys())
        if not candidate or candidate.keys() - original.keys() or (missing and not allow_missing):
            raise ValueError("decoder projection inventories differ")
        for key in sorted(candidate):
            name = original[key]
            x, y = a.get_tensor(name), b.get_tensor(candidate[key])
            if x.shape != y.shape or x.dtype != torch.bfloat16 or y.dtype != x.dtype:
                raise ValueError(f"incompatible BF16 projections for {name}")
            delta = y.to("cuda", torch.float32) - x.to("cuda", torch.float32)
            norm, residual = measure(delta)
            energy += norm ** 2
            for rank, error in residual.items():
                totals[rank] += error ** 2
            rows.append(dict(tensor=name, shape=list(x.shape), delta_frobenius=norm,
                             residual_frobenius=residual))
    return dict(device=device, torch_version=str(torch.__version__), seed=42, ranks=RANKS,
                scope="matched BF16 decoder attention and MLP projection weights",
                method="randomized SVD up to 80 directions, four power iterations, FP32",
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                relative_residual={r: math.sqrt(v / energy) if energy else 0.0 for r, v in totals.items()},
                missing_projections=[original[k] for k in missing], projections=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("merged", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-missing", action="store_true",
                        help="measure the intersection and list omitted reference projections")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new output file")
    result = compare(args.base, args.merged, args.allow_missing)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
