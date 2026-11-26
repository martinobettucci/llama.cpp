"""Measure the singular spectrum of the exact unquantized LoRA update for each target."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open


def measure(directory):
    config = json.loads((directory / "adapter_config.json").read_text())
    rank = config["r"]
    if any(config.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out")):
        raise ValueError("expected standard LoRA with uniform scaling")
    scale = config["lora_alpha"] / rank
    suffix = ".lora_A.weight"
    updates = []
    with safe_open(directory / "adapter_model.safetensors", framework="np") as file:
        names = set(file.keys())
        for key in sorted(k for k in names if k.endswith(suffix)):
            target = key.removesuffix(suffix)
            b_name = target + ".lora_B.weight"
            a = file.get_tensor(key).astype(np.float64)
            b = file.get_tensor(b_name).astype(np.float64)
            if a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError("factor rank mismatch for " + target)
            # Orthogonal factors preserve singular values. Only the r-by-r core needs an SVD.
            ra = np.linalg.qr(a.T, mode="r")
            rb = np.linalg.qr(b, mode="r")
            singular = np.linalg.svd(scale * rb @ ra.T, compute_uv=False)
            energy = np.cumsum(singular**2)
            updates.append(dict(target=target, shape=[b.shape[0], a.shape[1]], rank_cap=rank,
                                singular_values=singular.tolist(), frobenius=float(np.sqrt(energy[-1])),
                                rank_99pct_energy=int(np.searchsorted(energy, .99 * energy[-1])) + 1
                                if energy[-1] else 0))
        if 2 * len(updates) != len(names):
            raise ValueError("unpaired tensors or unsupported adapter entries")
    return dict(rank=rank, scale=scale, matrices=len(updates),
                frobenius=float(np.linalg.norm([u["frobenius"] for u in updates])), updates=updates)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.write_text(json.dumps(measure(args.directory), allow_nan=False) + "\n")
