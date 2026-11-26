"""Compare Gemma residuals at decision markers and replay the F32 readout on the exact native states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from d1a.core.head import PointerHead
from safetensors.torch import load_file


def read_meta(directory):
    return json.loads((directory / "trace.json").read_text())


def read_rows(directory, key, meta):
    rows = np.fromfile(directory / (key + ".f32"), dtype="<f4").reshape(len(meta["positions"]), meta["width"])
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite rows in " + key)
    return rows


def residual_metrics(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    delta = a - b
    return dict(relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(b), 1e-30)),
                max_abs=float(np.max(np.abs(delta))),
                cosine=float(np.sum(a*b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30)))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("native", type=Path)
parser.add_argument("checkpoint", type=Path, help="original D1A checkpoint with head.safetensors")
parser.add_argument("--reference", type=Path)
parser.add_argument("--relative-threshold", type=float, default=.01)
args = parser.parse_args()
meta = read_meta(args.native)
cfg = json.loads((args.checkpoint / "d1a_config.json").read_text())
head = PointerHead(meta["width"], cfg["head_dim"]).eval()
head.load_state_dict(load_file(args.checkpoint / "head.safetensors"))
states = torch.from_numpy(read_rows(args.native, "result_norm", meta))
with torch.inference_mode():
    scores = head(states[-1], states[:-1], temperature=1)
    probabilities = torch.softmax(scores / cfg["temperature"], dim=0).numpy()
answer = meta["answer"]
if answer["type"] == "noul":
    native_probabilities = [1-answer["noul"], answer["noul"]]
else:
    native_probabilities = list(answer["probabilities"].values())
result = dict(case_id=meta["case_id"], n_options=len(scores), temperatures=[cfg["temperature"], meta["temperature"]],
              readout_max_abs_raw_logit_error=float(np.max(np.abs(np.array(meta["scores"]) - scores.numpy()))),
              readout_max_abs_calibrated_probability_error=float(np.max(np.abs(np.array(native_probabilities) - probabilities))))
if args.reference:
    ref = read_meta(args.reference)
    for name in ("case_id", "positions", "ids", "width", "layers"):
        if meta[name] != ref[name]:
            raise ValueError("trace mismatch in " + name)
    layers = [f"l_out-{i}" for i in range(meta["layers"])] + ["result_norm"]
    residuals = {key: residual_metrics(read_rows(args.native, key, meta), read_rows(args.reference, key, ref))
                 for key in layers}
    result.update(relative_threshold=args.relative_threshold, residuals=residuals,
                  first_above_threshold=next((k for k in layers if residuals[k]["relative_l2"] > args.relative_threshold), None),
                  end_to_end_max_abs_raw_logit_error=float(np.max(np.abs(np.array(ref["scores"]) - meta["scores"]))))
print(json.dumps(result, indent=2, allow_nan=False))
