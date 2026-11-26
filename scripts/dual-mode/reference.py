"""Score benchmark cases with the original unmerged D1A Torch implementation."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from d1a.backends.checkpoint import Checkpoint, LoadOptions
from d1a.core.api import SystemOneRequest, to_record
from d1a.core.encoding import SERVE_MAX_BRANCH, SERVE_MAX_STATE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backbone", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
parser.add_argument("--trace", type=Path, help="save first case decoder residuals at readout positions")
args = parser.parse_args()
device = args.device
if device == "auto":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
if device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA requested, but PyTorch cannot access a CUDA device")
if device == "mps" and not torch.backends.mps.is_available():
    parser.error("MPS requested, but PyTorch cannot access an MPS device")
device_name = torch.cuda.get_device_name(0) if device == "cuda" else device
print(f"Reference inference device: {device_name}", file=sys.stderr)

# Redirect the reference loader to the local, fingerprint-verified snapshot.
ck = Checkpoint(str(args.checkpoint.resolve()))
ck.meta.base = str(args.backbone.resolve())
ck.meta.base_revision = None
tok, model = ck.load(device, LoadOptions(merge=False, backend="torch"))
with torch.inference_mode(), args.cases.open() as stream:
    for index, line in enumerate(stream):
        case = json.loads(line)
        start = time.monotonic()
        rec, meta = to_record(SystemOneRequest.model_validate(case["request"]))
        enc = model.encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
        answers = {}
        probabilities = model.probs(enc)
        elapsed = time.monotonic() - start
        if index == 0 and args.trace:
            from reference_trace import save_trace
            save_trace(args.trace, model, enc, case["id"])
        if gate := os.environ.pop("DUAL_MODE_MEMORY_GATE", None):
            Path(gate + ".ready").touch()
            while not Path(gate).exists():
                time.sleep(.05)
        for q, p in zip(meta, probabilities, strict=True):
            probs = dict(zip(q["keys"], p.float().tolist(), strict=True))
            answers[q["id"]] = ({"type": "noul", "noul": probs["true"]} if q["type"] == "noul"
                                else {"type": q["type"], "probabilities": probs})
        print(json.dumps({"case_id": case["id"], "seconds": elapsed, "device": device,
                          "response": {"answers": answers, "usage": {"output_tokens": 0}},
                          "input_ids": enc["ids"]}), flush=True)
