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
from reference_placement import parameter_placement, place_on_cuda_with_host_ple

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("backbone", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
parser.add_argument("--trace", type=Path, help="save first case decoder residuals at readout positions")
parser.add_argument("--cpu-ple", action="store_true", help="keep the large per-layer embedding lookup on CPU for small CUDA cards")
parser.add_argument("--resident-layers", type=int, help="with --cpu-ple, stream the remaining frozen layers through CUDA")
parser.add_argument("--output", type=Path, help="write JSONL to a new file instead of stdout")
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
if args.cpu_ple and device != "cuda":
    parser.error("--cpu-ple requires CUDA")
if args.resident_layers is not None and not args.cpu_ple:
    parser.error("--resident-layers requires --cpu-ple")
if args.cpu_ple:
    tok, model = ck.load("cpu", LoadOptions(merge=False, backend="torch", attn="sdpa"))
    place_on_cuda_with_host_ple(model, resident_layers=args.resident_layers)
    model.device = device
else:
    tok, model = ck.load(device, LoadOptions(merge=False, backend="torch"))
placement = parameter_placement(model, device)
if args.resident_layers is not None:
    placement["resident_layers"] = args.resident_layers
out = args.output.open("x") if args.output else sys.stdout
with torch.inference_mode(), args.cases.open() as stream:
    for index, line in enumerate(stream):
        case = json.loads(line)
        start = time.monotonic()
        rec, meta = to_record(SystemOneRequest.model_validate(case["request"]))
        enc = model.encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
        answers = {}
        probabilities = model.probs(enc)
        if device == "cuda":
            torch.cuda.synchronize()
            placement["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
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
        print(json.dumps({"case_id": case["id"], "seconds": elapsed, **placement, "cpu_ple": args.cpu_ple,
                          "response": {"answers": answers, "usage": {"output_tokens": 0}},
                          "input_ids": enc["ids"]}), file=out, flush=True)
