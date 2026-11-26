"""Score benchmark cases with the original unmerged D1A Torch implementation."""
import argparse
import json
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
args = parser.parse_args()

# Redirect the reference loader to the local, fingerprint-verified snapshot.
ck = Checkpoint(str(args.checkpoint.resolve()))
ck.meta.base = str(args.backbone.resolve())
ck.meta.base_revision = None
tok, model = ck.load("cpu", LoadOptions(merge=False, backend="torch"))
with torch.inference_mode(), args.cases.open() as stream:
    for line in stream:
        case = json.loads(line)
        start = time.monotonic()
        rec, meta = to_record(SystemOneRequest.model_validate(case["request"]))
        enc = model.encode(tok, rec, max_state=SERVE_MAX_STATE, max_branch=SERVE_MAX_BRANCH)
        answers = {}
        for q, p in zip(meta, model.probs(enc), strict=True):
            probs = dict(zip(q["keys"], p.float().tolist(), strict=True))
            answers[q["id"]] = ({"type": "noul", "noul": probs["true"]} if q["type"] == "noul"
                                else {"type": q["type"], "probabilities": probs})
        print(json.dumps({"case_id": case["id"], "seconds": time.monotonic()-start,
                          "response": {"answers": answers, "usage": {"output_tokens": 0}},
                          "input_ids": enc["ids"]}), flush=True)
