"""Run the pinned Chon or Strands v2 implementation on the same typed requests as D1A."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

import torch


def load(args):
    if args.runtime == "chon":
        from chon.infer import DecisionModel

        if args.backbone is None:
            raise ValueError("Chon needs its local Gemma IT backbone")
        model = DecisionModel.load(str(args.backbone), adapter=str(args.checkpoint), device=args.device,
                                   dtype="bfloat16", reader="hf", merge=False, think=False)

        def evaluate(request):
            answers, usage = model.predict(request["state"], request["questions"])
            return {"answers": answers, "usage": usage}
    else:
        from strands_decider.core import Request
        from strands_decider.decision import load_decision_engine

        model = load_decision_engine(str(args.checkpoint), device=args.device, dtype="bfloat16", reuse_state=False)

        def evaluate(request):
            return model.evaluate(Request.model_validate(request)).model_dump(mode="json", exclude_none=True)

    return evaluate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", choices=["chon", "strands-v2"])
parser.add_argument("checkpoint", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("--backbone", type=Path)
parser.add_argument("--device", required=True, choices=["cpu", "cuda", "mps"])
args = parser.parse_args()
if not args.checkpoint.is_dir() or (args.backbone and not args.backbone.is_dir()):
    parser.error("local model directories are required")
with redirect_stdout(sys.stderr):
    evaluate = load(args)
with torch.inference_mode(), args.cases.open() as stream:
    for line in stream:
        case = json.loads(line)
        with redirect_stdout(sys.stderr):
            start = time.monotonic()
            response = evaluate(case["request"])
            elapsed = time.monotonic() - start
        expected = len(response["answers"]) if args.runtime == "strands-v2" else 0
        if response["usage"]["output_tokens"] != expected:
            raise ValueError(f"unexpected {args.runtime} usage on {case['id']}")
        print(json.dumps({"case_id": case["id"], "runtime": args.runtime, "device": args.device,
                          "seconds": elapsed, "response": response}), flush=True)
