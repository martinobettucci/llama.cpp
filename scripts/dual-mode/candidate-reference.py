"""Run the pinned Chon or Strands v2 implementation on the same typed requests as D1A."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

import torch
from reference_placement import place_on_cuda_with_host_ple


def load(args):
    load_device = "cpu" if args.cpu_ple else args.device
    if args.runtime == "chon":
        from chon.infer import DecisionModel

        if args.backbone is None:
            raise ValueError("Chon needs its local Gemma IT backbone")
        model = DecisionModel.load(str(args.backbone), adapter=str(args.checkpoint), device=load_device,
                                   dtype="bfloat16", reader="hf", merge=False, think=False)
        if args.cpu_ple:
            place_on_cuda_with_host_ple(model.model)
            model.device = torch.device("cuda")
            model.letter_ids = model.letter_ids.to(model.device)

        def evaluate(request):
            answers, usage = model.predict(request["state"], request["questions"])
            return {"answers": answers, "usage": usage}
    else:
        from strands_decider.core import Request
        from strands_decider.decision import load_decision_engine

        model = load_decision_engine(str(args.checkpoint), device=load_device, dtype="bfloat16", reuse_state=False)
        if args.cpu_ple:
            place_on_cuda_with_host_ple(model.backend.model)
            model.backend.device = torch.device("cuda")

        def evaluate(request):
            return model.evaluate(Request.model_validate(request)).model_dump(mode="json", exclude_none=True)

    return evaluate


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", choices=["chon", "strands-v2"])
parser.add_argument("checkpoint", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("--backbone", type=Path)
parser.add_argument("--device", required=True, choices=["cpu", "cuda", "mps"])
parser.add_argument("--cpu-ple", action="store_true", help="keep the Gemma per-layer table on CPU")
parser.add_argument("--output", type=Path, help="save rows in a new JSONL file")
args = parser.parse_args()
if args.cpu_ple and args.device != "cuda":
    parser.error("--cpu-ple requires CUDA")
if not args.checkpoint.is_dir() or (args.backbone and not args.backbone.is_dir()):
    parser.error("local model directories are required")
with redirect_stdout(sys.stderr):
    evaluate = load(args)
out = args.output.open("x") if args.output else sys.stdout
with torch.inference_mode(), args.cases.open() as stream:
    for line in stream:
        case = json.loads(line)
        with redirect_stdout(sys.stderr):
            start = time.monotonic()
            response = evaluate(case["request"])
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start
        expected = len(response["answers"]) if args.runtime == "strands-v2" else 0
        if response["usage"]["output_tokens"] != expected:
            raise ValueError(f"unexpected {args.runtime} usage on {case['id']}")
        print(json.dumps({"case_id": case["id"], "runtime": args.runtime, "device": args.device,
                          "cpu_ple": args.cpu_ple, "seconds": elapsed, "response": response}), file=out, flush=True)
