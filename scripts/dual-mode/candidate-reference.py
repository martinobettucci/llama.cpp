"""Score pinned candidate checkpoints on the same typed requests as D1A."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import tempfile
import time

import torch
from reference_placement import parameter_placement, place_on_cuda_with_host_ple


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
        torso = model.model

        def evaluate(request):
            answers, usage = model.predict(request["state"], request["questions"])
            return {"answers": answers, "usage": usage}
    elif args.runtime == "jeff":
        from jeff_reference import load_jeff

        torso, evaluate = load_jeff(args.checkpoint, args.device, args.cpu_ple)
    elif args.runtime == "classone":
        from classone_reference import load_classone

        torso, evaluate = load_classone(args.checkpoint, args.device, args.cpu_ple)
    elif args.runtime == "jevling":
        from jevling_reference import load_jevling

        torso, evaluate = load_jevling(args.checkpoint, args.device, args.cpu_ple)
    elif args.runtime == "strands-v1":
        from strands_decider.infer import load_engine
        from strands_decider.schema import SystemOneRequest

        if args.backbone is None:
            raise ValueError("Strands v1 needs its local Gemma IT backbone")
        # Redirect only the base location and host embedding placement. The SDK
        # loads the published tokenizer, three-seed adapter, pointer and calibration.
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            config_name = "strands_decider_config.json"
            for path in args.checkpoint.iterdir():
                if path.name != config_name:
                    (snapshot / path.name).symlink_to(path.resolve())
            config = json.loads((args.checkpoint / config_name).read_text())
            if config["base_model"] != "google/gemma-4-E2B-it":
                raise ValueError("unexpected Strands v1 backbone")
            config.update(base_model=str(args.backbone.resolve()), host_embeddings=args.cpu_ple)
            (snapshot / config_name).write_text(json.dumps(config))
            model = load_engine(str(snapshot), device=args.device, use_prefix_cache=False)
        torso = model.model.torso

        def evaluate(request):
            return model.evaluate(SystemOneRequest.model_validate(request)).model_dump(mode="json", exclude_none=True)
    else:
        from strands_decider.core import Request
        from strands_decider.decision import load_decision_engine

        model = load_decision_engine(str(args.checkpoint), device=load_device, dtype="bfloat16", reuse_state=False)
        if args.cpu_ple:
            place_on_cuda_with_host_ple(model.backend.model)
            model.backend.device = torch.device("cuda")
        torso = model.backend.model

        def evaluate(request):
            return model.evaluate(Request.model_validate(request)).model_dump(mode="json", exclude_none=True)

    placement = parameter_placement(torso, args.device)
    print(json.dumps(placement), file=sys.stderr, flush=True)
    return evaluate, placement, torso


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", choices=["chon", "strands-v1", "strands-v2", "jevling", "classone", "jeff"])
parser.add_argument("checkpoint", type=Path)
parser.add_argument("cases", type=Path)
parser.add_argument("--backbone", type=Path)
parser.add_argument("--device", required=True, choices=["cpu", "cuda", "mps"])
parser.add_argument("--cpu-ple", action="store_true", help="keep the Gemma per-layer table on CPU")
parser.add_argument("--trace-passes", action="store_true", help="record each invocation of the first Gemma decoder layer")
parser.add_argument("--output", type=Path, help="save rows in a new JSONL file")
args = parser.parse_args()
if args.cpu_ple and args.device != "cuda":
    parser.error("--cpu-ple requires CUDA")
if not args.checkpoint.is_dir() or (args.backbone and not args.backbone.is_dir()):
    parser.error("local model directories are required")
with redirect_stdout(sys.stderr):
    evaluate, placement, torso = load(args)
passes = []
if args.trace_passes:
    layers = [m for name, m in torso.named_modules() if name.endswith("layers.0")
              and type(m).__name__ == "Gemma4TextDecoderLayer"]
    if len(layers) != 1:
        raise ValueError("expected one first Gemma text decoder layer")

    def record_pass(module, inputs, kwargs):
        hidden = inputs[0] if inputs else kwargs["hidden_states"]
        passes.append(dict(device=str(hidden.device), batch=hidden.shape[0], tokens_per_row=hidden.shape[1]))

    layers[0].register_forward_pre_hook(record_pass, with_kwargs=True)

out = args.output.open("x") if args.output else sys.stdout
with torch.inference_mode(), args.cases.open() as stream:
    for line in stream:
        case = json.loads(line)
        passes.clear()
        with redirect_stdout(sys.stderr):
            start = time.monotonic()
            response = evaluate(case["request"])
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - start
        expected = len(response["answers"]) if args.runtime.startswith("strands-") else 0
        if response["usage"]["output_tokens"] != expected:
            raise ValueError(f"unexpected {args.runtime} usage on {case['id']}")
        trace = {}
        if args.trace_passes:
            if not passes or any(p["device"].split(":")[0] != args.device for p in passes):
                raise ValueError("missing decoder execution on the requested device")
            trace["decoder_passes"] = passes
        print(json.dumps({"case_id": case["id"], "runtime": args.runtime, **placement, **trace,
                          "cpu_ple": args.cpu_ple, "seconds": elapsed, "response": response}), file=out, flush=True)
