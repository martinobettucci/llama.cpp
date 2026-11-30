"""Convert the D1A text pointer head to a standalone F32 GGUF."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
config = json.loads((args.checkpoint / "d1a_config.json").read_text())
width = {"google/gemma-4-E2B-it": 1536, "google/gemma-4-E4B-it": 2560}.get(config["base"])
if (width is None or config["head_dim"] != 256
        or config["special_embeddings"] or config["option_isolation"]):
    raise ValueError("unsupported D1A configuration")
temperature = config["temperature"]
if not math.isfinite(temperature) or temperature <= 0:
    raise ValueError("invalid calibration temperature")
path = args.checkpoint / "head.safetensors"
weights = load_file(path)
expected = {f"{role}.{kind}": shape for role in ("q", "k")
            for kind, shape in (("weight", (256, width)), ("bias", (256,)))}
if set(weights) != set(expected):
    raise ValueError("incomplete or unexpected pointer head")
writer = gguf.GGUFWriter(args.output, "gemma4")
writer.add_string("decision.type", "d1a-pointer-v1")
writer.add_string("decision.base", config["base"])
writer.add_string("decision.base_revision", config["base_revision"])
writer.add_string("decision.source_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
writer.add_float32("decision.temperature", temperature)
for name, shape in expected.items():
    tensor = weights[name]
    if tensor.shape != shape or not np.isfinite(tensor).all():
        raise ValueError(f"invalid head tensor {name}")
    writer.add_tensor(name, tensor.astype(np.float32))
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
