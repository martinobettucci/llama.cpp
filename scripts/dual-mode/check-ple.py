"""Compare the native per-layer token embedding table to the original BF16 safetensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf


def digest_region(path, offset, length):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        while length:
            chunk = stream.read(min(length, 4 * 1024 * 1024))
            if not chunk:
                raise ValueError("truncated embedding table")
            digest.update(chunk)
            length -= len(chunk)
    return digest.hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("fixtures", type=Path, help="original causal rows from encoding-fixtures.py")
parser.add_argument("models", type=Path, nargs="+")
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
with args.source.open("rb") as source:
    length = int.from_bytes(source.read(8), "little")
    meta = json.loads(source.read(length))["model.language_model.embed_tokens_per_layer.weight"]
    count, width = meta["shape"]
    first, end = meta["data_offsets"]
    if meta["dtype"] != "BF16" or end-first != 2*count*width:
        raise ValueError("unexpected source PLE dtype or dimensions")
    start = 8 + length + first
first_case = json.loads(args.fixtures.read_text().splitlines()[0])
sample_ids = sorted({i for q in first_case["expected"].values() for i in q["ids"]})
source_hash = digest_region(args.source, start, end-first)
results = {}
for path in args.models:
    model = gguf.GGUFReader(path)
    table = next(t for t in model.tensors if t.name == "per_layer_token_embd.weight")
    layers = int(model.fields["gemma4.block_count"].contents())
    if list(table.shape) != [width, count] or width % layers:
        raise ValueError(f"incorrect native PLE dimensions in {path}")
    error2 = np.zeros(layers)
    source2 = np.zeros(layers)
    max_abs = np.zeros(layers)
    with args.source.open("rb") as source:
        for token in sample_ids:
            source.seek(start + token * width * 2)
            raw = np.frombuffer(source.read(width * 2), dtype="<u2")
            expected = (raw.astype("<u4") << 16).view("<f4").astype(np.float64).reshape(layers, -1)
            actual = gguf.dequantize(table.data[token:token+1], table.tensor_type).astype(np.float64).reshape(expected.shape)
            if not np.isfinite(actual).all():
                raise ValueError(f"nonfinite embedding row {token} in {path}")
            diff = actual-expected
            error2 += np.square(diff).sum(axis=1)
            source2 += np.square(expected).sum(axis=1)
            max_abs = np.maximum(max_abs, np.abs(diff).max(axis=1))
    item = dict(storage=table.tensor_type.name, rows=count, row_width=width, layers=layers,
                sampled_relative_l2=np.sqrt(error2 / np.maximum(source2, 1e-30)).tolist(), sampled_max_abs=max_abs.tolist())
    if table.tensor_type == gguf.GGMLQuantizationType.BF16:
        item["whole_table_sha256"] = digest_region(path, table.data_offset, table.n_bytes)
        item["byte_identical_to_source"] = item["whole_table_sha256"] == source_hash
    results[path.name] = item
args.output.write_text(json.dumps(dict(source_table_sha256=source_hash, sampled_token_ids=sample_ids,
                                       case_id=first_case["id"], models=results), indent=2) + "\n")
