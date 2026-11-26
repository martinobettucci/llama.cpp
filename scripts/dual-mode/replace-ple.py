"""Copy a verified Q4_K_M backbone, replacing only its per-layer token table from the verified BF16 model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf

TABLE = "per_layer_token_embd.weight"
SPEC = Path(__file__).with_name("decision-config.json")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_digest(tensor):
    return hashlib.sha256(memoryview(tensor.data).cast("B")).hexdigest()


def original_bf16_table(path, template):
    """Map the original Google table without materializing its 4.7 GB payload."""
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length < 100_000_000:
            raise ValueError("invalid safetensors header")
        header = json.loads(stream.read(length))
    tensor = header["model.language_model.embed_tokens_per_layer.weight"]
    rows, width = tensor["shape"]
    start, end = tensor["data_offsets"]
    if tensor["dtype"] != "BF16" or list(template.shape) != [width, rows] or end - start != rows * width * 2:
        raise ValueError("incompatible source table")
    offset = 8 + length + start
    raw = np.memmap(path, mode="r", dtype=np.uint8, offset=offset, shape=(rows, width * 2))
    return template._replace(tensor_type=gguf.GGMLQuantizationType.BF16, n_bytes=raw.nbytes, data_offset=offset, data=raw)


def build(models, directory, safetensors=None):
    spec = json.loads(SPEC.read_text())
    readers = {}
    parents = {}
    for quant in (["Q4_K_M"] if safetensors else ["Q4_K_M", "BF16"]):
        path = models / f"gemma-4-E2B-it-{quant}.gguf"
        digest = sha256(path)
        if spec["backbone_sha256"].get(digest) != path.name:
            raise ValueError(f"unexpected parent GGUF: {path.name}")
        parents[path.name] = digest
        readers[quant] = gguf.GGUFReader(path)
    base = readers["Q4_K_M"]
    original = next(t for t in base.tensors if t.name == TABLE)
    if safetensors:
        lock = json.loads(SPEC.with_name("reference-sources.json").read_text())["hf_reference"]
        digest = sha256(safetensors)
        if digest != lock["files"]["model.safetensors"]["digest"] or base.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError("incorrect original safetensors snapshot or byte order")
        parents[safetensors.name] = digest
        replacement = original_bf16_table(safetensors, original)
    else:
        source = readers["BF16"]
        if base.endianess != source.endianess:
            raise ValueError("incompatible byte orders")
        replacement = next(t for t in source.tensors if t.name == TABLE)
    if list(original.shape) != list(replacement.shape) or original.tensor_type == replacement.tensor_type:
        raise ValueError("PLE table must have the same shape and a different representation")
    chosen = [replacement if t.name == TABLE else t for t in base.tensors]
    path = directory / "gemma-4-E2B-it-Q4_K_M-ple-BF16.gguf"
    writer = gguf.GGUFWriter(path, arch="gemma4", endianess=base.endianess)
    try:
        for field in base.fields.values():
            if field.name.startswith("GGUF.") or field.name == gguf.Keys.General.ARCHITECTURE:
                continue
            value = field.contents()
            if field.name == gguf.Keys.General.ALIGNMENT:
                writer.data_alignment = value
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, value, field.types[0], sub_type=subtype)
        for t in chosen:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for t in chosen:
            writer.write_tensor_data(t.data, tensor_endianess=base.endianess)
    finally:
        writer.close()
    reread = gguf.GGUFReader(path)
    for expected, actual in zip(chosen, reread.tensors, strict=True):
        if (expected.name != actual.name or expected.tensor_type != actual.tensor_type or
                list(expected.shape) != list(actual.shape) or tensor_digest(expected) != tensor_digest(actual)):
            raise ValueError("incorrect copied tensor " + expected.name)
    digest = sha256(path)
    spec["backbone_sha256"] = {digest: path.name}
    spec["derived_from"] = parents
    spec["replacement"] = dict(tensor=TABLE, original_type=original.tensor_type.name, new_type=replacement.tensor_type.name,
                               bytes_before=original.n_bytes, bytes_after=replacement.n_bytes, verified_tensors=len(chosen))
    (directory / "decision-config.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--safetensors", type=Path, help="take the BF16 table directly from the pinned original weights")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        directory = Path(temp) / "mixed"
        directory.mkdir()
        build(args.models, directory, args.safetensors)
        directory.rename(args.output)
