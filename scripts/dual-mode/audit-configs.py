"""Verify pinned checkpoint configuration bytes and compare published tokenizer and architecture metadata."""
import argparse
import hashlib
import json
from pathlib import Path


def blob_id(entry):
    return entry.get("lfs", {}).get("sha256") or entry["blobId"]


def verify(path, entry):
    data = path.read_bytes()
    if entry.get("lfs"):
        digest = hashlib.sha256(data).hexdigest()
    else:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if len(data) != entry["size"] or digest != blob_id(entry):
        raise ValueError("invalid pinned configuration: " + str(path))
    return json.loads(data)


def flattened(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flattened(item, f"{prefix}.{key}" if prefix else key))
        return result
    return {prefix: value}


def study(root):
    manifests = {p.stem: json.loads(p.read_text()) for p in (root/"audit/hub").glob("*.json")}
    base = "google--gemma-4-E2B-it-training"
    records = {}
    for name, manifest in manifests.items():
        objects = {obj["rfilename"]: obj for obj in manifest["siblings"]}
        files = {n: verify(root/"audit/configs"/name/n, obj) for n, obj in objects.items()
                 if n.endswith("config.json") and obj["size"] < 1000000}
        model = files.get("config.json", {})
        text = model.get("text_config", model)
        records[name] = dict(repository=manifest["id"], revision=manifest["sha"],
                             tokenizer={n: blob_id(objects[n]) for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                                        if n in objects},
                             text={k: text[k] for k in ("model_type", "num_hidden_layers", "hidden_size", "rms_norm_eps",
                                                        "sliding_window", "layer_types", "num_kv_shared_layers",
                                                        "hidden_size_per_layer_input", "attention_bias") if k in text},
                             full_config_files={n: blob_id(objects[n]) for n in files},
                             tokenizer_config=flattened(files.get("tokenizer_config.json", {})))
    for name, entry in records.items():
        ref = records[base]
        entry["tokenizer_vs_training_it"] = {
            key: "absent" if key not in entry["tokenizer"] else
                 "same_blob" if entry["tokenizer"][key] == ref["tokenizer"].get(key) else "different_blob"
            for key in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
        a, b = ref["tokenizer_config"], entry["tokenizer_config"]
        entry["tokenizer_config_differences"] = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]) if b else None
        entry["text_config_differences"] = {k: dict(base=ref["text"].get(k), candidate=v) for k, v in entry["text"].items()
                                            if ref["text"].get(k) != v}
    for entry in records.values():
        del entry["tokenizer_config"]
    return records


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.write_text(json.dumps(study(args.workspace), indent=2) + "\n")
