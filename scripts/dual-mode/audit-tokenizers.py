"""Compare pinned tokenizer vocabularies, merges, added tokens and processing rules against the IT training revision."""
import argparse
import hashlib
import json
from pathlib import Path


def load(root, digest, source):
    data = (root/source["path"]).read_bytes()
    actual = hashlib.sha256(data).hexdigest() if len(digest) == 64 else hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    if actual != digest or len(data) != source["size"]:
        raise ValueError("invalid tokenizer snapshot: " + source["path"])
    return json.loads(data)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workspace", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
sources = json.loads((args.workspace/"audit/tokenizer-sources.json").read_text())
base_digest = next(d for d, s in sources.items() if "google--gemma-4-E2B-it-training" in s["snapshots"])
base = load(args.workspace, base_digest, sources[base_digest])
ref_vocab = base["model"]["vocab"]
reports = {}
for digest, source in sources.items():
    obj = load(args.workspace, digest, source)
    vocab = obj["model"]["vocab"]
    changed = sorted((k, ref_vocab.get(k), vocab.get(k)) for k in ref_vocab.keys() | vocab.keys() if ref_vocab.get(k) != vocab.get(k))
    a = {s["content"]: s for s in base["added_tokens"]}
    b = {s["content"]: s for s in obj["added_tokens"]}
    changed_added = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    reports[digest] = dict(snapshots=source["snapshots"], vocab_size=len(vocab), changed_vocab_entries=len(changed),
        vocab_difference_examples=changed[:20], added_tokens_changed=changed_added,
        merges_identical=obj["model"].get("merges") == base["model"].get("merges"),
        other_model_fields_changed=sorted(k for k in obj["model"].keys() | base["model"].keys()
                                          if k not in ("merges","vocab") and obj["model"].get(k) != base["model"].get(k)),
        processing_fields_changed=sorted(k for k in obj.keys() | base.keys()
                                          if k not in ("model","added_tokens") and obj.get(k) != base.get(k)))
args.output.write_text(json.dumps(dict(reference=base_digest,tokenizers=reports),indent=2,ensure_ascii=False)+"\n")
