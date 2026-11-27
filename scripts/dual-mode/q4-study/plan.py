"""Payload size of a tensor-type allocation: plan.py STOCK.gguf [GROUP=TYPE ...]

Groups: ple (per_layer_token_embd), tok (token_embd), attn (attn_q/k/v/o), ffn (ffn_gate/up/down), q6 (tensors that
are Q6_K in the stock file). Unlisted tensors keep their stock type.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "engine/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as Type  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES  # noqa: E402

reader = GGUFReader(sys.argv[1])
args = sys.argv[2:]
write = None
if "--write" in args:
    i = args.index("--write")
    write = Path(args[i + 1])
    del args[i:i + 2]
spec = dict(a.split("=") for a in args)
pins = []
GROUPS = {"ple": r"^per_layer_token_embd\.weight$", "tok": r"^token_embd\.weight$",
          "attn": r"\.attn_(q|k|v|output)\.weight$", "ffn": r"\.ffn_(gate|up|down)\.weight$"}


def nbytes(n, t):
    block, size = GGML_QUANT_SIZES[t]
    return n // block * size


stock = total = 0
for t in reader.tensors:
    n = int(t.n_elements)
    cur = t.tensor_type
    stock += int(t.n_bytes)
    new = cur
    for g, pat in GROUPS.items():
        if g in spec and re.search(pat, t.name) and cur not in (Type.F32, Type.BF16, Type.F16):
            if g != "q6" and not (cur == Type.Q6_K and "q6" not in spec and g in ("attn", "ffn")):
                new = Type[spec[g].upper()]
    if "q6" in spec and cur == Type.Q6_K:
        new = Type[spec["q6"].upper()]
    total += nbytes(n, new) if new != cur else int(t.n_bytes)
    if cur not in (Type.F32, Type.BF16, Type.F16) or sum(d > 1 for d in t.shape) >= 2:
        pins.append(f"^{re.escape(t.name)}$={new.name.lower()}")  # 2-D F32/BF16 tensors keep their stock type
if write:
    write.write_text("\n".join(pins) + "\n")
print(f"stock payload {stock} new payload {total} delta {total - stock:+d} ({(total - stock) / 2**20:+.1f} MiB)")
