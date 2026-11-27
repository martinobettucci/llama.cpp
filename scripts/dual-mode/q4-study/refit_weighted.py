"""Fixed-code refit (WSP v1.1): refit the FP16 block scales of K-quant tensors against BF16 with imatrix weights.

refit_weighted.py SOURCE.gguf BF16.gguf IMATRIX.gguf DEST.gguf MANIFEST.json

Integer codes and 6-bit sub-block scales stay as they are. Per 256-weight block, Q4_K and Q5_K refit (d, dmin) by weighted
least squares, Q6_K refits d. The weight of element j of a row is the imatrix mean square of input column j, so the objective
approximates the output error. A block changes only if its weighted error drops after FP16 rounding.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "engine/gguf-py"))
from gguf import GGUFReader, GGMLQuantizationType as Type
from gguf.quants import Q4_K, Q5_K, Q6_K, dequantize

SIZES = {Type.Q4_K: (Q4_K, 144), Type.Q5_K: (Q5_K, 176), Type.Q6_K: (Q6_K, 210)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def importance(path):
    reader = GGUFReader(path)
    t = {x.name: x for x in reader.tensors}
    out = {}
    for name in t:
        if name.endswith(".in_sum2"):
            base = name[: -len(".in_sum2")]
            s2 = np.asarray(t[name].data, dtype=np.float64).reshape(-1)
            n = np.asarray(t[base + ".counts"].data, dtype=np.float64).reshape(-1)
            if len(n) == 1:
                out[base] = s2 / max(n[0], 1.0)
    return out


def refit(source, reference, imatrix, dest):
    if dest.exists():
        raise FileExistsError(dest)
    weights = importance(imatrix)
    if not weights:
        raise ValueError("no usable imatrix entries")
    shutil.copyfile(source, dest)
    edited = GGUFReader(dest, mode="r+")
    teacher = {t.name: t for t in GGUFReader(reference).tensors}
    stats = []
    for tensor in edited.tensors:
        if tensor.tensor_type not in SIZES:
            continue
        cls, nbytes = SIZES[tensor.tensor_type]
        target = teacher[tensor.name]
        if target.tensor_type not in (Type.BF16, Type.F16, Type.F32) or int(target.n_elements) != int(tensor.n_elements):
            raise ValueError(f"incompatible teacher for {tensor.name}")
        ne0 = int(tensor.shape[0])
        w_cols = weights.get(tensor.name)
        if w_cols is not None and len(w_cols) != ne0:
            w_cols = None
        blocks = tensor.data.reshape(-1, nbytes)
        tblocks = target.data.reshape(len(blocks), -1)
        per_row = ne0 // 256
        changed, before, after = 0, 0.0, 0.0
        for start in range(0, len(blocks), 4096):
            chunk = blocks[start:start + 4096]
            y = dequantize(tblocks[start:start + len(chunk)], target.tensor_type).reshape(-1, 256).astype(np.float64)
            x = cls.dequantize_blocks(chunk).astype(np.float64)
            if w_cols is None:
                w = np.ones_like(x)
            else:
                cols = (np.arange(start, start + len(chunk)) % per_row)[:, None] * 256 + np.arange(256)[None, :]
                w = np.maximum(w_cols[cols], 1e-12)
            proposal = chunk.copy()
            if tensor.tensor_type == Type.Q6_K:
                d = proposal[:, 208:210].view("<f2")
                energy = (w * x * x).sum(1)
                gain = np.divide((w * x * y).sum(1), energy, where=energy > 0, out=np.ones(len(x)))
                d[:] = (d.astype(np.float64) * np.maximum(gain[:, None], 0.0)).astype(np.float16)
            else:
                # x = d * a - dmin * b with a, b from the stored codes; solve the 2x2 weighted normal equations per block
                d0 = proposal[:, 0:2].view("<f2").astype(np.float64)[:, 0]
                m0 = proposal[:, 2:4].view("<f2").astype(np.float64)[:, 0]
                probe = proposal.copy()
                probe[:, 0:2].view("<f2")[:] = 1.0
                probe[:, 2:4].view("<f2")[:] = 0.0
                a = cls.dequantize_blocks(probe).astype(np.float64)
                probe[:, 0:2].view("<f2")[:] = 0.0
                probe[:, 2:4].view("<f2")[:] = 1.0
                b = -cls.dequantize_blocks(probe).astype(np.float64)
                if not np.allclose(d0[:, None] * a - m0[:, None] * b, x, rtol=1e-3, atol=1e-6 * np.abs(x).max()):
                    raise ValueError(f"block layout check failed for {tensor.name}")
                saa, sbb, sab = (w * a * a).sum(1), (w * b * b).sum(1), (w * a * b).sum(1)
                say, sby = (w * a * y).sum(1), (w * b * y).sum(1)
                det = saa * sbb - sab * sab
                ok = np.abs(det) > 1e-30 * np.maximum(saa * sbb, 1e-300)
                d_new = np.where(ok, (say * sbb - sby * sab) / np.where(ok, det, 1), d0)
                m_new = np.where(ok, -(saa * sby - sab * say) / np.where(ok, det, 1), m0)
                d_new = np.where(np.isfinite(d_new) & (d_new >= 0), d_new, d0)
                m_new = np.where(np.isfinite(m_new) & (m_new >= 0), m_new, m0)
                proposal[:, 0:2].view("<f2")[:, 0] = d_new.astype(np.float16)
                proposal[:, 2:4].view("<f2")[:, 0] = m_new.astype(np.float16)
            initial = (w * (x - y) ** 2).sum(1)
            final = (w * (cls.dequantize_blocks(proposal).astype(np.float64) - y) ** 2).sum(1)
            take = np.isfinite(final) & (final < initial)
            head = slice(208, 210) if tensor.tensor_type == Type.Q6_K else slice(0, 4)
            chunk[take, head] = proposal[take, head]
            changed += int(take.sum())
            before += float(initial.sum())
            after += float(np.where(take, final, initial).sum())
        stats.append(dict(tensor=tensor.name, type=tensor.tensor_type.name, weighted=w_cols is not None, blocks=len(blocks),
                          changed=changed, wsse_before=before, wsse_after=after))
        print(f"{tensor.name} {tensor.tensor_type.name} changed {changed}/{len(blocks)} wsse {before:.4g} -> {after:.4g}", flush=True)
    edited.data.flush()
    if source.stat().st_size != dest.stat().st_size:
        raise ValueError("size changed")
    return dict(source=digest(source), bf16=digest(reference), imatrix=digest(imatrix), edited=digest(dest),
                bytes=dest.stat().st_size, tensors=stats)


if __name__ == "__main__":
    src, ref, imx, dst, manifest = map(Path, sys.argv[1:6])
    result = refit(src, ref, imx, dst)
    with manifest.open("x") as out:
        json.dump(result, out, indent=2)
