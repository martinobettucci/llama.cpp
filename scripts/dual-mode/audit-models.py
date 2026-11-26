"""Compare local safetensors shards or header-only snapshots against a reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "F64": "<f8", "I64": "<i8",
          "I32": "<i4", "I16": "<i2", "U32": "<u4", "U16": "<u2", "I8": "i1", "U8": "u1", "BOOL": "?"}


def index(files, headers):
    tensors = {}
    for path in files:
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if size < 2 or size > 100_000_000:
                raise ValueError(f"invalid tensor header in {path}")
            meta = json.loads(stream.read(size))
        meta.pop("__metadata__", None)
        for name, entry in meta.items():
            start, end = entry["data_offsets"]
            if name in tensors or not 0 <= start <= end or any(n < 0 for n in entry["shape"]):
                raise ValueError(f"invalid or duplicate tensor {name}")
            if not headers and size + 8 + end > path.stat().st_size:
                raise ValueError(f"truncated {path}")
            tensors[name] = dict(shape=entry["shape"], dtype=entry["dtype"], bytes=end-start,
                                 parameters=math.prod(entry["shape"]), path=str(path), offset=8+size+start)
    return tensors


def view(t):
    dtype = np.dtype(DTYPES[t["dtype"]])
    if t["parameters"] * dtype.itemsize != t["bytes"]:
        raise ValueError(f"invalid byte length for {t}")
    return np.memmap(t["path"], dtype, "r", offset=t["offset"], shape=(t["parameters"],))


def values(chunk, dtype):
    if dtype == "BF16":
        return (chunk.astype("<u4") << 16).view("<f4")
    return chunk


def metrics(base, candidate, spectrum):
    x, y = view(base), view(candidate)
    hx, hy = hashlib.sha256(), hashlib.sha256()
    aa = bb = ab = dd = 0.0
    identical = nonfinite_pairs = nonfinite_mismatches = 0
    raw_x, raw_y = hashlib.sha256(), hashlib.sha256()
    for pos in range(0, len(x), 131072):
        raw_a, raw_b = x[pos:pos+131072], y[pos:pos+131072]
        raw_x.update(raw_a.tobytes())
        raw_y.update(raw_b.tobytes())
        va, vb = values(raw_a, base["dtype"]), values(raw_b, candidate["dtype"])
        if va.dtype.kind in "iu" or vb.dtype.kind in "iu":
            # longdouble on this platform has at least 64 mantissa bits for integer comparison.
            if np.finfo(np.longdouble).nmant < 63 and (va.dtype.itemsize == 8 or vb.dtype.itemsize == 8):
                raise ValueError("exact 64-bit integer comparison needs a wider mantissa")
            equal = va.astype(np.longdouble) == vb.astype(np.longdouble)
        else:
            equal = (va == vb) | (np.isnan(va) & np.isnan(vb))
        identical += int(np.count_nonzero(equal))
        a, b = va.astype("<f8"), vb.astype("<f8")
        hx.update(a.tobytes())
        hy.update(b.tobytes())
        finite = np.isfinite(a) & np.isfinite(b)
        if not finite.all():
            nonfinite_pairs += int(np.count_nonzero(~finite))
            nonfinite_mismatches += int(np.count_nonzero(~finite & ~equal))
            a, b = a[finite], b[finite]
        delta = a-b
        aa += a @ a
        bb += b @ b
        ab += a @ b
        dd += delta @ delta
    result = dict(base_raw_sha256=raw_x.hexdigest(), candidate_raw_sha256=raw_y.hexdigest(),
                  nonfinite_pairs=nonfinite_pairs, nonfinite_mismatches=nonfinite_mismatches,
                  base_sha256_f64le=hx.hexdigest(), candidate_sha256_f64le=hy.hexdigest(),
                  identical_parameters=identical, frobenius=math.sqrt(dd),
                  relative_error=math.sqrt(dd/aa) if aa else None,
                  cosine=float(ab/math.sqrt(aa*bb)) if aa and bb else None)
    if dd and not nonfinite_pairs and len(base["shape"]) == 2:
        m, n = base["shape"]
        rows = np.linspace(0, m - 1, min(64, m), dtype=np.int64)
        cols = np.linspace(0, n - 1, min(64, n), dtype=np.int64)
        indices = rows[:, None] * n + cols[None, :]
        sample = values(x[indices], base["dtype"]).astype(np.float64) - values(y[indices], candidate["dtype"])
        singular = np.linalg.svd(sample, compute_uv=False)
        tolerance = float(max(sample.shape) * np.finfo(np.float64).eps * singular[0])
        result["sampled_submatrix"] = dict(shape=list(sample.shape), numerical_rank=int(np.sum(singular > tolerance)),
                                           absolute_rank_tolerance=tolerance, singular_values=singular.tolist())
        # A submatrix cannot have larger singular values than its parent.
        # Its tail energy bounds the minimum full-matrix residual from below.
        result["rank16_min_residual_frobenius"] = float(np.linalg.norm(singular[16:]))
    if spectrum and dd and not nonfinite_pairs and len(base["shape"]) == 2:
        if base["parameters"] > 16_000_000:
            result["spectrum_status"] = "above exact SVD budget of 16 million matrix elements"
            return result
        m = values(x, base["dtype"]).astype("float64") - values(y, candidate["dtype"])
        singular = np.linalg.svd(m.reshape(base["shape"]), compute_uv=False)
        energy = np.cumsum(singular**2)
        result["rank_99pct_energy"] = int(np.searchsorted(energy, .99*energy[-1])+1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--headers-only", action="store_true", help="report matching layouts only")
    parser.add_argument("--spectrum", action="store_true", help="full SVD of each changed matrix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = index(args.base, args.headers_only)
    candidate = index(args.candidate, args.headers_only)
    # Some text-only exports remove the wrapper around the Gemma language model.
    # Record the on-disk name so a match can be traced back to each checkpoint.
    aligned = {}
    for name, entry in candidate.items():
        target = name
        if name not in base:
            alternatives = ["model.language_model." + name, "model." + name]
            if name.startswith("language_model.model."):
                alternatives.append("model.language_model." + name.removeprefix("language_model.model."))
            matches = [alias for alias in alternatives if alias in base]
            if len(matches) > 1:
                raise ValueError(f"ambiguous base tensor for {name}: {matches}")
            if matches:
                target = matches[0]
        if target in aligned:
            raise ValueError(f"ambiguous name mapping for {target}")
        aligned[target] = dict(entry, source_name=name)
    candidate = aligned
    rows = []
    shared = equal_params = equal_tensors = 0
    for name in sorted(base.keys() | candidate.keys()):
        a, b = base.get(name), candidate.get(name)
        row = {"name": name, "base": a, "candidate": b}
        if not a or not b:
            row["status"] = "additional" if b else "absent"
        elif a["shape"] != b["shape"]:
            row["status"] = "shape_change"
        elif args.headers_only:
            row["status"] = "unverified_values"
        else:
            row.update(metrics(a, b, args.spectrum))
            exact = row["identical_parameters"] == a["parameters"]
            row["status"] = "equal_values" if exact else "modified"
            equal_params += row["identical_parameters"]
            equal_tensors += int(exact)
            if exact and a["dtype"] == b["dtype"] and row["base_raw_sha256"] == row["candidate_raw_sha256"]:
                shared += a["bytes"]
        rows.append(row)
    summary = {"base_bytes": sum(t["bytes"] for t in base.values()),
               "base_parameters": sum(t["parameters"] for t in base.values()),
               "candidate_bytes": sum(t["bytes"] for t in candidate.values())}
    if not args.headers_only:
        summary.update(shared_tensor_bytes=shared, equal_tensor_fraction=equal_tensors/len(base),
                       equal_parameter_fraction=equal_params/summary["base_parameters"])
        summary["shared_weight_ratio"] = shared / summary["base_bytes"]
        summary["candidate_bytes_without_exact_match"] = summary["candidate_bytes"] - shared
    args.output.write_text(json.dumps({"summary": summary, "tensors": rows}, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
