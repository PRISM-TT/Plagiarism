"""Bounded numerical identity and unscaled LoRA-product screening.

Only hashes and limited product samples are persisted. No model is loaded.
"""

import hashlib
import json
import re

MAX_TENSOR = 8 * 1024**2
MAX_MODULES = 128
MAX_RANK = 128  # Comparison bounds, not the SDK's independent admission ceiling.
ROLE = re.compile(r"^(.*)\.lora_([AB])(?:\.([A-Za-z0-9_-]+))?\.weight$")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def summarize(name, array):
    import numpy as np

    match = ROLE.fullmatch(name)
    if array.dtype.kind != "f" or array.size < (32 if match else 128) or array.nbytes > MAX_TENSOR:
        return {}
    a = np.asarray(array, dtype="<f8")
    if not np.isfinite(a).all():
        return {}
    peak = float(np.max(np.abs(a)))
    if not peak or float(np.std(a / peak)) <= 1e-10:
        return {}
    a = a.copy()
    a[a == 0] = 0  # Normalize signed zero, never rounding other values.
    flat = sha(a.tobytes(order="C"))
    shape = list(a.shape)
    result = {
        "numeric_value": sha(json.dumps([shape, flat], separators=(",", ":")).encode()),
        "flat_numeric_value": sha(json.dumps([int(a.size), flat], separators=(",", ":")).encode()),
    }
    if a.ndim == 2:
        orientations = [
            json.dumps([shape, flat], separators=(",", ":")),
            json.dumps([shape[::-1], sha(a.T.tobytes(order="C"))], separators=(",", ":")),
        ]
        result["matrix_orientation"] = sha(min(orientations).encode())
    if not match or a.ndim != 2:
        return result
    module, role, adapter = match.groups()
    module = module + (":" + adapter if adapter else "")
    rank = a.shape[0] if role == "A" else a.shape[1]
    long = a.shape[1] if role == "A" else a.shape[0]
    if not 1 <= rank <= MAX_RANK or long < 32:
        return result
    # Stable independent of factor labels, rank ordering or original dtype.
    seed = int(sha(("lora-product-v1:" + str(long)).encode())[:16], 16)
    rng = np.random.default_rng(seed)
    if role == "A":
        x = rng.choice([-1.0, 1.0], size=(long, 8)) / long**0.5
        small = a @ x
        gram = a @ a.T
    else:
        rows = np.sort(rng.choice(long, size=min(64, long), replace=False))
        small = a[rows, :]
        gram = a.T @ a
    result["_factor"] = {
        "module": module,
        "role": role,
        "rank": rank,
        "long": long,
        "small": small,
        "gram": gram,
    }
    return result


def attach(fp, records):
    import numpy as np

    factors = {}
    products = []
    for record in records:
        data = record.get("_advanced", {})
        for kind in ("numeric_value", "flat_numeric_value", "matrix_orientation"):
            if data.get(kind):
                fp.features.setdefault(kind, []).append(data[kind])
        factor = data.get("_factor")
        if factor:
            key = (factor["module"], factor["role"])
            if key in factors:
                continue
            if len(factors) >= MAX_MODULES * 2:
                continue
            factors[key] = factor
    for (module, role), a in factors.items():
        if role != "A":
            continue
        b = factors.get((module, "B"))
        if not b or a["rank"] != b["rank"]:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            norm2 = float(np.sum(a["gram"] * b["gram"].T))
            sample = b["small"] @ a["small"]
        if (
            not np.isfinite(sample).all()
            or not np.isfinite(norm2)
            or norm2 <= 1e-20
            or float(np.std(sample)) <= 1e-12
        ):
            continue
        products.append(
            {
                "module": module,
                "shape": [b["long"], a["long"]],
                "rank": a["rank"],
                "norm": norm2**0.5,
                "sample": sample.reshape(-1).tolist(),
            }
        )
    if products:
        fp.advanced = {
            "version": 1,
            "lora_products": products,
            "bounds": {
                "tensor_bytes": MAX_TENSOR,
                "modules": MAX_MODULES,
                "comparison_rank": MAX_RANK,
            },
            "scope": "Unscaled B@A: full factors used for a Frobenius norm and deterministic limited output/input projections. Alpha/rank and serving configuration are not compared; unexamined product entries are unverified.",
        }
        fp.features["lora_product_shape"] = sorted(
            {sha(json.dumps(p["shape"]).encode()) for p in products}
        )
    for kind in ("numeric_value", "flat_numeric_value", "matrix_orientation"):
        if kind in fp.features:
            fp.features[kind] = sorted(set(fp.features[kind]))


def compare_products(left, right):
    import numpy as np

    a = left.get("lora_products", [])
    b = right.get("lora_products", [])
    if not a or not b or len(a) > MAX_MODULES or len(b) > MAX_MODULES:
        return None
    edges = []
    scores = {}
    for i, x in enumerate(a):
        hits = []
        for j, y in enumerate(b):
            if x["shape"] != y["shape"] or len(x["sample"]) != len(y["sample"]):
                continue
            u = np.asarray(x["sample"], dtype=np.float64)
            v = np.asarray(y["sample"], dtype=np.float64)
            if not np.isfinite(u).all() or not np.isfinite(v).all():
                continue
            un = float(np.linalg.norm(u))
            vn = float(np.linalg.norm(v))
            if min(un, vn, x["norm"], y["norm"]) <= 1e-10:
                continue
            distance = float(np.linalg.norm(u - v) / max(un, vn))
            cos = float(u @ v / (un * vn))
            normdiff = abs(x["norm"] - y["norm"]) / max(x["norm"], y["norm"])
            if distance <= 0.01 and cos >= 0.999 and normdiff <= 0.01:
                hits.append(j)
                scores[i, j] = {
                    "submitted_module": x["module"],
                    "reference_module": y["module"],
                    "submitted_rank": x["rank"],
                    "reference_rank": y["rank"],
                    "relative_sample_l2": distance,
                    "cosine": cos,
                    "relative_full_product_norm_difference": normdiff,
                    "sampled_values": len(u),
                }
        edges.append(hits)
    assigned = {}

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or assign(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in sorted(range(len(a)), key=lambda i: len(edges[i])):
        assign(i, set())
    selected = [scores[i, j] for j, i in assigned.items()]
    if not selected:
        return None
    return {
        "matched_modules": len(selected),
        "submitted_modules": len(a),
        "reference_modules": len(b),
        "module_pairs": selected,
        "meaning": "Sampled unscaled LoRA B@A products and full product norms are similar. Factor scaling/permutations can preserve this evidence. This is not full update equality or proof of copied training; alpha/rank and serving configuration require human review.",
    }
