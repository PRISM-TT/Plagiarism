"""Streaming LLM weight inspection. No model loading, pickle or participant code."""

import hashlib
import io
import json
import math
import struct
from pathlib import Path

from .fingerprints import MAX_MEMBERS, Fingerprint, _numpy, digest

MAX_LLM_FILE = 8 * 1024**3
MAX_LLM_TOTAL = 16 * 1024**3
MAX_HEADER = 16 * 1024**2
CHUNK = 4 * 1024**2
DTYPES = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "BF16",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "u1",
    "BOOL": "?",
}


def unique_pairs(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError("duplicate tensor/metadata key")
        result[k] = v
    return result


def safe_header(stream, size):
    raw = stream.read(8)
    if len(raw) != 8:
        raise ValueError("truncated safetensors prefix")
    length = struct.unpack("<Q", raw)[0]
    if not 2 <= length <= min(MAX_HEADER, size - 8):
        raise ValueError("invalid safetensors header length")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("truncated safetensors header")
    header = json.loads(raw, object_pairs_hook=unique_pairs)
    if not isinstance(header, dict) or len(header) > MAX_MEMBERS + 1:
        raise ValueError("invalid/excessive tensor header")
    records = []
    base = 8 + length
    np = _numpy()
    for name, d in header.items():
        if name == "__metadata__":
            if d is None:
                continue  # MLX emits an absent metadata map as JSON null.
            if not isinstance(d, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in d.items()
            ):
                raise ValueError("invalid safetensors metadata")
            continue
        if not isinstance(d, dict) or not isinstance(d.get("shape"), list) or len(d["shape"]) > 32:
            raise ValueError("invalid tensor descriptor")
        shape = d["shape"]
        offset = d.get("data_offsets")
        dtype = DTYPES.get(d.get("dtype"))
        if dtype is None:
            raise ValueError("unsupported safetensors dtype: " + str(d.get("dtype")))
        if any(type(n) is not int or n < 0 for n in shape):
            raise ValueError("invalid tensor dimensions")
        if (
            not isinstance(offset, list)
            or len(offset) != 2
            or any(type(n) is not int for n in offset)
        ):
            raise ValueError("invalid tensor offsets")
        a, b = offset
        unit = 2 if dtype == "BF16" else np.dtype(dtype).itemsize
        if not 0 <= a <= b <= size - base or math.prod(shape) * unit != b - a:
            raise ValueError("tensor size/offset mismatch")
        records.append(
            {"name": name, "shape": shape, "dtype": dtype, "offset": base + a, "size": b - a}
        )
    cursor = base
    for r in sorted(records, key=lambda r: r["offset"]):
        if r["size"] == 0:
            continue
        if r["offset"] != cursor:
            raise ValueError("overlapping or gapped safetensors payloads")
        cursor += r["size"]
    if cursor != size:
        raise ValueError("trailing or missing safetensors payload")
    if not records:
        raise ValueError("safetensors contains no tensors")
    return records


def array_record(stream, r):
    """Hash all bytes and collect bounded numeric samples in the same tensor pass."""
    np = _numpy()
    dtype = r["dtype"]
    unit = 2 if dtype == "BF16" else np.dtype(dtype).itemsize
    count = r["size"] // unit
    isfloat = dtype == "BF16" or np.dtype(dtype).kind == "f"
    indexes = (
        np.linspace(0, count - 1, min(512, count), dtype=np.int64)
        if isfloat and count >= 128
        else np.array([], dtype=np.int64)
    )
    values = []
    hashed = hashlib.sha256()
    stream.seek(r["offset"])
    done = 0
    prefix = None
    lora_block = None
    while done < r["size"]:
        raw = stream.read(min(CHUNK, r["size"] - done))
        if not raw:
            raise ValueError("truncated tensor payload")
        hashed.update(raw)
        if done == 0:
            prefix = prefix_fingerprint(r, raw[: min(256, count) * unit])
            lora_block = lora_block_fingerprint(r, raw)
        wanted = (
            indexes[(indexes >= done // unit) & (indexes < (done + len(raw)) // unit)]
            - done // unit
        )
        if wanted.size:
            a = np.frombuffer(raw, dtype="<u2" if dtype == "BF16" else dtype)[wanted]
            if dtype == "BF16":
                a = (a.astype("<u4") << 16).view("<f4")
            values.extend(a.astype(np.float64).tolist())
        done += len(raw)
    logical_dtype = "bfloat16" if dtype == "BF16" else np.dtype(dtype).str
    result = {
        "name": r["name"],
        "shape": r["shape"],
        "dtype": logical_dtype,
        "size": r["size"],
        "hash": digest(
            json.dumps(
                [logical_dtype, r["shape"], hashed.hexdigest()], separators=(",", ":")
            ).encode()
        ),
    }
    if len(values) >= 128 and np.isfinite(values).all() and float(np.std(values)) > 1e-8:
        result["sample"] = values
    if prefix:
        result["prefix_hash"] = prefix
    if lora_block:
        result["lora_block_hash"] = lora_block
    return result


def prefix_fingerprint(r, raw):
    """Small informative numeric prefix; evidence only, never full tensor equality."""
    np = _numpy()
    dtype = r["dtype"]
    if dtype != "BF16" and np.dtype(dtype).kind != "f":
        return None
    unit = 2 if dtype == "BF16" else np.dtype(dtype).itemsize
    if len(raw) < 128 * unit:
        return None
    raw = raw[: 256 * unit]
    a = np.frombuffer(raw, dtype="<u2" if dtype == "BF16" else dtype)
    if dtype == "BF16":
        a = (a.astype("<u4") << 16).view("<f4")
    if not np.isfinite(a).all() or float(np.std(a.astype(np.float64))) <= 1e-8:
        return None
    logical = "bfloat16" if dtype == "BF16" else np.dtype(dtype).str
    return digest(
        json.dumps(
            ["llm-prefix-v1", logical, r["shape"], digest(raw)], separators=(",", ":")
        ).encode()
    )


def lora_geometry(r):
    shape = r["shape"]
    if len(shape) != 2 or min(shape) < 8:
        return None
    a, b = shape
    if a <= 256 and b >= 2 * a:
        return ("A", b, 64)
    if b <= 256 and a >= 2 * b:
        return ("B", a, 7 * b + 8)
    return None


def lora_block_fingerprint(r, raw):
    """Rank-independent retained factor samples. Never computes/claims full deltas."""
    np = _numpy()
    g = lora_geometry(r)
    dtype = r["dtype"]
    if not g or (dtype != "BF16" and np.dtype(dtype).kind != "f"):
        return None
    role, nonrank, needed = g
    unit = 2 if dtype == "BF16" else np.dtype(dtype).itemsize
    if len(raw) < needed * unit:
        return None
    if role == "A":
        block = raw[: 64 * unit]
    else:
        stride = r["shape"][1] * unit
        block = b"".join(raw[i * stride : i * stride + 8 * unit] for i in range(8))
    a = np.frombuffer(block, dtype="<u2" if dtype == "BF16" else dtype)
    if dtype == "BF16":
        a = (a.astype("<u4") << 16).view("<f4")
    if not np.isfinite(a).all() or float(np.std(a.astype(np.float64))) <= 1e-8:
        return None
    logical = "bfloat16" if dtype == "BF16" else np.dtype(dtype).str
    return digest(
        json.dumps(
            ["llm-lora-block-v1", role, logical, nonrank, digest(block)], separators=(",", ":")
        ).encode()
    )


def gguf_header(stream, size):
    """Parse v2/v3 little-endian GGUF; numeric LoRA tensors only, bounded metadata."""

    def take(n):
        if n < 0 or stream.tell() + n > size:
            raise ValueError("truncated GGUF")
        raw = stream.read(n)
        if len(raw) != n:
            raise ValueError("truncated GGUF")
        return raw

    def number(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

    def string():
        n = number("Q")
        if n > MAX_HEADER:
            raise ValueError("GGUF string limit exceeded")
        return take(n).decode("utf8")

    def value(kind, depth=0):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind in sizes:
            raw = take(sizes[kind])
            return struct.unpack("<I", raw)[0] if kind == 4 else None
        if kind == 8:
            return string()
        if kind != 9 or depth:
            raise ValueError("unsupported GGUF metadata type")
        subtype = number("I")
        n = number("Q")
        if n > 1000000:
            raise ValueError("GGUF metadata array limit exceeded")
        if subtype in sizes:
            take(n * sizes[subtype])
        elif subtype == 8:
            for _ in range(n):
                string()
        else:
            raise ValueError("invalid GGUF array type")
        return None

    if take(4) != b"GGUF" or number("I") not in (2, 3):
        raise ValueError("unsupported GGUF version/endianness")
    tensors = number("Q")
    metadata = number("Q")
    if not 0 < tensors <= MAX_MEMBERS or metadata > 100000:
        raise ValueError("GGUF entry limit exceeded")
    alignment = 32
    seen = set()
    for _ in range(metadata):
        key = string()
        if key in seen:
            raise ValueError("duplicate GGUF metadata key")
        seen.add(key)
        kind = number("I")
        v = value(kind)
        if key == "general.alignment":
            if kind != 4:
                raise ValueError("invalid GGUF alignment type")
            alignment = v
        if stream.tell() > 64 * 1024**2:
            raise ValueError("GGUF metadata byte limit exceeded")
    if not alignment or alignment > 4096 or alignment & (alignment - 1):
        raise ValueError("invalid GGUF alignment")
    records = []
    names = set()
    quantized = False
    for _ in range(tensors):
        name = string()
        nd = number("I")
        if name in names or not 1 <= nd <= 4:
            raise ValueError("invalid/duplicate GGUF tensor")
        names.add(name)
        shape = [number("Q") for _ in range(nd)][::-1]
        kind = number("I")
        offset = number("Q")
        if any(n <= 0 for n in shape) or offset % alignment:
            raise ValueError("invalid GGUF dimensions/offset")
        dtype = {0: "<f4", 1: "<f2", 30: "BF16"}.get(kind)
        if dtype is None:
            quantized = True
        records.append(
            {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "offset": offset,
                "size": math.prod(shape) * (4 if kind == 0 else 2) if dtype else None,
            }
        )
    base = (stream.tell() + alignment - 1) // alignment * alignment
    ordered = sorted(records, key=lambda r: r["offset"])
    for i, r in enumerate(ordered):
        bound = ordered[i + 1]["offset"] if i + 1 < len(ordered) else size - base
        if (
            r["offset"] >= bound
            or base + r["offset"] >= size
            or (r["size"] is not None and r["offset"] + r["size"] > bound)
        ):
            raise ValueError("overlapping/out-of-bounds GGUF tensors")
        r["offset"] += base
    if quantized:
        raise ValueError(
            "quantized GGUF: exact-byte matching supported; numeric equivalence is not decoded"
        )
    return records


def stream_fingerprint(stream, size, label):
    if not 0 <= size <= MAX_LLM_FILE:
        raise ValueError("LLM weight file exceeds 8 GiB limit")
    stream.seek(0)
    hashed = hashlib.sha256()
    done = 0
    while done < size:
        raw = stream.read(min(CHUNK, size - done))
        if not raw:
            raise ValueError("truncated weight file")
        hashed.update(raw)
        done += len(raw)
    fp = Fingerprint(label, hashed.hexdigest(), size, kind="weights")
    stream.seek(0)
    magic = stream.read(4)
    stream.seek(0)
    try:
        records = gguf_header(stream, size) if magic == b"GGUF" else safe_header(stream, size)
        arrays = [array_record(stream, r) for r in records]
        from .advanced import MAX_TENSOR, attach, summarize

        advanced_bytes = 0
        for r, record in zip(records, arrays, strict=False):
            if r["size"] > MAX_TENSOR or advanced_bytes + r["size"] > 128 * 1024**2:
                continue
            dtype = r["dtype"]
            np = _numpy()
            if dtype != "BF16" and np.dtype(dtype).kind != "f":
                continue
            advanced_bytes += r["size"]
            stream.seek(r["offset"])
            raw = stream.read(r["size"])
            if len(raw) != r["size"]:
                raise ValueError("truncated advanced tensor read")
            a = np.frombuffer(raw, dtype="<u2" if dtype == "BF16" else dtype)
            if dtype == "BF16":
                a = (a.astype("<u4") << 16).view("<f4")
            record["_advanced"] = summarize(r["name"], a.reshape(r["shape"]))
        attach(fp, arrays)
        fp.tensor_bytes = sum(r["size"] for r in arrays)
        fp.canonical = digest(json.dumps(sorted(r["hash"] for r in arrays)).encode())
        fp.shape = digest(json.dumps(sorted((r["dtype"], r["shape"]) for r in arrays)).encode())
        fp.features["tensor"] = [r["hash"] for r in arrays if r["size"] >= 512 and "sample" in r]
        fp.features["llm_prefix"] = [r["prefix_hash"] for r in arrays if r.get("prefix_hash")]
        fp.features["llm_lora_block"] = [
            r["lora_block_hash"] for r in arrays if r.get("lora_block_hash")
        ]
        fp.sketches = [
            {k: r[k] for k in ("name", "shape", "dtype", "hash", "sample")}
            for r in arrays
            if "sample" in r
        ]
        fp.complete = True
    except (
        ValueError,
        TypeError,
        KeyError,
        UnicodeError,
        OverflowError,
        struct.error,
        AttributeError,
        RecursionError,
    ) as e:
        fp.issues.append("LLM tensor inspection: " + str(e))
    return fp


def llm_bytes(data, label, budget):
    budget.consume(len(data))
    return [stream_fingerprint(io.BytesIO(data), len(data), label)]


def llm_file(path, label, budget):
    size = Path(path).stat().st_size
    budget.consume(size)
    with Path(path).open("rb") as f:
        return [stream_fingerprint(f, size, label)]


class LLMBudget:
    def __init__(self):
        self.total = 0
        self.members = 0

    def consume(self, size):
        self.members += 1
        self.total += size
        if size > MAX_LLM_FILE or self.total > MAX_LLM_TOTAL or self.members > MAX_MEMBERS:
            raise ValueError("LLM inspection resource limit exceeded")


def approved_bases():
    path = Path(__file__).parent / "data/llm_catalog.json"
    if not path.is_file():
        return {}
    return {
        r["host_reported_sha256"]: r
        for r in json.loads(path.read_text(encoding="utf8")).get("approved_models", [])
        if r.get("host_reported_sha256")
    }
