"""Safe tensor readers. Pickle is never deserialized; submitted Python never runs."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from safetensors import safe_open


def tensor_hash(tensor: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(json.dumps(list(tensor.shape)).encode())
    digest.update(np.ascontiguousarray(tensor).tobytes())
    return digest.hexdigest()


def header(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensors header")
        size = struct.unpack("<Q", raw)[0]
        if size > min(16_000_000, path.stat().st_size - 8):
            raise ValueError("Invalid or excessive safetensors header")
        data = json.loads(stream.read(size))
    if not isinstance(data, dict):
        raise ValueError("Invalid safetensors header object")
    return {k: v for k, v in data.items() if k != "__metadata__"}


@contextmanager
def open_tensors(path: Path, max_bytes: int = 256_000_000):
    meta = header(path)
    for value in meta.values():
        if not isinstance(value, dict) or len(value.get("data_offsets", [])) != 2:
            raise ValueError("Invalid tensor metadata")
        start, end = value["data_offsets"]
        if end - start > max_bytes or math.prod(value["shape"]) * 8 > max_bytes:
            raise ValueError("Tensor exceeds analysis memory limit; increase configured limit")
    # mmap opens the container without holding the entire adapter in RAM.
    with safe_open(path, framework="numpy") as reader:

        def read(key: str):
            if meta[key]["dtype"] == "BF16":
                # Decode IEEE bfloat16 directly. Hashes retain the on-disk dtype separately.
                with path.open("rb") as stream:
                    length = struct.unpack("<Q", stream.read(8))[0]
                    start, end = meta[key]["data_offsets"]
                    stream.seek(8 + length + start)
                    raw = stream.read(end - start)
                words = np.frombuffer(raw, dtype="<u2")
                return (words.astype("<u4") << 16).view("<f4").reshape(meta[key]["shape"])
            return reader.get_tensor(key)

        yield meta, read


def update_stats(a1, b1, a2, b2, scale1=1.0, scale2=1.0) -> dict:
    """Frobenius metrics from rank-sized contractions; no dense B@A allocation."""
    a1, b1, a2, b2 = (np.asarray(t, dtype=np.float64) for t in (a1, b1, a2, b2))
    n1 = max(0.0, float(np.trace((b1.T @ b1) @ (a1 @ a1.T)))) * scale1**2
    n2 = max(0.0, float(np.trace((b2.T @ b2) @ (a2 @ a2.T)))) * scale2**2
    inner = float(np.trace((b1.T @ b2) @ (a2 @ a1.T))) * scale1 * scale2
    cosine = inner / math.sqrt(n1 * n2) if n1 > 0 and n2 > 0 else None
    return {
        "cosine": float(np.clip(cosine, -1, 1)) if cosine is not None else None,
        "norm1": math.sqrt(n1),
        "norm2": math.sqrt(n2),
        "inner_product": inner,
        "relative_distance": math.sqrt(max(0.0, n1 + n2 - 2 * inner)) / math.sqrt(n1)
        if n1
        else None,
    }


def spectrum(a, b, rtol=1e-6):
    # Reduced QR also supports input/output dimensions smaller than r.
    ra = np.linalg.qr(np.asarray(a, dtype=np.float64).T, mode="reduced")[1]
    rb = np.linalg.qr(np.asarray(b, dtype=np.float64), mode="reduced")[1]
    singular = np.linalg.svd(rb @ ra.T, compute_uv=False)
    rank = (
        int(np.count_nonzero(singular > singular[0] * rtol)) if singular.size and singular[0] else 0
    )
    return rank, singular.tolist()
