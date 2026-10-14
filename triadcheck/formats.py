"""Additional numeric formats adopted from the reviewed CHROMA parsers."""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from chroma_guard.fingerprints import _cheat_json, _flax_msgpack, _linear_json
from chroma_guard.llm import gguf_header


def kind(path: Path):
    with path.open("rb") as stream:
        prefix = stream.read(16)
    if prefix.startswith(b"\x93NUMPY"):
        return ".npy"
    if prefix.startswith(b"\x89HDF\r\n\x1a\n"):
        return ".h5"
    if prefix.startswith(b"GGUF"):
        return ".gguf"
    if (
        len(prefix) >= 10
        and prefix[8:9] == b"{"
        and 2 <= struct.unpack("<Q", prefix[:8])[0] <= 16 * 1024**2
    ):
        return ".safetensors"
    if prefix.startswith(b"PK") and path.suffix.lower() in {
        ".zip",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".model",
    }:
        try:
            with zipfile.ZipFile(path) as archive:
                names = [info.filename for info in archive.infolist() if not info.is_dir()]
                if names and len(names) <= 5000:
                    if all(name.endswith(".npy") for name in names):
                        return ".npz"
                    if any(name.endswith("/data.pkl") for name in names):
                        return ".pt"
        except zipfile.BadZipFile:
            pass
    return path.suffix.lower()


def npy_header(stream, size, limit):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in {(2, 0), (3, 0)}:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported NPY version")
    expected = math.prod(shape) * dtype.itemsize
    if dtype.hasobject or dtype.fields or dtype.kind not in "biufc":
        raise ValueError("NPY object/structured data refused (allow_pickle=False)")
    if expected > limit or expected != size - stream.tell():
        raise ValueError("NPY declared shape/storage size invalid or excessive")
    return shape, fortran, dtype


@contextmanager
def extra_weights(path: Path, limit: int):
    ext = kind(path)
    if ext == ".npy":
        with path.open("rb") as stream:
            npy_header(stream, path.stat().st_size, limit)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        yield ["array"], lambda key: array
    elif ext in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError as exc:
            raise ValueError("HDF5 requires optional triadcheck[formats] / h5py") from exc
        with h5py.File(path, "r") as reader:
            names, seen = [], set()

            def inspect(group):
                identity = hash(group.id)
                if identity in seen:
                    return
                seen.add(identity)
                for name in group:
                    if len(names) + len(seen) >= 5000:
                        raise ValueError("HDF5 object limit exceeded")
                    link = group.get(name, getlink=True)
                    if not isinstance(link, h5py.HardLink):
                        raise ValueError("HDF5 external/soft links refused")
                    value = group[name]
                    if isinstance(value, h5py.Group):
                        inspect(value)
                    elif isinstance(value, h5py.Dataset):
                        if value.is_virtual or value.external:
                            raise ValueError("HDF5 external/virtual storage refused")
                        if (
                            value.dtype.hasobject
                            or value.dtype.fields
                            or value.dtype.kind not in "biufc"
                            or value.size * max(value.dtype.itemsize, 8) > limit
                        ):
                            raise ValueError(
                                "HDF5 unsupported dtype or tensor exceeds memory limit"
                            )
                        names.append(value.name)

            inspect(reader)
            yield sorted(set(names)), lambda key: reader[key][()]
    elif ext in {".json", ".csv", ".msgpack"}:
        if path.stat().st_size > min(limit, 16 * 1024**2) and ext != ".msgpack":
            raise ValueError("Numeric text policy exceeds size limit")
        data = path.read_bytes()
        if ext == ".json":
            value = json.loads(data)
            if isinstance(value, dict) and {"play", "accuse"} <= value.keys():
                _cheat_json(data)  # Validate the published schema before reading vectors.
                reader = {
                    key + ".w": np.asarray(value[key]["w"], dtype="<f8")
                    for key in ("play", "accuse")
                }
            elif isinstance(value, dict) and {"weights", "features"} <= value.keys():
                _linear_json(data)
                reader = {"weights": np.asarray(value["weights"], dtype="<f8")}
            else:
                raise ValueError("JSON is metadata, not a supported numeric policy schema")
            if any(value.nbytes > limit for value in reader.values()):
                raise ValueError("JSON policy exceeds tensor memory limit")
        elif ext == ".csv":
            rows = data.splitlines()
            columns = rows[0].count(b",") + 1 if rows else 0
            if (
                not columns
                or len(rows) * columns > 4_000_000
                or any(not row.strip() or row.count(b",") + 1 != columns for row in rows)
            ):
                raise ValueError("Numeric CSV must be a bounded rectangular matrix")
            if len(rows) * columns * 8 > limit:
                raise ValueError("CSV exceeds tensor memory limit")
            reader = {
                "array": np.loadtxt(
                    io.BytesIO(data), delimiter=",", dtype="<f8", ndmin=2, comments=None
                )
            }
        else:
            if len(data) > limit:
                raise ValueError("MessagePack exceeds memory limit")
            reader = _flax_msgpack(data, return_arrays=True)
        yield sorted(reader), lambda key: reader[key]
    elif ext == ".gguf":
        with path.open("rb") as stream:
            records = gguf_header(stream, path.stat().st_size)
        reader = {record["name"]: record for record in records}
        if any(math.prod(record["shape"]) * 8 > limit for record in records):
            raise ValueError("GGUF tensor exceeds memory limit")

        def read(key):
            record = reader[key]
            dtype = "<u2" if record["dtype"] == "BF16" else record["dtype"]
            values = np.memmap(
                path, dtype=dtype, mode="r", offset=record["offset"], shape=tuple(record["shape"])
            )
            return (values.astype("<u4") << 16).view("<f4") if record["dtype"] == "BF16" else values

        yield sorted(reader), read
    else:
        raise ValueError(f"Unsupported extra numeric format: {ext}")


def numeric_policy(path: Path) -> bool:
    if path.suffix.lower() != ".json" or path.stat().st_size > 16 * 1024**2:
        return False
    try:
        value = json.loads(path.read_bytes())
        return isinstance(value, dict) and (
            {"play", "accuse"} <= value.keys() or {"weights", "features"} <= value.keys()
        )
    except (ValueError, RecursionError):
        return False
