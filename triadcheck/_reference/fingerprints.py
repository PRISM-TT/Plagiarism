"""Bounded, non-executing file inspection. No pickle/model deserialization."""

from __future__ import annotations

import hashlib
import io
import json
import keyword
import math
import re
import struct
import tokenize
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE = 512 * 1024 * 1024
MAX_TOTAL = 1024 * 1024 * 1024
MAX_MEMBERS = 5000
MAX_DEPTH = 3
SOURCE_SUFFIXES = {
    ".py",
    ".ipynb",
    ".cpp",
    ".cc",
    ".c",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".ts",
    ".rs",
    ".go",
}
WEIGHT_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
    ".hdf5",
    ".onnx",
    ".npy",
    ".npz",
    ".safetensors",
    ".pkl",
    ".pickle",
    ".joblib",
    ".bin",
    ".keras",
    ".pb",
    ".model",
    ".weights",
    ".msgpack",
    ".csv",
    ".cheat_json",
    ".linear_json",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


@dataclass
class Fingerprint:
    path: str
    sha256: str
    size: int
    kind: str = "binary"
    features: dict = field(default_factory=dict)
    canonical: str | None = None
    shape: str | None = None
    sketches: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    tensor_bytes: int = 0
    complete: bool = False
    advanced: dict = field(default_factory=dict)


@dataclass
class Budget:
    total: int = 0
    members: int = 0

    def consume(self, size):
        self.members += 1
        self.total += size
        if size > MAX_FILE or self.total > MAX_TOTAL or self.members > MAX_MEMBERS:
            raise ValueError("inspection resource limit exceeded")


def source_features(data, suffix):
    if len(data) > 2 * 1024 * 1024:
        raise ValueError("source file exceeds 2 MiB inspection limit")
    text = data.decode("utf-8-sig")
    if suffix == ".ipynb":
        obj = json.loads(text)
        text = "\n".join(
            "".join(c.get("source", []))
            for c in obj.get("cells", [])
            if c.get("cell_type") == "code"
        )
    tokens = []
    if suffix not in {".py", ".ipynb"}:
        # Conservative lexical treatment for C-like languages; no compiler execution.
        pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|[A-Za-z_][A-Za-z_0-9]*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[^\s]'
        reserved = set(
            "if else for while return class struct public private protected static void int float double bool char long short unsigned signed const switch case break continue try catch throw new delete import package using namespace include define true false null nullptr this def let fn mut async await function export".split()
        )
        for item in re.findall(pattern, text):
            if item.startswith(("//", "/*")):
                continue
            tokens.append(
                "ID" if re.fullmatch(r"[A-Za-z_]\w*", item) and item not in reserved else item
            )
        if len(tokens) < 80:
            return []
        hashes = [
            digest("\x1f".join(tokens[i : i + 9]).encode())[:24] for i in range(len(tokens) - 8)
        ]
        return sorted({min(hashes[i : i + 5]) for i in range(max(1, len(hashes) - 4))})
    # Keep operators, keywords, and literal values; abstract identifiers for rename resilience.
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type in {
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
            tokenize.ENCODING,
        }:
            continue
        tokens.append(
            "ID" if t.type == tokenize.NAME and not keyword.iskeyword(t.string) else t.string
        )
    if len(tokens) < 80:
        return []
    hashes = [digest("\x1f".join(tokens[i : i + 9]).encode())[:24] for i in range(len(tokens) - 8)]
    # Winnowing preserves long copied spans while reducing inverted-index size.
    return sorted({min(hashes[i : i + 5]) for i in range(max(1, len(hashes) - 4))})


def _numpy():
    try:
        import numpy as np

        return np
    except ImportError:
        raise ValueError("numpy is required for tensor inspection") from None


def _array_record(name, array):
    np = _numpy()
    if array.dtype.hasobject or array.dtype.fields or array.dtype.kind not in "biufc":
        raise ValueError("object, structured, or nonnumeric tensor rejected")
    if array.nbytes > MAX_FILE:
        raise ValueError("tensor exceeds size limit")
    arr = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    shape = list(arr.shape)
    dtype = arr.dtype.str
    raw_hash = digest(arr.tobytes())
    exact = digest(json.dumps([dtype, shape, raw_hash], separators=(",", ":")).encode())
    rec = {"name": name, "shape": shape, "dtype": dtype, "hash": exact, "size": int(arr.nbytes)}
    from .advanced import summarize

    rec["_advanced"] = summarize(name, arr)
    if arr.dtype.kind == "f" and arr.nbytes:
        from .llm import lora_block_fingerprint, prefix_fingerprint

        desc = {"name": name, "shape": shape, "dtype": dtype}
        prefix = memoryview(arr).cast("B")[: min(arr.nbytes, 4 * 1024 * 1024)].tobytes()
        h = prefix_fingerprint(desc, prefix)
        block = lora_block_fingerprint(desc, prefix)
        if h:
            rec["prefix_hash"] = h
        if block:
            rec["lora_block_hash"] = block
    # Deterministic sample: evidence only, never a claim of full weight equality.
    if arr.dtype.kind == "f" and arr.size >= 128:
        flat = arr.reshape(-1)
        idx = np.linspace(0, arr.size - 1, min(512, arr.size), dtype=np.int64)
        values = flat[idx].astype(np.float64)
        if np.isfinite(values).all() and float(values.std()) > 1e-8:
            rec["sample"] = values.tolist()
    return rec


def _safetensors(data):
    if len(data) < 8:
        raise ValueError("truncated safetensors")
    length = struct.unpack("<Q", data[:8])[0]
    if length > min(16 * 1024 * 1024, len(data) - 8):
        raise ValueError("invalid safetensors header")

    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError("duplicate safetensors key")
            d[k] = v
        return d

    header = json.loads(data[8 : 8 + length], object_pairs_hook=pairs)
    if not isinstance(header, dict) or len(header) > MAX_MEMBERS:
        raise ValueError("invalid/excessive tensor header")
    np = _numpy()
    dtypes = {
        "F64": "<f8",
        "F32": "<f4",
        "F16": "<f2",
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
    records, intervals = [], []
    base = 8 + length
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        a, b = desc["data_offsets"]
        shape = desc["shape"]
        if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a <= b <= len(data) - base:
            raise ValueError("invalid tensor offsets")
        if any(not isinstance(x, int) or x < 0 for x in shape):
            raise ValueError("invalid tensor dimensions")
        dtype = dtypes.get(desc["dtype"])
        if dtype is None:
            raise ValueError("unsupported safetensors dtype: " + desc["dtype"])
        if math.prod(shape) * np.dtype(dtype).itemsize != b - a:
            raise ValueError("tensor size does not match shape")
        intervals.append((a, b))
        arr = np.frombuffer(data[base + a : base + b], dtype=dtype).reshape(shape)
        records.append(_array_record(name, arr))
    nonempty = sorted((a, b) for a, b in intervals if b > a)
    if any(x[1] > y[0] for x, y in zip(nonempty, nonempty[1:], strict=False)):
        raise ValueError("overlapping safetensors payloads")
    return records


def _tensors(data, suffix):
    np = _numpy()
    if suffix == ".csv":
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("numeric CSV exceeds 16 MiB inspection limit")
        # Plain numeric matrices only. Labels, formulas and state-key parsing are not evaluated.
        lines = data.splitlines()
        if not lines or len(lines) > 2000000:
            raise ValueError("empty/excessive numeric CSV rows")
        columns = lines[0].count(b",") + 1
        if columns > 65536 or len(lines) * columns > 4000000:
            raise ValueError("numeric CSV element limit exceeded")
        if any(not row.strip() or row.count(b",") + 1 != columns for row in lines):
            raise ValueError("numeric CSV must be a rectangular matrix without headers")
        arr = np.loadtxt(io.BytesIO(data), delimiter=",", dtype="<f8", ndmin=2, comments=None)
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite numeric CSV values rejected")
        return [_array_record("array", arr)]
    if suffix == ".cheat_json":
        return _cheat_json(data)
    if suffix == ".linear_json":
        return _linear_json(data)
    if suffix == ".msgpack":
        return _flax_msgpack(data)
    if suffix == ".safetensors":
        return _safetensors(data)
    if suffix in {".npy", ".npz"}:
        # Preflight NPY headers before loading to avoid shape-based huge allocations.
        def load_npy(raw, name):
            stream = io.BytesIO(raw)
            ver = np.lib.format.read_magic(stream)
            if ver == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif ver in {(2, 0), (3, 0)}:
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("unsupported NumPy format version")
            if dtype.hasobject:
                raise ValueError("pickle/object numpy array rejected")
            if math.prod(shape) * dtype.itemsize > MAX_FILE:
                raise ValueError("declared tensor exceeds size limit")
            if math.prod(shape) * dtype.itemsize != len(raw) - stream.tell():
                raise ValueError("invalid numpy payload size")
            return _array_record(name, np.load(io.BytesIO(raw), allow_pickle=False))

        if suffix == ".npy":
            return [load_npy(data, "array")]
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if len(infos) > MAX_MEMBERS or sum(i.file_size for i in infos) > MAX_FILE:
                raise ValueError("NPZ resource limit exceeded")
            if len({i.filename for i in infos}) != len(infos):
                raise ValueError("duplicate NPZ members")
            return [
                load_npy(z.read(i), i.filename[:-4]) for i in infos if i.filename.endswith(".npy")
            ]
    if suffix in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError:
            raise ValueError("h5py is required for HDF5 tensor inspection") from None
        records = []
        total = [0]
        with h5py.File(io.BytesIO(data), "r") as f:
            seen = set()
            inspected = [0]

            def verify_links(group):
                token = hash(group.id)
                if token in seen:
                    return
                seen.add(token)
                for name in group:
                    inspected[0] += 1
                    if inspected[0] > MAX_MEMBERS:
                        raise ValueError("HDF5 link limit exceeded")
                    link = group.get(name, getlink=True)
                    if isinstance(link, (h5py.ExternalLink, h5py.SoftLink)):
                        raise ValueError("external/soft HDF5 links rejected")
                    obj = group[name]
                    if isinstance(obj, h5py.Group):
                        verify_links(obj)

            verify_links(f)

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    total[0] += obj.size * obj.dtype.itemsize
                    if total[0] > MAX_FILE or len(records) >= MAX_MEMBERS:
                        raise ValueError("HDF5 resource limit exceeded")
                    if obj.is_virtual or obj.external:
                        raise ValueError("external HDF5 data rejected")
                    records.append(_array_record(name, obj[()]))

            # visititems does not dereference external links.
            f.visititems(visit)
        return records
    if suffix == ".onnx":
        try:
            import onnx
        except ImportError:
            raise ValueError("onnx is required for ONNX tensor inspection") from None
        model = onnx.load_model_from_string(data)
        records = []
        total = 0
        nodes = 0
        attributes = 0

        def tensor(t, name):
            nonlocal total
            if t.external_data:
                raise ValueError("external ONNX tensors rejected")
            total += math.prod(t.dims) * 16
            if total > MAX_FILE or len(records) >= MAX_MEMBERS:
                raise ValueError("ONNX resource limit exceeded")
            records.append(_array_record(t.name or name, onnx.numpy_helper.to_array(t)))

        def visit_nodes(items, path, depth):
            nonlocal nodes, attributes, total
            if depth > 32:
                raise ValueError("ONNX graph nesting limit exceeded")
            for i, node in enumerate(items):
                nodes += 1
                if nodes > MAX_MEMBERS:
                    raise ValueError("ONNX node limit exceeded")
                for j, attribute in enumerate(node.attribute):
                    attributes += 1
                    if attributes > MAX_MEMBERS:
                        raise ValueError("ONNX attribute limit exceeded")
                    label = f"{path}/node.{i}/attribute.{j}"
                    if attribute.type == onnx.AttributeProto.TENSOR:
                        tensor(attribute.t, label)
                    elif attribute.type == onnx.AttributeProto.TENSORS:
                        for k, t in enumerate(attribute.tensors):
                            tensor(t, label + f"/{k}")
                    elif attribute.type == onnx.AttributeProto.GRAPH:
                        visit_graph(attribute.g, label, depth + 1)
                    elif attribute.type == onnx.AttributeProto.GRAPHS:
                        for k, graph in enumerate(attribute.graphs):
                            visit_graph(graph, label + f"/{k}", depth + 1)
                    elif attribute.type in (
                        onnx.AttributeProto.SPARSE_TENSOR,
                        onnx.AttributeProto.SPARSE_TENSORS,
                    ):
                        raise ValueError("sparse ONNX attribute tensors unsupported")
                    elif node.op_type == "Constant" and attribute.type in (
                        onnx.AttributeProto.FLOAT,
                        onnx.AttributeProto.FLOATS,
                        onnx.AttributeProto.INT,
                        onnx.AttributeProto.INTS,
                    ):
                        kind = attribute.type
                        values = (
                            (
                                [attribute.f]
                                if kind == onnx.AttributeProto.FLOAT
                                else attribute.floats
                            )
                            if kind in (onnx.AttributeProto.FLOAT, onnx.AttributeProto.FLOATS)
                            else (
                                [attribute.i] if kind == onnx.AttributeProto.INT else attribute.ints
                            )
                        )
                        if len(values) > MAX_FILE // 8 or len(records) >= MAX_MEMBERS:
                            raise ValueError("ONNX constant resource limit exceeded")
                        total += len(values) * 8
                        if total > MAX_FILE:
                            raise ValueError("ONNX resource limit exceeded")
                        records.append(
                            _array_record(
                                label,
                                np.asarray(
                                    values,
                                    dtype="<f4"
                                    if kind
                                    in (onnx.AttributeProto.FLOAT, onnx.AttributeProto.FLOATS)
                                    else "<i8",
                                ),
                            )
                        )

        def visit_graph(graph, path, depth):
            if depth > 32:
                raise ValueError("ONNX graph nesting limit exceeded")
            if graph.sparse_initializer:
                raise ValueError("sparse ONNX initializers unsupported")
            for i, t in enumerate(graph.initializer):
                tensor(t, path + f"/initializer.{i}")
            visit_nodes(graph.node, path, depth)

        visit_graph(model.graph, "graph", 0)
        if len(model.functions) > MAX_MEMBERS:
            raise ValueError("ONNX function limit exceeded")
        for i, function in enumerate(model.functions):
            visit_nodes(function.node, f"function.{i}", 0)
        return records
    return []


def _cheat_json(data):
    """Published Cheat two-head MLP schema; keep arbitrary JSON as opaque metadata."""
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("JSON policy exceeds 16 MiB limit")

    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise ValueError("duplicate JSON policy key")
            obj[k] = v
        return obj

    obj = json.loads(data, object_pairs_hook=pairs)
    np = _numpy()
    records = []
    for key in ("play", "accuse"):
        head = obj[key]
        if not isinstance(head, dict):
            raise ValueError("invalid JSON policy head")
        hidden = head.get("hidden")
        hidden = [hidden] if type(hidden) is int else hidden
        dims = [head.get("in"), *(hidden if isinstance(hidden, list) else []), 1]
        if (
            not isinstance(hidden, list)
            or not hidden
            or len(dims) > 32
            or any(type(n) is not int or not 1 <= n <= 65536 for n in dims)
        ):
            raise ValueError("invalid JSON policy dimensions")
        weights = head.get("w")
        expected = sum(a * b + b for a, b in zip(dims, dims[1:], strict=False))
        if not isinstance(weights, list) or len(weights) != expected or expected > 2000000:
            raise ValueError("JSON policy parameter count differs from dimensions")
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in weights):
            raise ValueError("nonnumeric/nonfinite JSON policy weights")
        records.append(_array_record(key + ".w", np.asarray(weights, dtype="<f8")))
    return records


def _linear_json(data):
    """Published linear-policy weights/features schema; never evaluate source."""
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("linear JSON policy exceeds 4 MiB limit")

    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate linear JSON policy key")
            out[key] = value
        return out

    obj = json.loads(data, object_pairs_hook=pairs)
    weights = obj.get("weights")
    features = obj.get("features")
    if not isinstance(weights, list) or not 1 <= len(weights) <= 65536:
        raise ValueError("invalid/excessive linear JSON weight vector")
    if (
        not isinstance(features, list)
        or len(features) != len(weights)
        or any(not isinstance(f, str) or not 1 <= len(f) <= 256 for f in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("invalid linear JSON feature names")
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in weights):
        raise ValueError("nonnumeric/nonfinite linear JSON weights")
    return [_array_record("weights", _numpy().asarray(weights, dtype="<f8"))]


def _flax_msgpack(data, return_arrays=False):
    """Flax's published ndarray extensions only; never import Flax/JAX or custom objects."""
    try:
        import msgpack
    except ImportError:
        raise ValueError("msgpack is required for Flax MessagePack inspection") from None
    np = _numpy()
    tensor_total = [0]
    leaves = [0]
    limits = {
        "max_str_len": 2 * 1024 * 1024,
        "max_bin_len": MAX_FILE,
        "max_ext_len": MAX_FILE,
        "max_array_len": MAX_MEMBERS,
        "max_map_len": MAX_MEMBERS,
    }

    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("duplicate MessagePack mapping key")
            out[k] = v
        return out

    def extension(code, payload):
        if code not in (1, 3):
            raise ValueError("unsupported Flax MessagePack extension: " + str(code))
        obj = msgpack.unpackb(payload, raw=True, **limits)
        if not isinstance(obj, (list, tuple)) or len(obj) != 3:
            raise ValueError("invalid Flax ndarray extension")
        shape, dtype, raw = obj
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) > 32
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError("invalid Flax tensor dimensions")
        if not isinstance(dtype, (bytes, str)) or not isinstance(raw, bytes):
            raise ValueError("invalid Flax ndarray payload")
        dtype = np.dtype(dtype.decode("ascii") if isinstance(dtype, bytes) else dtype)
        if dtype.hasobject or dtype.fields or dtype.kind not in "biufc":
            raise ValueError("unsafe Flax tensor dtype")
        size = math.prod(shape) * dtype.itemsize
        tensor_total[0] += size
        leaves[0] += 1
        if (
            size != len(raw)
            or size > MAX_FILE
            or tensor_total[0] > MAX_FILE
            or leaves[0] > MAX_MEMBERS
        ):
            raise ValueError("invalid/excessive Flax tensor payload size")
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    obj = msgpack.unpackb(data, raw=False, ext_hook=extension, object_pairs_hook=pairs, **limits)
    records = {} if return_arrays else []
    nodes = [0]

    def walk(value, path, depth=0):
        nodes[0] += 1
        if nodes[0] > MAX_MEMBERS or depth > 32:
            raise ValueError("Flax tree resource limit exceeded")
        if isinstance(value, np.ndarray):
            name = json.dumps(path, separators=(",", ":"))
            if return_arrays:
                records[name] = value
            else:
                records.append(_array_record(name, value))
        elif isinstance(value, dict):
            if "__msgpack_chunked_array__" in value:
                raise ValueError("chunked Flax arrays are unsupported")
            for key, item in value.items():
                walk(item, path + [str(key)], depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, path + [str(index)], depth + 1)

    walk(obj, [])
    return records


def fingerprint(data, path):
    fp = Fingerprint(path, digest(data), len(data))
    suffix = Path(path).suffix.lower()
    if data.startswith(b"\x93NUMPY"):
        suffix = ".npy"
    # Published checkpoints can have no extension (or a renamed extension).
    # Route HDF5 content through the same bounded numeric/link checks as .h5.
    if data.startswith(b"\x89HDF\r\n\x1a\n"):
        suffix = ".h5"
    if len(data) <= 16 * 1024 * 1024 and (suffix == ".json" or data.lstrip().startswith(b"{")):
        try:
            obj = json.loads(data)
            if isinstance(obj, dict) and "play" in obj and "accuse" in obj:
                suffix = ".cheat_json"
            elif isinstance(obj, dict) and "weights" in obj and "features" in obj:
                suffix = ".linear_json"
        except (ValueError, UnicodeError, RecursionError):
            pass
    if data[:1] == b"\x80" and suffix not in WEIGHT_SUFFIXES:
        suffix = ".pkl"
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        fp.issues.append("Git LFS pointer is not the model payload")
        return fp
    if suffix in SOURCE_SUFFIXES:
        fp.kind = "source"
        try:
            fp.features["source"] = source_features(data, suffix)
            fp.complete = True
        except (
            UnicodeError,
            SyntaxError,
            tokenize.TokenError,
            ValueError,
            TypeError,
            AttributeError,
        ) as e:
            fp.issues.append("source inspection failed: " + str(e))
    elif suffix in WEIGHT_SUFFIXES:
        fp.kind = "weights"
        try:
            records = _tensors(data, suffix)
            if records:
                from .advanced import attach

                attach(fp, records)
                fp.tensor_bytes = sum(r["size"] for r in records)
                # Ignore tensor names/order; retain multiplicity, dtype, shape, and all bytes.
                fp.canonical = digest(json.dumps(sorted(r["hash"] for r in records)).encode())
                fp.shape = digest(
                    json.dumps(sorted((r["dtype"], r["shape"]) for r in records)).encode()
                )
                fp.features["tensor"] = [
                    r["hash"] for r in records if r["size"] >= 512 and r.get("sample")
                ]
                fp.features["llm_prefix"] = [
                    r["prefix_hash"] for r in records if r.get("prefix_hash")
                ]
                fp.features["llm_lora_block"] = [
                    r["lora_block_hash"] for r in records if r.get("lora_block_hash")
                ]
                fp.sketches = [
                    {k: r[k] for k in ("name", "shape", "dtype", "hash", "sample")}
                    for r in records
                    if "sample" in r
                ]
                fp.complete = True
            elif suffix not in {".pt", ".pth", ".ckpt", ".keras"}:
                fp.issues.append("opaque format: exact-byte and block inspection only")
        except Exception as e:
            fp.issues.append("tensor inspection failed: " + str(e))
    # Ignore low entropy chunks (padding/zero tensors) to reduce misleading matches.
    blocks = []
    for i in range(0, len(data), 65536):
        b = data[i : i + 65536]
        if len(b) >= 32768 and len(set(b)) >= 32:
            blocks.append(digest(b))
    if blocks:
        fp.features["block"] = sorted(set(blocks))
    return fp


def scan_bytes(data, path, budget, depth=0):
    budget.consume(len(data))
    fp = fingerprint(data, path)
    result = [fp]
    if data[:4] in {b"PK\x03\x04", b"PK\x05\x06"} and Path(path).suffix.lower() != ".npz":
        fp.kind = "archive"
        if depth >= MAX_DEPTH:
            fp.issues.append("archive nesting limit exceeded")
            return result
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                infos = z.infolist()
                if len(infos) > MAX_MEMBERS or len({i.filename for i in infos}) != len(infos):
                    raise ValueError("excessive or duplicate archive members")
                if sum(i.file_size for i in infos) > MAX_TOTAL - budget.total:
                    raise ValueError("archive expansion limit exceeded")
                storage = []
                for info in infos:
                    if info.is_dir():
                        continue
                    parts = info.filename.replace("\\", "/").split("/")
                    if ".." in parts or info.filename.startswith(("/", "\\")) or ":" in parts[0]:
                        raise ValueError("unsafe archive member path")
                    if (info.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError("archive symlink rejected")
                    if info.flag_bits & 1:
                        raise ValueError("encrypted archive rejected")
                    if info.file_size > MAX_FILE:
                        raise ValueError("archive member size limit exceeded")
                    member = z.read(info)
                    childpath = path + "!" + info.filename
                    children = scan_bytes(member, childpath, budget, depth + 1)
                    result.extend(children)
                    if (
                        len(parts) >= 2
                        and parts[-2] == "data"
                        and parts[-1].isdigit()
                        and len(member) >= 512
                    ):
                        storage.append(digest(member))
                        children[0].kind = "pytorch_storage"
                        # Ephemeral inspection signal; not persisted as an index feature.
                        children[0]._informative_storage = len(set(member)) >= 16
                if storage and any(i.filename.endswith("data.pkl") for i in infos):
                    fp.canonical = digest(json.dumps(sorted(storage)).encode())
                    fp.features["storage"] = sorted(set(storage))
                    fp.kind = "pytorch_archive"
                    fp.issues.append(
                        "PyTorch storage bytes inspected without executing pickle; tensor shapes/values unavailable"
                    )
                else:
                    fp.complete = True
        except Exception as e:
            fp.issues.append("archive inspection failed: " + str(e))
    return result


def scan(path):
    path = Path(path)
    if not path.exists():
        raise ValueError("submission does not exist")
    if path.is_symlink():
        raise ValueError("submission symlink rejected")
    budget = Budget()
    results = []
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    for file in files:
        if path.is_dir() and ".git" in file.relative_to(path).parts:
            continue
        if file.is_symlink():
            raise ValueError("directory contains a symlink")
        if file.is_dir():
            continue
        size = file.stat().st_size
        if size > MAX_FILE:
            raise ValueError("file exceeds 512 MiB limit")
        label = str(file.relative_to(path)) if path.is_dir() else file.name
        results.extend(scan_bytes(file.read_bytes(), label, budget))
    if not results:
        raise ValueError("empty submission")
    return results
