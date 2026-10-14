from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .core import WEIGHT_EXTS, Entry, Report, files, lfs_pointer, read_json, sha256
from .formats import extra_weights, kind, npy_header, numeric_policy
from .numeric_pickle import load_numeric
from .tensors import open_tensors, tensor_hash


@contextmanager
def read_weights(path, cfg):
    limit = cfg["weights"]["max_tensor_bytes"]
    ext = kind(path)
    if ext == ".safetensors":
        with open_tensors(path, limit) as (meta, read):
            yield sorted(meta), read
    elif ext == ".npz":
        import zipfile

        with zipfile.ZipFile(path) as archive:
            if any(item.file_size > limit for item in archive.infolist()):
                raise ValueError("NPZ member exceeds tensor memory limit")
            if len(archive.infolist()) > 5000 or len(
                {item.filename for item in archive.infolist()}
            ) != len(archive.infolist()):
                raise ValueError("NPZ duplicate/member limit exceeded")
            for item in archive.infolist():
                if item.filename.endswith(".npy"):
                    with archive.open(item) as stream:
                        npy_header(stream, item.file_size, limit)
        with np.load(path, allow_pickle=False) as reader:
            yield sorted(reader.files), lambda key: reader[key]
    elif ext in {".pkl", ".pickle"}:
        reader = load_numeric(path, limit)
        yield sorted(reader), lambda key: reader[key]
    elif ext in {".pt", ".pth", ".ckpt"}:
        raise ValueError(
            "Checkpoint tensor layout unverified: no unpickling or torch loading; raw storage hashes remain available"
        )
    elif ext == ".onnx":
        try:
            import onnx
            from onnx import numpy_helper
        except ImportError as exc:
            raise ValueError("ONNX inspection requires optional triadcheck[onnx]") from exc
        model = onnx.load_model(path, load_external_data=False)
        if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
            raise ValueError("ONNX external data unsupported; no external paths are read")
        reader = {t.name: t for t in model.graph.initializer}
        if any(math.prod(t.dims) * 8 > limit for t in reader.values()):
            raise ValueError("ONNX tensor exceeds memory limit")
        yield sorted(reader), lambda key: numpy_helper.to_array(reader[key])
    elif ext in {".npy", ".h5", ".hdf5", ".json", ".csv", ".msgpack", ".gguf"}:
        with extra_weights(path, limit) as (keys, read):
            yield keys, read
    else:
        raise ValueError(
            f"Safe tensor extraction unsupported for {ext}; SHA256 only. Arbitrary objects are never deserialized."
        )


@dataclass
class Weight:
    entry: Entry
    path: Path
    sha: str
    tensors: dict
    storage_canonical: str | None = None


def inspect(entry, path, cfg, report):
    relative = path.relative_to(entry.root).as_posix()
    if lfs_pointer(path):
        report.add(
            entry,
            "weights",
            "review",
            "Incomplete submission: Git LFS weight pointer",
            {"file": relative},
        )
        return None
    file_hash = sha256(path)
    tensors = {}
    storage_canonical = None
    storage_hashes = []
    if kind(path) in {".pt", ".pth", ".ckpt"}:
        try:
            from .references import fingerprints

            fp = next(
                (
                    item
                    for item in fingerprints(path, relative, True)
                    if item.kind == "pytorch_archive"
                ),
                None,
            )
            if fp and fp.features.get("storage"):
                storage_canonical = fp.canonical
                storage_hashes = fp.features["storage"]
        except Exception as exc:
            report.error(entry, "weights", exc)
    try:
        if path.stat().st_size > cfg["weights"]["max_file_bytes"]:
            raise ValueError("Weight file exceeds configured load limit; file hash only")
        with read_weights(path, cfg) as (keys, read):
            for key in keys:
                tensor = read(key)
                if tensor.dtype.kind not in "biufc":
                    raise ValueError(f"Nonnumeric tensor: {key}")
                tensors[key] = {
                    "shape": list(tensor.shape),
                    "sha256": tensor_hash(tensor),
                    "dtype": str(tensor.dtype),
                }
                if not np.all(np.isfinite(tensor)):
                    report.add(
                        entry,
                        "weights",
                        "review",
                        "Nonfinite weight tensor",
                        {"file": relative, "tensor": key},
                    )
    except Exception as exc:
        report.add(
            entry,
            "weights",
            "review",
            "Weight tensor analysis incomplete",
            {"file": relative, "error": str(exc)},
            proves="Only the recorded subset of weight metadata was read safely.",
            does_not_prove="An unsupported or incomplete tensor inspection cannot rule out copying or a language model.",
        )
    report.add(
        entry,
        "weights",
        "info",
        "Weight inventory",
        {
            "file": relative,
            "sha256": file_hash,
            "bytes": path.stat().st_size,
            "tensors": tensors,
            "raw_storage_hashes": storage_hashes,
            "raw_storage_multiset": storage_canonical,
        },
    )
    lm_keys = [
        key
        for key in tensors
        if any(
            pattern in key.lower()
            for pattern in ("lm_head", "embed_tokens", "word_embeddings", "wte.weight")
        )
    ]
    if entry.track in {"uno", "bluff"} and (lm_keys or kind(path) == ".gguf"):
        report.add(
            entry,
            "weights",
            "high",
            "Possible forbidden language-model weights",
            {"file": relative, "tensor_names": lm_keys},
            rule="UNO-BLUFF-NO-LM",
            proves="Language-model-associated tensor names or a GGUF artifact were found.",
            does_not_prove="Names and formats are heuristics; organizers must confirm model architecture and usage.",
        )
    return Weight(entry, path, file_hash, tensors, storage_canonical)


def compare(left, right, cfg):
    matches = []
    if left.tensors and right.tensors:
        with (
            read_weights(left.path, cfg) as (_, read1),
            read_weights(right.path, cfg) as (_, read2),
        ):
            for key1, meta1 in sorted(left.tensors.items()):
                keys2 = (
                    [key1]
                    if key1 in right.tensors and right.tensors[key1]["shape"] == meta1["shape"]
                    else [
                        key
                        for key, meta in sorted(right.tensors.items())
                        if meta["shape"] == meta1["shape"]
                    ]
                )
                for key2 in keys2:
                    a, b = read1(key1).ravel(), read2(key2).ravel()
                    if np.iscomplexobj(a) or np.iscomplexobj(b):
                        continue
                    inner, norm1, norm2 = 0.0, 0.0, 0.0
                    # Chunked accumulation avoids whole-weight float64 copies.
                    for start in range(0, len(a), 65536):
                        x = a[start : start + 65536].astype(np.float64)
                        y = b[start : start + 65536].astype(np.float64)
                        inner += float(x @ y)
                        norm1 += float(x @ x)
                        norm2 += float(y @ y)
                    cosine = (
                        float(np.clip(inner / math.sqrt(norm1 * norm2), -1, 1))
                        if norm1 and norm2
                        else None
                    )
                    if cosine is not None and not math.isfinite(cosine):
                        cosine = None
                    matches.append(
                        {
                            "tensor1": key1,
                            "tensor2": key2,
                            "shape": meta1["shape"],
                            "cosine": cosine,
                            "identical_hash": meta1["sha256"] == right.tensors[key2]["sha256"],
                            "best_scale": inner / norm1 if norm1 else None,
                            "residual_after_scaling": math.sqrt(
                                max(0.0, norm2 - inner**2 / norm1) / norm2
                            )
                            if norm1 and norm2
                            else None,
                        }
                    )
    score = max((abs(m["cosine"]) for m in matches if m["cosine"] is not None), default=0.0)
    if left.sha == right.sha:
        score = 1.0
    same_storage = bool(
        left.storage_canonical and left.storage_canonical == right.storage_canonical
    )
    if same_storage:
        score = 1.0
    return {
        "kind": "weights",
        "team1": left.entry.team,
        "team2": right.entry.team,
        "track": left.entry.track if left.entry.track == right.entry.track else "uno/bluff",
        "file1": left.path.relative_to(left.entry.root).as_posix(),
        "file2": right.path.relative_to(right.entry.root).as_posix(),
        "score": score,
        "identical_file": left.sha == right.sha,
        "same_raw_storage": same_storage,
        "sha256_1": left.sha,
        "sha256_2": right.sha,
        "tensors": matches,
        "severity": "high" if score >= cfg["thresholds"]["weight_high"] else "info",
    }


def run(entries: list[Entry], cfg: dict, report: Report):
    weights = []
    for entry in entries:
        if entry.track not in {"uno", "bluff", "llm"}:
            continue
        try:
            for path in (
                [entry.only_file] if entry.only_file else files(entry.root, cfg, artifacts=True)
            ):
                if (
                    path.suffix.lower() in WEIGHT_EXTS
                    or kind(path) in {".npy", ".h5", ".gguf"}
                    or numeric_policy(path)
                    or (
                        path.suffix.lower() == ".csv"
                        and any(
                            part.lower() in {"weights", "models", "checkpoints"}
                            for part in path.relative_to(entry.root).parts[:-1]
                        )
                    )
                ):
                    try:
                        result = inspect(entry, path, cfg, report)
                        if result:
                            weights.append(result)
                    except Exception as exc:
                        report.error(entry, "weights", exc)
                if path.name in {"config.json", "model_config.json"}:
                    try:
                        model = read_json(path)
                        names = (
                            str(model.get("architectures", ""))
                            + " "
                            + str(model.get("model_type", ""))
                        )
                        if any(
                            p in names.lower()
                            for p in (
                                "causallm",
                                "maskedlm",
                                "gpt",
                                "llama",
                                "qwen",
                                "gemma",
                                "bert",
                                "nemotron",
                            )
                        ):
                            report.add(
                                entry,
                                "weights",
                                "high",
                                "Language-model architecture metadata",
                                {
                                    "file": path.relative_to(entry.root).as_posix(),
                                    "architecture": names,
                                },
                                rule="UNO-BLUFF-NO-LM",
                            )
                    except Exception as exc:
                        report.error(entry, "weights", exc)
        except Exception as exc:
            report.error(entry, "weights", exc)
    for left, right in combinations(weights, 2):
        if left.entry.team == right.entry.team:
            continue
        try:
            pair = compare(left, right, cfg)
            report.pairs.append(pair)
            if pair["severity"] != "info":
                for entry, other in (
                    (left.entry, right.entry.team),
                    (right.entry, left.entry.team),
                ):
                    report.add(
                        entry,
                        "weights",
                        pair["severity"],
                        f"Weight similarity with {other}",
                        pair,
                        proves="Files or the listed same-shape tensors are identical or highly aligned, allowing scale/noise.",
                        does_not_prove="Constant tensors, shared pretrained non-LM models, common initialization and independent training can explain alignment; similarity is not proof of copying.",
                    )
        except Exception as exc:
            report.error(left.entry, "weights", exc)
