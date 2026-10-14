"""Model-weight selection and bounded inspection, without source-code matching."""

import io
import json
import struct
import zipfile
from pathlib import Path, PurePosixPath

from .fingerprints import MAX_FILE, MAX_MEMBERS, scan_bytes

MODEL_DIRS = {"weights", "models", "checkpoints", "adapters", "adapter", "lora", "lora_adapter"}
LLM_METADATA = {
    "adapter_config.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "trainer_state.json",
    "training_args.bin",
    "README.md",
}
MODEL_SUFFIXES = {
    ".safetensors",
    ".gguf",
    ".npy",
    ".npz",
    ".h5",
    ".hdf5",
    ".onnx",
    ".pt",
    ".pth",
    ".ckpt",
    ".keras",
    ".msgpack",
    ".pkl",
    ".pickle",
    ".joblib",
    ".weights",
    ".cheat_json",
    ".linear_json",
}
MAX_INPUT_ENTRIES = 100000


def recognizable_model_file(name):
    return PurePosixPath(name).suffix.lower() in MODEL_SUFFIXES


def declared_paths(contract):
    models = (contract or {}).get("declared_models")
    if models is None:
        return []
    if not isinstance(models, list) or any(not isinstance(p, str) for p in models):
        raise ValueError("models must be an array of relative model-file paths")
    for p in models:
        if (
            not p
            or "\\" in p
            or PurePosixPath(p).is_absolute()
            or ".." in PurePosixPath(p).parts
            or ":" in p
        ):
            raise ValueError("unsafe declared model-file path")
    return models


def is_model_path(name, declared=(), image=False):
    parts = PurePosixPath(name).parts
    if name in declared:
        return True
    # A Git-metadata path must not hide a recognizable model payload.
    if recognizable_model_file(name):
        return True
    if ".git" in parts and not any(p.lower() in MODEL_DIRS for p in parts[:-1]):
        return False
    if PurePosixPath(name).name in LLM_METADATA or name.endswith(".index.json"):
        # Files in model folders are probed so metadata-looking names cannot hide weights.
        return any(p.lower() in MODEL_DIRS for p in parts[:-1])
    if any(p.lower() in MODEL_DIRS for p in parts[:-1]):
        return True
    if name in declared:
        return True
    # Image exports sometimes place a weights file directly beside their launcher.
    stem = PurePosixPath(name).stem.lower()
    return image and (
        stem in {"weights", "model", "policy", "checkpoint"}
        or stem.startswith(("model_", "policy_", "checkpoint_"))
    )


def model_fingerprints(data, path, budget):
    # The bounded streaming parser also understands BF16 and floating-point GGUF LoRAs.
    is_safe = False
    if len(data) >= 10:
        size = struct.unpack("<Q", data[:8])[0]
        is_safe = 2 <= size <= min(16 * 1024 * 1024, len(data) - 8) and data[8:9] == b"{"
    if data.startswith(b"GGUF") or path.lower().endswith((".safetensors", ".gguf")) or is_safe:
        from .llm import llm_bytes

        return llm_bytes(data, path, budget)
    base = PurePosixPath(path).name
    if base in LLM_METADATA or base.endswith(".index.json"):
        numeric_magic = data.startswith((b"\x93NUMPY", b"\x89HDF\r\n\x1a\n", b"PK"))
        numeric_json = False
        if len(data) <= 16 * 1024 * 1024 and data.lstrip().startswith(b"{"):
            try:
                obj = json.loads(data)
                numeric_json = isinstance(obj, dict) and (
                    ("play" in obj and "accuse" in obj) or ("weights" in obj and "features" in obj)
                )
            except (ValueError, UnicodeError, RecursionError):
                pass
        if not numeric_magic and not numeric_json:
            # Only well-formed textual metadata can be ignored. Arbitrary binary
            # data using a config/tokenizer filename is incomplete weight evidence.
            textual = False
            try:
                if base.endswith(".json"):
                    textual = isinstance(json.loads(data), dict)
                elif base == "README.md":
                    text = data.decode("utf8")
                    textual = "\x00" not in text
            except (ValueError, UnicodeError, RecursionError):
                pass
            if textual:
                return []
    probe = path
    if len(data) <= 16 * 1024 * 1024 and data.lstrip().startswith(b"{"):
        try:
            obj = json.loads(data)
            if isinstance(obj, dict) and "play" in obj and "accuse" in obj:
                probe = path + ".json"
        except (ValueError, UnicodeError, RecursionError):
            pass
    # Recognize numerical archives even if somebody changes their extension.
    if data.startswith(b"PK") and not path.lower().endswith(".npz"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                files = [i for i in z.infolist() if not i.is_dir()]
                if (
                    files
                    and len(files) <= MAX_MEMBERS
                    and all(i.filename.endswith(".npy") for i in files)
                ):
                    probe = path + ".npz"
        except (ValueError, zipfile.BadZipFile):
            pass
    if len(data) >= 8 and not path.lower().endswith(".safetensors"):
        size = struct.unpack("<Q", data[:8])[0]
        if 2 <= size <= min(16 * 1024 * 1024, len(data) - 8):
            try:
                header = json.loads(data[8 : 8 + size])
                tensors = (
                    [v for k, v in header.items() if k != "__metadata__"]
                    if isinstance(header, dict)
                    else []
                )
                if tensors and all(
                    isinstance(v, dict) and {"dtype", "shape", "data_offsets"} <= v.keys()
                    for v in tensors
                ):
                    probe = path + ".safetensors"
            except (ValueError, UnicodeError, RecursionError):
                pass
    found = scan_bytes(data, probe, budget)
    result = []
    if found[0].kind == "pytorch_archive":
        found[0].features["storage"] = sorted(
            {
                f.sha256
                for f in found
                if f.kind == "pytorch_storage" and getattr(f, "_informative_storage", False)
            }
        )
    for fp in found:
        if found[0].kind == "pytorch_archive" and fp.kind not in {
            "pytorch_archive",
            "pytorch_storage",
        }:
            continue
        if fp.kind == "pytorch_storage" and not getattr(fp, "_informative_storage", False):
            continue
        if probe != path:
            fp.path = path + fp.path[len(probe) :]
        if fp.kind == "source" and fp.complete:
            continue
        fp.features.pop("source", None)
        if fp.kind == "binary" or fp.kind == "source":
            # Opaque selected model data can still match known weight bytes; it cannot
            # create source evidence and cannot produce a complete no-match verdict.
            fp.kind = "weights"
            fp.complete = False
            if not fp.issues:
                fp.issues.append("opaque selected weight payload: exact/block inspection only")
        result.append(fp)
    return result


def scan_weight_files(path, contract=None):
    from .llm import LLMBudget, llm_file

    path = Path(path)
    declared = declared_paths(contract)
    budget = LLMBudget()
    fps = []
    warnings = []
    selected = []

    def inspect_file(file, label):
        with file.open("rb") as stream:
            prefix = stream.read(10)
        safe = (
            len(prefix) >= 10
            and 2 <= struct.unpack("<Q", prefix[:8])[0] <= 16 * 1024 * 1024
            and prefix[8:9] == b"{"
        )
        if file.suffix.lower() in {".safetensors", ".gguf"} or prefix.startswith(b"GGUF") or safe:
            return llm_file(file, label, budget)
        if file.stat().st_size > MAX_FILE:
            raise ValueError("non-LLM weight file exceeds 512 MiB limit")
        return model_fingerprints(file.read_bytes(), label, budget)

    if path.is_symlink():
        raise ValueError("weight input symlink rejected")
    weight_zip = False
    if path.is_file() and path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [i.filename for i in z.infolist() if not i.is_dir()]
            weight_zip = bool(names) and (
                all(n.endswith(".npy") for n in names)
                or any(n.endswith("/data.pkl") for n in names)
            )
    if path.is_dir():
        files = set()
        for number, f in enumerate(path.rglob("*"), 1):
            if number > MAX_INPUT_ENTRIES:
                raise ValueError("directory metadata entry limit exceeded")
            label = f.relative_to(path).as_posix()
            if f.is_symlink() and (f.name.lower() in MODEL_DIRS or is_model_path(label, declared)):
                raise ValueError("model path symlink rejected")
            if f.is_file() and (path.name.lower() in MODEL_DIRS or is_model_path(label, declared)):
                files.add(f)
        for name in declared:
            file = path / name
            if not file.is_file():
                warnings.append("Declared model file missing: " + name)
            else:
                files.add(file)
        for file in sorted(files):
            if ".git" in file.relative_to(path).parts and not is_model_path(
                file.relative_to(path).as_posix(), declared
            ):
                continue
            if file.is_symlink() or any(p.is_symlink() for p in file.parents if p != path.parent):
                raise ValueError("model path symlink rejected")
            label = file.relative_to(path).as_posix()
            selected.append(label)
            fps.extend(inspect_file(file, label))
    elif (
        path.is_file()
        and path.suffix.lower() == ".zip"
        and zipfile.is_zipfile(path)
        and not weight_zip
    ):
        if path.is_symlink():
            raise ValueError("model archive symlink rejected")
        if path.stat().st_size > MAX_FILE:
            raise ValueError("source ZIP exceeds 512 MiB limit")
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            if len(infos) > 100000 or len({i.filename for i in infos}) != len(infos):
                raise ValueError("source ZIP duplicate/metadata limit exceeded")
            manifests = [
                i.filename
                for i in infos
                if PurePosixPath(i.filename).name == "submission.json"
                and len(PurePosixPath(i.filename).parts) <= 2
            ]
            prefix = manifests[0].rpartition("/")[0] if len(manifests) == 1 else ""
            for info in infos:
                name = info.filename
                parts = PurePosixPath(name).parts
                if (
                    not parts
                    or name.startswith(("/", "\\"))
                    or "\\" in name
                    or ".." in parts
                    or ":" in parts[0]
                ):
                    raise ValueError("unsafe source ZIP path")
                relative = (
                    name[len(prefix) + 1 :] if prefix and name.startswith(prefix + "/") else name
                )
                if info.is_dir() or not is_model_path(relative, declared):
                    continue
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("weight ZIP symlink rejected")
                if info.file_size > MAX_FILE:
                    raise ValueError("weight ZIP member exceeds 512 MiB limit")
                selected.append(relative)
                fps.extend(model_fingerprints(z.read(info), path.name + "!" + name, budget))
            for name in declared:
                if name not in selected:
                    warnings.append("Declared model file missing: " + name)
    else:
        if not path.is_file() or path.is_symlink():
            raise ValueError("weight input must exist and be a regular file/folder")
        selected = [path.name]
        fps = inspect_file(path, path.name)
    return fps, {
        "mode": "weights_only",
        "selected_model_files": selected,
        "warnings": warnings,
        "selection": "weight/model/checkpoint/adapter folders, safetensors/GGUF files and manifest-declared paths; direct weight input supported",
    }
