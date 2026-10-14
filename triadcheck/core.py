from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "models": {},
    "adapter": {
        "rank": 31,
        "min_rank": None,
        "max_rank": None,
        "max_bytes": None,
        "dtype": None,
        "target_modules": None,
        "lora_alpha_min": None,
        "lora_alpha_max": None,
        "rank_rtol": 1e-6,
    },
    "thresholds": {
        "adapter_high": 0.95,
        "adapter_review": 0.80,
        "code_high": 0.70,
        "code_review": 0.40,
        "weight_high": 0.95,
    },
    "window": {"start": "2026-10-14T13:00:00+05:30", "end": "2026-10-15T13:00:00+05:30"},
    "code": {
        "k": 7,
        "window": 5,
        "common_teams": 3,
        "workers": 1,
        "max_file_bytes": 2_000_000,
        "min_prompt_chars": 30,
        "min_tokens": 30,
        "metadata_filenames": ["submission.json", "adapter_config.json"],
    },
    "git": {"huge_initial_lines": 1000, "date_mismatch_seconds": 0, "timeout": 60},
    "weights": {"max_tensor_bytes": 256_000_000, "max_file_bytes": 1_000_000_000},
    "limits": {"max_adapter_tensor_bytes": 256_000_000},
    "scan": {"large_data_bytes": 100_000, "allowed_gateway_patterns": []},
    "ignore_globs": [],
    "top_k": 20,
    "references": {
        "enabled": True,
        "db": None,
        "foss_only": False,
        "limit": 100,
        "exclude_sources": [],
        "include_code": True,
    },
    "intake": {
        "max_archive_bytes": 8 * 1024**3,
        "max_total_bytes": 1024**3,
        "max_file_bytes": 512 * 1024**2,
        "max_members": 100_000,
    },
}
SKIP_DIRS = {
    ".git",
    "vendor",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".pytest_cache",
}
WEIGHT_EXTS = {
    ".safetensors",
    ".pt",
    ".pth",
    ".onnx",
    ".npz",
    ".pkl",
    ".pickle",
    ".joblib",
    ".h5",
    ".gguf",
    ".npy",
    ".hdf5",
    ".ckpt",
    ".keras",
    ".msgpack",
    ".model",
    ".weights",
}
CODE_EXTS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".java",
    ".rs",
    ".go",
    ".sh",
    ".md",
    ".json",
    ".yaml",
    ".yml",
}


def merge(base: dict, updates: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load_config(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("Config must be a YAML/JSON object")
    config = merge(DEFAULTS, data)
    if not isinstance(config["models"], dict):
        raise ValueError("models must be a mapping")
    for key, model in config["models"].items():
        if not isinstance(model, dict):
            raise ValueError(f"models.{key} must be an object")
        for field_name in ("model_id_aliases", "base_model_name_or_path"):
            if not isinstance(model.get(field_name, []), list):
                raise ValueError(f"models.{key}.{field_name} must be a list")
            if not all(isinstance(value, str) and value for value in model.get(field_name, [])):
                raise ValueError(f"models.{key}.{field_name} must contain nonempty strings")
    if utc_time(config["window"]["start"]) >= utc_time(config["window"]["end"]):
        raise ValueError("Development window start must precede end")
    for group in ("adapter", "code"):
        low, high = (config["thresholds"][f"{group}_{suffix}"] for suffix in ("review", "high"))
        if not 0 <= low <= high <= 1:
            raise ValueError(f"Invalid {group} similarity thresholds")
    for key in ("k", "window", "workers"):
        if not isinstance(config["code"][key], int) or config["code"][key] < 1:
            raise ValueError(f"code.{key} must be a positive integer")
    if config["adapter"]["rank"] is not None and config["adapter"]["rank"] < 1:
        raise ValueError("adapter.rank must be positive or null")
    return config


def utc_time(value: str) -> datetime:
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00").replace(" IST", "+05:30"))
    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone(timedelta(hours=5, minutes=30)))
    return result.astimezone(timezone.utc)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lfs_pointer(path: Path) -> bool:
    with path.open("rb") as stream:
        return stream.read(128).startswith(b"version https://git-lfs")


def inside(root: Path, path: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def files(root: Path, config: dict, artifacts=False):
    """Stable traversal; never follow submitted directory or file symlinks."""
    import os

    skipped = SKIP_DIRS - {".git", "vendor", "node_modules"} if artifacts else SKIP_DIRS
    for parent, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in skipped
            and not (Path(parent) / d).is_symlink()
            and inside(root, Path(parent) / d)
        )
        for name in sorted(names):
            path = Path(parent) / name
            relative = path.relative_to(root).as_posix()
            if (
                artifacts
                and ".git" in path.relative_to(root).parts
                and path.suffix.lower() not in WEIGHT_EXTS
            ):
                continue
            if path.is_symlink() or not inside(root, path):
                continue
            if any(fnmatch.fnmatch(relative, glob) for glob in config["ignore_globs"]):
                continue
            yield path


def source_file(path: Path) -> bool:
    return (path.suffix.lower() in CODE_EXTS or path.name == "Dockerfile") and not (
        path.name.endswith((".min.js", ".lock", "-lock.json", ".generated.py"))
        or path.name in {"package-lock.json", "yarn.lock", "poetry.lock", "uv.lock"}
    )


@dataclass(frozen=True)
class Entry:
    team: str
    track: str
    root: Path
    manifest: Path | None = None
    origin: str | None = None
    capture: dict | None = None
    only_file: Path | None = None


@dataclass
class Report:
    findings: list[dict] = field(default_factory=list)
    pairs: list[dict] = field(default_factory=list)
    teams: dict[str, dict] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    reference_matches: list[dict] = field(default_factory=list)

    def add(
        self,
        entry: Entry,
        module: str,
        severity: str,
        message: str,
        evidence: Any = None,
        proves: str | None = None,
        does_not_prove: str | None = None,
        rule: str | None = None,
    ):
        self.findings.append(
            {
                "team": entry.team,
                "track": entry.track,
                "module": module,
                "severity": severity,
                "message": message,
                "rule": rule,
                "evidence": evidence if evidence is not None else {},
                "proves": proves
                or "The recorded static observation was present in the scanned input.",
                "does_not_prove": does_not_prove
                or "This is evidence for human review, not proof of intent, copying, or grounds for automatic disqualification.",
            }
        )

    def error(self, entry: Entry, module: str, exc: Exception):
        detail = str(exc)
        if entry.capture:
            for prefix in (str(entry.root), str(entry.root).replace("\\", "\\\\")):
                detail = detail.replace(prefix, entry.origin or "<capture>")
        self.add(
            entry,
            module,
            "review",
            "Analysis incomplete",
            {"error": f"{type(exc).__name__}: {detail}"},
            proves="This input could not be fully analyzed.",
            does_not_prove="An incomplete scan is not a clean result or a rule violation.",
        )


def discover(root: Path, report: Report) -> list[Entry]:
    entries = []
    for team in sorted(root.iterdir()):
        if not team.is_dir() or team.is_symlink() or team.name.startswith("."):
            continue
        report.teams[team.name] = {"tracks": [], "validation": "not scanned"}
        for track in ("uno", "bluff", "chess"):
            matches = sorted(
                p
                for p in team.iterdir()
                if p.name.lower() == track and p.is_dir() and not p.is_symlink()
            )
            for directory in matches:
                entries.append(Entry(team.name, track, directory.resolve()))
                report.teams[team.name]["tracks"].append(track)
    return entries


def read_json(path: Path) -> dict:
    if path.stat().st_size > 2_000_000:
        raise ValueError(f"JSON too large: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return value
