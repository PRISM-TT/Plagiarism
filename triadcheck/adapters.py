from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .core import Entry, Report, inside, lfs_pointer, read_json, sha256
from .tensors import open_tensors, spectrum, tensor_hash, update_stats

SIMILARITY_CAVEAT = (
    "Similarity is not proof of copying; independent fine-tuning from the same data "
    "can correlate. The empirical background includes suspicious pairs and is not "
    "a calibrated probability of plagiarism."
)


@dataclass
class Adapter:
    entry: Entry
    path: object
    model: str
    config: dict
    layers: dict[str, tuple[str, str]]
    file_hash: str
    hashes: dict[str, str]

    @property
    def scale(self):
        rank = self.config["r"]
        return self.config.get("lora_alpha", rank) / (
            math.sqrt(rank) if self.config.get("use_rslora") else rank
        )


def balanced(a, b) -> bool:
    """Very weak heuristic: orthogonal matching factor components in descending order."""
    ga = a.astype(np.float64) @ a.astype(np.float64).T
    gb = b.astype(np.float64).T @ b.astype(np.float64)
    da, db = np.diag(ga), np.diag(gb)
    off_a = np.linalg.norm(ga - np.diag(da)) / max(np.linalg.norm(ga), 1e-30)
    off_b = np.linalg.norm(gb - np.diag(db)) / max(np.linalg.norm(gb), 1e-30)
    strength = np.sqrt(np.maximum(da * db, 0))
    return bool(
        off_a < 0.01
        and off_b < 0.01
        and np.allclose(da, db, rtol=0.05, atol=1e-8)
        and len(strength) > 1
        and np.all(np.diff(strength) <= 1e-8)
        and strength[0] > 0
    )


def validate(entry: Entry, cfg: dict, report: Report) -> Adapter | None:
    start = len(report.findings)
    report.teams.setdefault(entry.team, {})["validation"] = "incomplete"

    def flag(message, evidence=None, severity="high"):
        report.add(entry, "adapter", severity, message, evidence, rule="CHESS-ADAPTER")

    try:
        manifest_path = entry.manifest or entry.root / "submission.json"
        if not inside(entry.root, manifest_path) or manifest_path.is_symlink():
            raise ValueError("submission.json must be a local regular file")
        manifest = read_json(manifest_path)
        base_root = manifest_path.parent
        missing_keys = sorted(
            {"protocol", "model_id", "adapter", "harness_config"} - manifest.keys()
        )
        if missing_keys:
            flag("submission.json missing required keys", {"keys": missing_keys})
        declared = manifest.get("adapter")
        if declared is None or declared is False:
            report.add(
                entry,
                "adapter",
                "info",
                "No adapter declared",
                {"model_id": manifest.get("model_id")},
            )
            matches = [
                k
                for k, m in cfg["models"].items()
                if isinstance(manifest.get("model_id"), str)
                and manifest.get("model_id") in [k, m.get("repo"), *m.get("model_id_aliases", [])]
            ]
            if len(matches) != 1:
                flag("Unknown or ambiguous model_id", {"model_id": manifest.get("model_id")})
            if any(
                (base_root / "assets" / "adapter" / name).is_file()
                for name in ("adapter_model.safetensors", "adapter_config.json")
            ):
                flag("Undeclared adapter directory is present")
            report.teams[entry.team]["validation"] = (
                "flagged"
                if any(f["severity"] != "info" for f in report.findings[start:])
                else "no adapter"
            )
            return None
        if not isinstance(declared, str):
            raise ValueError("adapter must be a relative directory string or null")
        directory = base_root / declared
        if not inside(entry.root, directory) or directory.is_symlink():
            raise ValueError("Adapter path escapes the submission or is a symlink")
        if directory.resolve() != (base_root / "assets" / "adapter").resolve():
            flag("Adapter is outside required assets/adapter directory", {"path": declared})
        path, config_path = (
            directory / "adapter_model.safetensors",
            directory / "adapter_config.json",
        )
        for file in (path, config_path):
            if not file.is_file() or file.is_symlink() or not inside(entry.root, file):
                raise ValueError(f"Incomplete submission: missing or unsafe {file.name}")
            if lfs_pointer(file):
                raise ValueError(f"Incomplete submission: Git LFS pointer in {file.name}")
        ac = read_json(config_path)
        rank = ac.get("r")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError("Adapter r must be a positive integer")
        if ac.get("peft_type") != "LORA":
            flag("peft_type must be LORA", {"actual": ac.get("peft_type")})
        limits = cfg["adapter"]
        if limits["rank"] is not None and rank != limits["rank"]:
            flag(
                "Declared rank violates configured rank",
                {"declared": rank, "required": limits["rank"]},
            )
        if (
            limits["min_rank"] is not None
            and rank < limits["min_rank"]
            or limits["max_rank"] is not None
            and rank > limits["max_rank"]
        ):
            flag(
                "Declared rank outside configured range",
                {"declared": rank, "min_rank": limits["min_rank"], "max_rank": limits["max_rank"]},
            )
        for key in ("rank_pattern", "alpha_pattern", "use_dora", "modules_to_save"):
            if ac.get(key):
                flag(f"Unsupported adapter option: {key}", {"value": ac[key]})
        if ac.get("fan_in_fan_out") or ac.get("bias", "none") != "none":
            flag(
                "Nonstandard adapter orientation or learned bias",
                {"fan_in_fan_out": ac.get("fan_in_fan_out"), "bias": ac.get("bias")},
            )
        alpha = ac.get("lora_alpha", rank)
        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not math.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError("lora_alpha must be positive and finite")
        for bound, op in (
            ("lora_alpha_min", lambda a, b: a < b),
            ("lora_alpha_max", lambda a, b: a > b),
        ):
            if limits[bound] is not None and op(alpha, limits[bound]):
                flag("lora_alpha outside configured bounds", {"alpha": alpha, bound: limits[bound]})
        targets = ac.get("target_modules", [])
        if limits["target_modules"] is not None:
            if not isinstance(targets, list) or set(targets) - set(limits["target_modules"]):
                flag(
                    "Target modules outside allowed set",
                    {"actual": targets, "allowed": limits["target_modules"]},
                )
        base = ac.get("base_model_name_or_path")
        bases = [
            key
            for key, model in cfg["models"].items()
            if base in model.get("base_model_name_or_path", [])
        ]
        ids = [
            key
            for key, model in cfg["models"].items()
            if isinstance(manifest.get("model_id"), str)
            and manifest.get("model_id")
            in [key, model.get("repo"), *model.get("model_id_aliases", [])]
        ]
        if len(bases) != 1:
            flag("Unknown or ambiguous base_model_name_or_path", {"actual": base, "matches": bases})
        if len(ids) != 1:
            flag(
                "Unknown or ambiguous model_id",
                {"actual": manifest.get("model_id"), "matches": ids},
            )
        if len(bases) == len(ids) == 1 and bases != ids:
            flag(
                "Serving model_id inconsistent with training base",
                {"base_registry": bases, "model_registry": ids},
            )
        model = bases[0] if len(bases) == 1 and ids == bases else None
        size = path.stat().st_size
        if limits["max_bytes"] is not None and size > limits["max_bytes"]:
            flag("Adapter exceeds byte cap", {"bytes": size, "cap": limits["max_bytes"]})
        layers, hashes, stats = {}, {}, []
        with open_tensors(path, cfg["limits"]["max_adapter_tensor_bytes"]) as (meta, read):
            pending = {}
            for key in sorted(meta):
                match = re.match(r"^(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$", key)
                if match:
                    layer, side = match.groups()
                    if side in pending.setdefault(layer, {}):
                        flag("Multiple LoRA factors for a single layer", {"tensor": key})
                        pending[layer]["duplicate"] = True
                    pending[layer][side] = key
                else:
                    flag("Unexpected tensor outside LoRA A/B pairs", {"tensor": key})
                tensor = read(key)
                hashes[key] = tensor_hash(tensor)
                if not np.all(np.isfinite(tensor)):
                    flag("Nonfinite tensor", {"tensor": key})
                actual_dtype = meta[key]["dtype"].lower()
                dtype_aliases = {
                    "float32": "f32",
                    "float16": "f16",
                    "bfloat16": "bf16",
                    "float64": "f64",
                }
                expected_dtype = dtype_aliases.get(
                    str(limits["dtype"]).lower(), str(limits["dtype"]).lower()
                )
                if limits["dtype"] is not None and actual_dtype != expected_dtype:
                    flag(
                        "Tensor dtype mismatch",
                        {"tensor": key, "actual": actual_dtype, "expected": expected_dtype},
                    )
                if actual_dtype not in {"f16", "f32", "f64", "bf16"}:
                    flag(
                        "LoRA tensors must use floating dtype",
                        {"tensor": key, "actual": actual_dtype},
                    )
            for layer, factors in sorted(pending.items()):
                if set(factors) != {"A", "B"}:
                    flag("Unpaired LoRA factors", {"layer": layer, "factors": factors})
                    continue
                if re.sub(r"\.lora_[AB]", ".lora_FACTOR", factors["A"]) != re.sub(
                    r"\.lora_[AB]", ".lora_FACTOR", factors["B"]
                ):
                    flag("LoRA A/B adapter-name mismatch", {"layer": layer, "factors": factors})
                    continue
                a, b = read(factors["A"]), read(factors["B"])
                if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
                    flag(
                        "LoRA shape violation",
                        {"layer": layer, "A": list(a.shape), "B": list(b.shape), "r": rank},
                    )
                    continue
                if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                    continue
                if isinstance(targets, list) and targets and layer.split(".")[-1] not in targets:
                    flag(
                        "Tensor module absent from declared target_modules",
                        {"layer": layer, "targets": targets},
                    )
                spec = cfg["models"].get(model, {})
                expected = spec.get("tensor_shapes", {})
                for key, tensor in ((factors["A"], a), (factors["B"], b)):
                    if key in expected and list(tensor.shape) != expected[key]:
                        flag(
                            "Tensor differs from registry expected shape",
                            {
                                "tensor": key,
                                "actual": list(tensor.shape),
                                "expected": expected[key],
                            },
                        )
                effective, singular = spectrum(a, b, limits["rank_rtol"])
                if effective > rank:
                    flag(
                        "Effective numerical rank exceeds declared rank",
                        {"layer": layer, "effective_rank": effective, "r": rank},
                    )
                stats.append(
                    {
                        "layer": layer,
                        "A_shape": list(a.shape),
                        "B_shape": list(b.shape),
                        "effective_rank": effective,
                        "singular_values": singular,
                    }
                )
                if balanced(a, b):
                    report.add(
                        entry,
                        "adapter",
                        "review",
                        "Weak signal: SVD-balanced factors",
                        {"layer": layer},
                        proves="Factors approximately have orthogonal, balanced components in decreasing magnitude.",
                        does_not_prove="Weak signal only: legitimate initialization or optimization can do this. It does not prove high-rank truncation.",
                    )
                layers[layer] = factors["A"], factors["B"]
            expected_modules = cfg["models"].get(model, {}).get("expected_modules")
            if expected_modules is not None and set(layers) != set(expected_modules):
                flag(
                    "Layer coverage differs from registry",
                    {
                        "missing": sorted(set(expected_modules) - set(layers)),
                        "unexpected": sorted(set(layers) - set(expected_modules)),
                    },
                )
        if not layers:
            flag("No comparable LoRA layers")
        report.add(
            entry,
            "adapter",
            "info",
            "Adapter inventory and layer coverage",
            {
                "path": path.relative_to(entry.root).as_posix(),
                "sha256": sha256(path),
                "bytes": size,
                "tensor_hashes": hashes,
                "rank": rank,
                "alpha": alpha,
                "use_rslora": ac.get("use_rslora", False),
                "target_modules": targets,
                "coverage": sorted(layers),
                "layers": stats,
                "rank_limit_needs_organizer_confirmation": limits["rank"] == 31,
            },
            proves="These are the submitted adapter's recorded properties and numerical spectra.",
            does_not_prove="Alpha and coverage may be unconstrained; a compliant rank does not establish training provenance.",
        )
        report.teams[entry.team]["validation"] = (
            "flagged" if any(f["severity"] != "info" for f in report.findings[start:]) else "passed"
        )
        unsupported = (
            any(
                ac.get(k)
                for k in (
                    "rank_pattern",
                    "alpha_pattern",
                    "use_dora",
                    "modules_to_save",
                    "fan_in_fan_out",
                )
            )
            or ac.get("bias", "none") != "none"
        )
        if model and layers and not unsupported:
            return Adapter(entry, path, model, ac, layers, sha256(path), hashes)
        if unsupported:
            report.add(
                entry,
                "adapter",
                "review",
                "Effective-update comparison skipped for unsupported adapter semantics",
            )
    except Exception as exc:
        report.error(entry, "adapter", exc)
    return None


def compare(left: Adapter, right: Adapter, cfg: dict) -> dict:
    layers = []
    with (
        open_tensors(left.path, cfg["limits"]["max_adapter_tensor_bytes"]) as (_, read1),
        open_tensors(right.path, cfg["limits"]["max_adapter_tensor_bytes"]) as (_, read2),
    ):
        for layer in sorted(left.layers.keys() & right.layers.keys()):
            a1, b1 = (read1(k) for k in left.layers[layer])
            a2, b2 = (read2(k) for k in right.layers[layer])
            if a1.shape[1] != a2.shape[1] or b1.shape[0] != b2.shape[0]:
                layers.append(
                    {"layer": layer, "cosine": None, "reason": "Effective-update dimensions differ"}
                )
                continue
            metrics = update_stats(a1, b1, a2, b2, left.scale, right.scale)
            layers.append({"layer": layer, **metrics})
    valid = [x for x in layers if x["cosine"] is not None]
    cosines = [x["cosine"] for x in valid]
    weights = [x["norm1"] * x["norm2"] for x in valid]
    mean = float(np.mean(cosines)) if valid else None
    weighted = float(np.average(cosines, weights=weights)) if valid else None
    # Max-layer evidence catches a small copied subset even when other layers diverge.
    score = max(mean, weighted, max(cosines)) if valid else None
    if left.file_hash == right.file_hash:
        score = 1.0
    threshold = cfg["thresholds"]["adapter_high"]
    return {
        "kind": "adapter",
        "team1": left.entry.team,
        "team2": right.entry.team,
        "track": "chess",
        "base_model": left.model,
        "score": score,
        "mean": mean,
        "median": float(np.median(cosines)) if valid else None,
        "weighted_cosine": weighted,
        "max_layer_cosine": max(cosines) if valid else None,
        "fraction_above_high": sum(c >= threshold for c in cosines) / len(cosines) if valid else 0,
        "shared_layers": len(valid),
        "coverage1": len(left.layers),
        "coverage2": len(right.layers),
        "identical_file": left.file_hash == right.file_hash,
        "sha256_1": left.file_hash,
        "sha256_2": right.file_hash,
        "identical_tensor_hashes": sorted(
            k for k in left.hashes.keys() & right.hashes.keys() if left.hashes[k] == right.hashes[k]
        ),
        "layers": layers,
    }


def background(pairs: list[dict]):
    """Empirical pair background, never assume the observed pairs are truly unrelated."""
    for pair in pairs:
        population = [
            p["mean"]
            for p in pairs
            if p["base_model"] == pair["base_model"] and p["mean"] is not None
        ]
        if pair["mean"] is None:
            continue
        std = float(np.std(population)) if population else 0
        pair["background"] = {
            "count": len(population),
            "mean": float(np.mean(population)),
            "std": std,
            "z_score": (pair["mean"] - float(np.mean(population))) / std
            if len(population) >= 3 and std > 1e-12
            else None,
            "percentile": 100
            * (
                sum(x < pair["mean"] for x in population)
                + 0.5 * sum(x == pair["mean"] for x in population)
            )
            / len(population),
            "distribution": sorted(population),
            "caveat": "Unlabeled empirical pair background, including this pair; unrelated status is unknown. Small cohorts cannot calibrate significance.",
        }


def run(entries: list[Entry], cfg: dict, report: Report):
    adapters = [
        a for entry in entries if entry.track == "chess" if (a := validate(entry, cfg, report))
    ]
    pairs = []
    for left, right in combinations(adapters, 2):
        if left.model != right.model or left.entry.team == right.entry.team:
            continue
        try:
            pairs.append(compare(left, right, cfg))
        except Exception as exc:
            report.error(left.entry, "adapter_similarity", exc)
    background(pairs)
    for pair in pairs:
        score = pair["score"]
        severity = (
            "high"
            if score is not None and score >= cfg["thresholds"]["adapter_high"]
            else "review"
            if score is not None and score >= cfg["thresholds"]["adapter_review"]
            else "info"
        )
        pair["severity"] = severity
        report.pairs.append(pair)
        if severity != "info":
            for team, other in ((pair["team1"], pair["team2"]), (pair["team2"], pair["team1"])):
                report.add(
                    Entry(team, "chess", left.entry.root),
                    "adapter_similarity",
                    severity,
                    f"Similar effective updates with {other}",
                    pair,
                    proves="The recorded effective LoRA updates align in the listed shared layers.",
                    does_not_prove=SIMILARITY_CAVEAT,
                )
