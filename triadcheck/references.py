"""One offline evidence pipeline for the bundled public corpus and local references."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from . import adapters
from .reference_database import Database
from chroma_guard.fingerprints import Budget, scan_bytes, source_features
from chroma_guard.llm import LLMBudget, llm_file
from importlib.resources import files as resource_files
from chroma_guard.weights import MODEL_DIRS, model_fingerprints
from .core import WEIGHT_EXTS, Entry, Report, files, inside, read_json, source_file
from .formats import kind, numeric_policy

DEFAULT_DB = Path(str(resource_files("chroma_guard").joinpath("data", "references.sqlite3")))
CAVEAT = (
    "An indexed-reference match is reuse evidence, not proof of plagiarism, intent, or a rule verdict. "
    "Public accessibility does not grant reuse permission. Shared bases, initialization, SDK material and legitimate reuse can explain overlaps."
)
FULL_METHODS = {"exact_bytes", "same_tensor_values", "same_pytorch_storage"}


def declared(entry: Entry) -> list[str]:
    if entry.only_file:
        return []
    path = entry.manifest or entry.root / "submission.json"
    if not path.is_file():
        return []
    if not inside(entry.root, path) or path.is_symlink():
        raise ValueError("Unsafe submission manifest")
    manifest = read_json(path)
    result = manifest.get("models", [])
    if isinstance(result, list):
        result = [item.get("path") if isinstance(item, dict) else item for item in result]
    if not isinstance(result, list) or any(not isinstance(value, str) for value in result):
        raise ValueError("Manifest models must be relative file paths")
    values = []
    for value in result:
        parts = PurePosixPath(value).parts
        if (
            not value
            or "\\" in value
            or ":" in value
            or PurePosixPath(value).is_absolute()
            or ".." in parts
        ):
            raise ValueError("Unsafe manifest model path")
        target = path.parent / value
        if not inside(entry.root, target):
            raise ValueError("Manifest model path escapes capture")
        values.append(target.relative_to(entry.root).as_posix())
    adapter = manifest.get("adapter")
    if isinstance(adapter, str):
        target = path.parent / adapter / "adapter_model.safetensors"
        if inside(entry.root, target):
            values.append(target.relative_to(entry.root).as_posix())
    return values


def is_weight(path: Path, root: Path, declarations=()):
    relative = path.relative_to(root).as_posix()
    if relative in declarations or path.suffix.lower() in WEIGHT_EXTS:
        return True
    if kind(path) in {".npy", ".h5", ".gguf", ".safetensors"} or numeric_policy(path):
        return True
    return any(
        part.lower() in MODEL_DIRS for part in path.relative_to(root).parts[:-1]
    ) and path.name not in {
        "README.md",
        "config.json",
        "adapter_config.json",
        "tokenizer.json",
        "generation_config.json",
        "tokenizer_config.json",
    }


def fingerprints(path: Path, label: str, weight: bool):
    if kind(path) in {".safetensors", ".gguf"}:
        return llm_file(path, label, LLMBudget())
    if path.stat().st_size > 512 * 1024**2:
        raise ValueError("Reference comparison non-LLM file exceeds 512 MiB limit")
    data = path.read_bytes()
    return (
        model_fingerprints(data, label, Budget()) if weight else scan_bytes(data, label, Budget())
    )


def score(match):
    evidence = match["evidence"]
    if match["method"] == "sampled_lora_product_similarity":
        pairs = evidence.get("module_pairs", [])
        return sum(pair["cosine"] for pair in pairs) / len(pairs) if pairs else 0.0
    if (
        match["method"] in FULL_METHODS
        or match["method"].startswith("shared_")
        and "containment" not in evidence
    ):
        return 1.0
    return abs(float(evidence.get("cosine", evidence.get("containment", 1.0))))


def emit(entry, result, report, relative, weight=True, cfg=None):
    for warning in result["warnings"]:
        report.add(
            entry,
            "references",
            "review",
            "Reference comparison incomplete/limited",
            {"file": relative, "warning": warning},
            proves="The recorded limitation affected this reference comparison.",
            does_not_prove="Unsupported/sampled inspection and an empty match list cannot establish originality.",
        )
    for match in result["matches"]:
        if match["method"] == "sampled_lora_product_similarity":
            accepted = compatible_bases(entry, cfg)
            compatible = []
            for origin in match["references"]:
                try:
                    detail = json.loads(origin.get("details", "{}"))
                except (ValueError, TypeError):
                    continue
                if detail.get("declared_base") in accepted:
                    compatible.append(origin)
            if not compatible:
                continue
            match = {**match, "references": compatible}
        record = {
            "kind": "reference",
            "team": entry.team,
            "track": entry.track,
            "file": relative,
            "score": score(match),
            "evidence_type": "weights" if weight else "source",
            **match,
            "severity": "high" if match["method"] in FULL_METHODS else "review",
        }
        report.reference_matches.append(record)
        if match["method"] == "exact_bytes":
            proves = "The submitted complete file has the indexed SHA256. The reference's hash provenance is included in its source metadata."
        elif match["method"] == "same_tensor_values":
            proves = "The full dtype/shape/value tensor multiset agrees, independently of names, order and container metadata."
        elif match["method"] == "same_pytorch_storage":
            proves = "The full multiset of raw checkpoint storage buffers agrees without unpickling; tensor layouts are unverified."
        elif match["method"].startswith("sampled_"):
            proves = "Only the recorded deterministic samples/prefixes agree; remaining tensor values are unverified."
        else:
            proves = "Only the recorded source fingerprints, tensor hashes or informative binary/storage blocks overlap."
        report.add(
            entry,
            "references",
            record["severity"],
            f"Indexed reference evidence: {match['method']}",
            record,
            proves=proves,
            does_not_prove=CAVEAT,
            rule="REFERENCE-REUSE-REVIEW",
        )
        if (
            weight
            and entry.track in {"uno", "bluff"}
            and any(origin["game"] == "llm" for origin in match["references"])
        ):
            report.add(
                entry,
                "weights",
                "high",
                "Weight evidence overlaps an indexed language-model reference",
                record,
                proves="The recorded weight evidence matches an origin categorized as an LLM in the finite corpus.",
                does_not_prove="Catalog labels, partial samples, and shared initialization require architecture and runtime review before concluding an LM was used.",
                rule="UNO-BLUFF-NO-LM",
            )
    if result["matches_truncated"]:
        report.add(
            entry,
            "references",
            "review",
            "Reference evidence display truncated",
            {
                "file": relative,
                "match_count": result["match_count"],
                "shown": len(result["matches"]),
            },
            proves="All candidates were searched, but the configured output limit omitted some evidence rows.",
            does_not_prove="The displayed subset is not a complete list of matched origins.",
        )


def run(entries, cfg, report: Report, baselines=(), db_path=None, local_entries=()):
    settings = cfg["references"]
    if not settings["enabled"]:
        report.metadata["references"] = {"enabled": False}
        local_adapters(entries, local_entries, cfg, report)
        return
    path = Path(db_path or settings["db"] or DEFAULT_DB)
    db = Database(path)
    try:
        report.metadata["references"] = {
            "enabled": True,
            "database_sha256": _file_hash(path),
            "scope": "foss_only" if settings["foss_only"] else "all_indexed",
            "coverage": {
                game: db.stats(game, settings["foss_only"])
                for game in sorted({entry.track for entry in entries})
            },
            "llm_coverage": db.llm_coverage(settings["foss_only"]),
            "excluded_sources": settings["exclude_sources"],
            "limitations": [
                "Finite offline snapshot; no match cannot prove originality.",
                "Public LoRA factor samples are not compared; the corpus cannot support gauge-invariant deltas without full local factors.",
                "Approved-base catalog hashes never exempt event rule violations.",
            ],
        }
        baseline_features = set()
        baseline_hashes = {hashlib.sha256(source.text.encode()).hexdigest() for source in baselines}
        for source in baselines:
            try:
                baseline_features.update(
                    source_features(source.text.encode(), Path(source.path).suffix.lower())
                )
            except (ValueError, SyntaxError, UnicodeError):
                continue
        todo, teams = [], {}
        for entry in entries:
            try:
                declarations = declared(entry)
                for name in declarations:
                    if not (entry.root / name).is_file():
                        report.add(
                            entry,
                            "references",
                            "review",
                            "Declared weight file missing",
                            {"file": name},
                        )
                for file in (
                    [entry.only_file] if entry.only_file else files(entry.root, cfg, artifacts=True)
                ):
                    weight = is_weight(file, entry.root, declarations) or bool(
                        entry.only_file and not source_file(file)
                    )
                    source = (
                        settings["include_code"]
                        and source_file(file)
                        and file.name not in cfg["code"]["metadata_filenames"]
                    )
                    if not weight and not source:
                        continue
                    try:
                        if (
                            source
                            and not weight
                            and file.stat().st_size > cfg["code"]["max_file_bytes"]
                        ):
                            continue  # Code module records the source limit separately.
                        label = file.relative_to(entry.root).as_posix()
                        fps = None if weight else fingerprints(file, label, False)
                        for fp in fps or []:
                            for feature in fp.features.get("source", []):
                                teams.setdefault(feature, set()).add(entry.team)
                        todo.append((entry, file, label, weight, fps))
                    except Exception as exc:
                        report.error(entry, "references", exc)
            except Exception as exc:
                report.error(entry, "references", exc)
        common = {
            feature
            for feature, owners in teams.items()
            if len(owners) > cfg["code"]["common_teams"]
        }
        for entry, file, label, weight, fps in todo:
            try:
                if fps is None:
                    fps = fingerprints(file, label, True)
                for fp in fps:
                    if "source" in fp.features:
                        fp.features["source"] = sorted(
                            set(fp.features["source"]) - baseline_features - common
                        )
                # Exact source identity is also SDK-exempt in the index reader's starter list.
                if not weight and (
                    any(fp.sha256 in baseline_hashes for fp in fps)
                    or all(fp.kind == "source" and not fp.features.get("source") for fp in fps)
                ):
                    continue
                result = db.check(
                    file,
                    entry.track,
                    exclude_source=settings["exclude_sources"],
                    limit=settings["limit"],
                    foss_only=settings["foss_only"],
                    weights_only=weight,
                    captured_fingerprints=fps,
                )
                emit(entry, result, report, label, weight, cfg)
            except Exception as exc:
                report.error(entry, "references", exc)
        report.metadata["references"]["inspected_files"] = len(todo)
        report.metadata["references"]["matched_records"] = len(report.reference_matches)
    finally:
        db.close()
    local_adapters(entries, local_entries, cfg, report)


def local_adapters(entries, reference_entries, cfg, report):
    if not reference_entries:
        return
    reference_report = Report()
    known = []
    for entry in reference_entries:
        if entry.track == "chess":
            adapter = adapters.validate(entry, cfg, reference_report)
            if adapter:
                known.append(adapter)
    report.metadata["local_adapter_references"] = {
        "comparable": len(known),
        "findings": reference_report.findings,
    }
    for entry in entries:
        if entry.track != "chess":
            continue
        adapter = adapters.validate(entry, cfg, Report())
        if not adapter:
            continue
        for known_adapter in known:
            if adapter.model != known_adapter.model:
                continue
            try:
                pair = adapters.compare(adapter, known_adapter, cfg)
                value = pair["score"]
                if value is None or value < cfg["thresholds"]["adapter_review"]:
                    continue
                severity = "high" if value >= cfg["thresholds"]["adapter_high"] else "review"
                record = {
                    "kind": "adapter_reference",
                    "team": entry.team,
                    "track": "chess",
                    "file": str(adapter.path.relative_to(entry.root)),
                    "score": value,
                    "severity": severity,
                    "method": "gauge_invariant_local_adapter",
                    "evidence": pair,
                    "references": [
                        {
                            "id": known_adapter.entry.team,
                            "label": known_adapter.entry.team,
                            "url": "",
                            "path": str(known_adapter.path.relative_to(known_adapter.entry.root)),
                        }
                    ],
                }
                report.reference_matches.append(record)
                report.add(
                    entry,
                    "references",
                    severity,
                    "Effective LoRA updates align with local adapter reference",
                    record,
                    proves="The effective update metrics agree in the listed layers, using complete local A/B factors and configured scaling.",
                    does_not_prove=adapters.SIMILARITY_CAVEAT,
                )
            except Exception as exc:
                report.error(entry, "references", exc)


def _file_hash(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1024 * 1024):
            hashed.update(data)
    return hashed.hexdigest()


def compatible_bases(entry, cfg):
    if not cfg or entry.only_file or entry.track != "chess":
        return set()
    try:
        manifest = read_json(entry.manifest or entry.root / "submission.json")
        path = (
            (entry.manifest or entry.root / "submission.json").parent
            / manifest["adapter"]
            / "adapter_config.json"
        )
        if not inside(entry.root, path):
            return set()
        base = read_json(path).get("base_model_name_or_path")
        matches = [
            model
            for name, model in cfg["models"].items()
            if base in model.get("base_model_name_or_path", [])
            and manifest.get("model_id")
            in [name, model.get("repo"), *model.get("model_id_aliases", [])]
        ]
        return set(matches[0]["base_model_name_or_path"]) if len(matches) == 1 else set()
    except (KeyError, TypeError, ValueError, OSError):
        return set()
