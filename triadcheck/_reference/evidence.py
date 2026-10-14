"""Neutral human-review packets. Identity/similarity is never a verdict."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(4 * 1024**2):
            h.update(block)
    return h.hexdigest()


def annotate_match(match):
    method = match["method"]
    if method == "exact_bytes":
        strength = "payload_identity"
    elif method in {
        "same_tensor_values",
        "same_pytorch_storage",
        "same_numeric_values",
        "same_flat_numeric_values",
        "same_matrix_values_up_to_transpose",
    }:
        strength = "numeric_or_storage_identity"
    elif method == "sampled_lora_product_similarity":
        strength = "sampled_unscaled_lora_product_similarity"
    else:
        strength = "partial_or_sampled_screening"
    match.update(evidence_class=strength, cheating_established=False, human_decision=None)
    match["alternative_explanations"] = [
        "Permitted public/pretrained/SDK reuse under the organizer policy",
        "Independent deterministic training with the same recipe, data and seed",
        "Shared initialization or common components; partial/sampled evidence needs corroboration",
    ]
    return match


def finalize(report, databases=()):
    from . import __version__

    report["review_policy"] = {
        "human_decision": None,
        "automatic_penalty": False,
        "cheating_established": False,
        "instruction": "Collect and preserve evidence, including contrary evidence. A human applies the published rules and considers the participant explanation. A no-match result does not establish originality; any match is evidence only and does not establish misconduct.",
        "confidence_percent": None,
    }
    report["evidence_packet"] = {
        "format_version": 1,
        "scanner_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_indexes": [
            {"label": label, "sha256": file_hash(path)} for label, path in databases
        ],
        "input_binding": "For directories the selected weight inventory is bound; this is not a hash of the entire repository. Archive/repository identity fields apply where present.",
    }
    for match in report.get("matches", []):
        annotate_match(match)
    return report


def merge(primary, extra, label, limit):
    # Preserve complete subreports so truncation in one source is never hidden.
    primary.setdefault("additional_comparisons", []).append({"label": label, "report": extra})
    for match in extra["matches"]:
        primary["matches"].append({**match, "comparison_scope": label})
    primary["match_count"] += extra["match_count"]
    if primary["match_count"]:
        primary["status"] = "review_required"
    elif extra["status"] == "inconclusive" or primary["status"] == "inconclusive":
        primary["status"] = "inconclusive"
    primary["matches_truncated"] = primary["match_count"] > limit
    primary["matches"] = primary["matches"][:limit]
    primary["warnings"] = sorted(set(primary["warnings"] + extra["warnings"]))
    return primary


def save(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("evidence report symlink rejected")
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf8", dir=path.parent, delete=False, suffix=".tmp"
    ) as f:
        temporary = Path(f.name)
        json.dump(report, f, ensure_ascii=True, indent=2)
        f.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
