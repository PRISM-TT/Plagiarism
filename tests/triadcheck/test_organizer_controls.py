import json

import numpy as np

from triadcheck import adapters, reporting
from triadcheck.core import DEFAULTS, Report, merge


def train(seed):
    """Independent synthetic rank-2 regression training; no participant code."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(80, 12))
    truth = rng.normal(size=(8, 2)) @ rng.normal(size=(2, 12))
    y = x @ truth.T
    a = rng.normal(scale=0.1, size=(2, 12))
    b = rng.normal(scale=0.1, size=(8, 2))
    initial = np.mean((x @ a.T @ b.T - y) ** 2)
    for _ in range(120):
        hidden = x @ a.T
        residual = hidden @ b.T - y
        da = b.T @ residual.T @ x / len(x)
        db = residual.T @ hidden / len(x)
        a -= 0.006 * da
        b -= 0.006 * db
    assert np.mean((x @ a.T @ b.T - y) ** 2) < initial
    return {
        "m.q_proj.lora_A.weight": a.astype("float32"),
        "m.q_proj.lora_B.weight": b.astype("float32"),
    }


def test_independent_trained_updates_are_informative_controls(make_adapter, cfg):
    config = merge(cfg, {"adapter": {"rank": None}})
    report = Report()
    entries = [make_adapter(str(seed), train(seed), rank=2, alpha=2) for seed in (11, 23)]
    adapters.run(entries, config, report)
    assert len(report.pairs) == 1
    assert report.pairs[0]["severity"] == "info"
    assert abs(report.pairs[0]["mean"]) < 0.4


def test_zero_updates_with_independent_initialization_are_uninformative(make_adapter, cfg):
    config = merge(cfg, {"adapter": {"rank": None}})
    entries = []
    for seed in (11, 23):
        rng = np.random.default_rng(seed)
        arrays = {
            "m.q_proj.lora_A.weight": rng.normal(size=(2, 12)).astype("float32"),
            "m.q_proj.lora_B.weight": np.zeros((8, 2), dtype="float32"),
        }
        entries.append(make_adapter(str(seed), arrays, rank=2, alpha=2))
    report = Report()
    adapters.run(entries, config, report)
    pair = report.pairs[0]
    assert pair["mean"] is None and pair["score"] is None
    assert pair["severity"] == "info"


def test_deterministic_independent_training_keeps_decisions_null(make_adapter, cfg, tmp_path):
    config = merge(cfg, {"adapter": {"rank": None}})
    report = Report()
    adapters.run(
        [
            make_adapter(team, train(11), rank=2, alpha=2)
            for team in ("independent1", "independent2")
        ],
        config,
        report,
    )
    assert report.pairs[0]["identical_file"]
    assert report.pairs[0]["mean"] > 0.99
    reporting.write(report, tmp_path / "review", config)
    packet = json.loads((tmp_path / "review/findings.json").read_text())
    assert packet["plagiarism_verdict"] is None
    assert packet["human_decision"] is None
    assert packet["originality_established"] is False


def test_default_profile_accepts_current_sdk_ranks(make_adapter, cfg):
    config = merge(DEFAULTS, {"models": cfg["models"]})
    for rank in (1, 32):
        rng = np.random.default_rng(rank)
        arrays = {
            "m.q_proj.lora_A.weight": rng.normal(size=(rank, 64)).astype("float32"),
            "m.q_proj.lora_B.weight": rng.normal(size=(64, rank)).astype("float32"),
        }
        report = Report()
        adapters.validate(make_adapter(str(rank), arrays, rank=rank, alpha=rank), config, report)
        assert report.teams[str(rank)]["validation"] == "passed"


def test_single_check_requires_opt_in_for_source_evidence(tmp_path):
    from triadcheck import references
    from triadcheck.cli import main
    from triadcheck.reference_database import Database

    root = tmp_path / "submission"
    root.mkdir()
    file = root / "agent.py"
    file.write_text(
        "def choose(state):\n    return sum(state) + 3\n"
        + "".join(
            f"def feature_{index}(state):\n    return sum(value ** 2 for value in state) + {index}\n"
            for index in range(10)
        )
    )
    db_path = tmp_path / "private.sqlite3"
    db = Database(db_path, write=True)
    try:
        db.add(
            references.fingerprints(file, file.name, False),
            {"id": "public-code", "game": "uno", "label": "Shared source"},
        )
    finally:
        db.close()
    default = tmp_path / "default"
    full = tmp_path / "full"
    args = ["check", str(root), "--game", "uno", "--db", str(db_path)]
    assert main([*args, "--out", str(default)]) == 0
    assert main([*args, "--include-code", "--out", str(full)]) == 0
    limited = json.loads((default / "findings.json").read_text())
    expanded = json.loads((full / "findings.json").read_text())
    assert limited["reference_matches"] == []
    assert any(row["evidence_type"] == "source" for row in expanded["reference_matches"])
    assert expanded["plagiarism_verdict"] is None
