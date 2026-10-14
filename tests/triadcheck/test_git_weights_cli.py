import json
import os
import subprocess

import numpy as np
import pytest

from triadcheck import provenance, weights
from triadcheck.cli import main
from triadcheck.core import Entry, Report, load_config, merge, utc_time


def test_ist_window():
    assert utc_time("2026-10-14T13:00:00").isoformat() == "2026-10-14T07:30:00+00:00"
    assert utc_time("2026-10-14T13:00:00+05:30") == utc_time("2026-10-14T07:30:00Z")


def git_command(root, *args, date="2026-10-13T10:00:00+05:30", committer=None):
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": committer or date}
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_git_flags_shared_objects_last_touch(tmp_path, cfg):
    entries = []
    for team in ("one", "two"):
        root = tmp_path / team / "chess"
        root.mkdir(parents=True)
        git_command(root, "init")
        (root / "submission.json").write_text('{"model_id":"same"}')
        (root / "agent.py").write_text("# shared\n" * 10)
        directory = root / "assets" / "adapter"
        directory.mkdir(parents=True)
        (directory / "adapter_model.safetensors").write_bytes(b"synthetic")
        git_command(root, "add", ".")
        git_command(root, "commit", "-m", "Initial")
        (root / "submission.json").write_text('{"model_id":"changed"}')
        git_command(root, "add", ".")
        git_command(
            root,
            "commit",
            "-m",
            "After freeze",
            date="2026-10-15T14:00:00+05:30",
            committer="2026-10-15T16:00:00+05:30",
        )
        entries.append(Entry(team, "chess", root))
    report = Report()
    cfg = merge(cfg, {"git": {"huge_initial_lines": 3}})
    provenance.run(entries, cfg, report)
    text = json.dumps(report.findings)
    for needle in (
        "before development window",
        "after freeze",
        "date mismatch",
        "huge initial",
        "pre-window",
        "Identical Git blob",
        "Identical Git tree",
        "last_touched",
    ):
        assert needle in text
    assert not any(f["message"] == "Analysis incomplete" for f in report.findings)
    assert all("forged" in f["does_not_prove"] for f in report.findings)


def test_weight_scale_noise_and_pickle_never_loads(tmp_path, cfg):
    rng = np.random.default_rng(23)
    original = rng.normal(size=(64, 64)).astype("float32")
    entries = []
    for team, tensor in (
        ("one", original),
        ("two", original * 2 + rng.normal(size=original.shape) * 0.01),
        ("other", rng.normal(size=original.shape)),
    ):
        root = tmp_path / team / "uno"
        root.mkdir(parents=True)
        np.savez(root / "policy.npz", policy=tensor)
        entries.append(Entry(team, "uno", root))
    # A pickle carrying code that would create a marker if unpickled.
    import pickle

    marker = tmp_path / "executed"

    class Dangerous:
        def __reduce__(self):
            return eval, (f"__import__('pathlib').Path({str(marker)!r}).write_text('bad')",)

    payload = pickle.dumps(Dangerous())
    for entry in entries[:2]:
        (entry.root / "unsafe.pkl").write_bytes(payload)
    report = Report()
    weights.run(entries, cfg, report)
    assert not marker.exists()
    pair = next(
        p
        for p in report.pairs
        if p["file1"] == "policy.npz"
        and p["file2"] == "policy.npz"
        and {p["team1"], p["team2"]} == {"one", "two"}
    )
    assert pair["score"] > 0.95
    assert pair["tensors"][0]["best_scale"] == pytest.approx(2.0, abs=0.005)
    assert any(p["identical_file"] and p["file1"] == "unsafe.pkl" for p in report.pairs)
    assert any("analysis incomplete" in f["message"] for f in report.findings)


def test_end_to_end_broken_repo_and_deterministic_outputs(tmp_path, make_adapter, factors, cfg):
    good = make_adapter("good", factors)
    broken = make_adapter("bad", factors)
    (broken.root / "assets/adapter/adapter_config.json").write_text("INVALID JSON")
    (good.root / "agent.py").write_text(
        'import chess.engine\nPROMPT="<script>alert(1)</script> and a long malicious prompt"\n'
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    out1, out2 = tmp_path / "report1", tmp_path / "report2"
    for out in (out1, out2):
        assert (
            main(
                [
                    "run",
                    "--submissions",
                    str(good.root.parents[1]),
                    "--config",
                    str(config),
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        assert {f.name for f in out.iterdir()} == {
            "summary.md",
            "report.html",
            "findings.json",
            "pairs.csv",
        }
    for filename in ("summary.md", "report.html", "findings.json", "pairs.csv"):
        assert (out1 / filename).read_bytes() == (out2 / filename).read_bytes()
    payload = json.loads((out1 / "findings.json").read_text())
    assert payload["adjudication"] == "human_review_only"
    assert any(
        f["team"] == "bad" and f["message"] == "Analysis incomplete" for f in payload["findings"]
    )
    assert all("proves" in f and "does_not_prove" in f for f in payload["findings"])
    assert "<script>alert(1)</script>" not in (out1 / "report.html").read_text()


def test_invalid_baseline_and_config_are_fatal(tmp_path, cfg):
    root = tmp_path / "submissions" / "team" / "chess"
    root.mkdir(parents=True)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    assert (
        main(
            [
                "run",
                "--submissions",
                str(root.parents[1]),
                "--config",
                str(config),
                "--baseline",
                str(tmp_path / "missing.zip"),
                "--out",
                str(tmp_path / "report"),
            ]
        )
        == 2
    )
    config.write_text('{"window":{"start":"2026-10-16","end":"2026-10-15"}}')
    with pytest.raises(ValueError):
        load_config(config)


def test_multiprocessing_same_result(tmp_path, cfg):
    from triadcheck import code

    entries = []
    for name in ("one", "two", "three"):
        root = tmp_path / name / "uno"
        root.mkdir(parents=True)
        (root / "agent.py").write_text(
            "def score(cards, scores):\n    result = []\n    for card in cards:\n        if scores.get(card, 0) > 0:\n            result.append((scores[card], card))\n    return sorted(result, reverse=True)\n"
        )
        entries.append(Entry(name, "uno", root))
    one, two = Report(), Report()
    code.run(entries, cfg, one, [])
    code.run(entries, merge(cfg, {"code": {"workers": 2}}), two, [])
    assert one.pairs == two.pairs
