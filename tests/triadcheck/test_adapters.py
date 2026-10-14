import json

import numpy as np
import pytest

from triadcheck import adapters
from triadcheck.core import Report
from triadcheck.tensors import spectrum


def adapter(entry, cfg):
    report = Report()
    result = adapters.validate(entry, cfg, report)
    assert result is not None, report.findings
    return result, report


@pytest.mark.parametrize("variant", ["exact", "alpha", "gauge", "permutation", "noise", "rslora"])
def test_gauge_invariant_copies(variant, factors, make_adapter, cfg):
    rng = np.random.default_rng(19)
    changed = {k: v.copy() for k, v in factors.items()}
    alpha, extra = 31, {}
    if variant == "alpha":
        alpha = 93
    elif variant == "rslora":
        extra = {"use_rslora": True}
    elif variant == "gauge":
        g = rng.normal(size=(31, 31)) * 0.05 + np.eye(31)
        for k in changed:
            changed[k] = (
                g @ factors[k] if ".lora_A." in k else factors[k] @ np.linalg.inv(g)
            ).astype("float32")
    elif variant == "permutation":
        permutation = rng.permutation(31)
        for k in changed:
            changed[k] = (
                factors[k][permutation, :] if ".lora_A." in k else factors[k][:, permutation]
            )
    elif variant == "noise":
        changed = {
            k: (v + rng.normal(size=v.shape) * 0.01).astype("float32") for k, v in factors.items()
        }
    left, _ = adapter(make_adapter("one", factors), cfg)
    right, _ = adapter(make_adapter("two", changed, alpha=alpha, extra=extra), cfg)
    pair = adapters.compare(left, right, cfg)
    assert pair["mean"] > 0.95
    assert all(layer["cosine"] > 0.95 for layer in pair["layers"])
    if variant != "noise":
        assert pair["mean"] == pytest.approx(1.0, abs=1e-6)
    if variant == "exact":
        assert pair["identical_file"]
        assert len(pair["identical_tensor_hashes"]) == 6
    if variant == "alpha":
        assert pair["layers"][0]["norm2"] / pair["layers"][0]["norm1"] == pytest.approx(3.0)


def test_unrelated_and_null(factors, make_adapter, cfg):
    rng = np.random.default_rng(81)
    unrelated = {k: rng.normal(size=v.shape).astype("float32") for k, v in factors.items()}
    one, two = make_adapter("one", factors), make_adapter("two", unrelated)
    report = Report()
    adapters.run([one, two], cfg, report)
    pair = report.pairs[0]
    assert abs(pair["mean"]) < 0.1
    assert pair["severity"] == "info"
    assert pair["background"]["count"] == 1
    assert pair["background"]["z_score"] is None


@pytest.mark.parametrize("declared", [31, 64])
def test_bad_rank(declared, make_adapter, cfg):
    rng = np.random.default_rng(1)
    tensors = {
        "m.q_proj.lora_A.weight": rng.normal(size=(64, 96)).astype("float32"),
        "m.q_proj.lora_B.weight": rng.normal(size=(96, 64)).astype("float32"),
    }
    report = Report()
    entry = make_adapter("bad", tensors, rank=declared)
    adapters.validate(entry, cfg, report)
    messages = [f["message"] for f in report.findings]
    assert any(
        "shape violation" in m if declared == 31 else "Declared rank violates" in m
        for m in messages
    )
    assert report.teams["bad"]["validation"] != "passed"


def test_lfs_and_broken_container(factors, make_adapter, cfg):
    for name, content in (
        ("lfs", b"version https://git-lfs.github.com/spec/v1\noid sha256:123\nsize 456\n"),
        ("broken", b"broken"),
    ):
        entry = make_adapter(name, factors)
        (entry.root / "assets/adapter/adapter_model.safetensors").write_bytes(content)
        report = Report()
        assert adapters.validate(entry, cfg, report) is None
        assert any(f["message"] == "Analysis incomplete" for f in report.findings)
        if name == "lfs":
            assert "Incomplete submission" in report.findings[0]["evidence"]["error"]


def test_nonfinite_unknown_model_and_unpaired(factors, make_adapter, cfg):
    changed = {k: v.copy() for k, v in factors.items()}
    changed[next(iter(changed))][0, 0] = np.nan
    changed.pop(next(k for k in changed if ".lora_B." in k))
    entry = make_adapter("bad", changed, extra={"base_model_name_or_path": "unknown"})
    report = Report()
    assert adapters.validate(entry, cfg, report) is None
    text = json.dumps(report.findings)
    assert "Nonfinite tensor" in text
    assert "Unpaired" in text
    assert "Unknown or ambiguous base" in text


def test_subset_and_truncated(factors, make_adapter, cfg):
    left, _ = adapter(make_adapter("one", factors), cfg)
    subset = {k: v for k, v in factors.items() if ".layers.0." in k}
    right, _ = adapter(make_adapter("two", subset), cfg)
    pair = adapters.compare(left, right, cfg)
    assert pair["mean"] == pytest.approx(1.0)
    assert pair["coverage1"] == 3 and pair["coverage2"] == 1
    # Best rank-15 approximation, represented in balanced LoRA factors.
    truncated = {}
    for layer in left.layers:
        ka, kb = left.layers[layer]
        u, s, vh = np.linalg.svd(
            factors[kb].astype("float64") @ factors[ka].astype("float64"), full_matrices=False
        )
        truncated[ka] = (np.sqrt(s[:15])[:, None] * vh[:15]).astype("float32")
        truncated[kb] = (u[:, :15] * np.sqrt(s[:15])).astype("float32")
    right, report = adapter(make_adapter("three", truncated, rank=15, alpha=15), cfg)
    pair = adapters.compare(left, right, cfg)
    assert pair["mean"] > 0.80
    assert any("Weak signal" in f["message"] for f in report.findings)


def test_core_spectrum_matches_dense():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(5, 12)), rng.normal(size=(13, 5))
    rank, singular = spectrum(a, b)
    assert rank == 5
    np.testing.assert_allclose(singular, np.linalg.svd(b @ a, compute_uv=False)[:5], rtol=1e-10)


def test_unsupported_semantics_skip_comparison(factors, make_adapter, cfg):
    entry = make_adapter("bad", factors, extra={"rank_pattern": {"m": 2}})
    report = Report()
    assert adapters.validate(entry, cfg, report) is None
    assert any("comparison skipped" in f["message"] for f in report.findings)


def test_adapter_names_must_pair(factors, make_adapter, cfg):
    mismatched = {
        key.replace(".lora_A.weight", ".lora_A.first.weight").replace(
            ".lora_B.weight", ".lora_B.second.weight"
        ): value
        for key, value in factors.items()
    }
    entry = make_adapter("bad", mismatched)
    report = Report()
    assert adapters.validate(entry, cfg, report) is None
    assert any("adapter-name mismatch" in f["message"] for f in report.findings)
