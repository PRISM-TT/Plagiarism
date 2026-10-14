import json
import pickle
import socket
import struct
import sys

import numpy as np
import pytest

from triadcheck import adapters, code, scan, weights
from triadcheck.cli import main
from triadcheck.core import Entry, Report, merge


def test_constraints_dtype_cap_alpha_targets(factors, make_adapter, cfg):
    entry = make_adapter("one", factors, alpha=64)
    cfg = merge(
        cfg,
        {
            "adapter": {
                "max_bytes": 1,
                "dtype": "float16",
                "target_modules": ["v_proj"],
                "lora_alpha_max": 32,
            }
        },
    )
    report = Report()
    adapters.validate(entry, cfg, report)
    text = json.dumps(report.findings)
    assert (
        "byte cap" in text
        and "dtype mismatch" in text
        and "outside configured bounds" in text
        and "outside allowed set" in text
    )


def test_bf16_without_torch_decodes_exactly(tmp_path, cfg, monkeypatch):
    path = tmp_path / "weights.safetensors"
    header = json.dumps(
        {"policy": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    expected = np.array([1.0, -2.5], dtype="<f4")
    raw = (expected.view("<u4") >> 16).astype("<u2").tobytes()
    path.write_bytes(struct.pack("<Q", len(header)) + header + raw)
    monkeypatch.setitem(sys.modules, "torch", None)
    report = Report()
    entry = Entry("one", "uno", tmp_path)
    weights.inspect(entry, path, cfg, report)
    assert not any("incomplete" in finding["message"] for finding in report.findings)
    from triadcheck.tensors import open_tensors

    with open_tensors(path) as (_, read):
        np.testing.assert_array_equal(read("policy"), expected)


def test_multiline_prompt_evidence(cfg):
    text = 'PROMPT = """Choose a legal move carefully.\nInspect king safety and all forcing threats.\nReturn one move as JSON."""\n'
    source = code.make_source("one", "chess", "harness.py", text, cfg)
    assert (1, 3) in [span for spans in source.strings.values() for span in spans]


def test_offline_run_no_network_calls(tmp_path, make_adapter, factors, cfg, monkeypatch):
    entry = make_adapter("one", factors)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))

    def forbidden(*args, **kwargs):
        raise AssertionError("Network call attempted")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    assert (
        main(
            [
                "run",
                "--submissions",
                str(entry.root.parents[1]),
                "--config",
                str(config),
                "--out",
                str(tmp_path / "report"),
            ]
        )
        == 0
    )
    payload = json.loads((tmp_path / "report/findings.json").read_text())
    assert not any("Network call attempted" in str(f) for f in payload["findings"])


def test_network_review_and_models_fallback(tmp_path, cfg):
    root = tmp_path / "chess"
    root.mkdir()
    (root / "agent.py").write_text(
        "import transformers\nimport socket\nmodel=transformers.from_pretrained('extra')\nmove=random.choice(list(board.legal_moves))\n"
    )
    (root / "extra.gguf").write_bytes(b"GGUF")
    report = Report()
    scan.run([Entry("one", "chess", root)], cfg, report)
    text = json.dumps(report.findings)
    assert (
        "Learned-model library" in text
        and "Model-loading" in text
        and "weight artifact outside" in text
        and "move fallback" in text
    )


def test_zero_adapter_copy_detected(make_adapter, factors, cfg):
    zeros = {k: np.zeros_like(v) for k, v in factors.items()}
    report = Report()
    adapters.run([make_adapter("one", zeros), make_adapter("two", zeros)], cfg, report)
    assert report.pairs[0]["score"] == 1
    assert report.pairs[0]["mean"] is None
    assert report.pairs[0]["identical_file"]


def test_npz_object_refused(tmp_path, cfg):
    path = tmp_path / "objects.npz"
    np.savez(path, policy=np.array([{"arbitrary": "object"}], dtype=object))
    report = Report()
    weights.inspect(Entry("one", "uno", tmp_path), path, cfg, report)
    assert "allow_pickle=False" in json.dumps(report.findings)


@pytest.mark.parametrize("protocol", [3, 4, 5])
def test_numeric_pickle_tensors_and_fortran(tmp_path, cfg, protocol):
    from triadcheck.numeric_pickle import load_numeric

    tensor = np.arange(120, dtype=np.float32).reshape(10, 12)
    path = tmp_path / "weights.pkl"
    path.write_bytes(
        pickle.dumps(
            {"state": {"policy": tensor, "fortran": np.asfortranarray(tensor)}}, protocol=protocol
        )
    )
    result = load_numeric(path, 1_000_000)
    np.testing.assert_array_equal(result["state.policy"], tensor)
    np.testing.assert_array_equal(result["state.fortran"], tensor)
    report = Report()
    weights.inspect(Entry("one", "uno", tmp_path), path, cfg, report)
    assert not any("incomplete" in f["message"] for f in report.findings)


def test_pickle_object_arrays_and_cycles_refused(tmp_path):
    from triadcheck.numeric_pickle import load_numeric

    path = tmp_path / "objects.pkl"
    path.write_bytes(pickle.dumps(np.array([{"x": 1}], dtype=object)))
    with pytest.raises(ValueError):
        load_numeric(path, 1_000_000)
    cycle = {}
    cycle["again"] = cycle
    path.write_bytes(pickle.dumps(cycle))
    with pytest.raises(ValueError, match="Cyclic"):
        load_numeric(path, 1_000_000)
