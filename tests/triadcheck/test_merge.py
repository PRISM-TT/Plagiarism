import io
import json
import socket
import sqlite3
import tarfile
import zipfile

import numpy as np
import pytest

from triadcheck import intake, references, weights
from triadcheck._reference.database import Database
from triadcheck.cli import main
from triadcheck.core import Entry, Report, merge


def tar_bytes(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, payload in members:
            if isinstance(payload, tarfile.TarInfo):
                archive.addfile(payload)
            else:
                item = tarfile.TarInfo(name)
                item.size = len(payload)
                archive.addfile(item, io.BytesIO(payload))
    return stream.getvalue()


def docker_bytes(layers):
    config = json.dumps({"config": {"WorkingDir": "/app"}}).encode()
    names = [f"layer{i}/layer.tar" for i in range(len(layers))]
    manifest = json.dumps([{"Config": "config.json", "Layers": names}]).encode()
    return tar_bytes(
        [("manifest.json", manifest), ("config.json", config), *zip(names, layers, strict=False)]
    )


def npy_bytes(values):
    stream = io.BytesIO()
    np.save(stream, values, allow_pickle=False)
    return stream.getvalue()


def private_db(path, file, game="uno", source="known", category="local_reference"):
    db = Database(path, write=True)
    try:
        db.add(
            references.fingerprints(file, file.name, True),
            {
                "id": source,
                "game": game,
                "label": "Known reference",
                "category": category,
                "url": "https://example.invalid/reference",
                "license": "unknown",
            },
        )
    finally:
        db.close()
    return path


def test_bundled_corpus_readonly_and_finite():
    before = references._file_hash(references.DEFAULT_DB)
    db = Database(references.DEFAULT_DB)
    try:
        assert db.conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert db.stats()["sources"] >= 237
        assert db.llm_coverage()["full_tensor_artifacts"] == 8
        assert db.llm_coverage()["sampled_tensor_artifacts"] == 178
        with pytest.raises(sqlite3.OperationalError):
            db.conn.execute("DELETE FROM sources")
    finally:
        db.close()
    assert references._file_hash(references.DEFAULT_DB) == before


def test_public_tensor_repacking_and_scaled_noise(tmp_path, cfg):
    rng = np.random.default_rng(204)
    original = rng.normal(size=(64, 64)).astype("float32")
    known = tmp_path / "known.npz"
    np.savez(known, policy=original)
    db = private_db(tmp_path / "private.sqlite3", known)
    root = tmp_path / "team" / "uno"
    root.mkdir(parents=True)
    np.savez(root / "renamed.npz", different=original)
    report = Report()
    references.run([Entry("team", "uno", root)], cfg, report, db_path=db)
    assert any(row["method"] == "same_tensor_values" for row in report.reference_matches)
    # Preserve tensor name for deterministic sample correspondence.
    (root / "renamed.npz").unlink()
    np.savez(
        root / "noise.npz",
        policy=(original * 2 + rng.normal(size=original.shape) * 0.002).astype("float32"),
    )
    report = Report()
    references.run([Entry("team", "uno", root)], cfg, report, db_path=db)
    sample = next(
        row for row in report.reference_matches if row["method"] == "sampled_weight_similarity"
    )
    assert sample["severity"] == "review"
    assert sample["evidence"]["relative_l2_after_scale"] < 0.01
    assert sample["evidence"]["best_scale"] == pytest.approx(0.5, abs=0.001)
    assert (
        "remaining"
        in next(
            f["proves"] for f in report.findings if "sampled_weight_similarity" in f["message"]
        ).lower()
    )


def test_corpus_exclusion_and_foss_scope(tmp_path, cfg):
    file = tmp_path / "policy.npy"
    np.save(file, np.random.default_rng(1).normal(size=(64, 64)).astype("float32"))
    db = private_db(tmp_path / "private.sqlite3", file)
    for settings in ({"exclude_sources": ["known"]}, {"foss_only": True}):
        report = Report()
        references.run(
            [Entry("team", "uno", tmp_path)],
            merge(cfg, {"references": settings}),
            report,
            db_path=db,
        )
        assert not report.reference_matches


def test_public_lora_samples_not_used_as_delta(factors, make_adapter, tmp_path, cfg):
    known = make_adapter("known", factors)
    file = known.root / "assets/adapter/adapter_model.safetensors"
    db = private_db(tmp_path / "private.sqlite3", file, game="llm")
    changed = {key: tensor.copy() for key, tensor in factors.items()}
    # Prefix-preserving change would match the old sampled factor method.
    for tensor in changed.values():
        tensor.reshape(-1)[600:] *= 1.5
    entry = make_adapter("changed", changed)
    report = Report()
    references.run([entry], cfg, report, db_path=db)
    assert not any(
        row["method"]
        in {"sampled_weight_similarity", "sampled_llm_tensor_overlap", "sampled_lora_rank_overlap"}
        for row in report.reference_matches
    )
    assert any(
        "LoRA factor samples" in limitation
        for limitation in report.metadata["references"]["limitations"]
    )


def test_local_reference_gauge_invariant(factors, make_adapter, cfg):
    rng = np.random.default_rng(9)
    gauge = np.eye(31) + 0.02 * rng.normal(size=(31, 31))
    rotated = {
        key: (gauge @ value if "lora_A" in key else value @ np.linalg.inv(gauge)).astype("float32")
        for key, value in factors.items()
    }
    known, entry = make_adapter("known", factors), make_adapter("team", rotated)
    report = Report(teams={"team": {"validation": "not scanned"}})
    references.run(
        [entry], merge(cfg, {"references": {"enabled": False}}), report, local_entries=[known]
    )
    row = report.reference_matches[0]
    assert row["method"] == "gauge_invariant_local_adapter"
    assert row["score"] == pytest.approx(1.0)
    assert set(report.teams) == {"team"}


def test_batch_zip_adapters_and_bad_archive_isolated(tmp_path, make_adapter, factors, cfg):
    entries = [make_adapter(team, factors) for team in ("one", "two")]
    root = tmp_path / "captures"
    for entry in entries:
        target = root / entry.team
        target.mkdir(parents=True)
        with zipfile.ZipFile(target / "chess.zip", "w") as archive:
            for file in entry.root.rglob("*"):
                if file.is_file():
                    archive.write(file, "wrapped/" + file.relative_to(entry.root).as_posix())
    (root / "bad").mkdir()
    with zipfile.ZipFile(root / "bad/chess.zip", "w") as archive:
        archive.writestr("../escape.py", "BAD")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    out = tmp_path / "report"
    assert (
        main(["run", "--submissions", str(root), "--config", str(config), "--out", str(out)]) == 0
    )
    payload = json.loads((out / "findings.json").read_text())
    assert next(pair for pair in payload["pairs"] if pair["kind"] == "adapter")[
        "mean"
    ] == pytest.approx(1.0)
    assert any(f["team"] == "bad" and f["module"] == "intake" for f in payload["findings"])
    assert any("provenance incomplete" in f["message"] for f in payload["findings"])
    assert not (tmp_path / "escape.py").exists()


@pytest.mark.parametrize(
    "name", ["../outside.py", "/absolute.py", "C:/absolute.py", "folder\\evil.py", "NUL.txt"]
)
def test_zip_capture_paths_rejected(tmp_path, cfg, name):
    file = tmp_path / "capture.zip"
    with zipfile.ZipFile(file, "w") as archive:
        info = zipfile.ZipInfo("safe.py")
        info.filename = name  # Preserve hostile raw names instead of ZipInfo's OS normalization.
        archive.writestr(info, "bad")
    with pytest.raises(ValueError):
        intake.capture(file, tmp_path / "captured", cfg)


def test_zip_duplicate_case_and_resource_limits(tmp_path, cfg):
    file = tmp_path / "capture.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("Agent.py", "first")
        archive.writestr("agent.py", "second")
    with pytest.raises(ValueError, match="Duplicate"):
        intake.capture(file, tmp_path / "case", cfg)
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("data.bin", bytes(100))
    with pytest.raises(ValueError, match="limit"):
        intake.capture(file, tmp_path / "size", merge(cfg, {"intake": {"max_file_bytes": 16}}))


def test_source_tar_links_rejected(tmp_path, cfg):
    file = tmp_path / "source.tar"
    link = tarfile.TarInfo("outside")
    link.type = tarfile.SYMTYPE
    link.linkname = "C:/Users/secret"
    file.write_bytes(tar_bytes([("outside", link)]))
    with pytest.raises(ValueError, match="links"):
        intake.capture(file, tmp_path / "captured", cfg)


def test_docker_final_layers_replacement_whiteout_and_dir_shadow(tmp_path, cfg):
    original = npy_bytes(np.full((16, 16), 1.0, dtype="float32"))
    fresh = npy_bytes(np.full((16, 16), 3.0, dtype="float32"))
    lower = tar_bytes(
        [
            ("app/models/policy.npy", original),
            ("app/remove.npy", original),
            ("app/tree/old.npy", original),
        ]
    )
    upper = tar_bytes(
        [
            ("app/.wh.remove.npy", b""),
            ("app/models/.wh..wh..opq", b""),
            ("app/models/policy.npy", fresh),
            ("app/tree", b"shadowed"),
        ]
    )
    file = tmp_path / "image.tar"
    file.write_bytes(docker_bytes([lower, upper]))
    root, _, info = intake.capture(file, tmp_path / "captured", cfg)
    assert info["kind"] == "saved_image"
    assert not (root / "remove.npy").exists()
    assert not (root / "tree/old.npy").exists()
    np.testing.assert_array_equal(
        np.load(root / "models/policy.npy"), np.full((16, 16), 3.0, dtype="float32")
    )


def test_single_check_private_db_json_no_network(tmp_path, cfg, monkeypatch, capsys):
    file = tmp_path / "policy.npy"
    np.save(file, np.random.default_rng(3).normal(size=(32, 32)).astype("float32"))
    db = private_db(tmp_path / "private.sqlite3", file)

    def forbidden(*args, **kwargs):
        raise AssertionError("Network attempted")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    out = tmp_path / "report"
    assert (
        main(["check", str(file), "--game", "uno", "--db", str(db), "--out", str(out), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["plagiarism_verdict"] is None
    assert any(row["method"] == "exact_bytes" for row in payload["reference_matches"])
    assert {path.name for path in out.iterdir()} == {
        "summary.md",
        "report.html",
        "findings.json",
        "pairs.csv",
    }


def test_index_immutable_and_bundled_database_protected(tmp_path, capsys):
    file = tmp_path / "weights.npy"
    np.save(file, np.arange(256, dtype="float32").reshape(16, 16))
    args = [
        "index",
        str(file),
        "--game",
        "uno",
        "--id",
        "capture-v1",
        "--label",
        "Capture",
        "--db",
        str(tmp_path / "private.sqlite3"),
    ]
    assert main(args) == 0
    assert main(args) == 2
    assert main(args[:-1] + [str(references.DEFAULT_DB)]) == 2


def test_hdf5_full_tensor_and_external_links(tmp_path, cfg):
    h5py = pytest.importorskip("h5py")
    tensor = np.random.default_rng(4).normal(size=(32, 32)).astype("float32")
    file = tmp_path / "weights.h5"
    with h5py.File(file, "w") as store:
        store.create_dataset("policy", data=tensor)
    with weights.read_weights(file, cfg) as (keys, read):
        np.testing.assert_array_equal(read(keys[0]), tensor)
    external = tmp_path / "external.h5"
    with h5py.File(external, "w") as store:
        store["external"] = h5py.ExternalLink(str(file), "/policy")
    with pytest.raises(ValueError, match="links"):
        with weights.read_weights(external, cfg):
            pass


def test_onnx_initializer_and_external_storage(tmp_path, cfg):
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper

    array = np.random.default_rng(5).normal(size=(16, 16)).astype("float32")
    tensor = numpy_helper.from_array(array, name="policy")
    model = helper.make_model(helper.make_graph([], "weights", [], [], initializer=[tensor]))
    file = tmp_path / "weights.onnx"
    onnx.save_model(model, file)
    with weights.read_weights(file, cfg) as (keys, read):
        np.testing.assert_array_equal(read(keys[0]), array)
    tensor.data_location = onnx.TensorProto.EXTERNAL
    tensor.external_data.add(key="location", value="../secret")
    tensor.ClearField("raw_data")
    model = helper.make_model(helper.make_graph([], "weights", [], [], initializer=[tensor]))
    file.write_bytes(model.SerializeToString())
    with pytest.raises(ValueError, match="external"):
        with weights.read_weights(file, cfg):
            pass


def test_flax_msgpack_numeric_extension(tmp_path, cfg):
    msgpack = pytest.importorskip("msgpack")
    array = np.random.default_rng(6).normal(size=(16, 16)).astype("float32")
    body = msgpack.packb((array.shape, array.dtype.str, array.tobytes()), use_bin_type=True)
    file = tmp_path / "weights.msgpack"
    file.write_bytes(msgpack.packb({"policy": msgpack.ExtType(1, body)}, use_bin_type=True))
    with weights.read_weights(file, cfg) as (keys, read):
        np.testing.assert_array_equal(read(keys[0]), array)


def test_json_policy_npy_and_nonfinite(tmp_path, cfg):
    file = tmp_path / "policy.json"
    file.write_text(json.dumps({"weights": [1.0, 2.0, 3.0], "features": ["a", "b", "c"]}))
    with weights.read_weights(file, cfg) as (keys, read):
        np.testing.assert_array_equal(read(keys[0]), [1.0, 2.0, 3.0])
    file.write_text('{"weights":[NaN],"features":["a"]}')
    with pytest.raises(ValueError):
        with weights.read_weights(file, cfg):
            pass


def test_single_file_does_not_scan_neighbor(tmp_path, cfg):
    known = tmp_path / "policy.npy"
    np.save(known, np.random.default_rng(12).normal(size=(32, 32)).astype("float32"))
    db = private_db(tmp_path / "private.sqlite3", known)
    neighbor = tmp_path / "other.npy"
    np.save(neighbor, np.zeros((16, 16), dtype="float32"))
    out = tmp_path / "report"
    assert main(["check", str(neighbor), "--game", "uno", "--db", str(db), "--out", str(out)]) == 0
    payload = json.loads((out / "findings.json").read_text())
    assert not payload["reference_matches"]
    inventories = [
        finding for finding in payload["findings"] if finding["message"] == "Weight inventory"
    ]
    assert [finding["evidence"]["file"] for finding in inventories] == ["other.npy"]


def test_direct_renamed_npz_zip_preserves_weight_scope(tmp_path, cfg):
    known = tmp_path / "policy.npz"
    np.savez(known, policy=np.random.default_rng(13).normal(size=(32, 32)).astype("float32"))
    db = private_db(tmp_path / "private.sqlite3", known)
    renamed = tmp_path / "renamed.zip"
    renamed.write_bytes(known.read_bytes())
    out = tmp_path / "report"
    assert main(["check", str(renamed), "--game", "uno", "--db", str(db), "--out", str(out)]) == 0
    payload = json.loads((out / "findings.json").read_text())
    assert payload["metadata"]["captures"][0]["kind"] == "single_file"
    assert any(row["method"] == "exact_bytes" for row in payload["reference_matches"])


def test_updated_rank_range_and_null_adapter(factors, make_adapter, cfg):
    from triadcheck import adapters

    range_cfg = merge(cfg, {"adapter": {"rank": None, "min_rank": 1, "max_rank": 32}})
    for rank in (1, 32):
        rng = np.random.default_rng(rank)
        arrays = {
            "m.q_proj.lora_A.weight": rng.normal(size=(rank, 64)).astype("float32"),
            "m.q_proj.lora_B.weight": rng.normal(size=(64, rank)).astype("float32"),
        }
        entry = make_adapter(f"rank{rank}", arrays, rank=rank, alpha=rank)
        report = Report()
        assert adapters.validate(entry, range_cfg, report) is not None
        assert report.teams[entry.team]["validation"] == "passed"
    entry = make_adapter("null", factors)
    manifest = json.loads((entry.root / "submission.json").read_text())
    manifest["adapter"] = None
    (entry.root / "submission.json").write_text(json.dumps(manifest))
    for file in (entry.root / "assets/adapter").iterdir():
        file.unlink()
    report = Report()
    assert adapters.validate(entry, range_cfg, report) is None
    assert report.teams[entry.team]["validation"] == "no adapter"


def test_model_path_objects_and_hidden_git_weight(tmp_path, cfg):
    root = tmp_path / "team"
    root.mkdir()
    tensor = np.random.default_rng(70).normal(size=(16, 16)).astype("float32")
    known = tmp_path / "known.npy"
    np.save(known, tensor)
    db = private_db(tmp_path / "private.sqlite3", known)
    (root / ".git").mkdir()
    np.save(root / ".git/hidden.npy", tensor)
    (root / "submission.json").write_text(
        json.dumps({"models": [{"path": ".git/hidden.npy", "format": "numpy"}]})
    )
    report = Report()
    references.run([Entry("team", "uno", root)], cfg, report, db_path=db)
    assert any(
        row["file"] == ".git/hidden.npy" and row["method"] == "exact_bytes"
        for row in report.reference_matches
    )


def test_raw_checkpoint_storage_without_torch_loading(tmp_path, cfg):
    raw = np.random.default_rng(71).normal(size=512).astype("float32").tobytes()
    entries = []
    for name in ("one", "two"):
        root = tmp_path / name / "uno"
        root.mkdir(parents=True)
        with zipfile.ZipFile(root / "weights.pt", "w") as archive:
            archive.writestr("archive/data.pkl", ("never unpickle " + name).encode())
            archive.writestr("archive/data/0", raw)
        entries.append(Entry(name, "uno", root))
    report = Report()
    weights.run(entries, cfg, report)
    assert report.pairs[0]["same_raw_storage"]
    assert report.pairs[0]["score"] == 1
    assert any("no unpickling" in str(finding["evidence"]) for finding in report.findings)
