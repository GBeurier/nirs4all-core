"""Private SDK Store v5 retention, with no executable state decoding on copy."""

import hashlib
import json
import shutil
import sqlite3
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace as workspace


def create_store(root):
    sdk = pytest.importorskip("nirs4all")
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    x = np.random.default_rng(42).normal(size=(30, 7))
    with sdk.run(
        [KFold(3), Ridge()],
        {"X": x, "y": x[:, 0] + x[:, 2]},
        engine="dag-ml",
        workspace_path=str(root),
        project="control",
        save_charts=False,
        save_artifacts=True,
        verbose=0,
    ):
        pass
    with WorkspaceStore(root) as store:
        failed = store.begin_run("incomplete", {}, [])
        store.fail_run(failed, "private diagnostic")
        [project] = store.list_projects().to_dicts()
    return project["project_id"], failed


def sidecars(root):
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.parent != root
    }


def copy_store(source, target):
    return workspace(target, "copy_sdk_v5", project_id="pilot", source=str(source))


def test_closed_store_round_trip(tmp_path):
    source = tmp_path / "source"
    project, failed = create_store(source)
    import joblib

    before = sidecars(source)
    original = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    native = tmp_path / "native"
    backup = tmp_path / "backup"
    restored = tmp_path / "restored"
    with patch.object(joblib, "load", side_effect=AssertionError("unexpected decode")):
        receipt = copy_store(source, native)
        listing = workspace(native, "list", read_only=True)
        assert listing["revision"] == receipt["revision"]
        assert listing["result"]["runs"] == []
        assert "private diagnostic" not in json.dumps(listing)
        assert str(source) not in json.dumps(listing)
        attempts = {r["sdk_run_id"]: r for r in listing["result"]["sdk_attempts"]}
        assert attempts.pop(failed)["status"] == "failed"
        [run] = attempts.values()
        assert run["status"] == "completed" and run["sdk_project_id"] == project
        [chain] = run["chains"]
        [external] = listing["result"]["unavailable"]
        assert external["artifact_id"] == chain["artifact_id"]
        assert external["state"]["codec"] == "joblib"
        assert external["missing"][0]["lock_sha256"] is None
        assert chain["retention"] == "full_training_refit"
        verified = workspace(
            native, "verify_sdk_v5", source=str(source), read_only=True
        )
        assert verified["result"] == listing["result"]["sdk_store"]
        assert verified["revision"] == receipt["revision"]
        assert sidecars(source) == before
        assert {
            p.name: p.read_bytes() for p in source.iterdir() if p.is_file()
        } == original
        with pytest.raises(RuntimeError, match="cannot reserve"):
            copy_store(source, native)
        source.rename(tmp_path / "offline")
        workspace(native, "backup", destination=str(backup), read_only=True)
        shutil.rmtree(native)
        assert workspace(backup, "list") == listing
        with pytest.raises(RuntimeError, match="unavailable_controller"):
            workspace(
                backup,
                "predict",
                artifact_id=external["artifact_id"],
                prediction_id="cold",
                dataset={},
            )
        workspace(backup, "restore_sdk_v5", destination=str(restored), read_only=True)
        assert sidecars(restored) == before
        workspace(backup, "verify_sdk_v5", source=str(restored), read_only=True)
        with pytest.raises(RuntimeError, match="cannot reserve"):
            workspace(backup, "restore_sdk_v5", destination=str(restored))

    import nirs4all
    from sklearn.linear_model import Ridge

    data = np.random.default_rng(320).normal(size=(16, 7))
    x = np.random.default_rng(42).normal(size=(30, 7))
    expected = Ridge().fit(x, x[:, 0] + x[:, 2]).predict(data)
    with patch.object(Ridge, "fit", side_effect=AssertionError("unexpected fit")):
        prediction = nirs4all.predict(
            chain_id=chain["chain_id"], workspace_path=str(restored), data=data
        )
    assert prediction.metadata["training_performed"] is False
    assert (
        prediction.metadata["artifact_fingerprint"]
        == "sha256:" + external["state"]["sha256"]
    )
    np.testing.assert_allclose(
        prediction.y_pred.reshape(-1), expected, rtol=2e-6, atol=2e-6
    )


def test_committed_wal_and_opaque_history(tmp_path):
    pytest.importorskip("nirs4all")
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    source = tmp_path / "source"
    with WorkspaceStore(source) as store:
        run = store.begin_run("scored", {}, [])
        pipeline = store.begin_pipeline(run, "p", [], [], "cohort", "data")
        chain = store.save_chain(pipeline, [], -1, "model", "", "score_only", {}, {})
        store.complete_pipeline(pipeline, 0.1, None, "rmse", 1)
        store.complete_run(run, {})
    db = sqlite3.connect(source / "store.sqlite")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute(
            "INSERT INTO runs (run_id,name,status) VALUES ('failed','f','failed')"
        )
        db.commit()
        db.execute("UPDATE runs SET status='completed' WHERE run_id='failed'")
        assert (source / "store.sqlite-wal").stat().st_size
        before = (source / "store.sqlite").read_bytes()
        native = tmp_path / "copy"
        copy_store(source, native)
        workspace(native, "verify_sdk_v5", source=str(source), read_only=True)
        assert before == (source / "store.sqlite").read_bytes()
    finally:
        db.close()

    view = workspace(native, "list")["result"]
    attempts = {r["sdk_run_id"]: r for r in view["sdk_attempts"]}
    assert attempts["failed"]["status"] == "failed"
    assert attempts[run]["chains"] == [
        {"pipeline_id": pipeline, "chain_id": chain, "retention": "score_only"}
    ]
    assert view["unavailable"] == []
    restored = tmp_path / "restore"
    workspace(native, "restore_sdk_v5", destination=str(restored))
    db = sqlite3.connect(restored / "store.sqlite")
    try:
        assert db.execute(
            "SELECT status FROM runs WHERE run_id='failed'"
        ).fetchone() == ("failed",)
    finally:
        db.close()


def test_score_only_predictions_need_exact_declarations(tmp_path):
    pytest.importorskip("nirs4all")
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

    source = tmp_path / "source"
    with WorkspaceStore(source) as store:
        run = store.begin_run("summary", {}, [])
        pipeline = store.begin_pipeline(run, "p", [], [], "cohort", "data")
        chain = store.save_chain(pipeline, [], -1, "model", "", "score_only", {}, {})
        ids = [
            store.save_prediction(
                pipeline,
                chain,
                "cohort",
                "model",
                "model",
                fold,
                "val",
                0.1,
                None,
                None,
                "rmse",
                "regression",
                3,
                5,
                {},
                {},
                None,
                None,
                0,
                0.0,
            )
            for fold in ("fold_0", "fold_1")
        ]
        store.complete_pipeline(pipeline, 0.1, None, "rmse", 2)
        store.complete_run(run, {})
    assert not list(source.rglob("*.parquet"))
    target = tmp_path / "target"

    def capture(declared):
        workspace(
            target,
            "copy_sdk_v5",
            source=str(source),
            project_id="pilot",
            metadata_only_ids=declared,
        )

    with pytest.raises(RuntimeError, match="missing_sdk_arrays"):
        capture([ids[0], ids[0]])
    with pytest.raises(RuntimeError, match="unknown_sdk_prediction"):
        capture([ids[0], "unknown"])
    assert not target.exists()
    capture(ids)
    backup = tmp_path / "backup"
    workspace(target, "backup", destination=str(backup))
    store_metadata = workspace(backup, "list")["result"]["sdk_store"]
    assert store_metadata["declared_metadata_only_ids"] == sorted(ids)
    restored = tmp_path / "restore"
    workspace(backup, "restore_sdk_v5", destination=str(restored))
    with WorkspaceStore.open_readonly(restored) as store:
        for key in ids:
            row = store.get_prediction(key, load_arrays=True)
            assert row["val_score"] == 0.1 and "y_pred" not in row


def test_refuse_unverified_store_without_publication(tmp_path):
    source = tmp_path / "source"
    create_store(source)
    target = tmp_path / "target"
    with pytest.raises(RuntimeError, match="read_only"):
        workspace(
            target, "copy_sdk_v5", read_only=True, source=str(source), project_id="p"
        )
    with pytest.raises(RuntimeError, match="inside_workspace"):
        copy_store(source, source / "nested")
    assert not (source / "nested").exists()
    extra = source / "other"
    extra.write_bytes(b"unrecognized")
    with pytest.raises(RuntimeError, match="unsupported_sdk_member"):
        copy_store(source, target)
    extra.unlink()
    [array] = (source / "arrays").glob("*.parquet")
    saved = array.rename(tmp_path / "saved")
    with pytest.raises(RuntimeError, match="missing_sdk_arrays"):
        copy_store(source, target)
    saved.rename(array)
    [state] = (source / "artifacts").rglob("*.joblib")
    state.write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="sdk_refit_integrity"):
        copy_store(source, target)
    db = sqlite3.connect(source / "store.sqlite")
    db.execute("PRAGMA user_version=6")
    db.close()
    with pytest.raises(RuntimeError, match="unsupported_sdk_version"):
        copy_store(source, target)
    assert not target.exists()


def test_damaged_array_cannot_be_restored_or_backed_up(tmp_path):
    source = tmp_path / "source"
    create_store(source)
    target = tmp_path / "target"
    copy_store(source, target)
    [array] = (source / "arrays").glob("*.parquet")
    (target / "objects" / hashlib.sha256(array.read_bytes()).hexdigest()).write_bytes(
        b"damaged"
    )
    with pytest.raises(RuntimeError, match="object_integrity"):
        workspace(target, "verify_sdk_v5", source=str(source), read_only=True)
    for action in ("restore_sdk_v5", "backup"):
        dest = tmp_path / action
        with pytest.raises(RuntimeError, match="object_integrity"):
            workspace(target, action, destination=str(dest))
        assert not dest.exists()


def test_verify_rejects_divergent_sdk_snapshot(tmp_path):
    source = tmp_path / "source"
    _, failed = create_store(source)
    target = tmp_path / "target"
    copy_store(source, target)

    def verify():
        workspace(target, "verify_sdk_v5", source=str(source), read_only=True)

    [array] = (source / "arrays").glob("*.parquet")
    extra = array.with_suffix(".extra")
    original = array.read_bytes()
    extra.write_bytes(original)
    with pytest.raises(RuntimeError, match="sdk_sidecar_mismatch"):
        verify()
    extra.unlink()
    array.unlink()
    with pytest.raises(RuntimeError, match="sdk_sidecar_mismatch"):
        verify()
    array.write_bytes(original[::-1])
    with pytest.raises(RuntimeError, match="sdk_sidecar_mismatch"):
        verify()
    array.write_bytes(original)
    verify()
    db = sqlite3.connect(source / "store.sqlite")
    try:
        db.execute("UPDATE runs SET name='changed' WHERE run_id=?", (failed,))
        db.commit()
    finally:
        db.close()
    with pytest.raises(RuntimeError, match="sdk_database_mismatch"):
        verify()
