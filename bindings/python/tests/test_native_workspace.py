"""Native publication survives conflicts and producer death."""

import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import time

import pytest
from nirs4all_core import native_workspace, run_multimodal
from test_native_multimodal import ragged_fixture

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI") or not os.environ.get("N4M_LIBRARY_PATH"),
    reason="native CLI and Methods required",
)


def test_native_workspace_history(tmp_path):
    root = tmp_path / "local project"
    native_workspace(root, "create", project_id="test")
    data, policies, pipeline, *_ = ragged_fixture()
    fields = {"pipeline": pipeline, "source_policies": policies}
    native_workspace(root, "save_recipe", recipe_id="one", **fields)
    run_id = "run:first"
    model = run_multimodal(data, pipeline, policies, run_id=run_id)
    path = model.export(tmp_path / "first")
    request = {"recipe_id": "one", "artifact": str(path), "run_id": run_id}
    with pytest.raises(RuntimeError, match="read_only"):
        native_workspace(root, "append", read_only=True, **request)
    assert native_workspace(root, "append", **request)["revision"] == 2
    original = native_workspace(root, "query", run_id=run_id)["result"]
    with pytest.raises(RuntimeError, match="run_identity_mismatch"):
        native_workspace(root, "append", **(request | {"run_id": "wrong"}))
    altered = model.to_dict()
    altered["target_models"][0]["model"]["training_outcome"]["score_set"]["reports"][0][
        "metrics"
    ]["rmse"] += 1
    bad = tmp_path / "bad"
    bad.write_text(json.dumps(altered))
    with pytest.raises(RuntimeError, match="invalid_artifact"):
        native_workspace(root, "append", **(request | {"artifact": str(bad)}))
    native_workspace(root, "save_recipe", recipe_id="two", **fields)
    with pytest.raises(RuntimeError, match="identity_conflict"):
        native_workspace(root, "append", **(request | {"recipe_id": "two"}))
    assert native_workspace(root, "append", **request)["revision"] == 2
    assert native_workspace(root, "query", run_id=run_id)["result"] == original
    view = native_workspace(root, "list")
    assert view["revision"] == 3 and len(view["result"]["runs"]) == 1
    entry = view["result"]["runs"][0]
    (root / "objects" / entry["sha256"]).write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="object_integrity"):
        native_workspace(root, "query", run_id=run_id)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process group interruption")
def test_interrupted_publication(tmp_path):
    root = tmp_path / "project"
    native_workspace(root, "create", project_id="test")
    data, policies, pipeline, *_ = ragged_fixture()
    native_workspace(
        root,
        "save_recipe",
        recipe_id="one",
        pipeline=pipeline,
        source_policies=policies,
    )
    for name in ("previous", "pending"):
        run_multimodal(data, pipeline, policies, run_id=name).export(tmp_path / name)
    native_workspace(
        root,
        "append",
        recipe_id="one",
        run_id="previous",
        artifact=str(tmp_path / "previous"),
    )
    before = native_workspace(root, "query", run_id="previous")
    artifact = tmp_path / "pending"
    request = {"recipe_id": "one", "artifact": str(artifact), "run_id": "pending"}
    inp = tmp_path / "request.json"
    inp.write_text(
        json.dumps(
            {
                "schema": "nirs4all.native-workspace.v1",
                "operation": dict(name="append", **request),
            }
        )
    )
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    # Block the catalog commit but allow reads and immutable object publication.
    with sqlite3.connect(root / "catalog.sqlite") as db:
        db.execute("BEGIN IMMEDIATE")
        child = subprocess.Popen(
            [
                os.environ["NIRS4ALL_CORE_CLI"],
                "workspace",
                "--workspace",
                root,
                "--input",
                inp,
            ],
            start_new_session=True,
            env=dict(os.environ, TMPDIR=str(tmp_path)),
        )
        try:
            deadline = time.monotonic() + 60
            while not (root / "objects" / digest).exists():
                assert child.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            assert child.poll() is None
        finally:
            if child.poll() is None and os.getpgid(child.pid) == child.pid:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    db.close()
    assert native_workspace(root, "query", run_id="previous") == before
    with pytest.raises(RuntimeError, match="unknown_entry"):
        native_workspace(root, "query", run_id="pending")
    assert native_workspace(root, "append", **request)["revision"] == 3
