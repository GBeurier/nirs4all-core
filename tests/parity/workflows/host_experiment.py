"""Standalone installed-client check for an SDK project with opaque Python state.

Run with the SDK interpreter, NIRS4ALL_CORE_CLI, RSCRIPT, OCTAVE and
NIRS4ALL_MATLAB configured as for the shared workspace workflow.
"""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nirs4all
import numpy as np
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from workspace import client_environment

HERE = Path(__file__).resolve().parent


def publish(project):
    x = np.random.default_rng(42).standard_normal((29, 7))
    y = x[:, 0] + x[:, 3] ** 2
    native_workspace(project, "create", project_id="opaque")
    with nirs4all.run(
        [KFold(3), StandardScaler(), Ridge()],
        (x, y, {"train": 24}),
        engine="dag-ml",
        workspace_path=project,
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ) as result:
        (dataset,) = result.per_dataset.values()
        (final,) = (
            row
            for row in result.predictions.filter_predictions(partition="test")
            if row["fold_id"] == "final"
        )
        return dataset["run_id"], final["test_score"]


def run(root):
    project = root / "project"
    run_id, test_score = publish(project)
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert catalog["revision"] == 1 and entry["run_id"] == run_id
    assert entry["validation_level"] == "native_results_and_opaque_host_bytes"
    assert entry["host_refit"]["requirement"]["runtime"] == "python"
    query = native_workspace(project, "query", run_id=run_id, read_only=True)
    result = query["result"]
    assert result["manifest"]["host_refit"] == entry["host_refit"]
    (held_out,) = (
        report
        for report in result["score_set"]["reports"]
        if report["partition"] == "test" and report["fold_id"] is None
    )
    assert held_out["row_count"] == 5
    np.testing.assert_allclose(held_out["metrics"]["rmse"], test_score)

    env = client_environment(root)
    rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    assert rscript and octave
    subprocess.run(
        [rscript, "--vanilla", HERE / "host_experiment.R"],
        cwd=root,
        env=env,
        check=True,
    )
    project.rename(root / "offline")
    (root / "snapshot").rename(root / "moved")
    subprocess.run(
        [octave, "-qf", HERE / "host_experiment.m"], cwd=root, env=env, check=True
    )

    # Compare raw JSON to preserve map keys, array shapes and full precision.
    for host in ("r", "octave"):
        for operation, expected in (("list", catalog), ("query", query)):
            path = root / f"{host}-{operation}.json"
            assert json.loads(path.read_bytes()) == expected, (host, operation)
    assert entry["members"]["host_state"]["sha256"] == entry["host_refit"]["sha256"]
    for member, reference in entry["members"].items():
        data = (root / "export" / member).read_bytes()
        assert hashlib.sha256(data).hexdigest() == reference["sha256"], member


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
    print("R backed up the Python experiment and Octave exported its verified members")
