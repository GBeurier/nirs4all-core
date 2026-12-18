"""Fresh Go clients over installed Core, with the shared dense and ragged cases."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import workspace

PARITY = Path(__file__).resolve().parents[1]


def dense(root, call):
    oracle = json.loads((PARITY / "expected/portable_python_oracle.json").read_bytes())
    expected = next(
        c for c in oracle["cases"] if c["name"] == "portable_methods_pipeline"
    )
    tolerance = oracle["metadata"]["tolerances"]
    data = oracle["dataset"]
    ids = [f"sample-{i}" for i in reversed(range(data["rows"]))]
    metadata = [{"row": 2**53 + i} for i in range(len(ids))]
    (root / "dense.json").write_text(
        json.dumps(dict(data, sample_ids=ids, metadata=metadata))
    )
    recipe = PARITY.parents[1] / expected["fixture"]
    result = call("--portable", recipe, "dense.json")
    assert call("--portable-yaml", recipe.with_suffix(".yaml"), "dense.json") == result
    (root / "broken.recipe").write_text("pipeline: [")
    call(
        "--portable-yaml",
        "broken.recipe",
        "dense.json",
        refuse="invalid --definition-yaml",
    )
    assert result["split"] == expected["split"]
    assert result["identities"]["sample_ids"] == ids
    assert result["identities"]["metadata"] == metadata
    for role, partition in (
        ("training", "trainIndices"),
        ("evaluation", "testIndices"),
    ):
        ordered = [ids[i] for i in expected["split"][partition]]
        assert result["identities"][role + "_sample_ids"] == ordered
    np.testing.assert_allclose(
        result["targets"], expected["targets"], rtol=0, atol=tolerance["targets_abs"]
    )
    for actual, ref in zip(result["variants"], expected["variants"], strict=True):
        assert actual["n_components"] == ref["n_components"]
        assert abs(actual["rmse"] - ref["rmse"]) <= tolerance["rmse_abs"]
        np.testing.assert_allclose(
            actual["predictions"],
            ref["predictions"],
            rtol=0,
            atol=tolerance["predictions_abs"],
        )
    assert result["selected"] in result["variants"]
    assert result["selected"]["n_components"] == expected["selected"]["n_components"]
    print("Go L1 passed for JSON and YAML, split identities, PLS sweep and winner")


def ragged(root, call):
    workspace.create(root, False)
    path = root / "history"
    assert call(path)["workspace_id"] == (root / "workspace.id").read_text()
    workspace.compare(call(path, "run:python")["result"], "run:python")
    train = ("train.json", "pipeline.json", "policies.json")
    model = root / "go.json"
    call("--fit", "run:go", *train, model)
    workspace.append_and_check(path, "go", "fit", model, [])
    workspace.compare(call(path, "run:go")["result"], "run:go")

    moved = model.rename(root / "relocated model.json")
    loaded = call("--load", moved, N4M_LIBRARY_PATH="")
    assert loaded == json.loads(moved.read_bytes())
    sources = [
        entry["model"]["package"]["training_outcome"]
        for entry in loaded["target_models"]
    ]
    for label, suffix in workspace.CASES:
        data = root / f"predict{suffix}.json"
        record = json.loads(data.read_bytes())
        prediction = call("--predict", f"run:go:{label}", moved, data)
        workspace.check_replay(
            prediction,
            record["dataset"],
            loaded["config"]["target_names"],
            workspace.replay_oracle(record if suffix else None),
            sources,
        )
    retrained = root / "retrained.json"
    run_id = "run:retrain:go:from:go"
    call("--retrain", run_id, moved, "train.json", retrained)
    workspace.append_and_check(path, "go", "retrain", retrained, [], producer="go")
    workspace.compare(call(path, run_id)["result"], run_id)
    print(
        "Go L2 passed for ragged fit, relocated load, two cold replays and explicit retraining"
    )

    call("--predict", "run:wrong", moved, "train.json", refuse="target-free")
    (root / "future.json").write_text(json.dumps(dict(loaded, schema_version=99)))
    call("--load", "future.json", refuse="Invalid native multimodal envelope")
    (root / "broken.json").write_text('{"schema":')
    call("--load", "broken.json", refuse="unexpected end of JSON input")
    call(
        "--load", moved, NIRS4ALL_CORE_CLI=str(root / "absent-cli"), refuse="absent-cli"
    )
    call(
        "--fit",
        "run:bad",
        *train,
        model,
        N4M_LIBRARY_PATH="",
        refuse="N4M_LIBRARY_PATH",
    )
    assert not model.exists() and loaded == json.loads(moved.read_bytes())
    print(
        "Rejected target leakage, malformed JSON, unsupported model version and missing dependencies"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="Go é ") as folder:
        root = Path(folder)
        tmp = root / "tmp"
        tmp.mkdir()
        binary = root / "client"
        source = PARITY.parents[1] / "examples/adapters/read-workspace.go"
        subprocess.run(["go", "build", "-trimpath", "-o", binary, source], check=True)
        env = {k: os.environ[k] for k in ("NIRS4ALL_CORE_CLI", "N4M_LIBRARY_PATH")}
        if "N4M_EXPECTED_LIBRARY_SHA256" in os.environ:
            env["N4M_EXPECTED_LIBRARY_SHA256"] = os.environ[
                "N4M_EXPECTED_LIBRARY_SHA256"
            ]
        env.update(HOME=folder, PATH=str(tmp), TMPDIR=str(tmp))

        def call(*args, refuse=None, **settings):
            result = subprocess.run(
                [binary, *args],
                cwd=root,
                env=env | settings,
                capture_output=True,
                check=False,
            )
            assert not list(tmp.iterdir()), "Core transport left temporary files"
            if refuse:
                assert result.returncode and not result.stdout
                assert refuse in result.stderr.decode(), result.stderr
                return
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        dense(root, call)
        ragged(root, call)


if __name__ == "__main__":
    main()
