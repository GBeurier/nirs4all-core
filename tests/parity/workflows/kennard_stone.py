"""Run the SDK's registered SNV/KS/PLS case and compare its validation fold across hosts."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import workspace

HERE = Path(__file__).resolve().parent


def sdk_case():
    # Mount only test definitions from the pinned SDK checkout. The product
    # itself must still come from the installed wheel.
    sys.path.insert(
        0, str(Path(os.environ["NIRS4ALL_SDK_SOURCE"]) / "tests/integration")
    )
    try:
        from parity import cases_baseline  # noqa: F401 -- registers the case
        from parity._datasets import dataset_path
        from parity._registry import get

        case = get("baseline_kennard_stone_plsr")
        return case, dataset_path(case.dataset_key)
    finally:
        sys.path.pop(0)


def clients(root):
    env = workspace.client_environment(root)
    lib = os.environ["N4M_LIBRARY_PATH"]
    for host, exe, args in (
        (
            "r",
            os.environ.get("RSCRIPT", "Rscript"),
            ["--vanilla", HERE / "kennard_stone.R"],
        ),
        (
            "octave",
            os.environ.get("OCTAVE", "octave-cli"),
            ["-qf", HERE / "kennard_stone.m"],
        ),
        ("js", "node", [HERE / "kennard_stone.mjs"]),
    ):
        executable = shutil.which(exe)
        assert executable, exe
        paths = dict(env, N4M_LIBRARY_PATH=lib, N4M_LIB_PATH=lib)
        if host == "js":
            for key in ("NIRS4ALL_RAGGED_NODE", "NIRS4ALL_METHODS_JS"):
                paths[key] = os.environ[key]
        subprocess.run([executable, *args], cwd=root, env=paths, check=True)
        yield host, json.loads((root / f"{host}.json").read_bytes())


def run():
    return run_order(True) + run_order(False) + run_scaler()


def run_order(snv_first):
    from nirs4all.data import DatasetConfigs

    case, path = sdk_case()
    dataset = DatasetConfigs(path, **case.dataset_kwargs)
    data = dataset.get_dataset_at(0)
    pool = {"partition": "train"}
    x = data.x(pool, layout="2d")
    y = data.y(pool).ravel()
    ids = np.asarray(data.index_column("sample", pool))
    assert x.shape == (130, 2151) and x.dtype == np.float32
    assert len(set(ids)) == len(x)
    external = data.index_column("sample", {"partition": "test"})
    assert len(external) == 59 and set(ids).isdisjoint(external)
    snv, splitter, step = case.pipeline
    # Kennard-Stone must see the row-local representation at its position.
    # No held-out target or fitted cross-row statistic enters that geometry.
    coordinates = snv.fit_transform(x) if snv_first else x
    ((train, valid),) = splitter.split(coordinates)
    assert (len(train), len(valid)) == (91, 39)
    assert sorted([*train, *valid]) == list(range(len(x)))
    assert step["model"].n_components == 10 and splitter.test_size == 0.3

    # The SDK transforms stored float32 spectra. The portable dense inputs
    # carry the same values through SNV at float64 precision.
    def reference(matrix):
        fit = snv.fit_transform(matrix[train])
        model = step["model"].fit(fit, y[train])
        return model.predict(snv.transform(matrix[valid])).ravel()

    sdk_expected = reference(x)
    portable_expected = reference(x.astype(np.float64))
    recipe = {
        "pipeline": [
            {"class": "n4m.SNV"},
            {"class": "n4m.KennardStone", "params": {"test_size": splitter.test_size}},
            {
                "model": {
                    "class": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": step["model"].n_components},
                }
            },
        ]
    }
    pipeline = case.pipeline
    if not snv_first:
        pipeline[:2] = reversed(pipeline[:2])
        steps = recipe["pipeline"]
        steps[:2] = reversed(steps[:2])
    expected_hash = (
        "572fcf7f326bba9705bc170390fba479144e0889cf818ece19ed7f4aeede2a7d"
        if snv_first
        else "eab54f2e39f5a2d94b835ed369cc806abb7f63d73b86ab292a289654cd767d0b"
    )
    return check_clients(
        "snv_ks_pls10" if snv_first else "ks_snv_pls10",
        dataset,
        pipeline,
        recipe,
        x,
        y,
        ids,
        train,
        valid,
        sdk_expected,
        portable_expected,
        expected_hash,
    )


def run_scaler():
    """Detect reuse of partitioning statistics in the final estimator."""
    from n4m.roles import KennardStone
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    data = json.loads(
        (HERE.parent / "expected/portable_python_oracle.json").read_bytes()
    )["dataset"]
    x = np.asarray(data["X"], dtype=np.float32).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"], dtype=np.float32)
    geometry = StandardScaler().fit_transform(x)
    ((train, valid),) = KennardStone(test_size=0.3).split(geometry)
    assert valid.tolist() == [1, 2, 5, 6, 9, 19, 21, 23, 33, 35, 37, 38]

    def predict(features):
        # Scaling inside PLS would mask a leaked scaler.
        model = PLSRegression(n_components=3, scale=False)
        return model.fit(features[train], y[train]).predict(features[valid]).ravel()

    expected = predict(StandardScaler().fit(x[train]).transform(x))
    assert np.max(np.abs(predict(geometry) - expected)) > 0.003
    pipeline = [
        StandardScaler(),
        KennardStone(test_size=0.3),
        {"model": PLSRegression(n_components=3, scale=False)},
    ]
    recipe = {
        "pipeline": [
            {"class": "n4m:preprocessing.scaling.standard_scale"},
            {"class": "n4m.KennardStone", "params": {"test_size": 0.3}},
            {
                "model": {
                    "class": "n4m.PLS",
                    "params": {"n_components": 3, "scale_x": False, "scale_y": False},
                }
            },
        ]
    }
    return check_clients(
        "scaler_ks_pls3",
        (x, y),
        pipeline,
        recipe,
        x,
        y,
        np.arange(len(x)),
        train,
        valid,
        expected,
        expected,
    )


def check_clients(
    name,
    dataset,
    pipeline,
    recipe,
    x,
    y,
    ids,
    train,
    valid,
    sdk_expected,
    portable_expected,
    expected_hash=None,
):
    import nirs4all
    import nirs4all_core

    # The dense portable bindings assign position_i. Keep the bijection with
    # SDK IDs in input order and verify both ordered sides of the actual split.
    dense = {
        "X": x.ravel().tolist(),
        "y": y.tolist(),
        "rows": len(x),
        "cols": x.shape[1],
    }
    positions = [f"position_{i}" for i in range(len(x))]
    payload = json.dumps(dense, allow_nan=False).encode()
    cohort_hash = hashlib.sha256(payload).hexdigest()
    split_hash = hashlib.sha256(
        json.dumps([ids[train].tolist(), ids[valid].tolist()]).encode()
    ).hexdigest()
    if expected_hash:
        assert split_hash == expected_hash
    rows = []

    def observe(host, targets, predictions, score):
        expected = sdk_expected if host == "sdk" else portable_expected
        observed = np.asarray(predictions)
        assert np.shape(targets) == observed.shape == expected.shape == (len(valid),)
        assert np.allclose(targets, y[valid], atol=1e-12, rtol=0)
        error = float(np.max(np.abs(observed - expected)))
        rmse = float(np.sqrt(np.mean((observed - y[valid]) ** 2)))
        reference_rmse = float(np.sqrt(np.mean((expected - y[valid]) ** 2)))
        assert error <= 1e-5 and abs(score - reference_rmse) <= 1e-6
        assert abs(score - rmse) <= 1e-6
        sdk_error = float(np.max(np.abs(observed - validation["y_pred"])))
        assert sdk_error <= 1e-4 and abs(score - sdk.cv_best_score) <= 1e-5
        rows.append(
            {
                "host": host,
                "operation": "validate",
                "case": name,
                "outcome": "passed",
                "input_json_sha256": cohort_hash,
                "split_sha256": split_hash,
                "max_abs_reference": error,
                "max_abs_sdk": sdk_error,
                "rmse": rmse,
                "rmse_abs_reference": abs(score - reference_rmse),
            }
        )

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sdk = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            engine="dag-ml",
            workspace_path=root / "sdk",
            verbose=0,
        )
        (validation,) = sdk.predictions.filter_predictions(partition="val")
        (training,) = [
            v
            for v in sdk.predictions.filter_predictions(partition="train")
            if v["fold_id"] == validation["fold_id"]
        ]
        assert np.array_equal(training["sample_indices"], ids[train])
        assert np.array_equal(validation["sample_indices"], ids[valid])
        assert abs(validation["val_score"] - sdk.cv_best_score) <= 1e-6
        observe("sdk", validation["y_true"], validation["y_pred"], sdk.cv_best_score)

        (root / "dataset.json").write_bytes(payload)
        (root / "recipe.json").write_text(json.dumps(recipe))
        core = nirs4all_core.run_portable_pipeline(recipe, dense)
        for host, result in [("python", core), *clients(root)]:
            assert result["split"] == {
                "kind": "KennardStone",
                "trainIndices": train.tolist(),
                "testIndices": valid.tolist(),
            }
            identity = result["identities"]
            assert (
                identity["kind"] == "positional" and identity["sample_ids"] == positions
            )
            assert identity["training_sample_ids"] == [positions[i] for i in train]
            assert identity["evaluation_sample_ids"] == [positions[i] for i in valid]
            assert result["evaluation"] == {
                "scope": "selection_validation",
                "independent_test": False,
            }
            selected = result["selected"]
            assert (
                selected["n_components"] == pipeline[-1]["model"].n_components
                and len(result["variants"]) == 1
            )
            assert selected["variant_id"] == core["selected"]["variant_id"]
            decision = result["owner"]["decision"]
            assert (
                decision["metric_name"] == "rmse"
                and decision["objective"] == "minimize"
            )
            assert abs(decision["selected_score"] - selected["rmse"]) <= 1e-6
            observe(host, result["targets"], selected["predictions"], selected["rmse"])
    return rows
