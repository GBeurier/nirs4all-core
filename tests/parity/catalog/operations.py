"""Public CLI checks for PLAN, training-only steps and terminal procedures."""

import json
import os
import random
import struct
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from run import materialize


def execute(command, request, matrix=None, refuse=None):
    with TemporaryDirectory() as work:
        source = Path(work) / "input.json"
        dest = Path(work) / "result.json"
        source.write_text(json.dumps(request))
        args = [
            os.environ["NIRS4ALL_CORE_CLI"],
            command,
            "--methods-library",
            os.environ["NIRS4ALL_METHODS_LIB"],
            "--input",
            source,
            "--output",
            dest,
        ]
        if matrix is None:
            args.extend(["--run-id", "operations", "--source-id", "spectra"])
        else:
            binary = Path(work) / "matrix.bin"
            binary.write_bytes(
                b"".join(struct.pack("<d", cell) for row in matrix for cell in row)
            )
            args.extend(
                [
                    "--matrix",
                    binary,
                    "--methods-library-sha256",
                    os.environ["N4M_EXPECTED_LIBRARY_SHA256"],
                ]
            )
        result = subprocess.run(args, check=False, capture_output=True, text=True)
        if refuse:
            assert result.returncode and refuse in result.stderr, result.stderr
            return None
        assert result.returncode == 0, result.stderr
        return json.loads(dest.read_text())


def predictions(model):
    return model["training_outcome"]["outputs"][0]["predictions"][0]


def check_training_only():
    ridge = {"role": "regressor", "method_id": "models.regularized.ridge", "params": {}}
    split = {
        "role": "splitter",
        "method_id": "splitters.kennard_stone",
        "params": {"test_size": 0.25},
    }
    for step in (
        split,
        {"role": "sample_filter", "method_id": "filters.y_outlier", "params": {}},
        {
            "role": "augmenter",
            "method_id": "augmentation.noise.gaussian_noise",
            "params": {},
            "augmentation_policy": {
                "sample_scope": "train_only",
                "feature_scope": "none",
            },
        },
    ):
        request, fits = materialize([step, ridge])
        model = execute("pipeline-run", request)
        assert len(model["package"]["execution_bundle"]["refit_artifacts"]) == 1
        refit = predictions(model)
        if step == split:
            invocation = model["package"]["template"]["campaign"]["split_invocation"]
            assert len(invocation["fold_set"]["folds"]) == 1
            assert (
                refit["sample_ids"]
                == invocation["fold_set"]["folds"][0]["train_sample_ids"]
            )
        else:
            assert refit["sample_ids"] == fits[0]["sample_ids"]
        retrained = execute(
            "pipeline-retrain", {"model": model, "dataset": request["dataset"]}
        )
        assert predictions(retrained) == refit
        probe = dict(zip(fits[0]["sample_ids"], fits[0]["x"], strict=True))
        cold = execute(
            "pipeline-predict",
            {
                "model": model,
                "sample_ids": refit["sample_ids"],
                "x": [probe[i] for i in refit["sample_ids"]],
            },
        )
        block = cold["outputs"][0]["predictions"][0]
        for key in ("sample_ids", "values", "target_names"):
            assert block[key] == refit[key]
        print(step["role"], "refit, retraining and cold prediction passed")
    request, _ = materialize([split])
    request["dataset"]["dataset"]["groups"] = {
        "dtype": "<U3",
        "shape": [24],
        "values": [f"g{i // 2}" for i in range(24)],
    }
    execute("pipeline-run", request, refuse="group")


def check_procedures():
    transform = {
        "role": "transformer",
        "method_id": "preprocessing.scatter.snv",
        "params": {},
    }
    request, _ = materialize([transform])
    data = request["dataset"]["dataset"]
    data.update(y=None, target_names=[])
    data["partitions"]["values"][-2:] = ["test", "test"]
    standalone = execute("pipeline-run", request)
    assert standalone["split"] is None
    (block,) = standalone["blocks"]
    ids = block["sample_ids"]
    assert ids == data["sample_ids"][:-2]
    rng = random.Random(39)
    groups = [i % 2 for i in range(len(ids))]
    for method in ("diagnostics.permanova", "diagnostics.permdisp"):
        params = {"n_permutations": 5}
        draws = {
            "node_id": "chart:procedure",
            "phase": "REFIT",
            "sample_ids": ids,
            "candidate": params,
            "records": [rng.sample(range(len(ids)), len(ids)) for _ in range(5)],
        }
        step = {
            "role": "procedure",
            "method_id": method,
            "params": params,
            "fit_inputs": {
                "groups": {"values": dict(zip(ids, groups, strict=True))},
                "draws": [draws],
            },
        }
        role = "labels" if method == "diagnostics.permanova" else "groups"
        if role == "labels":
            data.update(
                y={"shape": [24], "values": groups + [0, 1], "dtype": "int64"},
                target_names=["class"],
                task_type="classification",
            )
            del step["fit_inputs"]["groups"]
            step["fit_inputs"]["labels"] = {"target": "class"}
        else:
            data.update(y=None, target_names=[], task_type="regression")
        request["pipeline"]["steps"] = [transform, step]
        operation = execute("pipeline-run", request)
        (result,) = operation["blocks"]
        assert result["sample_ids"] == ids
        chart = {
            "sample_ids": ids,
            "cols": 8,
            "package_id": "chart:check",
            "operation": {
                "method_id": method,
                "params": params,
                "draws": draws,
                role: {"sample_ids": ids[::-1], "values": groups[::-1]},
            },
        }
        run = execute("procedure-charts-run", chart, block["values"])
        (expected,) = json.loads(run["record_json"])["procedure_results"]
        assert (
            expected["sample_ids"] == ids and expected["outputs"] == result["outputs"]
        )
        changed = deepcopy(chart)
        changed["operation"]["draws"]["sample_ids"] = ids[::-1]
        execute("procedure-charts-run", changed, block["values"], "recorded draws")
        draws["sample_ids"] = ids[::-1]
        execute("pipeline-run", request, refuse="missing draws for ordered fit scope")
        print(method, "terminal and raw chart match, wrong draw scope refused")


def check_partial():
    step = {
        "role": "procedure",
        "method_id": "diagnostics.regression_metrics",
        "params": {},
        "fit_inputs": {"y": {"target": "measured"}},
    }
    request, _ = materialize([step])
    dataset = request["dataset"]
    dataset.update(schema="nirs4all.dataset.v2", schema_version=2)
    data = dataset["dataset"]
    ids = data["sample_ids"]
    data.update(
        target_names=["measured", "other"],
        y={
            "shape": [24, 2],
            "values": [[i if i != 7 else None, 1] for i in range(24)],
            "dtype": "float64",
        },
        target_mask={
            "dtype": "bool",
            "shape": [24, 2],
            "values": [[i != 7, True] for i in range(24)],
        },
    )
    source = data["sources"][0]
    x = [[i + 0.125] for i in range(24)]
    source["array"].update(shape=[24, 1], values=x)
    source.update(feature_names=["prediction"], axis_coordinates={"wavelength": [900]})
    (result,) = execute("pipeline-run", request)["blocks"]
    observed = [i for i in range(24) if i != 7]
    observed_ids = [ids[i] for i in observed]
    assert result["sample_ids"] == observed_ids
    chart = {
        "sample_ids": observed_ids,
        "cols": 1,
        "package_id": "chart:observed",
        "operation": {
            "method_id": step["method_id"],
            "y": {"sample_ids": observed_ids[::-1], "cols": 1, "y": observed[::-1]},
        },
    }
    run = execute("procedure-charts-run", chart, [x[i] for i in observed])
    (expected,) = json.loads(run["record_json"])["procedure_results"]
    assert expected["outputs"] == result["outputs"]
    print("Named partial target matches the chart on observed rows")


def check_perturbation():
    step = {
        "role": "augmenter",
        "method_id": "augmentation.noise.gaussian_noise",
        "params": {},
        "augmentation_policy": {"sample_scope": "none", "feature_scope": "train_only"},
    }
    request, fits = materialize([step])
    first, second, refit = execute("pipeline-run", request)["blocks"]
    for block, fit in zip([first, second, refit], fits[1:] + fits[:1], strict=True):
        assert block["sample_ids"] == fit["train_ids"]
        assert block["values"] != fit["x"]
        if block["fold_id"]:
            assert block["validation"] == {
                "sample_ids": fit["sample_ids"],
                "values": fit["probe"],
            }
    request["dataset"]["dataset"].update(y=None, target_names=[])
    (target_free,) = execute("pipeline-run", request)["blocks"]
    assert target_free["values"] == refit["values"]
    print("Training perturbation preserves validation and works without targets")


if __name__ == "__main__":
    check_training_only()
    check_procedures()
    check_partial()
    check_perturbation()
