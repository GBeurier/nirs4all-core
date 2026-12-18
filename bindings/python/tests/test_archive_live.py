"""Opt-in native Package V2 replay in current Core V1 containers.

``NIRS4ALL_CORE_LIVE_ARCHIVE_V2`` holds the historical DAG-ML 0.3.23
two-target PLS witness from python-legacy023-replay-real-fixture-linux.
Re-export its exact outcome and package with write_native_predictor_package.
``NIRS4ALL_CORE_LIVE_CONFORMAL_ARCHIVE_V2`` holds a separate calibrated
two-feature, single-target PLS model. Both require the installed Core
dag-ml extra, packaging for the test and a compatible libn4m at
``NIRS4ALL_CORE_LIVE_METHODS_LIBRARY``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from importlib.metadata import requires, version
from pathlib import Path
from typing import Any

from nirs4all_core import (
    read_archive_v2_payloads,
    read_portable_predictor_package_v2,
    replay_methods_archive_v2,
    replay_methods_archive_v2_conformal_presentation_v1,
)

_ARCHIVE_ENV = "NIRS4ALL_CORE_LIVE_ARCHIVE_V2"
_CONFORMAL_ARCHIVE_ENV = "NIRS4ALL_CORE_LIVE_CONFORMAL_ARCHIVE_V2"
_LIBRARY_ENV = "NIRS4ALL_CORE_LIVE_METHODS_LIBRARY"
_TMPDIR_ENV = "NIRS4ALL_CORE_LIVE_TMPDIR"
_FINGERPRINT_PREFIX = b"n4a-matrix-f64-le.v1\0"
_HISTORICAL_PACKAGE_SHA256 = (
    "453948e9ba42c54ac17f72380248b2a7da684b22395d0bf553e3dcc2525793de"
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _feature_fingerprint(matrix: list[list[float]]) -> str:
    rows = len(matrix)
    columns = len(matrix[0])
    values = [value for row in matrix for value in row]
    hasher = hashlib.sha256()
    hasher.update(_FINGERPRINT_PREFIX)
    hasher.update(struct.pack("<QQ", rows, columns))
    hasher.update(struct.pack(f"<{len(values)}d", *values))
    return hasher.hexdigest()


def _contracts(
    package: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Sign a fresh target-free replay using the installed Core's DAG-ML extra."""
    from packaging.requirements import Requirement

    dag_ml: Any = importlib.import_module("dag_ml")
    [requirement] = [
        req
        for req in map(Requirement, requires("nirs4all-core") or [])
        if req.name == "dag-ml"
        and (req.marker is None or req.marker.evaluate({"extra": "dag-ml"}))
    ]
    installed = version("dag-ml")
    if dag_ml.__version__ != installed or installed not in requirement.specifier:
        raise AssertionError(
            f"DAG-ML {dag_ml.__version__} must match installed {installed} and {requirement}"
        )

    matrix = [[1.5, 0.5], [3.5, 1.5]]
    sample_ids = ["predict.0", "predict.1"]
    records: list[dict[str, Any]] = [
        {
            "observation_id": sample_id,
            "sample_id": sample_id,
            "target_id": None,
            "group_id": None,
            "origin_sample_id": None,
            "source_id": None,
            "is_augmented": False,
            "metadata": {},
        }
        for sample_id in sample_ids
    ]
    relations = {"records": records}
    relation_fingerprint = dag_ml.sample_relation_set_fingerprint_json(
        _canonical_json(relations)
    )
    requirements = package["execution_bundle"]["data_requirements"]
    envelopes: dict[str, Any] = {}
    inputs: dict[str, Any] = {}
    for requirement in requirements:
        key = f"{requirement['node_id']}.{requirement['input_name']}"
        envelopes[key] = {
            "schema_version": 1,
            "schema_fingerprint": requirement["schema_fingerprint"],
            "plan_fingerprint": requirement["plan_fingerprint"],
            "relation_fingerprint": relation_fingerprint,
            "data_content_fingerprint": _feature_fingerprint(matrix),
            "target_content_fingerprint": None,
            "coordinator_relations": relations,
        }
        inputs[key] = {
            "sample_ids": sample_ids,
            "x": matrix,
            "target_names": package["output_bindings"][0]["target_names"],
        }
    request = dag_ml.sign_training_replay_request(
        {
            "schema_version": 1,
            "request_id": "replay:nirs4all.core_live_witness",
            "source_outcome_fingerprint": package["training_outcome"][
                "outcome_fingerprint"
            ],
            "phase": "PREDICT",
            "data_envelope_keys": sorted(envelopes),
            "output_binding_ids": [package["output_bindings"][0]["binding_id"]],
            "request_fingerprint": "0" * 64,
        }
    )
    if hasattr(request, "to_dict"):
        request = request.to_dict()
    return request, envelopes, inputs


def _tamper_n4mm(source: Path, destination: Path) -> str:
    """Corrupt only the selected final refit's state and preserve the original manifest."""
    inventory = read_archive_v2_payloads(source)
    [refit] = json.loads(inventory["package"])["execution_bundle"]["refit_artifacts"]
    digest = refit["artifact"]["content_fingerprint"]
    members: dict[str, bytes] = inventory["members"]
    [member_path] = [
        path
        for path, data in members.items()
        if data.startswith(b"N4MM") and hashlib.sha256(data).hexdigest() == digest
    ]
    with (
        zipfile.ZipFile(source) as archive,
        zipfile.ZipFile(destination, "x") as altered,
    ):
        for info in archive.infolist():
            payload = archive.read(info.filename)
            if info.filename == member_path:
                payload = payload[:-1] + bytes([payload[-1] ^ 1])
            altered.writestr(info, payload)
    return member_path


@unittest.skipUnless(
    os.environ.get(_ARCHIVE_ENV) and os.environ.get(_LIBRARY_ENV),
    f"set {_ARCHIVE_ENV} and {_LIBRARY_ENV} to run the native witness",
)
class LiveArchiveV2ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.archive = Path(os.environ[_ARCHIVE_ENV])
        self.library = Path(os.environ[_LIBRARY_ENV])
        package = read_portable_predictor_package_v2(self.archive)
        self.assertEqual(
            hashlib.sha256(package).hexdigest(), _HISTORICAL_PACKAGE_SHA256
        )
        self.request, self.envelopes, self.inputs = _contracts(json.loads(package))

    def test_real_wheel_replays_multi_target_n4mm_with_valid_cross_link(self) -> None:
        outcome = replay_methods_archive_v2(
            self.archive,
            self.request,
            self.envelopes,
            self.inputs,
            methods_library_path=self.library,
            outcome_id="outcome:core.live_witness",
            run_id="run:core.live_witness",
            diagnostics={"proof": "real-wheel-libn4m"},
        )

        self.assertEqual(outcome["outcome_id"], "outcome:core.live_witness")
        self.assertEqual(outcome["run_id"], "run:core.live_witness")
        self.assertEqual(outcome["phase"], "PREDICT")
        self.assertEqual(outcome["controller_count"], 1)
        self.assertEqual(outcome["prediction_block_count"], 1)
        block = outcome["outputs"][0]["predictions"][0]
        self.assertEqual(block["sample_ids"], ["predict.0", "predict.1"])
        self.assertEqual(block["target_names"], ["protein", "moisture"])
        expected = [
            [1.6363636363636365, 13.272727272727273],
            [2.4999999999999996, 15.0],
        ]
        for row, reference in zip(block["values"], expected, strict=True):
            for value, target in zip(row, reference, strict=True):
                self.assertTrue(
                    math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-12),
                    (value, target),
                )

    def test_tampered_n4mm_is_refused_before_replay(self) -> None:
        temporary_root = os.environ.get(_TMPDIR_ENV, "/dev/shm")
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            altered = Path(directory) / "tampered.n4a"
            member_path = _tamper_n4mm(self.archive, altered)
            with self.assertRaisesRegex(ValueError, "mismatch|integrity") as captured:
                replay_methods_archive_v2(
                    altered,
                    self.request,
                    self.envelopes,
                    self.inputs,
                    methods_library_path=self.library,
                    outcome_id="outcome:core.live_witness.tampered",
                    run_id="run:core.live_witness.tampered",
                )
            self.assertIn(member_path, str(captured.exception))


@unittest.skipUnless(
    os.environ.get(_CONFORMAL_ARCHIVE_ENV) and os.environ.get(_LIBRARY_ENV),
    f"set {_CONFORMAL_ARCHIVE_ENV} and {_LIBRARY_ENV} to run the conformal child witness",
)
class LiveArchiveV2ConformalReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.archive = Path(os.environ[_CONFORMAL_ARCHIVE_ENV])
        self.library = Path(os.environ[_LIBRARY_ENV])
        self.package = json.loads(read_portable_predictor_package_v2(self.archive))
        self.assertIsNotNone(self.package.get("conformal_calibration"))
        self.assertEqual(len(self.package["output_bindings"][0]["target_names"]), 1)
        self.request, self.envelopes, self.inputs = _contracts(self.package)

    def test_archive_replays_in_isolated_child_to_closed_presentation(self) -> None:
        """The producer is gone; a wheel-only child reopens and presents it."""

        temporary_root = os.environ.get(_TMPDIR_ENV, "/dev/shm")
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            contract_path = Path(directory) / "contracts.json"
            contract_path.write_text(
                _canonical_json(
                    {
                        "request": self.request,
                        "envelopes": self.envelopes,
                        "inputs": self.inputs,
                    }
                ),
                encoding="utf-8",
            )
            child = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import json,sys; "
                        "from nirs4all_core import replay_methods_archive_v2_conformal_presentation_v1 as replay; "
                        "c=json.load(open(sys.argv[3], encoding='utf-8')); "
                        "p=replay(sys.argv[1],c['request'],c['envelopes'],c['inputs'],"
                        "methods_library_path=sys.argv[2],outcome_id='outcome:core.conformal.child',"
                        "run_id='run:core.conformal.child',diagnostics={'proof':'isolated-wheel-child'}); "
                        "print(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False))"
                    ),
                    str(self.archive),
                    str(self.library),
                    str(contract_path),
                ],
                check=False,
                cwd=directory,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"},
                capture_output=True,
                text=True,
            )

        self.assertEqual(child.returncode, 0, child.stderr)
        presentation = json.loads(child.stdout)
        calibration = self.package["conformal_calibration"]
        self.assertEqual(presentation["schema_version"], 1)
        self.assertEqual(
            presentation["package_fingerprint"], self.package["package_fingerprint"]
        )
        self.assertEqual(
            presentation["calibration_fingerprint"],
            calibration["calibration_fingerprint"],
        )
        self.assertEqual(presentation["sample_ids"], ["predict.0", "predict.1"])
        self.assertEqual(len(presentation["point_predictions"]), 2)
        self.assertEqual(
            [interval["coverage"] for interval in presentation["intervals"]],
            sorted(calibration["coverages"]),
        )
        self.assertRegex(presentation["presentation_fingerprint"], r"^[0-9a-f]{64}$")
        for interval in presentation["intervals"]:
            self.assertEqual(len(interval["lower"]), 2)
            self.assertEqual(len(interval["upper"]), 2)
            for point, lower, upper in zip(
                presentation["point_predictions"],
                interval["lower"],
                interval["upper"],
                strict=True,
            ):
                if lower is not None:
                    self.assertLessEqual(lower, point)
                    self.assertLessEqual(point, upper)

    def test_archive_tamper_precedes_library_configuration(self) -> None:
        temporary_root = os.environ.get(_TMPDIR_ENV, "/dev/shm")
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            altered = Path(directory) / "tampered-conformal.n4a"
            member_path = _tamper_n4mm(self.archive, altered)
            with self.assertRaises(ValueError) as captured:
                replay_methods_archive_v2_conformal_presentation_v1(
                    altered,
                    self.request,
                    self.envelopes,
                    self.inputs,
                    methods_library_path="/must-not-open-libn4m",
                    outcome_id="outcome:core.conformal.tampered",
                    run_id="run:core.conformal.tampered",
                )
        message = str(captured.exception)
        self.assertRegex(message, "mismatch|integrity")
        self.assertIn(member_path, message)
        self.assertNotIn("cannot configure the Methods runtime", message)


if __name__ == "__main__":
    unittest.main()
