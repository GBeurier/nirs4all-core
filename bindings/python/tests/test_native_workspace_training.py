"""Rebind a retained DAG package to explicit local components without execution."""

import hashlib
import json
from pathlib import Path

import pytest
from nirs4all_core import native_workspace


def test_training_installations(tmp_path: Path) -> None:
    project = tmp_path / "history"
    native_workspace(project, "create", project_id="fixture")
    executable = tmp_path / "interpreter"
    executable.write_bytes(b"not an executable")
    library = tmp_path / "lib"
    library.mkdir()
    module = library / "model.py"
    module.write_bytes(b"raise AssertionError()")
    transform = tmp_path / "transform"
    transform.write_bytes(b"fixture")
    model_spec = {
        "runtime": "example",
        "executable": str(executable),
        "components": [{"id": "lib", "path": str(library)}],
    }
    transform_spec = {
        **model_spec,
        "components": [{"id": "lib", "path": str(transform)}],
    }

    def measure(spec):
        result = native_workspace(
            project, "runtime_inventory", installation=spec, read_only=True
        )["result"]
        assert str(tmp_path) not in json.dumps(result)
        canonical = json.dumps(result["lock"], sort_keys=True, separators=(",", ":"))
        assert result["lock_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
        return result["lock_sha256"]

    model_lock = measure(model_spec)
    transform_lock = measure(transform_spec)
    pair = (
        Path(__file__).resolve().parents[2]
        / "rust/nirs4all/tests/fixtures/methods/multi_output_target_claims/explain"
    )
    requirements = [
        {"node": node, "runtime": "example", "lock_sha256": lock}
        for node, lock in (
            ("model:base", model_lock),
            ("model:second", model_lock),
            ("transform:snv", transform_lock),
        )
    ]
    reply = native_workspace(
        project,
        "import_training",
        outcome=str(pair / "outcome.json"),
        package=str(pair / "package.json"),
        requirements=requirements,
    )
    entry = reply["result"]
    assert reply["revision"] == 1

    def verify(*specs):
        return native_workspace(
            project,
            "verify_installations",
            installations=list(specs),
            run_id=entry["run_id"],
            read_only=True,
        )["result"]

    verified = verify(transform_spec, model_spec)
    assert verified["installation_indices"] == {
        "model:base": 1,
        "model:second": 1,
        "transform:snv": 0,
    }
    assert verified["controllers"] == entry["controllers"]
    assert (
        verified["package_sha256"]
        == hashlib.sha256((pair / "package.json").read_bytes()).hexdigest()
    )
    with pytest.raises(RuntimeError, match="runtime_installation_coverage"):
        verify(model_spec)
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        verify(model_spec, model_spec)
    (library / "extra").write_bytes(b"")
    with pytest.raises(RuntimeError, match="runtime_inventory_mismatch"):
        verify(model_spec, transform_spec)
    executable.unlink()
    view = native_workspace(project, "query", run_id=entry["run_id"], read_only=True)
    assert view["revision"] == 1
    assert (
        view["result"]["score_set"]
        == json.loads((pair / "outcome.json").read_bytes())["score_set"]
    )
