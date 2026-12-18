"""Fresh-process admission of an explicitly authorized offline wheel lock."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from nirs4all_core import native_workspace

CLI = os.environ.get("NIRS4ALL_CORE_CLI")
UV = shutil.which("uv")
pytestmark = pytest.mark.skipif(
    os.name != "posix" or not CLI or not UV,
    reason="requires POSIX, the installed Core CLI and uv",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_wheel(folder: Path) -> Path:
    """Supply a console entry point to catch path-dependent RECORD hashes."""
    wheel = folder / "local_probe-1.0.0-py3-none-any.whl"
    info = "local_probe-1.0.0.dist-info"
    files = {
        "local_probe.py": "def main():\n    return 0\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: local-probe\nVersion: 1.0.0\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\nlocal-probe = local_probe:main\n",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, body in files.items():
            archive.writestr(name, body)
        record = f"{info}/RECORD"
        archive.writestr(record, "".join(f"{key},,\n" for key in [*files, record]))
    return wheel


def test_offline_python_preparation(tmp_path: Path) -> None:
    assert CLI and UV
    python = Path(sys.executable).resolve()
    wheel = make_wheel(tmp_path)
    lock = {
        "schema": "nirs4all.python-wheels.v1",
        "python_sha256": sha(python),
        "uv_sha256": sha(Path(UV)),
        "packages": {"local-probe": {"version": "1.0.0", "sha256": sha(wheel)}},
        "imports": ["local_probe"],
    }
    request = tmp_path / "lock.json"
    request.write_text(json.dumps(lock))

    def prepare(root, refusal=None, *, restore=None):
        result = subprocess.run(
            [
                CLI,
                "runtime-prepare-python",
                "--input",
                request,
                "--destination",
                root,
                "--wheelhouse",
                tmp_path,
                "--uv",
                UV,
                "--python",
                python,
                *(["--restore-inventory-sha256", restore] if restore else []),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if refusal:
            assert result.returncode and refusal in result.stderr, result.stderr
            return None
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(prepare, [tmp_path, tmp_path])
    assert a["reused"] != b["reused"]
    assert a["installation"] == b["installation"]
    assert a["inventory"] == b["inventory"]
    other = tmp_path / "second host"
    other.mkdir()
    expected = a["inventory"]["lock_sha256"]
    # Resolve from retained, inert metadata after removing the training project.
    project = tmp_path / "project"
    backup = tmp_path / "backup"
    native_workspace(project, "create", project_id="fixture")
    pair = (
        Path(__file__).resolve().parents[2]
        / "rust/nirs4all/tests/fixtures/methods/multi_output_target_claims/explain"
    )
    requirements = [
        {"node": node, "runtime": "python", "lock_sha256": expected}
        for node in ("model:base", "model:second", "transform:snv")
    ]

    def retain(spec, digest):
        inventory = {
            **a["inventory"],
            "resolution": {"spec": spec, "sha256": digest},
        }
        return native_workspace(
            project,
            "import_training",
            outcome=str(pair / "outcome.json"),
            package=str(pair / "package.json"),
            requirements=requirements,
            inventories=[inventory],
        )

    with pytest.raises(RuntimeError, match="runtime_resolution_mismatch"):
        retain(lock, "a" * 64)
    for spec, error in (
        ({**lock, "path": str(python)}, "unknown field"),
        ({**lock, "imports": ["./module"]}, "invalid_python_import"),
        ({**lock, "schema": "unknown"}, "unsupported_python_lock"),
    ):
        canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
        with pytest.raises(RuntimeError, match=error):
            retain(spec, hashlib.sha256(canonical.encode()).hexdigest())
    published = retain(lock, a["resolution_sha256"])
    assert published["revision"] == 1
    native_workspace(project, "backup", destination=str(backup))
    shutil.rmtree(project)
    request.unlink()
    [run] = native_workspace(backup, "list", read_only=True)["result"]["runs"]
    assert str(tmp_path) not in json.dumps(run)
    [saved] = run["inventories"]
    assert saved["resolution"]["spec"] == lock
    assert saved["lock_sha256"] == expected
    request.write_text(json.dumps(saved["resolution"]["spec"]))
    prepare(other, "runtime_inventory_mismatch", restore="a" * 64)
    restored = prepare(other, restore=saved["lock_sha256"])
    verified = native_workspace(
        backup,
        "verify_installations",
        read_only=True,
        run_id=run["run_id"],
        installations=[restored["installation"]],
    )["result"]
    assert verified["installation_indices"] == {r["node"]: 0 for r in requirements}
    assert restored["installation"] != a["installation"]
    assert restored["inventory"] == a["inventory"]
    site = Path(a["installation"]["components"][0]["path"])
    (site / "local_probe.py").write_text("raise AssertionError()")
    prepare(tmp_path, "runtime_inventory_mismatch")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda _: prepare(tmp_path, restore=expected), range(2))
        )
    assert results[0]["reused"] != results[1]["reused"]
    assert results[0]["installation"] == results[1]["installation"]
    repaired = next(result for result in results if not result["reused"])
    assert not repaired["reused"] and repaired["inventory"] == restored["inventory"]
    assert repaired["installation"] != a["installation"] and site.exists()
    assert prepare(tmp_path)["installation"] == repaired["installation"]
    wheel.rename(tmp_path / "offline.missing")
    # Cold restarts must not acquire the writer slot or require the original wheel.
    db = sqlite3.connect(tmp_path / a["resolution_sha256"] / "installation.sqlite")
    try:
        db.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(prepare, tmp_path, restore=expected)
            try:
                assert check.result(timeout=15)["reused"]
            finally:
                db.rollback()
    finally:
        db.close()
    marker = Path(repaired["installation"]["components"][0]["path"]) / "extra"
    marker.touch()
    prepare(tmp_path, "python_install_failed", restore=expected)
    marker.unlink()
    assert prepare(tmp_path)["installation"] == repaired["installation"]
    (tmp_path / "offline.missing").rename(wheel)
    lock["packages"]["local-probe"]["sha256"] = "0" * 64
    request.write_text(json.dumps(lock))
    prepare(tmp_path, "python_install_failed")
    lock["schema"] = "unknown"
    request.write_text(json.dumps(lock))
    prepare(tmp_path, "unsupported_python_lock")
