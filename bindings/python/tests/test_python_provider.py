"""Fresh-process admission of an explicitly authorized offline wheel lock."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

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
    prepare(other, "runtime_inventory_mismatch", restore="a" * 64)
    restored = prepare(other, restore=expected)
    assert restored["installation"] != a["installation"]
    assert restored["inventory"] == a["inventory"]
    site = Path(a["installation"]["components"][0]["path"])
    (site / "local_probe.py").write_text("raise AssertionError()")
    prepare(tmp_path, "runtime_inventory_mismatch")
    repaired = prepare(tmp_path, restore=expected)
    assert not repaired["reused"] and repaired["inventory"] == restored["inventory"]
    assert repaired["installation"] != a["installation"] and site.exists()
    assert prepare(tmp_path)["installation"] == repaired["installation"]
    wheel.rename(tmp_path / "offline.missing")
    prepare(tmp_path, "python_install_failed", restore=expected)
    assert prepare(tmp_path)["installation"] == repaired["installation"]
    (tmp_path / "offline.missing").rename(wheel)
    lock["packages"]["local-probe"]["sha256"] = "0" * 64
    request.write_text(json.dumps(lock))
    prepare(tmp_path, "python_install_failed")
    lock["schema"] = "unknown"
    request.write_text(json.dumps(lock))
    prepare(tmp_path, "unsupported_python_lock")
