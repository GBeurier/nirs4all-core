"""Linux private R distributions are checked before namespace loading."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CLI = os.environ.get("NIRS4ALL_CORE_CLI")
pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not CLI,
    reason="requires Linux and the installed Core CLI",
)


def prepare(destination, bundle, spec, *, expected=None, refusal=None):
    assert CLI
    lock = destination / "lock.json"
    lock.write_text(json.dumps(spec))
    args = [
        CLI,
        "runtime-prepare-r",
        "--input",
        lock,
        "--bundle",
        bundle,
        "--destination",
        destination,
    ]
    if expected is not None:
        args.extend(["--restore-inventory-sha256", expected])
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if refusal:
        assert result.returncode and refusal in result.stderr, result.stderr
        return None
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_wrong_distribution_never_starts_r(tmp_path: Path):
    bundle = tmp_path / "source"
    script = bundle / "R/bin/Rscript"
    script.parent.mkdir(parents=True)
    marker = tmp_path / "ran"
    script.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
    script.chmod(0o700)
    spec = {
        "schema": "nirs4all.r-library.v1",
        "inventory_sha256": "a" * 64,
        "version": "4.3.3",
        "packages": {"test": "1.0"},
    }
    prepare(tmp_path, bundle, spec, refusal="runtime_inventory_mismatch")
    assert not marker.exists()
    prepare(
        tmp_path,
        bundle,
        {**spec, "packages": {"../test": "1.0"}},
        refusal="invalid_r_resolution",
    )
    (bundle / "link").symlink_to(script)
    prepare(tmp_path, bundle, spec, refusal="unsupported_component_entry")
    assert not marker.exists()


@pytest.mark.skipif(
    os.environ.get("NIRS4ALL_TEST_R_PROVIDER") != "1",
    reason="requires an explicitly approved private R distribution and lock",
)
def test_private_library_restore(tmp_path: Path):
    bundle = Path(os.environ["NIRS4ALL_R_BUNDLE"])
    spec = json.loads(Path(os.environ["NIRS4ALL_R_LOCK"]).read_text())
    first = prepare(tmp_path, bundle, spec)
    assert not first["reused"]
    saved = first["inventory"]["lock_sha256"]
    assert saved == spec["inventory_sha256"]
    assert str(tmp_path) not in json.dumps(first["inventory"])
    assert prepare(tmp_path, bundle, spec)["reused"]
    changed = {**spec, "version": "0.0.0"}
    prepare(tmp_path, bundle, changed, refusal="r_probe_failed")
    assert prepare(tmp_path, bundle, spec, expected=saved)["reused"]
    (Path(first["installation"]["components"][0]["path"]) / "extra").touch()
    restored = prepare(tmp_path, bundle, spec, expected=saved)
    assert restored["installation"] != first["installation"]
    assert restored["inventory"] == first["inventory"]
    assert Path(first["installation"]["executable"]).exists()
