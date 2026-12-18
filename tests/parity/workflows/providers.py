"""One offline resolution, preparation and restoration scenario for three installed hosts."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def python_client():
    import nirs4all_core as core

    # Exercise the embedded wheel and retain the same locks as the CLI clients.
    os.environ.pop("NIRS4ALL_CORE_CLI", None)
    env = os.environ
    for name, provider, options in [
        (
            "python",
            core.prepare_python_runtime,
            {
                "python": env["NIRS4ALL_PYTHON_BASE"],
                "uv": env["NIRS4ALL_UV"],
                "wheelhouse": env["NIRS4ALL_WHEELHOUSE"],
            },
        ),
        ("r", core.prepare_r_runtime, {"bundle": env["NIRS4ALL_R_BUNDLE"]}),
    ]:
        lock = json.loads(Path(env[f"NIRS4ALL_{name.upper()}_LOCK"]).read_bytes())
        if name == "python":
            lock["schema"] = "nirs4all.python-wheels.v2"
            Path("approved.json").write_text(json.dumps(lock))
            requirements = {
                **lock,
                "schema": "nirs4all.python-requirements.v1",
                "packages": {
                    package: "==" + wheel["version"]
                    for package, wheel in lock["packages"].items()
                },
            }
            Path("requirements.json").write_text(json.dumps(requirements))
            resolved = core.resolve_python_runtime(requirements, **options)
            assert resolved == lock
            lock = resolved
        reply = provider(lock, destination=Path("first"), **options)
        assert not reply["reused"]
        Path(f"first-{name}.json").write_text(json.dumps(reply))
        try:
            provider(
                lock,
                destination=Path("first"),
                restore_inventory_sha256="0" * 64,
                **options,
            )
        except RuntimeError as err:
            assert "runtime_inventory_mismatch" in str(err), err
        else:
            raise AssertionError("Mismatched inventory accepted")


def check(root):
    for name in ("python", "r"):
        first, second, third = (
            json.loads((root / f"{step}-{name}.json").read_bytes())
            for step in ("first", "second", "third")
        )
        for step, reply in zip(
            ("first", "second", "third"), (first, second, third), strict=True
        ):
            assert not reply["reused"]
            assert first["resolution_sha256"] == reply["resolution_sha256"]
            assert first["inventory"] == reply["inventory"]
            executable = Path(reply["installation"]["executable"])
            assert executable.is_file() and executable.is_relative_to(root / step)
        if name == "python":
            assert "site-packages" in first["inventory"]["lock"]["components"]
        print(name, first["inventory"]["lock_sha256"])


def main():
    with tempfile.TemporaryDirectory(prefix="provider-") as directory:
        root = Path(directory).resolve()
        for step in ("first", "second", "third"):
            (root / step).mkdir()
        for command in (
            [sys.executable, "-I", "-B", str(HERE / "providers.py"), "python"],
            [
                os.environ.get("RSCRIPT", "Rscript"),
                "--vanilla",
                str(HERE / "providers.R"),
            ],
            [os.environ.get("OCTAVE", "octave-cli"), "-qf", str(HERE / "providers.m")],
        ):
            subprocess.run(command, cwd=root, check=True)
        check(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["python"]:
        python_client()
    else:
        main()
