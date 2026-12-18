"""Private v5 comparison copy through installed R and Octave clients."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bindings/python/tests"))

from test_sdk_store_copy import create_store, sidecars
from workspace import HERE, client_environment


def sql_dump(source):
    db = sqlite3.connect(f"{(source / 'store.sqlite').as_uri()}?mode=ro", uri=True)
    try:
        return list(db.iterdump())
    finally:
        db.close()


def check_copy(root):
    source = root / "source"
    env = client_environment(root)
    rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    assert rscript and octave
    subprocess.run(
        [rscript, "--vanilla", HERE / "copy.R"], cwd=root, env=env, check=True
    )
    source.rename(root / "offline")
    shutil.rmtree(root / "project")
    (root / "backup").rename(root / "moved")
    subprocess.run([octave, "-qf", HERE / "restore.m"], cwd=root, env=env, check=True)

    original = root / "offline"
    restored = root / "restored"
    assert sidecars(restored) == sidecars(original)
    assert sql_dump(restored) == sql_dump(original)
    view = json.loads((root / "catalog.json").read_bytes())
    db = sqlite3.connect(f"{(original / 'store.sqlite').as_uri()}?mode=ro", uri=True)
    try:
        attempts = db.execute("SELECT run_id,status,project_id FROM runs").fetchall()
        [chain] = db.execute("SELECT chain_id FROM chains").fetchall()
    finally:
        db.close()
    entries = view["result"]["sdk_attempts"]
    assert sorted(attempts) == sorted(
        (e["sdk_run_id"], e["status"], e["sdk_project_id"]) for e in entries
    )
    [completed] = [e for e in entries if e["status"] == "completed"]
    assert completed["chains"][0]["chain_id"] == chain[0]
    print("R copied v5 and Octave restored all SQL rows and sidecars from backup")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="v5 comparison ") as tmp:
        root = Path(tmp)
        create_store(root / "source")
        check_copy(root)
