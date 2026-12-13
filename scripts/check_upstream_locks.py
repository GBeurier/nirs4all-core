#!/usr/bin/env python3
"""Verify the Core candidate cohort across parity refs and dependency locks."""

import argparse
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def toml(path):
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def check(published):
    upstreams = {row["key"]: row for row in toml("compat/upstreams.toml")["upstream"]}
    cargo = {row["name"]: row for row in toml("Cargo.lock")["package"]}
    wasm = ROOT / "bindings/wasm"
    package = json.loads((wasm / "package.json").read_text())
    npm = json.loads((wasm / "package-lock.json").read_text())["packages"]
    for field in ("dependencies", "devDependencies", "peerDependencies", "peerDependenciesMeta"):
        if npm[""][field] != package[field]:
            raise ValueError(f"npm root {field} differs from package.json")

    owners = (
        ("methods", ("n4m",), "0.7.0", "@nirs4all/methods"),
        ("dag_ml", ("dag-ml", "dag-ml-core", "dag-ml-results"), None, "dag-ml-wasm"),
        ("dag_ml_data", ("dag-ml-data", "dag-ml-data-core", "dag-ml-data-provider"), None, "dag-ml-data-wasm"),
        ("io", ("nirs4all-io", "nirs4all-io-core", "nirs4all-io-dagml"), None, "@nirs4all/io-wasm"),
        ("formats", ("nirs4all-formats", "nirs4all-formats-core"), None, None),
    )
    pending = []
    for key, crates, binding_version, npm_name in owners:
        owner = upstreams[key]
        if not re.fullmatch(r"[a-f0-9]{40}", owner["ref"]):
            raise ValueError(f"{key} must name an exact upstream revision")
        for crate in crates:
            row = cargo[crate]
            if row["version"] != (binding_version or owner["version"]):
                raise ValueError(f"{crate} differs from the locked parity version")
            if not row.get("checksum") or not row.get("source", "").startswith("registry+"):
                pending.append(crate)
                if owner.get("status") != "candidate":
                    raise ValueError(f"{crate} is missing a registry checksum outside a candidate")
        if npm_name:
            row = npm[f"node_modules/{npm_name}"]
            if row["version"] != owner["version"]:
                raise ValueError(f"{npm_name} differs from the locked parity version")
            if not row.get("resolved", "").startswith("https://registry.npmjs.org/") or not row.get("integrity"):
                pending.append(npm_name)
                if owner.get("status") != "candidate":
                    raise ValueError(f"{npm_name} is missing registry integrity outside a candidate")
    if any(row.get("resolved", "").startswith("file:") for row in npm.values()):
        raise ValueError("npm lockfiles must use portable package identities")
    if pending and published:
        raise ValueError("Unpublished upstream registry records: " + ", ".join(pending))
    print("Upstream locks match parity pins" + (f" (candidate records: {', '.join(pending)})" if pending else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", action="store_true", help="require registry integrity for candidate packages")
    try:
        check(parser.parse_args().published)
    except (ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
