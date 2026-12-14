"""Generate the catalog denominator from the owner crosswalk and the loaded ABI."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

HERE = Path(__file__).resolve().parent
COMPOSED = {
    "aom_pop.aom_chain_screen_refit",
    "aom_pop.aom_staged_chain_campaign",
    "aom_pop.linear_ridge_stack",
    "models.ensembles.moment_stack",
}


def dataset(classification):
    ids = [f"s{7 * i + 3:04}" for i in range(24)]
    x = [
        [((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37 + i / 8 for j in range(8)]
        for i in range(24)
    ]
    y = [
        i // 2 % 2 if classification else row[0] * 2 - row[2] + i / 4
        for i, row in enumerate(x)
    ]
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * 24,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": "catalog",
            "task_type": "classification" if classification else "regression",
            "sample_ids": ids,
            "sources": [
                {
                    "name": "spectra",
                    "sample_ids": ids,
                    "representation_id": "signal_1d",
                    "axes": ["sample", "wavelength"],
                    "feature_names": None,
                    "axis_units": {},
                    "axis_coordinates": {},
                    "array": {"dtype": "float64", "shape": [24, 8], "values": x},
                }
            ],
            "y": {
                "dtype": "int64" if classification else "float64",
                "shape": [24],
                "values": y,
            },
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [24], "values": ["train"] * 24},
        },
    }


def inventory(crosswalk, manifest):
    live = {m["method_id"]: m for m in manifest["methods"]}
    owners = crosswalk["methods"]
    if (
        crosswalk["abi"] != manifest["abi"]
        or len(live) != len(manifest["methods"])
        or set(live) != {k for k, v in owners.items() if v["generic_role"]}
    ):
        raise ValueError("loaded ABI and catalog generic IDs disagree")
    for key, owner in sorted(owners.items()):
        m = live.get(key, {})
        if m and set(m["roles"]) != set(owner["generic_role"]["roles"]):
            raise ValueError(f"{key} role drift")
        route = m.get("kind", "composition" if key in COMPOSED else "dedicated")
        for role in m.get("roles", [route]):
            yield {
                "method_id": key,
                "role": role,
                "route": route,
                "fixture": f"catalog.{key}.{role}.v1",
                "defaults": {
                    p["name"]: p["default"]
                    for p in m.get("params", [])
                    if p["default"] is not None
                },
                "required_params": [
                    p["name"] for p in m.get("params", []) if p["required"]
                ],
                "inputs": {k: v for k, v in m.get("inputs", {}).items() if v != "none"},
                "required_when": m.get("required_when", []),
                "profile": owner["evidence"]["kind"],
                "features": owner["feature_flags"],
            }


def measure(row, steps, runner):
    pending = {
        "status": "pending",
        "reason": "no executable Rust fixture for this role yet",
    }
    row.update(cli=pending, n4a=pending, parity=pending, fold_locality="pending")
    if not steps:
        return
    request = {
        "dataset": dataset(row["role"] == "classifier"),
        "pipeline": {"steps": steps, "candidates": [{}]},
    }
    message = {"schema_version": 1, "fixture": row["fixture"], "request": request}
    row.update(
        operation="refit_predict",
        request=request,
        comparison="same_host_direct",
        tolerance="exact",
    )
    reply = json.loads(
        subprocess.check_output([runner], input=json.dumps(message), text=True)
    )
    if reply["schema_version"] != 1 or reply["fixture"] != row["fixture"]:
        raise ValueError("runner response does not match fixture")
    row.update(cli=reply["cli"], n4a=reply["n4a"])
    expected = request["dataset"]["dataset"]["sample_ids"]

    def valid(cell):
        output = cell.get("output", {})
        values = output.get("values", [])
        return (
            cell["status"] == "pass"
            and output.get("sample_ids") == expected
            and len(values) == len(expected)
            and all(len(v) == 1 and type(v[0]) in (int, float) for v in values)
        )

    match = (
        valid(row["cli"])
        and valid(row["n4a"])
        and row["cli"]["output"] == row["n4a"]["output"]
    )
    row["parity"] = {"status": "pass" if match else "fail"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("crosswalk", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", action="store_true", help="allow pending cells")
    args = parser.parse_args()
    manifest = json.loads(subprocess.check_output([args.runner, "--manifest"]))
    rows = list(inventory(json.loads(args.crosswalk.read_text()), manifest))
    cases = json.loads((HERE / "baseline.json").read_text())
    fixtures = {(case[0]["method_id"], case[0]["role"]): case for case in cases}
    library = Path(os.environ["NIRS4ALL_METHODS_LIB"])
    shared = {
        "schema_version": 1,
        "sdk": "rust",
        "platform": platform.platform(),
        "abi": manifest["abi"],
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "core": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "records.jsonl").open("w") as stream:
        for row in rows:
            measure(
                row, fixtures.pop((row["method_id"], row["role"]), None), args.runner
            )
            print(json.dumps({**shared, **row}, allow_nan=False), file=stream)
    if fixtures or len(cases) == 0:
        raise ValueError(f"unmatched fixture inventory {fixtures}")
    counts = Counter(r["parity"]["status"] for r in rows)
    index = {
        **shared,
        "ids": len({r["method_id"] for r in rows}),
        "generic": len(manifest["methods"]),
        "kinds": Counter(m["kind"] for m in manifest["methods"]),
        "cells": counts,
        "by_role": {
            role: Counter(r["parity"]["status"] for r in rows if r["role"] == role)
            for role in sorted({r["role"] for r in rows})
        },
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index))
    return int(bool(counts["fail"] or (counts["pending"] and not args.baseline)))


if __name__ == "__main__":
    raise SystemExit(main())
