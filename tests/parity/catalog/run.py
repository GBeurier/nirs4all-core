"""Generate the catalog denominator from the owner crosswalk and the loaded ABI."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path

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
            "target_names": ["response"],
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


def materialize(steps):
    steps = deepcopy(steps)
    first = steps[0]
    record = dataset(first["role"] == "classifier")
    data = record["dataset"]
    source = data["sources"][0]
    ids = data["sample_ids"]
    x = source["array"]["values"]
    keys = [f"f{j}" for j in range(8)]
    source["feature_names"] = keys
    axis = [900 + 5 * j for j in range(8)]
    source["axis_coordinates"] = {"wavelength": axis}
    source["axis_units"] = {"wavelength": "nm"}
    numbers = {
        "weight": [1 + i % 5 for i in range(24)],
        "temperature": [i * i % 17 for i in range(24)],
        "inner": [i % 3 for i in range(24)],
        "group": [i // 4 for i in range(24)],
    }
    assignments = [0, 0, 1, 1, 2, 2, 3, 3]
    aux = {
        "feature_groups": dict(zip(keys, assignments)),
        "metadata": {
            name: {ids[i]: v[i] for i in reversed(range(24))}
            for name, v in numbers.items()
        },
    }
    mapping = first.get("fit_inputs", {})
    domain = mapping.get("target_domain", mapping.get("X_target"))
    paired = [
        [u * (1 + j / 16) + i % 3 for j, u in enumerate(row)] for i, row in enumerate(x)
    ]
    if domain:
        independent = domain == "reference"
        aux["domains"] = {
            domain: {
                "mode": "independent" if independent else "paired",
                "feature_ids": keys,
                "rows": {
                    (f"ref{i:02}" if independent else ids[i]): paired[i]
                    for i in reversed(range(24))
                },
            }
        }
    request = {"dataset": record, "pipeline": {"steps": steps, "candidates": [{}]}}
    if mapping:
        request["operands"] = aux
    fits = []
    all_rows = list(range(24))
    for k, (fit, probe) in enumerate(
        [
            (all_rows, all_rows),
            (all_rows[1::2], all_rows[::2]),
            (all_rows[::2], all_rows[1::2]),
        ]
    ):
        direct = {
            "x": [x[i] for i in fit],
            "y": [data["y"]["values"][i] for i in fit],
            "probe": [x[i] for i in probe],
            "sample_ids": [ids[i] for i in probe],
        }
        for key in ["sample_weight", "external_parameter", "groups", "fold_ids"]:
            if key in mapping:
                direct[key] = [numbers[mapping[key]["metadata"]][i] for i in fit]
        if "blocks" in mapping:
            direct["blocks"] = [3, 5]
        if "feature_groups" in mapping:
            direct["feature_groups"] = assignments
        if "axis" in mapping:
            direct["axis"] = axis
        if domain:
            direct["target_domain"] = (
                paired if independent else [paired[i] for i in fit]
            )
        if "draws" in mapping:
            n = len(fit)
            direct["draws"] = [
                [(i * i + 3 * i + j) % n for i in range(n)] for j in [1, 2]
            ]
            mapping["draws"].append(
                {
                    "node_id": "model:pls",
                    "candidate": first["params"],
                    "phase": "FIT_CV" if k else "REFIT",
                    "fold_id": f"core.fold.{k - 1}" if k else None,
                    "sample_ids": [ids[i] for i in fit],
                    "records": direct["draws"],
                }
            )
        fits.append(direct)
    return request, fits


def compare(reply, fits):
    if any(reply[key]["status"] != "pass" for key in ["cli", "n4a"]):
        return False
    expected = [{"sample_ids": f["sample_ids"]} for f in fits]
    direct = reply["cli"]["output"]
    sdk = reply["n4a"]["output"]
    if len(direct) != 3 or len(sdk) != 2:
        return False
    for block, identities in zip(direct, expected):
        if (
            block["sample_ids"] != identities["sample_ids"]
            or len(block["values"]) != len(block["sample_ids"])
            or not all(
                len(v) == 1 and type(v[0]) in (int, float) for v in block["values"]
            )
        ):
            return False
    oof = {key: direct[1][key] + direct[2][key] for key in ("sample_ids", "values")}
    return sdk == [direct[0], oof]


def measure(row, steps, runner):
    pending = {
        "status": "pending",
        "reason": "no executable Rust fixture for this role yet",
    }
    row.update(cli=pending, n4a=pending, parity=pending, fold_locality="pending")
    if not steps:
        return
    request, fits = materialize(steps)
    for fit in fits:
        fit["first_uses_y"] = "y" in row["inputs"]
    message = {
        "schema_version": 1,
        "fixture": row["fixture"],
        "request": request,
        "direct": fits,
    }
    row.update(
        operation="cv_refit_predict",
        request=request,
        direct=fits,
        comparison="same_host_direct",
        tolerance="exact",
    )
    reply = json.loads(
        subprocess.check_output([runner], input=json.dumps(message), text=True)
    )
    if reply["schema_version"] != 1 or reply["fixture"] != row["fixture"]:
        raise ValueError("runner response does not match fixture")
    row.update(cli=reply["cli"], n4a=reply["n4a"])
    match = compare(reply, fits)
    row["parity"] = {"status": "pass" if match else "fail"}
    if not match:
        return
    # Change one excluded validation observation per fold. All the other
    # validation rows remain fixed probes for the same training population.
    row["fold_locality"] = "pass"
    row["perturbations"] = []
    for fold in (0, 1):
        changed = deepcopy(message)
        source = changed["request"]["dataset"]["dataset"]
        source["sources"][0]["array"]["values"][fold][1] += 256
        y = source["y"]["values"]
        y[fold] = 1 - y[fold] if row["role"] == "classifier" else y[fold] + 1024
        changed["direct"] = []
        check = json.loads(
            subprocess.check_output([runner], input=json.dumps(changed), text=True)
        )["n4a"]
        probe = fits[fold + 1]["sample_ids"][1:]

        def fixed(cell, probe):
            ids = cell["output"][1]["sample_ids"]
            return [cell["output"][1]["values"][ids.index(key)] for key in probe]

        passed = check["status"] == "pass" and fixed(check, probe) == fixed(
            row["n4a"], probe
        )
        row["perturbations"].append(
            {
                "fold": fold,
                "changed": source["sample_ids"][fold],
                "probes": probe,
                "pass": passed,
            }
        )
        if not passed:
            row["fold_locality"] = "fail"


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
    cases += json.loads((HERE / "operands.json").read_text())
    fixtures = {(case[0]["method_id"], case[0]["role"]): case for case in cases}
    if len(fixtures) != len(cases):
        raise ValueError("duplicate primary method-role fixture")
    library = Path(os.environ["NIRS4ALL_METHODS_LIB"])
    shared = {
        "schema_version": 1,
        "sdk": "rust",
        "platform": platform.platform(),
        "abi": manifest["abi"],
        "build": manifest["build"],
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
    conditional = next(
        r
        for r in rows
        if r["method_id"] == "preprocessing.orthogonalization.epo"
        and r["role"] == "transformer"
    )
    conditional = {key: conditional[key] for key in ("method_id", "role", "inputs")}
    conditional["fixture"] = "catalog.epo.groups.v1"
    measure(
        conditional,
        [
            {
                "method_id": conditional["method_id"],
                "role": "transformer",
                "params": {"differences": "groups"},
                "fit_inputs": {"groups": {"metadata": "group"}},
            },
            {
                "method_id": "models.regularized.ridge",
                "role": "regressor",
                "params": {},
            },
        ],
        args.runner,
    )
    (args.output / "conditional.json").write_text(json.dumps({**shared, **conditional}))
    with (args.output / "inventory.tsv").open("w") as stream:
        print(
            "method_id",
            "role",
            "route",
            "rust_parity",
            "fold_locality",
            "required_inputs",
            sep="\t",
            file=stream,
        )
        for row in rows:
            required = [
                name for name, usage in row["inputs"].items() if usage == "required"
            ]
            print(
                row["method_id"],
                row["role"],
                row["route"],
                row["parity"]["status"],
                row["fold_locality"],
                ",".join(required) or "-",
                sep="\t",
                file=stream,
            )
    counts = Counter(r["parity"]["status"] for r in rows)
    index = {
        **shared,
        "ids": len({r["method_id"] for r in rows}),
        "generic": len(manifest["methods"]),
        "kinds": Counter(m["kind"] for m in manifest["methods"]),
        "cells": counts,
        "conditional": conditional["parity"],
        "locality": Counter(r["fold_locality"] for r in rows + [conditional]),
        "by_role": {
            role: Counter(r["parity"]["status"] for r in rows if r["role"] == role)
            for role in sorted({r["role"] for r in rows})
        },
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index))
    return int(
        bool(
            counts["fail"]
            or conditional["parity"]["status"] != "pass"
            or index["locality"]["fail"]
            or (counts["pending"] and not args.baseline)
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
