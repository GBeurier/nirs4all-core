"""Intervene on excluded values and check each installed host's learned state."""

import hashlib
import json
from copy import deepcopy
from unittest import TestCase


def read(root, name):
    return json.loads((root / f"{name}.json").read_bytes())


def prepare(root):
    """Provide one shared set of interventions, preserving all sample identities."""
    train = read(root, "train")
    pipeline = read(root, "pipeline")
    regression = train["dataset"].get("task_type") != "classification"
    if regression:
        train["dataset"]["partitions"]["values"][-2:] = ["test"] * 2
        # Put the better of these two candidates last in this fixture.
        pipeline["candidates"] = [{"alpha": 5.0}, {"alpha": 0.1}]
    masked = deepcopy(train)
    ds = masked["dataset"]
    for row, observed in zip(
        ds["y"]["values"], ds["target_mask"]["values"], strict=True
    ):
        for i, present in enumerate(observed):
            if not present:
                row[i] = 123456
    assert masked != train
    records = {"base": train, "masked": masked}
    if regression:
        changed = deepcopy(train)
        ds = changed["dataset"]
        ds["y"]["values"][-2:] = [[1000.0, -50.0], [-999.0, 5000.0]]
        for spectrum in ds["sources"][0]["array"]["values"][-2:]:
            spectrum[1] += 1000
        records["heldout"] = changed
    for name, value in [
        *records.items(),
        ("pipeline", pipeline),
        ("cases", list(records)),
    ]:
        (root / f"scope-{name}.json").write_text(json.dumps(value, allow_nan=False))


def fit_python(root):
    from nirs4all_core import run_multimodal

    for case in read(root, "scope-cases"):
        model = run_multimodal(
            read(root, f"scope-{case}"),
            read(root, "scope-pipeline"),
            read(root, "policies"),
            run_id=f"run:scope:python:{case}",
        )
        model.export(root / f"scope-python-{case}.json")


def compare(before, after):
    """Exclude request fingerprints, provenance, wall time and run identifiers."""
    for key in (
        "training_influence",
        "oof_averages",
        "ensemble_averages",
        "score_set",
        "selected_variant_id",
    ):
        assert before[key] and before[key] == after[key], key
    assert before["effective_plan"]["fold_set"] == after["effective_plan"]["fold_set"]
    state = before["execution_bundle"]["raw_artifact_payloads"]
    assert state and all(state.values())
    assert state == after["execution_bundle"]["raw_artifact_payloads"], "refit state"


def verify(root, hosts):
    cases = read(root, "scope-cases")
    dataset = read(root, "scope-base")["dataset"]
    ids = dataset["sample_ids"]
    regression = "heldout" in cases
    pool = ids[:-2] if regression else ids

    def outcomes(host, case):
        record = read(root, f"scope-{host}-{case}")
        targets = record["target_models"]
        assert [t["target_name"] for t in targets] == dataset["target_names"]
        return [t["model"]["training_outcome"] for t in targets]

    for host in hosts:
        baseline = outcomes(host, "base")
        for case in cases[1:]:
            for i, (before, after) in enumerate(
                zip(baseline, outcomes(host, case), strict=True)
            ):
                assert after["run_id"] == f"run:scope:{host}:{case}:target:{i}"
                assert before["effective_plan"]["fold_set"]["sample_ids"] == sorted(
                    pool
                )
                compare(before, after)
                if regression:
                    assert all(
                        set(entry["physical_sample_ids"]) <= set(pool)
                        for entry in before["training_influence"]["entries"]
                    )
                    scores = {
                        r["variant_id"]: r["metrics"]["rmse"]
                        for r in before["score_set"]["reports"]
                        if r["partition"] == "validation" and r["fold_id"] == "avg"
                    }
                    assert len(scores) == len(set(scores.values())) == 2
                    assert min(scores, key=scores.get) == before["selected_variant_id"]
                if case == "heldout":
                    assert before["data_identities"] != after["data_identities"]
                if host == "python" and i == 0:
                    damaged = deepcopy(after)
                    damaged["execution_bundle"]["raw_artifact_payloads"] = {}
                    with TestCase().assertRaisesRegex(AssertionError, "refit state"):
                        compare(before, damaged)
            yield {
                "host": host,
                "operation": "fit_scope",
                "case": case,
                "outcome": "passed",
                "artifact_sha256": hashlib.sha256(
                    (root / f"scope-{host}-{case}.json").read_bytes()
                ).hexdigest(),
            }
