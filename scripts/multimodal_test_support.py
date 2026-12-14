"""Identity checks and typed inputs for the synthetic multimodal replay tests."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def replay_prediction_values(outcome: dict[str, Any], sample_ids: list[str], target_names: list[str]) -> list[float]:
    """Validate one native prediction block and align its rows by exact identity."""
    import dag_ml

    require(isinstance(outcome, dict), "Replay output must be an object")
    outputs = outcome.get("outputs")
    require(isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], dict), "Exactly one replay output required")
    output = outputs[0]
    binding = output.get("binding")
    require(isinstance(binding, dict) and isinstance(binding.get("node_id"), str) and bool(binding["node_id"].strip()), "Replay output binding requires a producer node")
    predictions = output.get("predictions")
    require(isinstance(predictions, list) and len(predictions) == 1 and isinstance(predictions[0], dict), "Exactly one replay prediction block required")
    require(output.get("observation_predictions", []) == [] and output.get("aggregated_predictions", []) == [], "Unexpected additional replay prediction blocks")
    prediction = predictions[0]
    require(isinstance(target_names, list) and len(target_names) == 1 and isinstance(target_names[0], str) and bool(target_names[0]), "Exactly one replay target required")
    require(prediction.get("target_names") == target_names, "Replay prediction target names changed")
    actual_ids, values = prediction.get("sample_ids"), prediction.get("values")
    require(isinstance(sample_ids, list) and isinstance(actual_ids, list) and isinstance(values, list) and len(values) == len(actual_ids), "Replay sample IDs and prediction rows must match")
    for row in values:
        require(isinstance(row, list) and len(row) == 1, "Replay prediction row must have width one")
        require(type(row[0]) in (int, float) and math.isfinite(row[0]), "Replay prediction values must be finite numbers")
    alignment = dag_ml.align_named_source_rows({
        "sample_ids": sample_ids,
        "required_source_ids": [binding["node_id"]],
        "sources": [{"source_id": binding["node_id"], "sample_ids": actual_ids}],
    })
    return [values[index][0] for index in alignment["sources"][0]["row_indices"]]


def python_sources(sources: dict[str, Any]) -> dict[str, Any]:
    return {name: {"sample_ids": source["sample_ids"], "descriptor": source["descriptor"],
                   "values": np.asarray(source["rows"], dtype=np.dtype(source["descriptor"]["dtype"])) if name == "metadata" else np.asarray(source["data"], dtype=np.dtype(source["descriptor"]["dtype"])).reshape(source["shape"])}
            for name, source in sources.items()}
