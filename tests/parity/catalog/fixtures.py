"""Positive fixture inputs. Algorithm-specific values live only in test data."""

REQUIRED = {
    "op_kinds": [0],
    "param_offsets": [0, 0],
    "chain_offsets": [0, 1],
    "top_k": 3,
    "n_unique_per_block": [1, 1],
    "n_components_per_block": [1, 1],
    "mode_j": 2,
    "mode_k": 4,
    "window_size": 8,
    "n_neighbors": 6,
    "kernel_size": 3,
    "alphas": [0.5],
    "sigmas": [1.0],
    "white_reference": [50.0] * 8,
    "edges": [0.0, 10.0, 25.0, 50.0],
    "splices": [917.5],
    "start": 1,
    "end": 6,
    "num_samples": 6,
    "probabilities": [0.25, 0.5, 0.75],
    "offsets": [0, 6, 12, 24],
    "n_clusters_a": 2,
    "n_clusters_b": 2,
    "base_intercepts": [0.5, 0.125],
    "meta_weights": [0.25, 0.75],
    "meta_intercept": [0.0],
}

PARAMS = {
    "splitters.kennard_stone": {"test_size": 0.25},
}


def fixture(row):
    role = row["role"]
    if role in ("dedicated", "composition", "generic"):
        return None
    name = row["method_id"]
    step = {
        "method_id": name,
        "role": role,
        "params": {k: REQUIRED[k] for k in row["required_params"]}
        | PARAMS.get(name, {}),
    }
    if row["retention"]:
        step["allow_training_rows_in_artifact"] = True
    if role == "augmenter":
        step["augmentation_policy"] = {
            "sample_scope": "train_only",
            "feature_scope": "none",
        }
    available = {
        "target_domain": "standards",
        "axis": {"source": True, "unit": "nm"},
        "blocks": [3, 5],
        "feature_groups": {"source": True},
        "groups": {"relations": True},
    }
    inputs = {
        k: available[k]
        for k, v in row["inputs"].items()
        if v == "required" and k in available
    }
    if inputs:
        step["fit_inputs"] = inputs
    return [step]


def procedure(row, scope=0, paired=False):
    """Build ordered native arguments and separately keyed chart sources."""
    import random

    name = row["method_id"]
    params = {k: REQUIRED[k] for k in row["required_params"]}
    n = 48 if name != "diagnostics.factor_association_exact" else 10
    width = {
        "aom_pop.linear_stack_compress": 2,
        "diagnostics.bh_adjust": 1,
        "diagnostics.holm_adjust": 1,
        "diagnostics.correlation_test": 1,
        "diagnostics.regression_metrics": 1,
        "diagnostics.regression_scores": 1,
        "model_selection.normalize_loss": 1,
        "model_selection.relative_gain": 2,
        "utilities.ragged_summary": 1,
    }.get(name, 12)
    indices = list(range(n)) if not scope else list(range(scope - 1, n, 2))
    ids = [f"s{7 * i + 3:04}" for i in indices]
    population = [
        [
            ((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37 / 64 + (i + 1) / 256
            for j in range(width)
        ]
        for i in range(n)
    ]
    x = [population[i] for i in indices]
    if name == "utilities.ragged_summary":
        params["offsets"] = [0, 5, 12, len(ids)]
    step = {"role": "procedure", "method_id": name, "params": params}
    operation = {"method_id": name, "params": params, "sample_ids": ids}
    fit = {
        "train_ids": ids,
        "x": x,
        "y": [],
        "probe": [],
        "sample_ids": ids,
        "first_uses_y": False,
    }
    for key in ["groups", "labels", "fold_ids"]:
        if row["inputs"].get(key) == "required":
            v = [
                i % 5
                if key == "fold_ids"
                else i // 2 % 2
                if key == "labels"
                else i // 4 % 2
                for i in indices
            ]
            operation[key] = {"sample_ids": ids[::-1], "values": v[::-1]}
            fit[key] = v
    if row["inputs"].get("y") == "required":
        y = [v[0] * 2 - v[-1] / 2 + 0.125 for v in x]
        fit.update(y=y, first_uses_y=True)
        operation["y"] = {"sample_ids": ids[::-1], "y": y[::-1], "cols": 1}
    if row["inputs"].get("target_domain") == "required":
        ref = [[u * 1.1 + 0.05 for u in v] for v in x]
        if paired:
            params["paired"] = True
        operation["target_domain"] = [
            "paired" if paired else "independent",
            {
                "sample_ids": ids[::-1] if paired else ["ref" + v for v in ids],
                "x": [cell for row in (ref[::-1] if paired else ref) for cell in row],
                "cols": width,
            },
        ]
        fit["target_domain"] = ref
    if "draws" in row["inputs"]:
        rng = random.Random(135)
        fit["draws"] = [
            rng.sample(range(len(ids)), len(ids))
            for _ in range(row["defaults"]["n_permutations"])
        ]
        operation["draws"] = {
            "node_id": "chart:procedure",
            "phase": "REFIT",
            "sample_ids": ids,
            "candidate": params,
            "records": fit["draws"],
        }
    source = {
        "sample_ids": [f"s{7 * i + 3:04}" for i in range(n)],
        "x": [cell for row in population for cell in row],
        "cols": width,
    }
    return {"operation": operation, "source": source, "pipeline": {"steps": [step]}}, [
        fit
    ]


SHAPES = {
    "models.ensembles.random_subspace_pls": (48, 16),
    "models.multiblock.o2pls": (48, 16),
    "preprocessing.alignment.cow_align": (24, 128),
    "preprocessing.scatter.emsc": (24, 32),
    "selection.bipls": (48, 20),
    "selection.bve": (64, 16),
    "selection.interval_select": (48, 30),
    "selection.ipw": (64, 16),
    "selection.irf": (48, 32),
    "selection.iriv": (64, 16),
    "selection.randomization": (64, 16),
    "selection.rep": (64, 16),
    "selection.sipls": (48, 30),
    "selection.t2": (64, 16),
}
