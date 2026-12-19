"""Generate additional KS references without importing Core or changing the frozen SDK oracle."""

import json
from pathlib import Path

import numpy as np
from n4m.roles import KennardStone
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = ROOT / "tests/parity/expected"


def main() -> None:
    """Calculate all three extra split positions for the two historical KS fixtures."""
    oracle = json.loads((EXPECTED / "portable_python_oracle.json").read_bytes())
    data = oracle["dataset"]
    x = np.asarray(data["X"]).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"])
    snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    smoothed = savgol_filter(snv, 11, 2, mode="interp", axis=1)
    cases = []
    for name, representations, components in (
        ("portable_kennard_stone_snv_pls", [snv], [4]),
        ("portable_methods_pipeline", [snv, smoothed], [2, 4, 6, 8, 10]),
    ):
        for position, coordinates in enumerate(representations, 1):
            ((train, test),) = KennardStone(test_size=0.3).split(coordinates)
            # Both transforms are row-local. Only the distances depend on
            # splitter placement. PLS always receives the final representation.
            features = representations[-1]
            variants = []
            for count in components:
                model = PLSRegression(n_components=count).fit(features[train], y[train])
                predictions = model.predict(features[test]).ravel()
                variants.append(
                    {
                        "n_components": count,
                        "predictions": predictions.tolist(),
                        "rmse": float(np.sqrt(np.mean((predictions - y[test]) ** 2))),
                    }
                )
            cases.append(
                {
                    "name": name,
                    "prefix_length": position,
                    "split": {
                        "kind": "KennardStone",
                        "trainIndices": train.tolist(),
                        "testIndices": test.tolist(),
                    },
                    "targets": y[test].tolist(),
                    "variants": variants,
                    "selected": {
                        "n_components": min(variants, key=lambda v: v["rmse"])[
                            "n_components"
                        ]
                    },
                }
            )
    output = json.dumps(cases, allow_nan=False, indent=2) + "\n"
    for folder in (EXPECTED, ROOT / "bindings/rust/nirs4all/tests/parity/expected"):
        (folder / "portable_split_order.json").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
