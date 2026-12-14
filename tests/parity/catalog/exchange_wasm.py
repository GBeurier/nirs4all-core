"""Cross-load the same N4ME states without refitting at the destination."""

import json
from pathlib import Path

from browser import Browser
from operations import execute
from run import dataset, materialize


def compare(source, result):
    expected = source["outputs"][0]["predictions"][0]
    got = result["outputs"][0]["predictions"][0]
    assert all(got[k] == expected[k] for k in ("target_names", "sample_ids"))
    errors = [
        abs(a - b)
        for u, v in zip(expected["values"], got["values"], strict=True)
        for a, b in zip(u, v, strict=True)
    ]
    assert max(errors) < 1e-12
    return max(errors)


if __name__ == "__main__":
    browser = Browser(None, Path(__file__).with_name("catalog_wasm.mjs"))
    print(browser.manifest["build"])
    probe = dataset(False, n=5)
    raw = probe["dataset"]
    source = raw["sources"][0]
    names = [f"new{i}" for i in range(5)]
    source["sample_ids"] = raw["sample_ids"] = probe["origin_ids"] = names
    x = [[v + 0.03125 for v in row] for row in source["array"]["values"]]
    source["array"]["values"] = x
    raw["y"] = None
    raw["partitions"].update(dtype="<U7", values=["predict"] * len(names))

    def native_predict(model):
        return execute(
            "pipeline-predict", {"model": model, "sample_ids": names, "x": x}
        )

    def browser_predict(model):
        return browser.page.evaluate(
            "([text,data])=>catalog.exchange(text,data)", [json.dumps(model), probe]
        )

    for method, params in [
        ("models.regularized.ridge", {"alpha": 0.1}),
        ("models.pls.pls_regression", {"n_components": 2}),
    ]:
        case, _ = materialize(
            [
                {
                    "method_id": "preprocessing.scaling.standard_scale",
                    "role": "transformer",
                    "params": {},
                },
                {"method_id": method, "role": "regressor", "params": params},
            ]
        )
        train = case["dataset"]["dataset"]["sources"][0]
        for field in ("feature_names", "axis_units", "axis_coordinates"):
            source[field] = train[field]
        wasm = json.loads(
            browser.page.evaluate("data=>catalog.exchange(null,data)", case)
        )
        native = execute("pipeline-run", case)
        print(
            method,
            "WASM to native",
            compare(browser_predict(wasm), native_predict(wasm)),
            "native to WASM",
            compare(native_predict(native), browser_predict(native)),
        )
