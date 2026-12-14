"""Methods feasibility must precede both native loading and host fitting."""
from pathlib import Path
from unittest.mock import Mock, patch

import dag_ml
import numpy as np
import pytest

from nirs4all_core import methods
from nirs4all_core.methods.multimodal import MethodsMultimodalController
from nirs4all_core.methods.classification import METHOD, SOURCE_ORDER, MethodsMultimodalClassifierController


def _check_fit_refusal(components: int, pca: int, refusal: str, *, regression: bool = False, proposal: int | None = None) -> None:
    ids = ["a", "b", "c", "d", "e", "f"]
    schemas = {
        name: {
            "representation_id": representation,
            "input_shape": [6 if name == "image" else 2],
            "dtype": "float64",
            "identity": "{}",
        }
        for name, representation in zip(
            SOURCE_ORDER, ("signal_1d", "rgb_image", "series_mv", "tabular_mixed"), strict=True
        )
    }
    sources = {
        name: {
            "sample_ids": ids,
            "values": [[1.0, "x"]] * len(ids) if name == "metadata"
            else np.ones((len(ids), *schema["input_shape"])),
            "descriptor": schema,
        }
        for name, schema in schemas.items()
    }
    operator = {
        "type": "N4mMultimodalClassifierPipeline",
        "classification": {"schema_version": 1, "class_labels": [0, 1], "label_names": ["a", "b"]},
        "source_schemas": schemas,
        "recipe": {
            "schema_version": 1,
            "fusion": "early",
            "source_order": ["image"],
            "encoders": {"image": {"kind": "tensor_pca", "n_components": pca, "whiten": False, "random_state": 1}},
            "source_weights": {"image": 1.0},
            "model": {"method_id": METHOD, "params": {"n_components": components, "max_iter": 40}},
        },
    }
    controller_type = MethodsMultimodalClassifierController
    if regression:
        del operator["classification"]
        operator["type"] = "N4mMultimodalPipeline"
        operator["recipe"]["model"] = {
            "method_id": "models.regularized.ridge",
            "params": {"alpha": 1.0, "center_x": True, "center_y": True, "scale_x": False},
        }
        controller_type = MethodsMultimodalController
    controller = controller_type(
        operators={"model": operator}, sources=sources,
        targets={"sample_ids": ids, "values": [0, 1, 0, 1, 0, 1]},
    )
    task = {
        "node_plan": {
            "kind": "model", "node_id": "model", "controller_id": controller.controller_id,
            "controller_version": "1.0.0",
        },
        "phase": "FIT_CV",
        "data_views": {
            partition: {"partition": partition, "sample_ids": rows, "source_ids": list(SOURCE_ORDER)}
            for partition, rows in (("fold_train", ids[:4]), ("fold_validation", ids[4:]))
        },
    }
    if proposal is not None:
        key = "transformers__image__n_components" if regression else "model__n_components"
        task["node_plan"]["params"] = {key: proposal}
    constructor = Mock()
    with patch.dict("sys.modules", {"n4m": Mock(MultimodalClassifierPipeline=constructor, MultimodalPipeline=constructor)}):
        with pytest.raises(ValueError, match=refusal):
            controller.operator(task)
    constructor.assert_not_called()
    assert not controller.audit


def test_classifier_rejects_oversized_proposal_before_fit() -> None:
    _check_fit_refusal(1, 2, "PLS-logistic working set", proposal=4096)


def test_pca_is_bounded_by_inner_fit_rows_even_when_outer_width_and_rows_suffice() -> None:
    # Six available rows and six features, but only four training IDs in this invocation.
    _check_fit_refusal(1, 2, "PCA components exceed raw width or native training scope", regression=True, proposal=5)


def test_classifier_fit_refuses_components_exceeding_scope() -> None:
    _check_fit_refusal(4, 4, "PLS-logistic components exceed a native training scope")


def test_classifier_fit_refuses_components_exceeding_width() -> None:
    _check_fit_refusal(3, 2, "components exceed the declared guaranteed encoded feature width")


@pytest.mark.parametrize("pca", [5, 6])
def test_classifier_fit_refuses_encoder_pca_exceeding_scope(pca: int) -> None:
    _check_fit_refusal(1, pca, "classifier encoder PCA count exceeds a native training scope")


def test_execute_methods_training_refuses_infeasible_plan_before_fit(tmp_path: Path) -> None:
    # Synthetic grouped classification request, re-signed by TrainingRequest::compute_fingerprint
    # after setting model__n_components to the smallest training fold size (24).
    request = (Path(__file__).parent / "fixtures" / "infeasible_classifier.json").read_text()
    # The callback-free lane cannot construct a controller without the runtime.
    # No provider or library is available, so either attempted access would fail differently.
    with pytest.raises(dag_ml.DagMlError, match="PLS-logistic components exceed a native training scope"):
        methods.execute_methods_training_json(
            request, "{}", "{}", "{}", "{}", tmp_path / "absent.so",
            "outcome:test", "run:test", "bundle:test",
        )
