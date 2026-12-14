import sys
import unittest
from runpy import run_module
from types import SimpleNamespace
from unittest.mock import patch

import nirs4all_core as n4core


class UpstreamRegistryTests(unittest.TestCase):
    def test_expected_upstream_keys_are_registered(self) -> None:
        self.assertEqual(
            list(n4core.upstreams),
            ["dag_ml", "dag_ml_data", "formats", "io", "datasets", "methods"],
        )

    def test_status_is_serializable(self) -> None:
        status = n4core.upstream_status()
        self.assertEqual(len(status), 6)
        self.assertIn("available", status[0])
        self.assertIn("role", status[0])

    def test_lazy_proxy_points_to_registered_upstream(self) -> None:
        with patch("nirs4all_core.methods.require_upstream", return_value=SimpleNamespace(identity="owner")) as resolve:
            self.assertEqual(n4core.methods.identity, "owner")
            resolve.assert_called_once_with("methods")

    def test_methods_candidates_include_current_python_bindings(self) -> None:
        self.assertIn("nirs4all_methods", n4core.upstreams["methods"].candidates)
        self.assertIn("pls4all", n4core.upstreams["methods"].candidates)

    def test_missing_multimodal_dependencies_point_to_core_extra(self) -> None:
        hint = r"nirs4all-core\[multimodal\]"
        for name in ("multimodal", "multimodal_replay"):
            module = f"nirs4all_core.methods.{name}"
            with self.subTest(module=module), patch.dict(sys.modules, {"numpy": None}):
                sys.modules.pop(module, None)
                with self.assertRaisesRegex(ImportError, hint):
                    run_module(module)

        with patch.dict(sys.modules, {"n4m": None, "numpy": SimpleNamespace()}):
            sys.modules.pop("nirs4all_core.methods.multimodal", None)
            controller = run_module("nirs4all_core.methods.multimodal")
            with self.assertRaisesRegex(ImportError, hint):
                controller["_methods_pipeline"]()

    def test_require_upstream_resolves_an_owner_submodule(self) -> None:
        owner = SimpleNamespace(__name__="json")
        with patch("nirs4all_core._upstreams.import_upstream", return_value=owner):
            module = n4core.require_upstream("dag_ml", submodule="decoder")
        self.assertEqual(module.__name__, "json.decoder")

    def test_unknown_upstream_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            n4core.import_upstream("unknown")

    def test_local_implementation_registry_delegates_to_dag_ml(self) -> None:
        registry = SimpleNamespace(
            register_loss=lambda *_args, **_kwargs: None,
            register_metric=lambda *_args, **_kwargs: None,
            bind_training_loss=lambda *_args, **_kwargs: None,
        )
        module = SimpleNamespace(LocalImplementationRegistry=lambda: registry)
        with patch("nirs4all_core._upstreams.require_upstream", return_value=module):
            self.assertIs(n4core.local_implementation_registry(), registry)

    def test_local_implementation_registry_rejects_old_dag_ml(self) -> None:
        with patch(
            "nirs4all_core._upstreams.require_upstream",
            return_value=SimpleNamespace(),
        ):
            with self.assertRaisesRegex(ImportError, "upgrade dag-ml"):
                n4core.local_implementation_registry()

    def test_local_implementation_registry_rejects_old_registry_surface(self) -> None:
        module = SimpleNamespace(LocalImplementationRegistry=lambda: SimpleNamespace())
        with patch("nirs4all_core._upstreams.require_upstream", return_value=module):
            with self.assertRaisesRegex(ImportError, "register_loss, register_metric, bind_training_loss"):
                n4core.local_implementation_registry()


if __name__ == "__main__":
    unittest.main()
