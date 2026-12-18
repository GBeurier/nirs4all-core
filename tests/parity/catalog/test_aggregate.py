"""Source identity checks for the installed catalog comparison."""

import json
from pathlib import Path
from unittest import TestCase

from aggregate import methods_source


class MethodsSourceTests(TestCase):
    def setUp(self):
        self.wheel = json.loads(Path(__file__).with_name("methods-wheel.json").read_text())
        self.manifest = {
            "build": {"revision": "", "version": self.wheel["version"]},
            "abi": self.wheel["abi"],
        }
        self.index = dict(self.manifest, library_sha256=self.wheel["library_sha256"])

    def test_exact_library_keeps_reported_revision(self):
        source = methods_source(self.index, self.manifest)
        self.assertEqual(source["revision"], self.wheel["revision"])
        self.assertEqual(source["source"], "attested_wheel")
        self.assertEqual(self.index["build"]["revision"], "")

    def test_unknown_binary_or_abi_cannot_claim_the_wheel(self):
        with self.assertRaisesRegex(ValueError, "Unidentified"):
            methods_source(dict(self.index, library_sha256="0" * 64), self.manifest)
        with self.assertRaisesRegex(ValueError, "manifest drift"):
            methods_source(dict(self.index, abi="2.30.0"), self.manifest)

    def test_wheel_cannot_override_a_revision(self):
        build = dict(self.manifest["build"], revision="1" * 40)
        index = dict(self.index, build=build)
        with self.assertRaisesRegex(ValueError, "manifest drift"):
            methods_source(index, self.manifest)
        source = methods_source(index, dict(self.manifest, build=build))
        self.assertEqual(source, {"source": "embedded", "revision": "1" * 40})
