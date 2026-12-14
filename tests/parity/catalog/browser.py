"""One real, offline Chromium page for both sides of each WASM comparison."""

import atexit
import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from hosts import normalize_direct, project
from playwright.sync_api import sync_playwright


class Browser:
    def __init__(self, runner, entry):
        self.runner = runner
        root = Path(__file__).resolve().parents[3] / "bindings/wasm"
        modules = root / "node_modules"
        roots = {
            "src": root / "src",
            "native": root / "native",
            "yaml": modules / "yaml/browser",
            "methods": modules / "@nirs4all/methods/dist",
            "io": modules / "@nirs4all/io-wasm",
        }
        imports = {
            "nirs4all": "/src/index.js",
            "yaml": "/yaml/index.js",
            "@nirs4all/methods": "/methods/index.js",
            "@nirs4all/io-wasm/public-dataset": "/io/public-dataset.mjs",
        }

        def serve(route):
            path = urlparse(route.request.url).path
            if path == "/":
                route.fulfill(
                    content_type="text/html",
                    body='<script type="importmap">'
                    + json.dumps({"imports": imports})
                    + "</script>",
                )
                return
            if path == "/entry.mjs":
                file = entry
            else:
                key, _, part = path[1:].partition("/")
                if key not in roots or ".." in part:
                    route.abort()
                    return
                file = roots[key] / part
            if not file.is_file():
                route.abort()
                return
            route.fulfill(
                path=file,
                content_type="application/wasm"
                if file.suffix == ".wasm"
                else "text/javascript",
            )

        self.driver = sync_playwright().start()
        self.browser = self.driver.chromium.launch(args=["--disable-dev-shm-usage"])
        atexit.register(self.close)
        self.page = self.browser.new_page()
        self.page.route("**/*", serve)
        self.page.on("pageerror", lambda e: print(str(e)[:500]))
        self.page.goto("http://localhost/")
        self.manifest = self.page.evaluate(
            "async () => (window.catalog = await import('/entry.mjs')).inventory()"
        )
        self.manifest["build"]["browser"] = "Chromium " + self.browser.version

    def close(self):
        self.browser.close()
        self.driver.stop()

    def __call__(self, message):
        case, fits = message["request"], message["direct"]
        reply = json.loads(
            self.page.evaluate("s => catalog.run(s)", json.dumps(message))
        )
        if any(reply[key] != message[key] for key in ("schema_version", "fixture")):
            raise ValueError("browser response does not match fixture")
        for key in ["cli", "n4a"]:
            cell = reply[key]
            if cell["status"] != "pass":
                continue
            try:
                if key == "n4a":
                    record = cell.pop("record")
                    cell["output"] = project(
                        case,
                        record,
                        cell.pop("cold", None),
                        cell.pop("prob", None),
                        self.runner,
                    )
                elif (
                    "pipeline" in case
                    and case["pipeline"]["steps"][-1]["role"] == "augmenter"
                ):
                    cell["output"] = normalize_direct(
                        case, fits, cell["output"], self.runner
                    )
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                subprocess.CalledProcessError,
            ) as error:
                reply[key] = {"status": "fail", "reason": str(error)}
        return reply
