# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0033. Rebuild CPU evidence and challenge joins, display counts and the offline boundary."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import debug_archive as archive
import ir_debug as app
from lowering_demo import run as run_mixed
from packed_binding import sha


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class Viewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.mixed = cls.root / "mixed"
        run_mixed(cls.mixed)
        cls.sample = app.example()

    def setUp(self):
        self.directory = self.root / self._testMethodName
        self.directory.mkdir()
        for path in (self.mixed / "candidate").iterdir():
            (self.directory / path.name).write_bytes(path.read_bytes())
        self.log = self.directory / "execution.json"
        self.index = self.directory / "origins.json"

    def test_standard_library_offline_and_repeatable(self):
        html = self.directory / "out.html"
        root = self.directory / "ir"
        command = [sys.executable, "-I", "-S", app.__file__, "--output", str(html), "--ir-dir", str(root)]
        subprocess.run(command, check=True, cwd=self.directory, capture_output=True)
        files = list(root.glob("*/*.mlir"))
        self.assertEqual(len(files), 34)
        for path in files:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual, self.sample[int(path.parent.name)]["stages"][path.stem])
        with self.assertRaises(FileExistsError):
            app.export_ir(root, self.sample)
        page = html.read_text()
        self.assertEqual(page, app.render(self.sample, bundled=True))
        self.assertNotEqual(
            subprocess.run(command, check=False, cwd=self.directory, capture_output=True).returncode, 0
        )
        self.assertEqual(page, html.read_text())
        self.assertIn("default-src 'none'", page)
        for tag, name in (("style", "viewer.css"), ("script", "viewer.js")):
            body = page.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
            self.assertEqual(body, (app.UI / name).read_text())
            self.assertIn(f"'sha256-{app.checksum(body)}'", page)
        self.assertNotRegex(page, r"<(?:script|link|img) [^>]*(?:src|href)=")

    def test_bundled_projection_matches_fresh_mixed_batch(self):
        baseline = archive.project(self.mixed / "baseline")
        actual = archive.project(self.directory, example=True)
        expected = self.sample[2]
        self.assertEqual(actual, {**expected, "registered": bool(os.environ.get("RSI_OPT"))})
        self.assertEqual([r["published"] for r in actual["rows"]], [{"A": 3}, {"C": 4}])
        self.assertEqual(baseline["stages"]["00-model"], actual["stages"]["00-model"])
        self.assertEqual(baseline["writes"]["layer3"]["banks"], [0, 1])
        self.assertEqual(actual["writes"]["layer3"]["banks"], [1, 0])

    def test_example_inventory_and_independent_observations(self):
        self.assertEqual([len(r["rows"]) for r in self.sample], [5, 4, 2, 7])
        for run in self.sample:
            self.assertEqual(run["stages"], {name: sha(text) for name, text in run["ir"].items()})
            self.assertEqual(run["writes"]["layer3"]["from"][0]["slot"], "layer3.k")
            self.assertEqual(run["writes"]["layer3"]["results"][0], 7)
            for row in run["rows"]:
                self.assertEqual(row["bound"], run["stages"]["05-bound"])
                self.assertEqual(row["replays"], sum(s.startswith("segment.") for s in row["submit_returns"]))
                if row["abort"]:
                    self.assertFalse(row["published"])
        candidate, baseline, _, gpu = self.sample
        self.assertEqual(
            candidate["rows"][0]["independent_returns"], {"torch.mlp": 23, "torch.mlp.up_first@1": 1}
        )
        self.assertEqual(baseline["rows"][0]["independent_returns"], {"torch.mlp": 24})
        self.assertEqual(gpu["profile"]["windows"], [3, 4])
        self.assertEqual([sum(k) for k in gpu["profile"]["kernels"]], [1956, 1956])
        self.assertEqual(gpu["rows"][2]["frame"]["axes"], [[15] * 3])
        self.assertEqual(gpu["rows"][2]["frame"]["positions"], [71])
        self.assertEqual(gpu["rows"][5]["submit_returns"], ["update", "segment.0"])

    def test_unknown_without_execution(self):
        self.log.unlink()
        data = archive.project(self.directory)
        self.assertEqual(data["rows"], [])
        self.assertIsNone(data["profile"])
        write(self.log, [])
        with self.assertRaisesRegex(ValueError, "empty"):
            archive.project(self.directory)

    def test_versions_and_unsafe_json(self):
        data = archive.record(self.index)
        for key, value in (
            ("schema", "lowering@2"),
            ("entry", "qwen35.packed_extend@2"),
            ("generation", True),
            ("generation", 2**53),
            ("generation", float("nan")),
            ("target", "torch-cuda"),
            ("precision", "unrecognized"),
            ("passes", "custom"),
        ):
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                write(self.index, {**data, key: value})
                archive.project(self.directory)
        self.index.write_text('{"schema":"old","schema":"lowering@1"}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            archive.project(self.directory)

    def test_stage_digest_cannot_bless_wrong_private_ticket(self):
        path = self.directory / "03-private.mlir"
        data = archive.record(self.index)
        before = path.read_text()
        after = before.replace(
            "@write_layer3(%2, %arg1, %arg8, %arg9)", "@write_layer3(%2, %arg1, %arg9, %arg8)"
        )
        self.assertNotEqual(before, after)
        path.write_text(after)
        with self.assertRaisesRegex(ValueError, "digest"):
            archive.project(self.directory)
        data["stages"][5]["sha256"] = sha(after)
        write(self.index, data)
        with patch.dict(os.environ, RSI_OPT=""), self.assertRaisesRegex(ValueError, "private stage operands"):
            archive.project(self.directory)

    def test_untrusted_layout_never_interpreted(self):
        name = self.directory / "01-layout.mlir"
        name.write_text(name.read_text() + "\n// arbitrary input")
        index = archive.record(self.index)
        index["stages"][3]["sha256"] = sha(name.read_text())
        write(self.index, index)
        with (
            patch("check_lowering.Rules", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "template"),
        ):
            archive.project(self.directory)

    def test_untrusted_request_and_markup(self):
        payload = '</script><img src=x onerror="window.attacked=true">&\u2028\u2029'
        log = archive.record(self.log)
        log[0]["views"][0]["seq"] = payload
        log[0]["published"] = {payload: 3}
        write(self.log, log)
        (self.directory / "sitecustomize.py").write_text("raise Exception('archive imported')")
        data = archive.project(self.directory)
        self.assertNotIn("window.attacked", json.dumps(data))
        self.assertEqual(data["rows"][0]["published"], {"Q1": 3})
        data["ir"]["04-plan"] += payload
        page = app.render([data])
        self.assertEqual(page.count("</script>"), 2)
        body = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)[1]
        self.assertNotRegex(body, "[<>&]")
        self.assertEqual(json.loads(body)["runs"], [data])

    def test_link_and_traversal_rejected(self):
        self.log.unlink()
        self.log.symlink_to(self.mixed / "candidate/execution.json")
        with self.assertRaisesRegex(ValueError, "regular file"):
            archive.project(self.directory)
        self.log.unlink()
        index = archive.record(self.index)
        index["stages"][0]["file"] = "../outside.mlir"
        write(self.index, index)
        with self.assertRaisesRegex(ValueError, "digest"):
            archive.project(self.directory)

    def test_inconsistent_receipts(self):
        rows = archive.record(self.log)
        for key, value in (
            ("calls", True),
            ("calls", 2),
            ("abort", 0),
            ("published", {"B": 2}),
            ("bound", "foreign"),
            ("guard", "graph"),
            ("waited", True),
            ("replays", 1),
            ("private_returns", []),
            ("model_returns", []),
            ("independent_returns", {"torch.mlp": 24}),
            ("quarantined", True),
            ("frame", {**rows[0]["frame"], "readouts": [False]}),
        ):
            with (
                self.subTest(field=key, value=value),
                patch.dict(os.environ, RSI_OPT=""),
                self.assertRaises(ValueError),
            ):
                write(self.log, [{**rows[0], key: value}, rows[1]])
                archive.project(self.directory)

    def test_graph_causality_and_incarnations(self):
        gpu = self.sample[3]
        index = {"stage_private": gpu["writes"]}

        def check(rows):
            archive.check_history(index, rows, 262144, {1}, SimpleNamespace(capacity=128), True)

        check(gpu["rows"])
        for i, key, value in (
            (3, "generation", 0),
            (5, "private_returns", ["layer0"]),
            (5, "host_returns", ["pack", "acquire", "invoke"]),
            (5, "quarantined", True),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                rows = deepcopy(gpu["rows"])
                rows[i][key] = value
                check(rows)
        for key in ("version", "epoch", "length"):
            rows = deepcopy(gpu["rows"])
            rows[6]["views"][0][key] -= 1
            with self.assertRaisesRegex(ValueError, "stale"):
                check(rows)
        for axes in ([], [[16, 16]], [[16, 16, 17]], [[72] * 3]):
            rows = deepcopy(gpu["rows"])
            rows[3]["frame"]["axes"] = axes
            with self.assertRaises(ValueError):
                check(rows)

    def test_profile_window_arithmetic(self):
        gpu = self.sample[3]
        root = self.directory
        api = root / "stats_cuda_api_sum.csv"
        api.write_text("Name,Num Calls\ncudaGraphLaunch,14\n")
        (root / "stats_nvtx_pushpop_sum.csv").write_text("Range,Instances\n:rsi.image.submit,2\n")
        kernels = [n for span in gpu["profile"]["kernels"] for n in span]
        observed = {
            "runtime_launches": 14,
            "launches_per_range": [7, 7],
            "kernels_per_launch": kernels,
            "distinct_nodes": 1956,
            "one_owner": True,
            "same_nodes": True,
            "graph_kernels": 3912,
        }
        path = root / "observed.json"
        write(path, observed)
        self.assertEqual(archive.windows(root, gpu["rows"], [3, 4])["kernels"], gpu["profile"]["kernels"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            archive.windows(root, gpu["rows"], [4, 5])
        for key, value in (
            ("runtime_launches", 21),
            ("launches_per_range", [6, 8]),
            ("one_owner", 1),
            ("graph_kernels", 1956),
            ("distinct_nodes", 3912),
            ("same_nodes", False),
            ("kernels_per_launch", kernels[::-1][:7] + kernels[7:]),
        ):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Nsight"):
                write(path, {**observed, key: value})
                archive.windows(root, gpu["rows"], [3, 4])
        write(path, observed)
        api.write_text("Name,Num Calls\ncudaGraphLaunch,13\n")
        with self.assertRaisesRegex(ValueError, "Nsight"):
            archive.windows(root, gpu["rows"], [3, 4])

    def test_corrupt_example(self):
        with (
            patch.object(app, "EXAMPLE", hashlib.sha256(b"invalid").hexdigest()),
            self.assertRaisesRegex(ValueError, "digest"),
        ):
            app.example()


if __name__ == "__main__":
    unittest.main(verbosity=2)
