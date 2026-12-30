"""Tamper with copies of the reviewed scenario. No model, network, or MLIR dependency."""

import copy
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = replay.replay()
        for name, text in self.data["ir"].items():
            (self.root / (name + ".mlir")).write_bytes(text.encode())
        self.file = self.root / "example.json.gz"

    def archive(self, data):
        self.file.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
        return replay.replay(self.root)

    def test_render(self):
        self.assertEqual(self.archive(self.data), self.data)
        title = "</script><img>"
        html = replay.offline_page(replay.HERE, {"run": self.data, "example": title})
        self.assertNotIn(title, html)
        self.assertIn("connect-src 'none'", html)
        self.assertIn("blip.memory_extend@1", html)
        self.assertEqual(html.count("</script>"), 2)
        self.assertNotIn("{{", html)

    def test_receipts(self):
        for path, value in [
            (("revision",), "main"),
            (("last_logit_delta",), 0),
            (("images", "A", "projections"), []),
            (("images", "B", "memory"), self.data["images"]["A"]["memory"]),
            (("steps", 1, "published", "B"), self.data["steps"][2]["published"]["B"]),
            (("steps", 1, "checked", "B", "self", 2), "d" * 64),
            (("steps", 1, "checked", "B", "logits"), "e" * 64),
            (("steps", 2, "checked", "R", "cross", 0), "b" * 64),
            (("steps", 2, "memory", 1), self.data["images"]["B"]["memory"]),
            (("steps", 2, "frame", "positions", 0), 577),
            (("steps", 3, "private", 0, 1), "layer8"),
            (("steps", 4, "sites"), []),
            (("steps", 4, "calls"), True),
            (("steps", 4, "checked", "B", "score"), float("nan")),
            (("ir", "engine"), "wrong"),
            (("rejections",), []),
        ]:
            data = copy.deepcopy(self.data)
            target = data
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.archive(data)

    def test_bounded_unique_json(self):
        for data in (b'{"steps":1,"steps":2}', b" " * 1048577):
            self.file.write_bytes(gzip.compress(data, mtime=0))
            with self.assertRaises(ValueError):
                replay.read(self.file)

    def test_external_ir(self):
        (self.root / "state.mlir").write_bytes(b"unknown")
        with self.assertRaisesRegex(ValueError, "different stage"):
            self.archive(self.data)


if __name__ == "__main__":
    unittest.main()
