# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0029. Exercise real SSA, producer, cursor and request isolation boundaries."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import model_input
import model_ir
import torch
from chunk_schedule import Chunks
from cross_attention import ENTRY
from engine_ir import Engine, Work
from image_chunks import ChunkModel
from image_model import ImageEngine, ImageModel, Prompt
from input_demo import exercise, picture
from iree.compiler import ir
from media import Audio, Grid, Layout, Media, Video
from media_budget import Budget, Cost
from media_transfer import ImageRoute, Intent
from packed_model import Frame, PackedModel
from rules import LIMIT, MLIR, Rules
from test_core import verify
from test_image import reduced, sample
from test_media import transform
from test_packed_model import tiny
from test_storage import equal_slots


class ModelInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name) / "cpu"
        cls.report = exercise(cls.out)
        cls.args = reduced()

    def test_common_frontiers(self):
        for name in ("text", "lora"):
            case = self.report[name]
            self.assertEqual(case["input"]["segments"], (0, 3, 4))
            self.assertEqual(case["input"]["readouts"], (2, 3))
            self.assertEqual((case["committed"], case["reordered"]), ([3, 0], (0, 3)))
        case = self.report["image"]
        self.assertEqual(case["branch"], [34, (32, 64), (2, 6, 2)])
        self.assertEqual([case[k] for k in ("resume", "after", "encodes")], [[71, 15], [72, 16], [1, 0]])
        self.assertEqual([x["length"] for x in self.report["memory"]], [7, 8])
        self.assertEqual(self.report["memory"][0]["after"]["feature_bytes"], 1024)
        self.assertEqual([self.report[k]["rows"] for k in ("video", "audio")], [12, 96])

    def test_imported_and_bound_uses(self):
        c = self.args[0]
        basic = model_ir.entry(c)
        image = model_ir.entry(c, images=True)
        routed = model_ir.entry(c, lora=True)
        self.assertEqual(image.inputs[:5], basic.inputs)
        self.assertEqual(image.resources, basic.resources)
        self.assertEqual(routed.resources[:-2], basic.resources)
        self.assertEqual(image.results, routed.results)
        self.assertEqual([r.name for r in image.results[1:]], [s.name for s in model_ir.schema(c)])
        self.assertEqual({r.dims[0] for r in image.results[1:]}, {"B", "T"})
        self.assertEqual({r.dims[0] for r in image.resources if r.role == "state"}, {"B", "L"})
        edges = self.report["consumers"]
        self.assertEqual(edges[routed.contract]["adapter_ids"], (("decoder.layers[0].mlp", 5),))
        self.assertEqual(edges[image.contract]["positions"], ())
        self.assertEqual(edges[basic.contract]["positions"], (("text_positions", 0),))
        self.assertEqual(edges[ENTRY.contract]["visible"], (("visible_softmax", 1),))
        self.assertEqual(len(edges[ENTRY.contract]["read_only_memory"]), 2)
        with ir.Context():
            for name in ("image", "bound"):
                m = ir.Module.parse((self.out / f"{name}.mlir").read_text())
                uses = image.verify(ir.SymbolTable(m.operation)["extend"])
                self.assertEqual(uses["input", "features"], (("image_injection", 2),))
                self.assertEqual(uses["input", "axes"], (("image_positions", 0),))
                self.assertIn(("decoder.layers[0].mlp", 4), uses["input", "segments"])

    def test_typed_mutants_in_both_verifiers(self):
        c = self.args[0]
        base = model_ir.entry(c)
        image = model_ir.entry(c, images=True)
        from vision import entry

        encoder = entry(self.args[2])
        for name, spec, before, after, diagnostic in [
            ("text", base, "@embed(%arg0,", "@embed(%arg1,", "token consumer"),
            ("text", base, "@rope(%arg1)", "@rope(%arg4)", "position consumer"),
            ("text", base, "@select(%146, %arg3)", "@select(%146, %arg2)", "readout consumer"),
            ("text", base, "@select(%146,", "@select(%0,", "before tied head"),
            ("text", base, model_ir.PACKED, "qwen35.packed_extend@8", "unknown model"),
            ("image", image, "@embed(%arg0,", "@embed(%arg1,", "token consumer"),
            ("image", image, "@select(%147, %arg3)", "@select(%147, %arg2)", "readout consumer"),
            ("image", image, 'rsi.input = "positions"', 'rsi.input = "rotary"', "decoder field"),
            ("encode", encoder, 'rsi.input = "grid_thw"', 'rsi.input = "axes"', "encoder role"),
            ("encode", encoder, "tensor<?x3xi64>", "tensor<?x2xi64>", "encoder tensor"),
            ("cross", ENTRY, "tensor<?x4xf32>", "tensor<?x3xf32>", "memory role or type"),
            ("cross", ENTRY, "tensor<?xi64>", "tensor<?xi32>", "memory role or type"),
        ]:
            with self.subTest(name=name, after=after), ir.Context():
                text = (self.out / f"{name}.mlir").read_text()
                self.assertIn(before, text)
                bad = text.replace(before, after)
                m = ir.Module.parse(bad)
                m.operation.verify()
                with self.assertRaises(ValueError):
                    spec.verify(ir.SymbolTable(m.operation)[spec.symbol])
                verify(bad, diagnostic)

    def test_same_segment_rule_for_cold_hot_and_query_rows(self):
        self.assertEqual(tuple(model_input.positions(3, 4, 0, 4)), (0,))
        self.assertEqual(tuple(model_input.positions(3, 4, 3, 4)), (3,))
        for args in [(0, 0, 0, 3), (0, 1, True, 3), (0, 1, 4, 4), (2, 4, LIMIT, LIMIT)]:
            with self.assertRaises(ValueError):
                model_input.positions(*args)
        with self.assertRaises(ValueError):
            Frame.pack(((1,),), (False,), (0,))
        layout = (MLIR / "model-input.mlir").read_text()
        shape = {"segment": ("model.segment@1", "(index, index, index, index) -> (index, i1)")}
        changed = Rules("model-input.mlir", shape, text=layout.replace("%past, %rows", "%begin, %rows"))
        model = PackedModel(*tiny())
        engine = Engine(model)
        a = engine.store.open("A")
        engine.step([Work(a, (1,))], ())
        a = engine.store.view("A")
        with patch.object(model_input, "segment_rule", return_value=changed.segment):
            with self.assertRaisesRegex(ValueError, "context length"):
                engine.step([Work(a, (2,))], (0,))
        self.assertIs(engine.store.view("A"), a)
        self.assertEqual(model.calls, 1)
        after = Rules("model-input.mlir", shape, text=transform(layout))
        for start in (0, 3, 71):
            for past in (0, 1, 32, 71):
                for rows in (1, 4, 64):
                    self.assertEqual(
                        after.segment(start, start + rows, past, 72), (past + rows, past + rows <= 72)
                    )

    def test_dynamic_dimensions_and_capabilities(self):
        cpu = torch.device("cpu")
        values = dict(
            queries=torch.ones(7, 2),
            read_only_memory=torch.ones(64, 4),
            visible=torch.ones(7, 64, dtype=torch.bool),
            readouts=(6, 0, 6),
        )
        dims = {"T": 7, "M": 64, "R": 3}
        self.assertEqual(ENTRY.tensors(values, dims, cpu)[-1].tolist(), [6, 0, 6])
        for bad in [
            dict(queries=values["queries"].half()),
            dict(visible=values["visible"].T),
            dict(read_only_memory=torch.ones(7, 4)),
            dict(readouts=torch.arange(3).int()),
            dict(tokens=(1,)),
            dict(axes=torch.zeros(3, 7)),
        ]:
            with self.assertRaises(ValueError):
                ENTRY.tensors({**values, **bad}, dims, cpu)
        with self.assertRaises(ValueError):
            model_ir.entry(self.args[0], images=True, lora=True)
        layout = Layout()
        item = Media("A", 0, "fixture@1", "f" * 64, Grid(16, 16, 2))
        with self.assertRaisesRegex(ValueError, "no media"):
            model_ir.entry(self.args[0]).measure(layout, 7, [item])
        for kind in [Video(item.layout, (0, 2), 2), Audio(800, 400, 16000, 400, 160)]:
            media = replace(item, layout=kind)
            for spec in (model_ir.entry(self.args[0], images=True), ENTRY):
                with self.assertRaisesRegex(ValueError, "no executable"):
                    spec.measure(layout, 7, [media])
                with self.assertRaisesRegex(ValueError, "media source"):
                    spec.measure(layout, 7, [replace(media, content="")])

    def test_reordered_precomputed_groups(self):
        m = ImageModel(*self.args)
        e = ImageEngine(m)
        a, b = e.store.open("A"), e.store.open("B")
        first, second = sample("A"), sample("A", -1)
        pic = second.images[0]
        pair = Prompt(
            first.tokens + second.tokens,
            (*first.images, replace(pic, ordinal=1, span=replace(pic.span, start=10, end=14))),
        )
        other = sample("B", -2)
        a_in, b_in = e.precompute(a, pair), e.precompute(b, other)
        m._features.clear()
        with self.assertRaises(ValueError):
            e.step([(b, b_in), (a, replace(a_in, feature=b_in.feature))], [7, 23])
        self.assertEqual(m.calls, 0)
        actual = e.step([(b, b_in), (a, a_in)], [23, 7, 23])
        self.assertEqual(m.encoder.calls, 2)
        self.assertEqual(
            [(r.owner, r.source, r.target) for r in e.routes], [("B", 0, 2), ("A", 4, 10), ("A", 8, 18)]
        )
        for seq, prompt, rows in [("A", pair, [15, 15]), ("B", other, [7])]:
            ref = ImageEngine(m)
            expected = ref.step([(ref.store.open(seq), prompt)], rows)
            self.assertTrue(torch.equal(expected[seq], actual[seq]))
            equal_slots(ref.store.snapshot(ref.store.view(seq)), e.store.snapshot(e.store.view(seq)))
        for token in (a_in.feature, b_in.feature):
            m.resources.release(token)

    def test_split_swap_and_cache_isolation(self):
        model = ChunkModel(*self.args)
        limit = Cost(32, 512, 8, 192, 128)

        def queue(names):
            q = Chunks(model, Budget(limit, 4), cap=4)
            for name in names:
                q.submit(q.store.open(name), sample(name, 1 if name == "A" else -1))
            return q

        q = queue("AB")
        q.tick()
        a, b = (q.store.view(n) for n in "AB")
        self.assertNotEqual(a.cursor.feature.content, b.cursor.feature.content)
        with self.assertRaisesRegex(ValueError, "stale projection"):
            q.groups.check(a.cursor.pending.source, b.cursor.feature)
        # Give A just enough room to finish. B precedes the newly queued A on the next tick.
        first = q.tick(available=replace(limit, language_rows=4))["A"]
        q.submit(q.store.view("A"), Prompt((13,)))
        out = q.tick()
        self.assertEqual(q.rounds[-1]["queue"], ["B", "A"])
        self.assertEqual(q.rounds[-1]["frame"]["positions"], (4, 5, 6, 7, 8))
        for name in "AB":
            alone = queue(name)
            alone.tick()
            ref = alone.tick()[name]
            if name == "A":
                self.assertTrue(torch.equal(ref, first))
                alone.submit(alone.store.view(name), Prompt((13,)))
                ref = alone.tick()[name]
            self.assertTrue(torch.equal(ref, out[name]))
            equal_slots(alone.store.snapshot(alone.store.view(name)), q.store.snapshot(q.store.view(name)))

    def test_partial_is_not_a_complete_prompt(self):
        m = ChunkModel(*self.args)
        for ends in ((1, 10, 34), (1, 10, 35, 71), (71, 71)):
            with self.assertRaises(ValueError):
                Intent.issue("A", picture("A"), ends, version=1).validate(m, ImageRoute())
        self.assertEqual((m.calls, m.encoder.calls), (0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
