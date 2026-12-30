# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0020. CPU static-input and admission tests. No mock launch is GPU evidence."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import native
import torch
from cuda_plan import CudaPlan, Image, Launch, Recipe
from decode_graph import DecodeSession
from engine_ir import Engine, Work
from executor import Executor
from lora import TARGET, AdapterStore, fixture
from packed_binding import UP_FIRST
from packed_model import PackedModel
from paged import PagedStore
from rules import MLIR
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots
from transfer import PlacedStore, Route, storage

TEXT = (MLIR / "cuda-plan.mlir").read_text()
LAYERS = (3, 7, 11, 15, 19, 23)


class RecipeTests(unittest.TestCase):
    def test_program_dependencies(self):
        verify(TEXT)
        for old, new, why in [
            ("@warm(%buffers)", "@warm(%binding)", "graph dependency"),
            ("@context(%s1)", "@context(%s0)", "graph dependency"),
            ("context.19", "context.23", "graph dependency"),
            ("@wait(%done)", "@wait(%s6)", "graph dependency"),
            ("cuda.record", "cuda.wait", "graph import"),
            ("rsi.capacity = 16", "rsi.capacity = 65", "graph layout"),
            ("rsi.warmup = 3", "rsi.warmup = 0", "graph layout"),
        ]:
            with self.subTest(old=old):
                bad = TEXT.replace(old, new, 1)
                with self.assertRaises(ValueError):
                    Recipe(LAYERS, bad)
                verify(bad, why)

    def test_actual_lowered_order(self):
        recipe = Recipe(LAYERS)
        recorder = Mock()
        self.assertIs(recipe.prepare(recorder), recorder)
        self.assertIs(recipe.submit(recorder), recorder)
        self.assertEqual(
            [name for name, _, _ in recorder.mock_calls],
            ["allocate", "warm", "capture", "seal", "update"]
            + ["segment", "context"] * 6
            + ["segment", "record", "wait"],
        )

    def test_single_use_completion(self):
        plan = SimpleNamespace(serial=2, fence=None)
        image = SimpleNamespace(plan=plan)
        old, new = [Launch(image, None, i, {}, event=Mock()) for i in (1, 2)]
        plan.fence = (new, 2, new.event)
        with self.assertRaisesRegex(ValueError, "stale"):
            old.wait()
        with patch.object(new, "event", Mock()), self.assertRaisesRegex(ValueError, "stale"):
            new.wait()
        new.event.query.return_value = False
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            new.wait()
        new.event.query.return_value = True
        new.wait()
        self.assertTrue(new.complete)
        with self.assertRaisesRegex(ValueError, "stale"):
            new.wait()


class StaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def setUp(self):
        self.db = PagedStore(self.model, 12)
        self.plan = CudaPlan(Engine(self.model, store=self.db))
        self.plan.step([Work(self.db.open("A"), (2, 3, 4))], [2])
        self.view = self.db.view("A")

    def test_cpu_fallback_and_trace_are_distinct(self):
        self.assertIsNone(self.plan.prepare(self.view))
        self.plan.capture_trace(1, 2)
        self.plan.step([Work(self.view, (5,))], [0])
        row = self.plan.traces[-1]
        self.assertEqual(
            (row["guard"], row["graph_guard"], row["backend"], row["submitted"]),
            ("trace-replay", "not-captured", "torch-eager", 0),
        )
        self.assertEqual(len(row["graph_trace"]), 13)

    @torch.inference_mode()
    def test_real_indirect_reads_and_all_updates(self):
        # CPU runs the very same static tensor operations used during capture, without recording.
        p, db = self.plan, self.db
        p.step([Work(db.open("B"), (4, 3, 2))], [2])
        image = Image(p, self.view)
        image.allocate()
        image.warm()
        address = image.rows.data_ptr()
        pages = []
        for name, x in [("A", 22), ("B", 22), ("A", 8), ("A", 2), ("B", 6)]:
            view = db.view(name)
            state = db.snapshot(view)
            image.stage(view, torch.tensor([x]), torch.tensor([view.length]), state)
            pages.append(image.rows[0].item())
            self.assertEqual(address, image.rows.data_ptr())
            logits, *updates = image.forward(image.pool)
            visible = tuple(
                torch.cat((old, t)) if i in db.kv else t
                for i, (old, t) in enumerate(zip(state, updates, strict=True))
            )
            scores = p.step([Work(view, (x,))], [0])[name]
            self.assertTrue(torch.equal(logits, scores))
            equal_slots(visible, db.snapshot(db.view(name)))
        self.assertNotEqual(pages[0], pages[1])
        self.assertNotEqual(pages[0], pages[2])

    @torch.inference_mode()
    def test_legacy_empty_prefix_has_no_decode_replay(self):
        runner = Executor(*tiny())
        ids = torch.tensor([[32]])
        with patch.object(torch.cuda, "current_stream", return_value=None), patch.object(
            native, "recurrent", wraps=native.recurrent
        ) as update:
            session = DecodeSession(runner, buckets=(16,))
            session.begin(runner.empty)
            scores = session.step(ids)
            update.assert_not_called()
            self.assertEqual(dict(session.counts), {"fallback_prefill": 1})
            self.assertFalse(session.ready)
            _, state = runner.extend(ids)
            runner.extend(ids, state)
            self.assertEqual(update.call_count, 18)
            self.assertEqual(scores.shape, (1, 1, runner.c.vocab_size))

    @torch.inference_mode()
    def test_no_cold_graph_and_reordered_history(self):
        db, p = self.db, self.plan
        b, cold = db.open("B"), db.open("cold")
        p.step([Work(b, (32, 13))], [1])
        with self.assertRaisesRegex(ValueError, "history"):
            p.prepare(cold)
        self.assertEqual(p.admit([Work(cold, (32,))], (0,), None), "shape-or-capacity")
        with patch.object(native, "recurrent", wraps=native.recurrent) as update:
            p.step([Work(db.view(key), (32,)) for key in ("B", "cold", "A")], (0, 1, 2))
        self.assertEqual(p.engine.history[-1]["frame"]["past_splits"], (0, 2, 2, 5))
        self.assertEqual((update.call_count, p.traces[-1]["submitted"]), (36, 0))
        separate = Engine(self.model)
        for name, prior in [("cold", ()), ("A", (2, 3, 4)), ("B", (32, 13))]:
            first = separate.store.open(name)
            if prior:
                separate.step([Work(first, prior)], [len(prior) - 1])
            separate.step([Work(separate.store.view(name), (32,))], [0])
            equal_slots(db.snapshot(db.view(name)), separate.store.snapshot(separate.store.view(name)))

    def test_shape_layout_capacity_and_stale_plan(self):
        p, db = self.plan, self.db
        for tokens, rows in [((0, 1), (0,)), ((0,), ()), ((0,), (0, 0))]:
            self.assertEqual(p.admit((Work(self.view, tokens),), rows, None), "shape-or-capacity")
        short = CudaPlan(Engine(self.model, store=db), recipe=TEXT.replace("capacity = 16", "capacity = 3"))
        self.assertEqual(short.admit([Work(self.view, (1,))], (0,), None), "shape-or-capacity")
        with patch.object(short.recipe, "capacity", 4), self.assertRaisesRegex(ValueError, "recipe"):
            short.step([Work(self.view, (1,))], [0])
        other = PagedStore(self.model, 8, text=storage((2, "vk")))
        wrong = CudaPlan(Engine(self.model, store=other))
        view = other.open("x")
        self.assertEqual(wrong.admit([Work(view, (1,))], (0,), None), "graph-layout")
        with self.assertRaisesRegex(ValueError, "layout"):
            wrong.prepare(view)
        with patch.object(db, "bank_order", "vk"), self.assertRaisesRegex(ValueError, "layout"):
            p.step([Work(self.view, (1,))], [0])
        with patch.dict(p.registry.items, {}, clear=True), self.assertRaisesRegex(ValueError, "stale"):
            p.step([Work(self.view, (1,))], [0])

    def test_injected_failure_after_first_submit(self):
        # Host-only fault injection. Use a real Engine and write lease, no CUDA API.
        plan, db = self.plan, self.db
        image = Image(plan, self.view)
        image.allocate()
        image.ready = True
        image.graphs = [Mock() for _ in range(7)]
        plan.image = image
        saved, free, calls = db.snapshot(self.view), db.free, self.model.calls

        def after_submit(launch):
            self.assertEqual(launch.trace["submitted"], 1)
            with self.assertRaisesRegex(ValueError, "still in use"):
                plan.release()
            raise RuntimeError("injected context failure")

        with (
            patch.object(image, "stable", return_value=True),
            patch.object(Launch, "context", after_submit),
            self.assertRaisesRegex(RuntimeError, "injected context failure"),
        ):
            plan.step([Work(self.view, (1,))], [0])
        self.assertFalse(plan.active or image.ready or db._busy)
        self.assertEqual(sum(g.replay.call_count for g in image.graphs), 1)
        self.assertEqual((plan.traces[-1]["submitted"], self.model.calls - calls, db.free), (1, 1, free))
        self.assertIs(db.view("A"), self.view)
        equal_slots(db.snapshot(self.view), saved)
        plan.release()

    def test_leases_and_release(self):
        p, db = self.plan, self.db
        with patch.object(db, "_busy", {"A"}):
            for fn in (
                p.release,
                lambda: p.prepare(self.view),
                lambda: p.step([Work(self.view, (5,))], [0]),
            ):
                with self.assertRaises(ValueError):
                    fn()
        with self.assertRaisesRegex(ValueError, "unleased"):
            Launch(Image(p, self.view), self.view, 1, {}).update()
        db.cancel(self.view)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.step([Work(self.view, (5,))], [0])

    def test_foreign_implementation_has_safe_eager_binding(self):
        text = (MLIR / "plan.mlir").read_text().replace('"torch.mlp"', '"' + UP_FIRST + '"')
        alternate = CudaPlan(self.plan.engine, text=text)
        other = self.db.open("B", branch=self.view)
        alternate.image = SimpleNamespace(ready=True, plan=self.plan)
        result = alternate.step([Work(other, (4,))], [0])["B"]
        reference = self.plan.step([Work(self.view, (4,))], [0])["A"]
        self.assertTrue(torch.equal(result, reference))
        equal_slots(self.db.snapshot(self.db.view("A")), self.db.snapshot(self.db.view("B")))
        row = alternate.traces[-1]
        self.assertEqual(
            (row["impl"], row["graph_guard"], row["submitted"]), (UP_FIRST, "implementation", 0)
        )

    @torch.inference_mode()
    def test_adapter_and_placement(self):
        m = PackedModel(*tiny(), lora=True)
        db = AdapterStore(m, 8)
        p = CudaPlan(Engine(m, store=db))
        handles = [db.install("red", i, TARGET, 2, 1.0, *fixture(m.c, 17, 2)) for i in (1, 2)]
        for i, handle in enumerate(handles):
            p.step([Work(db.open(str(i), adapter=handle), (2, 3))], [1])
        image = Image(p, db.view("0"))
        image.allocate()
        image.ready = True
        p.image = image
        p.step([Work(db.view("1"), (4,))], [0])
        self.assertEqual(p.traces[-1]["graph_guard"], "adapter-version")
        placed = PlacedStore(m, 8, Route(), "prefill")
        pd = CudaPlan(Engine(m, store=placed))
        view = placed.open("X")
        with self.assertRaisesRegex(ValueError, "placement"):
            pd.prepare(view)
        self.assertEqual(pd.admit([Work(view, (1,))], (0,), None), "placement")


if __name__ == "__main__":
    unittest.main()
