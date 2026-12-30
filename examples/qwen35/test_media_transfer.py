# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0028. Weight-free protocol, visibility and graph controls over a real reduced image entry."""

import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from unittest.mock import Mock, patch

import torch
from cross_attention import CrossAttention
from cross_transfer import read_memory, restore, send_memory
from cuda_plan import Image, Launch, Recipe, stamp
from image_chunks import ChunkModel
from image_model import Prompt
from image_plan import Decode, DecodeModel
from media import Extent
from media_budget import Budget, Cost, cross_usage
from media_transfer import ImageReceiver, ImageRoute, ImageSender, Intent, Prefill
from rules import MLIR
from test_core import verify
from test_image import reduced, sample
from test_media import transform
from test_storage import equal_slots
from transfer import Route, pack, unpack

PROGRAM = (MLIR / "media-transfer.mlir").read_text()
LIMIT = Cost(16, 256, 8, 192, 96)


class BoundaryTests(unittest.TestCase):
    def test_checked_resume_and_rebinding(self):
        for text in (PROGRAM, transform(PROGRAM)):
            route = ImageRoute(text)
            self.assertEqual(route.resume(Extent(71, 15, 0, 131072), 3), (74, 18, 0))
            self.assertEqual(route.resume(Extent(7, 7, 64, 1024), 3), (10, 10, 1024))
            verify(text)
        for old, new in [
            ("%advance, %decoded", "%language, %decoded"),
            ("%feature_bytes, %zero", "%zero, %feature_bytes"),
        ]:
            route = ImageRoute(PROGRAM.replace(old, new))
            with self.assertRaisesRegex(ValueError, "coordinates"):
                route.resume(Extent(71, 15, 0, 131072), 0)

    def test_crossed_protocol_and_layout(self):
        with self.assertRaises(ValueError):
            Route(PROGRAM)
        for old, new in [
            ("image@1", "logical@1"),
            ("prefill_rows = 0", "prefill_rows = 4"),
            ("decode_rows = 2", "decode_rows = 0"),
            ("pd.install", "pd.freeze"),
            ("@grant(%ready)", "@grant(%image)"),
        ]:
            with self.assertRaises(ValueError):
                ImageRoute(PROGRAM.replace(old, new))

    def test_memory_and_visibility_required(self):
        _, spec, data = send_memory("cpu")
        route = ImageRoute()
        x = CrossAttention()
        budget = Budget(Cost(feature_bytes=1024, language_rows=1), 2)
        short = Budget(Cost(feature_bytes=1023, language_rows=1), 2)
        header, tensors = unpack(data)
        other = replace(spec, windows=((1, 7), (6, 9)))
        for cap, packet, msg in [
            (short, data, "capacity"),
            (budget, pack(header, {}), "wrong memory"),
            (budget, pack(asdict(other), tensors), "visibility"),
            (budget, pack(header, {"memory": tensors["memory"].flip(0)}), "content"),
            (budget, pack(header, {"memory": tensors["memory"].bfloat16()}), "format"),
        ]:
            with self.assertRaisesRegex(ValueError, msg):
                restore(route, cap, x, spec, packet)
            self.assertEqual(cross_usage(x), Cost())
            self.assertFalse(x._current)
        out = read_memory(route, "cpu", spec, data)
        self.assertEqual([row["visible"][0] for row in out], [[True, True], [False, True], [False, False]])


class HandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.args = reduced()
        cls.m, cls.n = ChunkModel(*cls.args), DecodeModel(*cls.args)

    def setUp(self):
        self.route = ImageRoute()
        self.p = Prefill(self.m, Budget(LIMIT, 4), self.route)
        db = self.p.store
        self.p.submit(db.open("cold"), sample("cold"))
        self.p.tick()
        db.close(db.view("cold"))
        self.p.submit(db.open("A"), sample("A"), readouts=(3, 7))
        free = Cost(0, 0, 4, 192, 96)
        self.p.tick(available=free)
        self.assertEqual(self.p.rounds[-1]["grants"][0][1], "hit")
        self.spec = Intent.issue("B", sample("B"), (4, 8), version=1)
        ticket = db.save(db.view("A"))
        self.p.tick(available=free)
        v = db.open("B", checkpoint=ticket)
        db.forget(ticket)
        self.p.resume(v)
        self.p.tick(available=free)
        self.p.evict(v.cursor.feature)
        self.old = db.view("B")
        self.before = db.snapshot(self.old)
        self.target(self.n)

    def target(self, m, spec=None, **options):
        self.d = Decode(m, self.route, spec or self.spec, **options)
        self.db, self.plan = self.d.store, self.d.plan
        self.sender = ImageSender(self.p, self.db.instance, self.spec)
        self.receiver = ImageReceiver(self.d, self.p.store.instance)

    def claim(self):
        self.ack = self.route.move("B", self.sender, self.receiver)
        self.view = self.db.view("B")
        return self.receiver.claim(self.ack)

    def test_same_tokens_new_pixels_and_wrong_cut(self):
        other = Intent.issue("B", sample("B", -1), (4, 8), version=1)
        self.assertEqual(other.prompt.tokens, self.spec.prompt.tokens)
        self.target(self.n, other)
        with self.assertRaisesRegex(ValueError, "wrong image"):
            self.receiver.prepare(self.sender.freeze("B"))
        for bad in [
            replace(self.spec, ends=(5, 8)),
            replace(self.spec, atomic=True),
            replace(self.spec, ends=(4, 7)),
            replace(self.spec, version=0),
        ]:
            with self.assertRaises(ValueError):
                bad.validate(self.m, self.route)
        self.assertFalse(self.db.inbox or self.d.ledger)

    def wrong_weights(self, i):
        parts = list(self.args)
        parts[i] = dict(parts[i])
        field = next(iter(parts[i]))
        parts[i][field] = parts[i][field] + 1
        self.target(DecodeModel(*parts))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.receiver.prepare(self.sender.freeze("B"))
        self.sender.cancel()

    def test_different_actual_language_weights(self):
        self.wrong_weights(1)

    def test_different_actual_vision_weights(self):
        self.wrong_weights(3)

    def test_mutated_packet_and_missing_slot(self):
        packet = self.sender.freeze("B")
        meta, states = unpack(packet)
        self.assertEqual(set(states), {s.name for s in self.n.schema})
        for key, value in [
            ("epoch", 0),
            ("version", 2),
            ("length", 9),
            ("cuts", [8]),
            ("readouts", [[], [7]]),
            ("next_position", 8),
            ("next_axes", [6, 6, 7]),
            ("remaining", [0, 4]),
            ("feature", 1),
            ("pending", {}),
            ("graph", 1),
        ]:
            bad = deepcopy(meta)
            v = bad["history"]["view"]
            (v if key in v else v["cursor"])[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "wrong image"):
                self.receiver.prepare(pack(bad, states))
        for role in ("layer0.recurrent", "layer1.conv", "layer3.k", "layer3.v"):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.receiver.prepare(pack(meta, {k: t for k, t in states.items() if k != role}))
        self.assertEqual(self.db.free, 64)
        self.assertFalse(self.db.inbox or self.db.reserved or self.d.ledger)

    def test_cancel_before_grant(self):
        packet = self.sender.freeze("B")
        self.receiver.prepare(packet)
        self.assertEqual(self.db.free, 60)
        for fn in (
            lambda: self.p.submit(self.old, Prompt((1,))),
            lambda: self.p.cancel(self.old),
            lambda: self.p.store.close(self.old),
        ):
            with self.assertRaises(ValueError):
                fn()
        abort = self.sender.cancel()
        self.receiver.abort(abort)
        self.receiver.abort(abort)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.receiver.prepare(packet)
        self.assertEqual(self.db.free, 64)
        self.assertFalse(self.db.reserved or self.db._readers or self.p.store.frozen)
        self.assertEqual(self.p.store.view("B").epoch, 2)

    def test_abort_before_packet(self):
        packet = self.sender.freeze("B")
        self.receiver.abort(self.sender.cancel())
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.receiver.prepare(packet)
        self.assertEqual(self.db.free, 64)

    def test_private_copy_failure_and_quarantine(self):
        packet = self.sender.freeze("B")
        with (
            patch.object(self.db, "_transfer", side_effect=RuntimeError("copy")),
            self.assertRaises(RuntimeError),
        ):
            self.receiver.prepare(packet)
        self.assertEqual(self.db.free, 64)
        with (
            patch.object(self.db, "synchronize", side_effect=RuntimeError("lost")),
            self.assertRaises(RuntimeError),
        ):
            self.receiver.prepare(packet)
        self.assertTrue(self.db._poisoned and self.db._quarantine)
        self.assertEqual(self.db.free, 60)
        self.assertFalse(self.d.ledger)

    def test_late_ack_one_writer_and_next_step(self):
        ready = self.receiver.prepare(self.sender.freeze("B"))
        self.assertFalse(self.db._current or self.d.ledger)
        grant = self.sender.grant(ready)
        ack = self.receiver.install(grant)
        view = self.db.view("B")
        first = self.p.current("B").prediction
        calls = self.n.calls
        with self.assertRaisesRegex(ValueError, "missing claim"):
            self.d.step(view, first)
        with self.assertRaisesRegex(ValueError, "placement"):
            self.plan.prepare(view)
        self.assertEqual(self.receiver.claim(ack), first)
        with self.assertRaisesRegex(ValueError, "claimed"):
            self.receiver.claim(ack)
        with self.assertRaisesRegex(ValueError, "pending input"):
            self.d.step(view, first + 1)
        self.assertEqual(calls, self.n.calls)
        for _ in range(3):
            h = self.d.current("B")
            self.p.submit(self.p.store.view("A"), Prompt((h.prediction,)))
            scores = self.d.step(h.view, h.prediction)["B"]
            self.assertTrue(torch.equal(scores, self.p.tick()["A"]))
            equal_slots(self.p.store.snapshot(self.p.store.view("A")), self.db.snapshot(self.db.view("B")))
            live = self.d.current("B")
            self.assertEqual(self.receiver.install(self.sender.grant(ready)), ack)
            self.assertIs(self.d.current("B"), live)
        self.sender.retire(ack)
        self.assertEqual(self.sender.retire(ack), ack)
        with self.assertRaisesRegex(ValueError, "retired"):
            self.p.store.open("B")
        self.assertEqual(sum(e[0] == "install" for e in self.db.events), 1)
        self.assertEqual(self.n.encoder.calls, 0)
        self.assertEqual(self.d.current("B").view.cursor.next_position, 9)
        self.assertEqual(self.d.current("B").view.length, 11)

    def test_mutation_after_ready_and_stale_page(self):
        ready = self.receiver.prepare(self.sender.freeze("B"))
        grant = self.sender.grant(ready)
        old = self.db.pool[0, 0].clone()
        self.db.pool[0, 0].add_(1)
        with self.assertRaisesRegex(ValueError, "restore mismatch"):
            self.receiver.install(grant)
        self.assertFalse(self.d.ledger)
        self.db.pool[0, 0].copy_(old)
        self.receiver.claim(self.receiver.install(grant))
        view = self.db.view("B")
        equal_slots(self.db.snapshot(view), self.before)
        for bank, j in enumerate(self.db.kv):
            self.assertTrue(
                torch.equal(self.db.pool[bank, :4].reshape(8, -1), self.before[j].reshape(8, -1))
            )
        self.db.generation[0] += 1
        with self.assertRaisesRegex(ValueError, "stale physical"):
            self.d.step(view, self.d.current("B").prediction)
        self.assertIs(self.db.view("B"), view)

    def test_cancel_during_stage_and_stale_decision(self):
        token = self.claim()

        def cancel(item, _):
            self.db.cancel(item.view)

        self.assertFalse(self.d.step(self.view, token, decide=cancel))
        current = self.db.view("B")
        equal_slots(self.db.snapshot(current), self.before)
        self.assertEqual(current.epoch, 3)
        self.assertFalse(self.db._busy or self.d.ledger)
        for v in (current, self.view):
            with self.assertRaises(ValueError):
                self.d.step(v, token)
        self.db.close(current)
        self.assertEqual(self.db.free, 64)

    def test_source_cannot_freeze_unfinished_checkpoint(self):
        self.p.submit(self.p.store.open("D"), sample("D"), readouts=(3, 7))
        self.p.tick(available=replace(LIMIT, language_rows=4))
        incomplete = ImageSender(
            self.p, self.db.instance, Intent.issue("D", sample("D"), (4, 8), version=2)
        )
        with self.assertRaisesRegex(ValueError, "queued"):
            incomplete.freeze("D")
        self.assertFalse(self.p.store.frozen)

    def test_small_pool_refuses_the_whole_snapshot(self):
        self.target(self.n, pages=3)
        with self.assertRaisesRegex(ValueError, "insufficient pages"):
            self.receiver.prepare(self.sender.freeze("B"))
        self.assertEqual(self.db.free, 3)
        self.assertFalse(self.db.inbox)

    def test_graph_capacity_and_registered_abi(self):
        self.target(self.n, capacity=8)
        token = self.claim()
        self.d.step(self.view, token)
        row = self.plan.traces[-1]
        self.assertEqual((row["submitted"], row["graph_guard"]), (0, "shape-or-capacity"))
        for text in (self.plan.bound.text, self.plan.recipe.text, self.plan.rules.text, self.d.engine.text):
            verify(text)
        bound = self.plan.bound.text
        verify(
            bound.replace("rsi.rows = array<i64: 1>", "rsi.rows = array<i64: 2>"),
            "invalid single-row image binding",
        )
        verify(bound.replace("%arg14, %arg2)", "%arg14, %arg3)", 1), "invalid image MLP")
        verify(
            bound.replace("%arg2, %arg4, %arg328", "%arg2, %arg1, %arg328", 1), "wrong segment or history"
        )
        with self.assertRaises(ValueError):
            Recipe(self.plan.bridges, self.plan.recipe.text)
        with self.assertRaises(ValueError):
            Recipe(self.plan.bridges, image=True)

    @torch.inference_mode()
    def test_static_indirection_and_position_address(self):
        token = self.claim()
        self.assertIsNone(self.plan.prepare(self.view))
        image = Image(self.plan, self.view)
        image.allocate()
        image.warm()
        extra = (torch.full((3, 1), 6), *image.extra[1:])
        args = self.view, torch.tensor([token]), torch.tensor([8]), self.before
        with self.assertRaisesRegex(ValueError, "static image"):
            image.stage(*args, (torch.full((3, 1), 8), *extra[1:]))
        image.stage(*args, extra)
        image.outputs = image.forward(image.pool)
        image.addresses = tuple(map(stamp, image.direct()))
        image.handles = ()
        self.assertTrue(image.stable())
        image.ready = True  # CPU negative guard only, no segment submission.
        self.plan.image = image
        with patch.object(image, "extra", (image.extra[0].clone(), *image.extra[1:])):
            self.assertFalse(image.stable())
            self.assertFalse(self.d.step(self.view, token, decide=lambda *_: None))
            row = self.plan.traces[-1]
            self.assertEqual((row["graph_guard"], row["submitted"]), ("address-changed", 0))
        self.plan.release()
        logits, *changes = image.outputs
        states = tuple(
            torch.cat((x, y)) if j in self.db.kv else y
            for j, (x, y) in enumerate(zip(self.before, changes, strict=True))
        )
        self.assertTrue(torch.equal(logits, self.d.step(self.view, token)["B"]))
        equal_slots(states, self.db.snapshot(self.db.view("B")))

    def test_fault_after_first_segment_no_automatic_retry(self):
        token = self.claim()
        image = Image(self.plan, self.view)
        image.allocate()
        image.ready = True
        image.graphs = [Mock() for _ in range(7)]
        self.plan.image = image
        calls, free = self.n.calls, self.db.free
        with (
            patch.object(image, "stable", return_value=True),
            patch.object(Launch, "context", side_effect=RuntimeError("injected")),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            self.d.step(self.view, token)
        self.assertEqual(sum(g.replay.call_count for g in image.graphs), 1)
        self.assertEqual((self.n.calls - calls, self.db.free), (1, free))
        self.assertFalse(image.ready or self.db._busy or self.plan.active)
        self.assertIs(self.d.current("B").view, self.view)
        equal_slots(self.before, self.db.snapshot(self.view))
        self.plan.release()
        self.d.step(self.view, token)
        self.assertEqual(self.plan.traces[-1]["submitted"], 0)

    def test_fence_failure_quarantines_after_private_write(self):
        token = self.claim()

        def fail():
            self.db._poisoned = True
            raise RuntimeError("lost completion")

        with (
            patch.object(self.db, "synchronize", fail),
            self.assertRaisesRegex(RuntimeError, "lost completion"),
        ):
            self.d.step(self.view, token)
        self.assertIs(self.db.view("B"), self.view)
        self.assertTrue(self.db._retained and self.db._busy)
        self.assertEqual(self.db.free, 59)
        with self.assertRaises(ValueError):
            self.d.step(self.view, token)


if __name__ == "__main__":
    unittest.main()
