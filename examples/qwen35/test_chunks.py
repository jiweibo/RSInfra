# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0027. Mutate each resource, lifetime and same-typed routing edge independently."""

import unittest
from dataclasses import astuple, replace
from unittest.mock import patch

import native
import torch
from chunk_demo import exercise
from chunk_schedule import Chunks
from cross_attention import Block, CrossAttention
from image_chunks import ChunkModel
from image_model import ImageBatch, Prompt
from media import Grid
from media_budget import Budget, Cost, cross_open, cross_step, cross_usage
from rules import LIMIT, MLIR
from test_core import verify
from test_image import reduced, sample
from test_media import transform
from test_storage import equal_slots
from vision import END, IMAGE, START

RULES = (MLIR / "media-schedule.mlir").read_text()
ROUND = (MLIR / "media-step.mlir").read_text()
LIMITS = Cost(32, 512, 8, 192, 96)


class BudgetTests(unittest.TestCase):
    def test_replay_and_transform(self):
        reference = exercise()
        self.assertEqual(reference, exercise(text=transform(RULES), step=transform(ROUND)))
        verify(RULES)
        verify(ROUND)
        rounds = reference["rounds"]
        self.assertEqual([r["patches"] for r in rounds], [16, 0, 0, 0, 0, 0, 0])
        self.assertEqual([r["language_rows"] for r in rounds], [8, 3, 5, 4, 8, 4, 1])
        self.assertEqual([r["after"]["kv_pages"] for r in rounds], [24, 36, 36, 60, 36, 48, 60])
        self.assertEqual([r["after"]["state_slots"] for r in rounds], [96, 96, 96, 144, 96, 96, 96])
        self.assertEqual(
            [r["queue"] for r in rounds], [list(s) for s in ("AB", "AB", "BA", "B", "PR", "R", "P")]
        )
        self.assertEqual([g[1] for g in rounds[4]["grants"]], ["pinned", "hit"])
        self.assertTrue(all(r["ops"] == ["reserve", "prepare", "dispatch", "retire"] for r in rounds))

    def test_cost_and_limits(self):
        b = Budget(LIMITS, 16)
        for past in (0, 1, 15, 16, 17, 65, 71):
            for rows in (1, 8, 15, 16, 33, 71):
                for hit in (True, False):
                    cost = b.charge(256, 131072, rows, resident=hit, past=past, slots=48, banks=12)
                    pages = 12 * ((past + rows + 15) // 16)
                    self.assertEqual(cost, Cost(0 if hit else 256, 0 if hit else 131072, rows, 48, pages))
                    self.assertFalse(b.shortages(cost, cost))
        for bad in (True, -1, 0.5, LIMIT + 1):
            with self.assertRaises(ValueError):
                Cost(kv_pages=bad)
        with self.assertRaises(ValueError):
            b.charge(1, 1, 1, past=LIMIT, resident=True)
        with self.assertRaises(ValueError):
            Budget(LIMITS, 0)

    def test_cross_lifetime_and_distinct_allocations(self):
        x = CrossAttention()
        blocks = (Block(Grid(16, 16, 2), torch.ones(64, 4), 0, 10),)
        b = Budget(Cost(feature_bytes=1024, language_rows=7), 16)
        a = cross_open(b, x, "A", blocks)
        with self.assertRaisesRegex(ValueError, "memory capacity"):
            cross_open(b, x, "B", blocks)
        self.assertEqual(cross_usage(x), Cost(feature_bytes=1024))
        with self.assertRaisesRegex(ValueError, "language_rows"):
            cross_step(b, x, [(a, torch.ones(8, 2))], [0])
        self.assertIs(x.view("A"), a)
        more = Budget(Cost(feature_bytes=2048, language_rows=7), 4)
        other = cross_open(more, x, "B", blocks)
        used, cost, _ = cross_step(more, x, [(other, torch.ones(7, 2))], [6], cancel=("B",))
        self.assertEqual((used, cost), (Cost(feature_bytes=2048), Cost(language_rows=7)))
        self.assertEqual(x.view("B").length, 0)
        for key in "AB":
            x.close(x.view(key))
        self.assertEqual(cross_usage(x), Cost())

    def test_per_dimension_and_boundary_mutants(self):
        for before, after, action in [
            ("%zero, %patches", "%zero, %rows", lambda b: b.charge(16, 256, 4, resident=False)),
            ("%bytes, %b :", "%b, %b :", lambda b: b.shortages(Cost(feature_bytes=1), Cost())),
            ("%before, %stop", "%before, %end", lambda b: b.cut((sample("A").images[0].span,), 4, False)),
        ]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                action(Budget(LIMITS, 4, text=RULES.replace(before, after)))


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.args = reduced()

    def setUp(self):
        self.m = ChunkModel(*self.args)
        self.s = Chunks(self.m, Budget(LIMITS, 4), cap=4)
        self.db = self.s.store
        self.a = self.db.open("A")
        self.p = sample("A")

    def test_every_resource_can_defer_alone(self):
        self.s.submit(self.a, self.p)
        for resource, short in zip(vars(LIMITS), (15, 255, 0, 47, 11), strict=True):
            with self.subTest(resource=resource):
                self.assertFalse(self.s.tick(available=replace(LIMITS, **{resource: short})))
                self.assertEqual(self.s.rounds[-1]["deferred"], [("A", (resource,))])
                self.assertEqual(self.s.usage(), Cost())
                self.assertIs(self.db.view("A"), self.a)
                self.assertEqual((self.m.encoder.calls, self.m.calls), (0, 0))
        self.s.tick()
        self.assertEqual(self.s.usage(), Cost(0, 256, 0, 48, 12))
        self.assertFalse(self.s.tick(available=replace(LIMITS, kv_pages=12)))
        self.assertEqual(self.s.rounds[-1]["deferred"], [("A", ("kv_pages",))])
        self.s.tick()
        self.assertEqual(self.s.usage(), Cost(0, 256, 0, 48, 24))
        self.assertEqual(self.m.encoder.calls, 1)

    def test_atomic_markers_and_bounded_wait(self):
        with self.assertRaisesRegex(ValueError, "no legal cut"):
            self.s.submit(self.a, self.p, atomic=True)
        s = Chunks(self.m, Budget(LIMITS, 4), cap=6, max_wait=2)
        s.submit(s.store.open("A"), self.p, atomic=True)
        s.tick()
        prior = s.store.view("A")
        self.assertEqual(prior.length, 1)
        s.submit(s.store.open("T"), Prompt((7,)))
        self.assertEqual(tuple(s.tick(available=replace(LIMITS, language_rows=5))), ("T",))
        self.assertFalse(s.tick(available=replace(LIMITS, language_rows=5)))
        self.assertEqual(s.rounds[-1]["rejected"], [("A", ("safe_cut",))])
        self.assertFalse(s.waiting)
        self.assertIs(prior, s.store.view("A"))
        s.resume(prior)
        s.tick()
        self.assertEqual(s.store.view("A").cursor.cuts, (1, 6))
        self.assertEqual(self.m.encoder.calls, 1)

    def test_frozen_inputs_and_duplicate_readouts(self):
        ids, images, probes = list(self.p.tokens), list(self.p.images), [7, 0, 3, 0]
        self.s.submit(self.a, Prompt(ids, images), readouts=probes)
        ids.clear()
        probes.clear()
        images.clear()
        out = self.s.tick()["A"]
        self.assertEqual(len(out), 3)
        self.assertTrue(torch.equal(out[0], out[2]))
        mid = self.db.view("A")
        self.assertEqual((mid.cursor.next_axes, mid.cursor.remaining), ((2, 3, 2), (2, 4)))
        self.assertFalse(self.s.waiting[0].images)
        self.assertEqual(len(self.s.tick()["A"]), 1)
        last = self.db.view("A").cursor
        self.assertEqual(
            (last.tokens, last.readouts, last.next_axes), (self.p.tokens, ((0, 3, 0), (7,)), (6, 6, 6))
        )

    def test_stale_epoch_close_reopen_and_duplicate(self):
        self.s.submit(self.a, self.p)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.s.submit(self.a, self.p)
        self.db.close(self.a)
        new = self.db.open("A")
        self.assertFalse(self.s.tick())
        self.assertEqual(self.s.rounds[-1]["rejected"], [("A", ("stale",))])
        self.s.submit(new, self.p)
        self.s.tick()
        mid = self.db.view("A")
        current = self.s.cancel(mid)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.s.resume(mid)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.s.submit(current, Prompt((1,)))
        self.s.resume(current)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.s.resume(current)
        self.s.tick()
        self.assertFalse(self.s.tick())
        self.assertEqual(self.m.calls, 2)

    def test_wrong_owner_no_partial_raw_or_invalid_readout(self):
        for p, rows in [
            (sample("B"), None),
            (replace(self.p, tokens=self.p.tokens[:4]), None),
            (self.p, [8]),
            (self.p, [True]),
            (self.p, [0, -1]),
            (replace(self.p, images=(replace(self.p.images[0], patches=b""),)), None),
        ]:
            with self.assertRaises(ValueError):
                self.s.submit(self.a, p, readouts=rows)
        self.assertFalse(self.s.waiting)
        self.assertEqual(self.m.encoder.calls, 0)

    def test_cache_is_not_prefix_and_pins_survive_owner(self):
        self.s.submit(self.a, self.p)
        self.s.tick()
        mid = self.db.view("A")
        saved = self.db.save(mid)
        self.db.close(mid)
        token = mid.cursor.feature
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.s.evict(token)
        fork = self.db.open("P", checkpoint=saved)
        self.db.forget(saved)
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.db.open("wrong", checkpoint=saved)
        self.s.tick()  # closed A's stale queue entry
        self.s.resume(fork)
        fresh = self.db.open("B")
        self.s.submit(fresh, sample("B"))
        self.s.tick(available=replace(LIMITS, patches=0, feature_bytes=0))
        self.assertEqual([self.db.view(k).length for k in "PB"], [8, 4])
        self.assertEqual(self.s.usage(), Cost(0, 256, 0, 96, 36))
        self.s.tick()
        equal_slots(self.db.snapshot(self.db.view("P")), self.db.snapshot(self.db.view("B")))
        self.s.evict(token)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.s.evict(token)
        self.assertEqual(self.s.usage().feature_bytes, 0)
        self.assertEqual(self.m.encoder.calls, 1)

    def test_abort_after_launch_reuses_feature_only(self):
        self.s.submit(self.a, self.p)
        with (
            patch.object(ImageBatch, "stage", side_effect=RuntimeError("injected failure")),
            self.assertRaises(RuntimeError),
        ):
            self.s.tick()
        record = self.s.rounds[-1]
        self.assertEqual((record["event"], record["patches"], record["language_rows"]), ("failed", 16, 4))
        self.assertFalse(self.db._busy)
        self.assertIsNone(self.s.reserved)
        self.assertIs(self.db.view("A"), self.a)
        self.assertEqual(self.s.usage(), Cost(feature_bytes=256))
        self.s.submit(self.a, self.p)
        self.s.tick()
        self.assertEqual(self.m.encoder.calls, 1)
        self.assertEqual(self.db.view("A").cursor.cuts, (4,))

    def test_discard_one_peer_and_reject_early_release(self):
        b = self.db.open("B")
        self.s.submit(self.a, self.p)
        self.s.submit(b, sample("B"))

        def choose(item, scores):
            with self.assertRaisesRegex(ValueError, "in-flight"):
                self.s.evict(item.feature)
            with self.assertRaisesRegex(ValueError, "busy"):
                self.s.tick()
            return 4 if item.view is b else None

        self.assertEqual(list(self.s.tick(decide=choose)), ["B"])
        self.assertIs(self.db.view("A"), self.a)
        self.assertEqual(self.s.usage(), Cost(0, 256, 0, 48, 12))
        self.assertEqual(self.s.rounds[-1]["language_rows"], 8)

    def test_stale_decision_prevents_any_writes(self):
        b = self.db.open("B")
        self.s.submit(self.a, self.p)
        self.s.submit(b, sample("B", -1))

        def choose(item, scores):
            if item.view is b:
                self.s.cancel(self.a)
            return 4

        with self.assertRaisesRegex(ValueError, "stale decision"):
            self.s.tick(decide=choose)
        self.assertEqual(self.db.view("A").length, 0)
        self.assertIs(self.db.view("B"), b)
        self.assertEqual(self.s.usage(), Cost(feature_bytes=512))

    def test_corruption_requires_explicit_recovery(self):
        self.s.submit(self.a, self.p)
        self.s.tick()
        old = self.db.view("A")
        state = self.db.snapshot(old)
        ticket = self.db.save(old)
        token = old.cursor.feature
        self.s.groups.values._live[token][1].data.zero_()
        with self.assertRaisesRegex(ValueError, "corrupted"):
            self.s.tick()
        with self.assertRaisesRegex(ValueError, "corrupted"):
            self.db.open("fork", checkpoint=ticket)
        self.assertIs(old, self.db.view("A"))
        equal_slots(state, self.db.snapshot(old))
        self.db.forget(ticket)
        self.db.close(self.s.cancel(old))
        self.s.evict(token)
        self.s.submit(self.db.open("A"), self.p)
        self.s.tick()
        equal_slots(state, self.db.snapshot(self.db.view("A")))
        self.assertEqual(self.m.encoder.calls, 2)

    def test_rollback_on_interval_or_cost_mutation(self):
        for old, new, diagnostic in [
            ("%left, %first :", "%stop, %first :", "window"),
            ("%per_bank, %banks :", "%per_bank, %slots :", "charge"),
        ]:
            s = Chunks(self.m, Budget(LIMITS, 4, text=RULES.replace(old, new)), cap=4)
            a = s.store.open("A")
            s.submit(a, self.p)
            with self.assertRaisesRegex(ValueError, diagnostic):
                s.tick()
            self.assertIs(s.store.view("A"), a)
            self.assertFalse(s.store._busy)
            self.assertIsNone(s.reserved)
        self.assertEqual(self.m.calls, 0)

    def test_failed_fence_quarantines_the_reservation(self):
        self.s.submit(self.a, self.p)

        def fail():
            self.db._poisoned = True
            raise RuntimeError("completion unknown")

        with patch.object(self.db, "synchronize", side_effect=fail), self.assertRaises(RuntimeError):
            self.s.tick()
        self.assertIs(self.db.view("A"), self.a)
        self.assertTrue(self.db._busy and self.db._retained)
        self.assertIsNotNone(self.s.reserved)
        self.assertTrue(self.s.rounds[-1]["poisoned"])
        with self.assertRaisesRegex(ValueError, "poisoned"):
            self.s.tick()
        with self.assertRaisesRegex(ValueError, "completion failed"):
            self.s.evict(next(iter(self.s.groups.entries.values())))

    def test_same_shape_wrong_group_and_private_write_alias(self):
        self.s.submit(self.a, self.p)
        self.s.submit(self.db.open("B"), sample("B", -1))
        self.s.tick()
        old = self.db.view("A")
        state = self.db.snapshot(old)
        groups = self.s.groups.entries
        other = self.db.view("B").cursor.feature
        with (
            patch.dict(groups, {old.cursor.feature.source: other}),
            self.assertRaisesRegex(ValueError, "stale projection"),
        ):
            self.s.tick()
        self.assertIs(self.db.view("A"), old)
        execute = self.m.extend

        def alias(*args, **kwargs):
            scores, writes = execute(*args, **kwargs)
            return scores, (*writes[:2], writes[0], *writes[3:])

        with (
            patch.object(self.m, "extend", side_effect=alias),
            self.assertRaisesRegex(ValueError, "illegal state alias"),
        ):
            self.s.tick()
        self.assertFalse(self.db._busy)
        self.assertIs(self.db.view("A"), old)
        equal_slots(state, self.db.snapshot(old))
        self.s.resume(old)
        self.s.tick()
        self.assertEqual(self.db.view("A").length, 8)
        self.assertEqual(self.db.view("B").length, 4)

    def test_two_images_one_encode_and_last_marker(self):
        second = sample("A", -1).images[0]
        second = replace(second, ordinal=1, span=replace(second.span, start=10, end=14))
        pair = Prompt(self.p.tokens * 2, (*self.p.images, second))
        self.s.submit(self.a, pair)
        windows = []
        for _ in range(4):
            self.s.tick()
            windows.append(self.s.rounds[-1]["frame"]["windows"][0])
        self.assertEqual(windows, [(0, 2), (2, 4), (4, 6), (6, 8)])
        live = self.db.view("A")
        self.assertEqual((self.m.encoder.calls, live.length, live.cursor.next_axes), (1, 16, (12, 12, 12)))
        self.assertIsNone(live.cursor.feature)

    def test_cold_single_row_uses_prefill_even_after_a_cached_peer(self):
        # The first cut in real image A is token 32 by itself. The second
        # segment starts at a nonzero packed offset but its own past is empty.
        prior = self.db.open("cached")
        self.s.submit(prior, Prompt((32, 13)))
        self.s.tick()
        raw = replace(self.p, tokens=(32, *self.p.tokens[1:]))
        self.s.submit(self.db.view("cached"), Prompt((32,)))
        self.s.submit(self.a, raw, readouts=(0,))
        with patch.object(native, "recurrent", wraps=native.recurrent) as update:
            mixed = self.s.tick(available=replace(LIMITS, language_rows=2))
        self.assertEqual(self.s.rounds[-1]["frame"]["past_splits"], (0, 2, 2))
        self.assertEqual(update.call_count, 18)
        self.assertEqual(self.db.view("A").cursor.cuts, (1,))
        single = Chunks(self.m, self.s.budget)
        single.submit(single.store.open("A"), raw, readouts=(0,))
        with patch.object(native, "recurrent", wraps=native.recurrent) as update:
            alone = single.tick(available=replace(LIMITS, language_rows=1))
        update.assert_not_called()
        self.assertTrue(torch.equal(mixed["A"], alone["A"]))
        equal_slots(self.db.snapshot(self.db.view("A")), single.store.snapshot(single.store.view("A")))

    def test_three_equal_segments_match_singleton_projection_and_state(self):
        # At [9,12), adding a batch axis before slicing used to produce stride
        # 288 in the mixed batch vs 96 in isolation and a different slot 27.
        limit = Cost(32, 512, 9, 288, 192)
        s = Chunks(self.m, Budget(limit, 5), cap=3)
        db = s.store
        first, second = (sample("Z", v).images[0] for v in (1, -1))
        first = replace(first, span=replace(first.span, start=1, end=5))
        second = replace(second, ordinal=1, span=replace(second.span, start=10, end=14))
        picture = (START, *(IMAGE,) * 4, END)
        p = Prompt((*picture, 44, 74, 30, *picture, 42), (first, second))
        s.submit(db.open("Z"), p, readouts=(9, 9))
        for n in (3, 3, 1, 2):
            s.tick(available=replace(limit, language_rows=n))
        prefix = db.save(db.view("Z"))
        for peer in ("X", "Y"):
            s.submit(db.open(peer), Prompt((3, 4, 5)))
        original = native.delta

        def inspect(c, x, *args, **kwargs):
            self.assertEqual(x.stride(0), x.size(1) * x.size(2))
            return original(c, x, *args, **kwargs)

        with patch.object(native, "delta", side_effect=inspect):
            packed = s.tick()["Z"]
        state = db.snapshot(db.view("Z"))
        s.cancel(db.view("Z"))
        s.resume(db.open("alone", checkpoint=prefix))
        single = s.tick()["alone"]
        self.assertTrue(torch.equal(packed, single))
        equal_slots(state, db.snapshot(db.view("alone")))

    def test_lease_and_view_identity(self):
        for old, new in [
            ("@dispatch(%prepared,", "@dispatch(%work,"),
            ("%patches, %bytes", "%bytes, %patches"),
        ]:
            with self.assertRaisesRegex(ValueError, "units or lease"):
                Chunks(self.m, self.s.budget, text=ROUND.replace(old, new))
        with self.assertRaisesRegex(ValueError, "foreign"):
            self.s.submit(replace(self.a), self.p)
        with self.assertRaisesRegex(ValueError, "unreserved"):
            self.s.engine.step((self._fake_work(),), ())
        self.s.submit(self.a, self.p)
        self.m.generation += 1
        with self.assertRaisesRegex(ValueError, "stale model"):
            self.s.tick()
        self.assertEqual(astuple(self.s.usage()), (0, 0, 0, 0, 0))

    def _fake_work(self):
        from engine_ir import Work

        return Work(self.a, (1,))


if __name__ == "__main__":
    unittest.main()
