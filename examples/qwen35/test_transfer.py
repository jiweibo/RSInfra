# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0018. Real logical images, physical page conversion and protocol failure cases."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from lora import TARGET, fixture
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from state_ir import storage_ids
from streams import streamed
from test_core import verify
from test_packed_model import tiny
from test_storage import equal_slots
from transfer import PlacedStore, Receiver, Route, Sender, pack, unpack


def endpoint(model, route, role, pages=8):
    db = PlacedStore(model, pages, route, role)
    session = Session(Plan(streamed(model, db)))
    handle = db.install("red", 1, TARGET, 2, 1.0, *fixture(model.c, 17, 2))
    return session, handle


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny(), lora=True)

    def setUp(self):
        self.route = Route()
        self.p, self.red = endpoint(self.model, self.route, "prefill")
        self.d, self.handle = endpoint(self.model, self.route, "decode")
        self.src, self.dst = self.p.store, self.d.store
        self.p.open("A", adapter=self.red)
        for ids in ((1, 2, 3), (4, 5)):
            self.p.step([Work(self.src.view("A"), ids)], [len(ids) - 1])
        self.old = self.src.view("A")
        self.before = self.src.snapshot(self.old)
        self.sender, self.sink = (
            Sender(self.p, self.dst.instance),
            Receiver(self.d, self.handle, self.src.instance),
        )
        self.packet = self.sender.freeze("A")

    def test_mlir_placement_and_edges(self):
        text = (MLIR / "transfer.mlir").read_text()
        for old, new, why in [
            ("@install(%permit)", "@install(%ready)", "dependency"),
            ("@retire(%ack)", "@retire(%image)", "dependency"),
            ('"decode"', '"prefill"', "dependency"),
            ("publish.snapshot", "release.source", "dependency"),
            ("decode_rows = 2", "decode_rows = 0", "layout"),
            ("logical@1", "logical@2", "entry"),
        ]:
            with self.subTest(new=new):
                changed = text.replace(old, new, 1)
                with self.assertRaises(ValueError):
                    Route(changed)
                verify(changed, why)
        changed = Route(text.replace("decode_rows = 2", "decode_rows = 3"))
        target, handle = endpoint(self.model, changed, "decode")
        self.assertEqual(target.store.page_rows, 3)
        target.store.instance = self.dst.instance
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Receiver(target, handle, self.src.instance).prepare(self.packet)

    def test_retry_must_reach_same_incarnation(self):
        other, h = endpoint(self.model, self.route, "decode")
        wrong = Receiver(other, h, self.src.instance)
        grant = self.sender.grant(self.sink.prepare(self.packet))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            wrong.prepare(self.packet)
        with self.assertRaisesRegex(ValueError, "unknown"):
            wrong.install(grant)
        with self.assertRaisesRegex(ValueError, "foreign grant"):
            Receiver(self.d, self.handle, other.store.instance).install(grant)
        ack = self.sink.install(grant)
        self.sender.retire(ack)
        self.assertFalse(other.ledger or other.store.inbox)

    def test_uncertain_copy_completion_quarantines_pages(self):
        with (
            patch.object(self.dst, "synchronize", side_effect=RuntimeError("device")),
            self.assertRaisesRegex(RuntimeError, "device"),
        ):
            self.sink.prepare(self.packet)
        self.assertTrue(self.dst._poisoned and self.dst._quarantine)
        self.assertFalse(self.dst._current or self.d.ledger)
        self.assertEqual(self.dst.free, 5)
        with self.assertRaisesRegex(ValueError, "stale placement"):
            self.sink.prepare(self.packet)

    def test_relocation_and_aliases(self):
        src, dst = self.src, self.dst
        self.assertEqual(src.layout[:2], (4, "kv"))
        self.assertEqual(dst.layout[:2], (2, "vk"))
        self.assertTrue(all(a ^ 1 == b for a, b in zip(src.kv, dst.kv, strict=True)))
        self.assertNotEqual(src.pool.data_ptr(), dst.pool.data_ptr())
        saved = self.p.current("A")
        pin = self.p.remember("A")
        receipt = self.route.move("A", self.sender, self.sink)
        self.assertEqual(self.sink.claim(receipt), saved.prediction)
        with self.assertRaisesRegex(ValueError, "claimed"):
            self.sink.claim(receipt)
        live = self.d.current("A")
        self.assertEqual(
            (live.tokens, live.cuts, live.prediction), (saved.tokens, saved.cuts, saved.prediction)
        )
        self.assertEqual((live.view.epoch, live.view.version, live.view.length), (2, 2, 5))
        old, new = src._pins[pin][0], dst._current["A"][1]
        self.assertEqual((len(old.table), len(new.table)), (2, 3))
        left, right = [set(storage_ids(t for t in image.fixed if t is not None)) for image in (old, new)]
        self.assertTrue(len(left) == len(right) == 36 and left.isdisjoint(right))
        for bank, index in enumerate(dst.kv):
            for position in range(5):
                page = new.table[position // 2].number
                self.assertTrue(
                    torch.equal(dst.pool[bank, page, position % 2], self.before[index][position].flatten())
                )
        self.assertEqual(src.free, 6)  # The old prefix reader survives source retirement.
        self.p.clear()
        src.release(self.red)
        self.assertEqual(src.free, 8)
        src.pool.zero_()
        equal_slots(dst.snapshot(live.view), self.before)
        self.d.remember("A")
        self.assertIsNotNone(self.d.lookup(live.tokens, live.cuts, adapter=self.handle))
        self.assertIsNone(self.d.lookup(live.tokens, (5,), adapter=self.handle))
        self.assertIsNone(self.d.lookup(live.tokens, live.cuts))

    def test_no_partial_visibility_or_old_writer(self):
        ready = self.sink.prepare(self.packet)
        self.assertEqual((self.dst.free, self.dst._current, self.d.ledger), (5, {}, {}))
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.d.open("A", adapter=self.handle)
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.dst.release(self.handle)
        with self.assertRaisesRegex(ValueError, "invalid ready"):
            self.sender.grant(ready[:-1])
        grant = self.sender.grant(ready)
        with self.assertRaisesRegex(ValueError, "invalid grant"):
            self.sink.install(grant[:37] + bytes(32))
        self.assertFalse(self.d.ledger)
        ack = self.sink.install(grant)
        count = self.model.calls
        with self.assertRaisesRegex(ValueError, "overlapping writer"):
            Engine(self.model, store=self.src).step([Work(self.old, (1,))], [0])
        with self.assertRaisesRegex(ValueError, "frozen writer"):
            self.src.cancel(self.old)
        with self.assertRaisesRegex(ValueError, "in-flight"):
            self.src.close(self.old)
        with self.assertRaisesRegex(ValueError, "cannot revoke"):
            self.sender.cancel()
        with self.assertRaisesRegex(ValueError, "invalid ack"):
            self.sender.retire(ack[:-1])
        with self.assertRaisesRegex(ValueError, "missing claim"):
            self.d.step([Work(self.dst.view("A"), (1,))], [0])
        first = self.sink.claim(ack)
        with self.assertRaisesRegex(ValueError, "wrong first"):
            self.d.step([Work(self.dst.view("A"), ((first + 1) % 64,))], [0])
        self.assertEqual(count, self.model.calls)
        self.d.step([Work(self.dst.view("A"), (first,))], [0])
        updated = self.dst.view("A")
        self.assertEqual(self.sender.freeze("A"), self.packet)
        self.assertEqual(self.sink.prepare(self.packet), ready)
        self.assertEqual(self.sink.install(self.sender.grant(ready)), ack)
        self.assertIs(self.dst.view("A"), updated)
        self.assertEqual(sum(e[0] == "install" for e in self.dst.events), 1)
        self.assertEqual(self.sender.retire(ack), self.sender.retire(ack))
        self.assertEqual(self.src.free, 8)
        with self.assertRaisesRegex(ValueError, "retired"):
            self.p.open("A")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.src.snapshot(self.old)

    def test_cancel_before_grant_and_late_messages(self):
        ready = self.sink.prepare(self.packet)
        abort = self.sender.cancel()
        self.assertEqual(self.sender.cancel(), abort)
        self.assertEqual(self.sink.abort(abort), self.sink.abort(abort))
        self.assertEqual(self.dst.free, 8)
        self.assertFalse(self.dst._current or self.dst._readers or self.dst.reserved)
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.sink.prepare(self.packet)
        with self.assertRaisesRegex(ValueError, "invalid ready"):
            self.sender.grant(ready)
        new = self.src.view("A")
        self.assertEqual(new.epoch, self.old.epoch + 1)
        equal_slots(self.src.snapshot(new), self.before)
        self.p.step([Work(new, (3,))], [0])
        again = Sender(self.p, self.dst.instance)
        offer = again.freeze("A")
        self.sink.abort(again.cancel())
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.sink.prepare(offer)

    def test_cancel_after_publication_does_not_reissue(self):
        grant = self.sender.grant(self.sink.prepare(self.packet))
        ack = self.sink.install(grant)
        self.dst.cancel(self.dst.view("A"))
        with self.assertRaisesRegex(ValueError, "stale output"):
            self.sink.claim(ack)
        self.dst.close(self.dst.view("A"))
        self.assertEqual(ack, self.sink.install(grant))
        self.sender.retire(ack)
        self.assertFalse(self.src._current or self.dst._current)
        self.assertEqual((self.src.free, self.dst.free), (8, 8))

    def test_integrity_schema_and_permitted_fields(self):
        meta, values = unpack(self.packet)
        self.assertEqual(len(values), 48)
        self.assertEqual(
            [sum(k.endswith("." + name) for k in values) for name in ("k", "v", "conv", "recurrent")],
            [6, 6, 18, 18],
        )
        with self.assertRaisesRegex(ValueError, "bad packet"):
            self.sink.prepare(self.packet[:-1])
        for slot in ("layer3.k", "layer0.conv", "layer0.recurrent"):
            with self.subTest(missing=slot), self.assertRaisesRegex(ValueError, "incomplete snapshot"):
                self.sink.prepare(pack(meta, {k: v for k, v in values.items() if k != slot}))
        for slot, value in [
            ("layer3.k", values["layer3.k"][:-1]),
            ("layer0.recurrent", values["layer0.recurrent"].bfloat16()),
            ("layer0.conv", torch.full_like(values["layer0.conv"], torch.nan)),
        ]:
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "slot|nonfinite"):
                self.sink.prepare(pack(meta, {**values, slot: value}))
        for path, bad in [
            (("history", "cuts"), [2]),
            (("history", "prediction"), True),
            (("history", "view", "length"), 3),
            (("history", "view", "epoch"), 0),
            (("identity", "numeric"), "fp16"),
            (("identity", "sampling"), "random"),
            (("identity", "weights"), "other"),
            (("identity", "adapter", "scale"), 0.5),
            (("identity", "graph"), 42),
            (("identity", "pointer"), 4),
            (("lease",), 2),
        ]:
            changed = deepcopy(meta)
            cur = changed
            for k in path[:-1]:
                cur = cur[k]
            cur[path[-1]] = bad
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.sink.prepare(pack(changed, values))
        self.assertFalse(self.dst._current or self.dst._readers or self.dst.reserved)
        self.assertEqual(self.dst.free, 8)

    def test_parameter_and_weight_mismatch(self):
        other = self.dst.install("red", 2, TARGET, 2, 1.0, *fixture(self.model.c, 31, 2))
        for adapter in (other, None):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                Receiver(self.d, adapter, self.src.instance).prepare(self.packet)
        config, weights = tiny()
        weights["norm.weight"].zero_()  # Identical IR and target projection, different base content.
        different, handle = endpoint(PackedModel(config, weights, lora=True), self.route, "decode")
        self.assertEqual(handle.digest, self.red.digest)
        different.store.instance = self.dst.instance
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Receiver(different, handle, self.src.instance).prepare(self.packet)
        grant = self.sender.grant(self.sink.prepare(self.packet))
        with patch.object(self.dst, "base_digest", "other"), self.assertRaisesRegex(ValueError, "stale"):
            self.sink.install(grant)
        self.assertFalse(self.d.ledger)
        self.assertEqual(self.sink.install(grant), self.sender.retire(self.sink.install(grant)))

    def test_allocation_and_private_contents_rechecked_at_grant(self):
        grant = self.sender.grant(self.sink.prepare(self.packet))
        with (
            patch.object(self.dst, "pool", torch.zeros_like(self.dst.pool)),
            self.assertRaisesRegex(ValueError, "pool changed"),
        ):
            self.sink.install(grant)
        saved = self.dst.pool.clone()
        self.dst.pool.zero_()
        with self.assertRaisesRegex(ValueError, "restore mismatch"):
            self.sink.install(grant)
        self.assertFalse(self.d.ledger or self.dst._current)
        self.assertEqual(self.sender.phase, "granted")
        self.dst.pool.copy_(saved)
        self.sender.retire(self.sink.install(grant))
        equal_slots(self.dst.snapshot(self.dst.view("A")), self.before)

    def test_copy_failure_capacity_and_retry(self):
        small, handle = endpoint(self.model, self.route, "decode", pages=2)
        small.store.instance = self.dst.instance
        with self.assertRaisesRegex(ValueError, "insufficient pages"):
            Receiver(small, handle, self.src.instance).prepare(self.packet)
        for failure in ("scatter", "gather"):
            with (
                patch.object(self.dst.rules, failure, side_effect=RuntimeError("copy")),
                self.assertRaisesRegex(RuntimeError, "copy"),
            ):
                self.sink.prepare(self.packet)
            self.assertEqual(self.dst.free, 8)
            self.assertFalse(self.dst._current or self.dst.reserved or self.dst.inbox)
        self.route.move("A", self.sender, self.sink)
        equal_slots(self.dst.snapshot(self.dst.view("A")), self.before)

    def test_refuse_empty_history_before_freezing(self):
        v = self.p.open("empty")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            Sender(self.p, self.dst.instance).freeze("empty")
        self.assertTrue(self.src.is_current(v))
        self.assertNotIn("empty", self.src.frozen)
        self.assertNotIn("empty", self.src._busy)

    def test_base_selection_and_missing_readout(self):
        self.sender.cancel()
        self.p.open("B")
        self.p.step([Work(self.src.view("B"), (5, 6))], [])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            Sender(self.p, self.dst.instance).freeze("B")
        self.p.step([Work(self.src.view("B"), (7,))], [0])
        expected = self.src.snapshot(self.src.view("B"))
        self.route.move("B", Sender(self.p, self.dst.instance), Receiver(self.d, None, self.src.instance))
        equal_slots(self.dst.snapshot(self.dst.view("B")), expected)
        self.assertIsNone(self.dst.adapter(self.dst.view("B")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
