# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0030. Separate structural checks, live CPU storage, and fault-injected completion."""

import os
import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import Mock, patch

import resource_demo
import resources
import torch
from chunk_schedule import Chunks
from cross_attention import Block, CrossAttention
from engine_ir import Engine, Work
from framework import Registry
from image_chunks import ChunkModel
from input_demo import picture
from iree.compiler import ir
from lora import TARGET, AdapterStore, fixture
from media import Grid
from media_budget import Budget, Cost
from packed_binding import ROUTED, SITE, generate
from packed_model import PackedModel, verify_model
from paged import PagedBatch
from plan import Plan
from prefix_spec import Session
from rules import LIMIT, MLIR
from streams import Flight, streamed
from test_core import verify
from test_image import reduced
from test_media import transform
from test_packed_model import tiny
from test_storage import equal_slots

TEXT = (MLIR / "resources.mlir").read_text()
COPY = next(line for line in TEXT.splitlines() if "memref.copy" in line)


class Contracts(unittest.TestCase):
    def test_policy_domains(self):
        for kind in resources.ABI:
            writable = kind in ("private", "workspace")
            for write, exclusive in product((False, True), repeat=2):
                args = {"write": write, "exclusive": exclusive}
                if write == writable and (exclusive or not write):
                    resources.permit(kind, 7, 7, LIMIT - 1, LIMIT, LIMIT, **args)
                else:
                    with self.assertRaisesRegex(ValueError, "unauthorized"):
                        resources.permit(kind, 7, 7, 1, 2, 2, **args)
            for case in (
                (0, 0, 0, 1),
                (1, 2, 0, 1),
                (1, 1, 2, 1),
                (1, 1, 0, 3),
                (True, 1, 0, 1),
                (1, 1, -1, 1),
                (1, 1, 1, LIMIT + 1),
            ):
                with self.assertRaises(ValueError):
                    resources.permit(kind, *case, 2, write=writable, exclusive=writable)
        widened = resources.policy(TEXT.replace("return %ok", "return %yes"))
        with self.assertRaises(ValueError):
            resources.permit("weight", 1, 1, 0, 2, 2, write=True, exclusive=True, rules=widened)

    def test_inline_and_actual_root_effects(self):
        lowered = transform(TEXT)
        self.assertNotIn("call @extract(", lowered)
        for code in (TEXT, lowered):
            rules = resources.policy(code)
            source = torch.arange(32, dtype=torch.uint8)
            target = torch.zeros(8, dtype=torch.uint8)
            rules.borrow(source, 12, 8, target)
            self.assertTrue(torch.equal(source[12:20], target))
            self.assertFalse(rules.access(3, 2, 0, 1, 1, False, False, False))
            if os.getenv("RSI_OPT"):
                verify(code)
        for before, after in [
            ("@extract(%out, %source,", "@extract(%source, %out,"),
            ("@extract(%out, %source,", "@extract(%source, %source,"),
            ("@window(%base, %at,", "@window(%out, %at,"),
            (COPY, COPY + "\n" + COPY),
            (COPY, ""),
            ('rsi.effect = "read"', 'rsi.effect = "write"'),
            ('generation = "version"', 'generation = "model"'),
            ('access = "read"', 'access = "write"'),
        ]:
            changed = TEXT.replace(before, after, 1)
            for code in (changed, transform(changed)):
                with (
                    self.subTest(change=before),
                    self.assertRaisesRegex(ValueError, "resource|storage effect"),
                ):
                    resources.policy(code)
                if os.getenv("RSI_OPT"):
                    verify(code, "resource" if '"' in before else "storage effect")

    def test_dynamic_address_and_external_alias_before_write(self):
        # The source root and type are correct. Only the run-time byte interval is wrong.
        changed = TEXT.replace("@window(%base, %at, %n)", "@window(%base, %n, %n)")
        source = torch.arange(32, dtype=torch.uint8)
        out = torch.full((6,), 255, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "feature address"):
            resources.policy(changed).borrow(source, 3, 6, out)
        self.assertEqual(out.tolist(), [255] * 6)
        data = bytearray(range(64))
        a, b = [torch.frombuffer(data, dtype=torch.uint8, count=16, offset=o) for o in (0, 8)]
        self.assertNotEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())
        with self.assertRaisesRegex(ValueError, "alias"):
            resources.policy().borrow(a, 0, 16, b)
        self.assertEqual(data, bytearray(range(64)))
        for writes, reads in [((b,), (a,)), ((a, b), ()), ((a[1:10],), (a[2:11],)), ((a,), (a[::2],))]:
            with self.assertRaisesRegex(ValueError, "alias"):
                resources.fresh(writes, reads)
        resources.fresh((a[8:],), (a[:8], a[:8]))

    def test_cross_call_write_in_tensor_model(self):
        m = PackedModel(*tiny())
        with ir.Context():
            module = ir.Module.parse(m.text)
            t = str(ir.SymbolTable(module.operation)["extend"].arguments[6].type)
        hidden = f"""
  func.func private @hidden(%weight: {t}) {{
    func.call @sink(%weight) : ({t}) -> ()
    return
  }}
  func.func private @sink({t})
"""
        wrong = m.text.replace("module {", "module {" + hidden, 1).replace(
            "    %0 =", f"    func.call @hidden(%arg6) : ({t}) -> ()\n    %0 =", 1
        )
        with ir.Context():
            module = ir.Module.parse(wrong)
            module.operation.verify()
            with self.assertRaises(ValueError):
                verify_model(m.c, module)
        if os.getenv("RSI_OPT"):
            verify(wrong, "model resource effect")


class Ownership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny(), lora=True)

    def session(self, pages=5):
        db = AdapterStore(self.model, pages)
        session = Session(Plan(streamed(self.model, db)))
        red = db.install("red", 1, TARGET, 2, 1.0, *fixture(self.model.c, 17, 2))
        a = session.open("A", adapter=red)
        session.step([Work(a, (3, 4, 5))], [2])
        return session, red

    def test_registry_uses_positions_and_effects(self):
        db = AdapterStore(self.model, 5)
        engine = Engine(self.model, store=db)
        wanted = resources.effects(self.model, SITE)
        impl = generate(self.model, ROUTED)
        self.assertEqual(impl.effects, wanted)
        self.assertEqual(wanted[-1], (6, "adapter", "read"))
        for wrong in [
            (),
            wanted[:-1],
            (*wanted[:-1], (6, "adapter", "write")),
            (*wanted[:-1], (2, "adapter", "read")),
            wanted[::-1],
        ]:
            with self.assertRaisesRegex(ValueError, "unavailable"):
                Plan(engine, registry=Registry(replace(impl, effects=wrong)))
        with self.assertRaisesRegex(ValueError, "insufficient workspace"):
            Plan(engine, workspace_bytes=16383)
        self.assertEqual(db.free, 5)

    def test_illegal_writes_preserve_parent_history_and_next_step(self):
        session, red = self.session()
        control, _ = self.session()
        db = session.store
        saved = session.current("A")
        view = saved.view
        image = db._current["A"][1]
        table = image.table
        slots = db.snapshot(view)
        page = db.pool[:, table[0].number, :3].clone()
        base = db._base.clone()
        adapter = db.resolve(red)
        self.assertEqual(db.refs[table[0].number], 1)
        with self.assertRaisesRegex(ValueError, "exclusive write"):
            db._transfer(table, 0, 3, tuple(torch.zeros_like(t) for t in slots), private=table)
        with self.assertRaisesRegex(ValueError, "stale physical"):
            db._validate(replace(table[0]))
        # Substitute an overlapping view for a later bank. Preflight the whole gather.
        for protected in (self.model.weights[0], db._weight(red), db.pool):
            values = [torch.zeros_like(x) for x in slots]
            last = db.kv[-1]
            values[last] = protected.flatten()[1 : 1 + slots[last].numel()].view_as(slots[last])
            with self.assertRaisesRegex(ValueError, "gather alias"):
                db._transfer(table, 0, 3, values)
            self.assertFalse(values[db.kv[0]].count_nonzero())
        # The tiny model's FP32 recurrent slot occupies one BF16 KV row. Its
        # dtype and rank can change through a view without changing the bytes.
        values = [torch.zeros_like(x[:1]) for x in slots]
        values[last] = image.fixed[1].view(torch.bfloat16).view_as(values[last])
        with self.assertRaisesRegex(ValueError, "gather alias"):
            db._transfer(table, 0, 1, values)
        self.assertFalse(values[db.kv[0]].count_nonzero())
        equal_slots(slots, db.snapshot(view))
        pin = session.remember("A")
        self.assertTrue(db.covers(pin, 3))
        execute = self.model.extend

        def forged(*args, **kw):
            scores, writes = execute(*args, **kw)
            values = list(writes)
            j = db.kv[0]
            values[j] = db.pool[0, table[0].number, 1].view_as(values[j])
            return scores, tuple(values)

        with (
            patch.object(self.model, "extend", side_effect=forged),
            self.assertRaisesRegex(ValueError, "alias"),
        ):
            session.step([Work(view, (6,))], [0])
        self.assertFalse(db._busy or db._writers or session.history[-1]["published"])
        self.assertIs(session.current("A"), saved)
        self.assertEqual((saved.tokens, saved.cuts), ((3, 4, 5), (3,)))
        self.assertTrue(torch.equal(page, db.pool[:, table[0].number, :3]))
        self.assertTrue(torch.equal(base, db._base) and torch.equal(adapter, db.resolve(red)))
        equal_slots(slots, db.snapshot(view))
        actual = session.step([Work(view, (6,))], [0])["A"]
        ref = control.step([Work(control.current("A").view, (6,))], [0])["A"]
        self.assertTrue(torch.equal(actual, ref))
        equal_slots(db.snapshot(db.view("A")), control.store.snapshot(control.store.view("A")))
        self.assertTrue(torch.equal(page, db.pool[:, table[0].number, :3]))
        session.clear()

    def test_replay_two_of_four_releases_the_rejected_pages(self):
        session, _ = self.session()
        control, _ = self.session()
        db = session.store
        saved = session.current("A")
        initial = db.snapshot(saved.view)
        free = db.free
        first = saved.prediction
        probe, _ = self.session()
        second = probe.step([Work(probe.current("A").view, (first,))], [0])["A"].argmax().item()
        accepted = (first, second)
        # Recovery materializes only the accepted frontier readout.
        reference = control.step([Work(control.current("A").view, accepted)], [1])["A"]
        third = reference[-1].argmax().item()
        draft = (*accepted, (third + 1) % self.model.c.vocab_size, 15)
        for replay in (False, True):
            trial = session.trial("A", draft, can_replay=replay)
            self.assertEqual(trial.tick(), "replay" if replay else "rejected")
            self.assertEqual(trial.accepted, 2)
            self.assertIsNone(trial.next_input)
            self.assertIs(session.current("A"), saved)
            self.assertEqual(db.free, free)
            self.assertFalse(db._writers or db._busy)
            equal_slots(initial, db.snapshot(saved.view))
        self.assertEqual(trial.tick(), "complete")
        self.assertEqual(trial.next_input, third)
        self.assertTrue(torch.equal(trial.scores, reference))
        self.assertEqual(session.current("A").tokens, saved.tokens + accepted)
        equal_slots(db.snapshot(db.view("A")), control.store.snapshot(control.store.view("A")))
        actual = session.step([Work(db.view("A"), (third,))], [0])["A"]
        expected = control.step([Work(control.store.view("A"), (third,))], [0])["A"]
        self.assertTrue(torch.equal(actual, expected))
        equal_slots(db.snapshot(db.view("A")), control.store.snapshot(control.store.view("A")))

    def test_one_shot_interval_and_capacity(self):
        session, _ = self.session(2)
        db = session.store
        a = session.current("A")
        with self.assertRaisesRegex(ValueError, "insufficient pages"):
            session.step([Work(a.view, (7, 8))], [1])
        self.assertIs(session.current("A"), a)
        self.assertFalse(db._writers or db._busy)
        pages = db._alloc(1, interval=(0, 3))
        values = db.snapshot(a.view)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            db._transfer(pages, 0, 1, values, private=pages)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            db._transfer(pages, 0, 3, values, private=(*pages,))
        db._transfer(pages, 0, 3, values, private=pages)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            db._transfer(pages, 0, 3, values, private=pages)
        db._ref(pages, -1)
        self.assertEqual(db.free, 1)

    def test_same_name_new_version_and_borrowed_prefix(self):
        session, old = self.session()
        db = session.store
        session.remember("A")
        new = db.install("red", 2, TARGET, 2, 1.0, *fixture(self.model.c, 31, 2))
        b = session.open("B", adapter=new)
        self.assertIsNone(session.lookup((3, 4, 5), (3,), adapter=new))
        a = db.view("A")
        ids, table = db.parameters((b, a))
        self.assertEqual(ids.tolist(), [2, 1])
        with self.assertRaisesRegex(ValueError, "wrong materialized"):
            db.check_parameters((b, a), ids, table.flip(0))
        with self.assertRaisesRegex(ValueError, "table alias"):
            db.check_parameters((a,), torch.tensor([1], dtype=torch.int32), db._weight(old)[None])
        old_state = db.snapshot(a)

        def cancel(item, _):
            if item.view is a:
                db.cancel(a)
                return None
            return 1

        session.step([Work(b, (6,)), Work(a, (6,))], [0, 1], decide=cancel)
        equal_slots(old_state, db.snapshot(db.view("A")))
        db.close(db.view("A"))
        with self.assertRaisesRegex(ValueError, "still pinned"):
            db.release(old)
        session.clear()
        db.release(old)
        for stale in (old, replace(new)):
            with self.assertRaisesRegex(ValueError, "stale"):
                db.resolve(stale)
        self.assertIs(db.adapter(db.view("B")), new)

    def test_workspace_lifetime_and_stream_failure(self):
        session, _ = self.session()
        db, plan = session.store, session.plan
        saved = session.current("A")
        reserve = plan._reserve
        leases, spans = [], []

        def observe():
            lease = reserve()
            leases.append(lease)

            def run(phase, values):
                out = lease(phase, values)
                if out is not None:
                    spans.append((phase, out.data_ptr(), out.nbytes))
                return out

            return run

        original = Flight.complete

        def check(flight, event):
            with self.assertRaisesRegex(ValueError, "busy"):
                plan._reserve()
            original(flight, event)

        with patch.object(plan, "_reserve", observe), patch.object(Flight, "complete", check):
            session.step([Work(saved.view, (6,))], [0])
        self.assertEqual([x[0] for x in spans], ["input", "staging"])
        self.assertEqual(spans[0][1], spans[1][1])
        self.assertEqual(plan.scratch_bytes, 16384)
        with self.assertRaisesRegex(ValueError, "stale workspace"):
            leases[0]("input", (db.pool,))
        before = session.current("A")
        with (
            patch.object(Flight, "complete", side_effect=RuntimeError("event")),
            self.assertRaises(RuntimeError),
        ):
            session.step([Work(before.view, (7,))], [0])
        self.assertIsNone(plan._inflight)
        self.assertIs(before, session.current("A"))
        self.assertEqual(plan.traces[-1]["dependencies"][-1][2], "drained")
        with (
            patch.object(Flight, "complete", side_effect=RuntimeError("event")),
            patch.object(session.engine._run, "_drain", side_effect=RuntimeError("drain")),
            self.assertRaisesRegex(RuntimeError, "drain"),
        ):
            session.step([Work(before.view, (7,))], [0])
        self.assertIsNotNone(plan._inflight)
        self.assertTrue(db._poisoned and db._busy and db._quarantine)
        with self.assertRaisesRegex(ValueError, "quarantined"):
            plan._reserve()

    def test_second_delta_is_checked_before_the_first_publish(self):
        session, _ = self.session()
        db = session.store
        a = session.current("A")
        b = session.open("B")
        saved = db.snapshot(a.view)
        free = db.free
        prepare = PagedBatch._prepare

        def duplicate(batch, pending):
            first, _ = prepare(batch, pending)
            return first, first

        # Both decisions and both views are valid. Only the second delta is wrong.
        with (
            patch.object(PagedBatch, "_prepare", duplicate),
            self.assertRaisesRegex(ValueError, "cross-sequence delta"),
        ):
            session.step([Work(a.view, (4,)), Work(b, (3,))], [0, 1])
        self.assertIs(session.current("A"), a)
        self.assertIs(db.view("A"), a.view)
        self.assertIs(db.view("B"), b)
        self.assertEqual(db.free, free)
        self.assertFalse(db._writers or db._busy or session.engine.history[-1]["published"])
        equal_slots(saved, db.snapshot(a.view))

    def test_stale_second_sequence_stops_publication(self):
        session, _ = self.session()
        db = session.store
        a = session.current("A")
        b = session.open("B")
        saved = db.snapshot(a.view)

        def invalidate(item, scores):
            if item.view is b:
                db.cancel(b)
            return item.view.length + 1

        with self.assertRaisesRegex(ValueError, "stale decision"):
            session.step([Work(a.view, (4,)), Work(b, (3,))], [0, 1], decide=invalidate)
        self.assertIs(session.current("A"), a)
        self.assertFalse(session.history[-1]["published"] or db._writers or db._busy)
        equal_slots(saved, db.snapshot(a.view))


class Readers(unittest.TestCase):
    def test_cancel_branch_then_last_reader(self):
        result = resource_demo.image()
        self.assertEqual((result["split"], result["window"], result["continued"]), (34, (32, 64), [71, 15]))
        self.assertEqual((result["encodes"], result["after_bytes"]), (1, 0))

    def test_independent_memory_waits_for_last_borrower(self):
        block = CrossAttention()
        memory = torch.arange(256, dtype=torch.float32).view(64, 4)
        a = block.open("A", [Block(Grid(16, 16, 2), memory, 2, 7)])
        owner, source = block._lookup(a)
        bank = block.features
        with bank.read(owner, source, a.memory, rows=(48, 64)) as last:
            block.step([(a, torch.ones(7, 2))], [6])
            b = block.view("A")
            self.assertEqual((b.length, b.memory.rows), (7, 64))
            with self.assertRaisesRegex(ValueError, "busy feature"):
                block.close(b)
            self.assertIs(block.view("A"), b)
            self.assertTrue(torch.equal(last, memory[48:]))
        block.close(b)
        self.assertFalse(bank._live or bank._readers)
        with self.assertRaisesRegex(ValueError, "released"):
            bank.check(owner, source, a.memory)

    def test_failed_fence_retains_source_and_copy(self):
        model = ChunkModel(*reduced())
        q = Chunks(model, Budget(Cost(256, 4096, 71, 192, 512), 16))
        q.submit(q.store.open("A"), picture("A"))
        q.tick()
        pool = q.groups
        (token,) = pool.entries.values()
        bank = pool.values
        with (
            patch.object(bank, "_complete", side_effect=RuntimeError("fence")),
            self.assertRaisesRegex(RuntimeError, "fence"),
            bank.read(pool.owner, token.source, token, rows=(32, 64)) as copy,
        ):
            self.assertEqual(copy.shape, (32, 32))
        self.assertEqual(len(bank._quarantine), 1)
        self.assertIs(next(iter(bank._quarantine.values()))[-1], copy)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            bank.check(pool.owner, token.source, token)
        with self.assertRaisesRegex(ValueError, "busy"):
            q.evict(token)
        self.assertEqual(q.usage().feature_bytes, 4096)

    def test_protocol_query_and_image_adapter_refusal(self):
        stream = Mock()
        event = stream.record_event.return_value
        event.query.return_value = False
        model = ChunkModel(*reduced())
        with self.assertRaisesRegex(ValueError, "unconfirmed feature event"):
            model.resources._complete(stream)
        event.synchronize.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "adapter"):
            model.extend(None, (), parameters=(object(), object()))
        self.assertEqual((model.calls, model.encoder.calls), (0, 0))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
