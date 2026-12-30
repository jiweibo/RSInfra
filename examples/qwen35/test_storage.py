# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Storage tests use 24 real (reduced-width) layers and 12 physical KV banks."""

import os
import subprocess
import unittest
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from packed_model import PackedModel
from paged import STORAGE as CONTRACTS
from paged import PagedStore
from rules import LIMIT, MLIR, Rules
from test_core import verify
from test_packed_model import tiny

STORAGE = (MLIR / "storage.mlir").read_text()
COPY = next(line for line in STORAGE.splitlines() if "memref.copy %src, %row" in line)
TYPES = "(memref<?xindex>, index, index, memref<?xbf16>, memref<?xbf16>) -> ()"
SLICE = "memref<?xbf16, strided<[1], offset: ?>>"
WRITE = f"    func.call @scatter(%table, %position, %width, %pool, %row) : {TYPES}"
EXTRA = STORAGE.replace(
    COPY, COPY + "\n    %zero = arith.constant 0 : index\n" + WRITE.replace("%position", "%zero")
)


def delegated():
    # Two reordered calls. Only the actual operands identify the destination.
    helpers = f"""
  func.func private @alias(%buffer: memref<?xbf16>) -> memref<?xbf16> {{
    return %buffer : memref<?xbf16>
  }}
  func.func private @move(%out: memref<?xbf16>, %input: {SLICE}) {{
    %alias = func.call @alias(%out) : (memref<?xbf16>) -> memref<?xbf16>
    memref.copy %input, %alias : {SLICE} to memref<?xbf16>
    return
  }}
  func.func private @read(%bank: memref<?xbf16>, %out: memref<?xbf16>, %i: index, %n: index) {{
    %slice = memref.subview %bank[%i] [%n] [1] : memref<?xbf16> to {SLICE}
    func.call @move(%out, %slice) : (memref<?xbf16>, {SLICE}) -> ()
    return
  }}
"""
    call = (
        "    func.call @read(%pool, %row, %address, %width) : "
        "(memref<?xbf16>, memref<?xbf16>, index, index) -> ()"
    )
    return STORAGE.replace(COPY, call).replace("module {", "module {" + helpers)


def variants(text):
    yield text
    if opt := os.getenv("MLIR_OPT"):
        yield subprocess.check_output([opt, "--inline", "--canonicalize"], text=True, input=text)


def fail_copy(db, direction, message):
    # Leave the sealed Plan imports intact. Fail inside the real transfer,
    # after the address/permission checks and before copying the selected row.
    from rules import copy_row

    def fault(src, dst):
        bank = dst if direction == "scatter" else src
        if bank.untyped_storage().data_ptr() == db.pool.data_ptr():
            raise RuntimeError(message)
        return copy_row(src, dst)

    return patch("rules.copy_row", fault)


def equal_slots(a, b):
    if len(a) != 48 or len(b) != 48:
        raise AssertionError("incomplete state")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if not torch.equal(x, y) or x.dtype != y.dtype:
            raise AssertionError(f"slot {i}")


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = PackedModel(*tiny())

    def test_cross_page_cow_and_lowering(self):
        variants = [None]
        if tool := os.getenv("MLIR_OPT"):
            lowered = subprocess.check_output(
                [tool, str(MLIR / "storage.mlir"), "--inline", "--canonicalize"], text=True
            )
            self.assertNotIn("call @offset", lowered)
            variants.append(lowered)
        for code in variants:
            db = PagedStore(self.model, 13, text=code)
            packed = Engine(self.model, store=db)
            dense = Engine(self.model)
            for engine in (packed, dense):
                for seq, length in (("A", 7), ("B", 32)):
                    engine.step([Work(engine.store.open(seq), tuple(range(length)))], [])
            b0 = db.snapshot(db.view("B"))

            def step(e):
                def accept(item, scores):
                    if item.view.seq == "B":
                        e.store.cancel(item.view)
                        return None
                    return 10

                return e.step(
                    [Work(e.store.view("A"), (7, 8, 9)), Work(e.store.view("B"), (5,))],
                    [2, 3],
                    decide=accept,
                )

            self.assertTrue(torch.equal(step(dense)["A"], step(packed)["A"]))
            a = db.view("A")
            self.assertEqual(db.describe(a), [(0, 1), (10, 1), (11, 1)])
            saved = db.snapshot(a)
            equal_slots(saved, dense.store.snapshot(dense.store.view("A")))
            equal_slots(db.snapshot(db.view("B")), b0)
            for bank, idx in enumerate(db.kv):
                self.assertTrue(torch.equal(db.pool[bank, 10, 3], saved[idx][7].flatten()))
                self.assertTrue(torch.equal(db.pool[bank, 11, 0], saved[idx][8].flatten()))
            c = db.open("C", branch=a)
            self.assertEqual(db.describe(c), db.describe(a))
            packed.step([Work(c, (10,))], [0])
            self.assertEqual(db.describe(db.view("C")), [(0, 1), (10, 1), (1, 2)])
            equal_slots(db.snapshot(a), saved)

    def test_rollback_and_reuse(self):
        db = PagedStore(self.model, 2)
        engine = Engine(self.model, store=db)
        a, b = db.open("A"), db.open("B")
        with self.assertRaisesRegex(ValueError, "insufficient pages"):
            engine.step([Work(a, (2,)), Work(b, (3,) * 5)], [])
        self.assertEqual((db.free, engine.history[-1]["calls"]), (2, 0))
        with (
            patch.object(db.rules, "scatter", side_effect=RuntimeError("copy failed")),
            self.assertRaisesRegex(RuntimeError, "copy failed"),
        ):
            engine.step([Work(a, (3,))], [])
        self.assertEqual(db.free, 2)
        self.assertIs(db.view("A"), a)
        engine.step([Work(a, (2, 3))], [])
        current = db.view("A")
        pin = db.pin(current)
        old = db._pins[pin][0].table[0]
        db.close(current)
        self.assertEqual(db.free, 1)
        db.unpin(pin)
        self.assertEqual(db.free, 2)
        engine.step([Work(b, (9,))], [])
        with self.assertRaisesRegex(ValueError, "stale physical"):
            db._validate(old)
        with self.assertRaisesRegex(ValueError, "stale reader"):
            db.unpin(pin)
        self.assertEqual(db.open("A").epoch, 2)

    def test_transitive_storage_effects(self):
        legal = delegated()
        for source in (
            EXTRA,
            STORAGE.replace(COPY, WRITE),
            STORAGE.replace(COPY, COPY + "\n" + COPY),
            STORAGE.replace(COPY, ""),
            legal.replace("@read(%pool, %row,", "@read(%row, %pool,"),
            legal.replace("@read(%pool, %row,", "@read(%pool, %pool,"),
            legal.replace("@read(%pool, %row,", "@read(%row, %row,"),
            legal.replace(
                f"%input, %alias : {SLICE} to memref<?xbf16>",
                f"%alias, %input : memref<?xbf16> to {SLICE}",
            ),
            STORAGE.replace("memref.copy %row, %dst", "memref.copy %pool, %dst"),
        ):
            for text in variants(source):
                with self.subTest(source=source[-360:]), self.assertRaisesRegex(ValueError, "storage effect"):
                    PagedStore(self.model, 8, text=text)
                if os.getenv("RSI_OPT"):
                    with self.subTest(verifier=source[-360:]):
                        verify(text, "storage effect")

    def test_shared_page_with_delegated_copy(self):
        for source in (STORAGE, delegated()):
            for text in variants(source):
                if os.getenv("RSI_OPT"):
                    verify(text)
                db = PagedStore(self.model, 8, text=text)
                engine, ref = Engine(self.model, store=db), Engine(self.model)
                for runner in (engine, ref):
                    runner.step([Work(runner.store.open("A"), (2, 5, 7))], [2])
                a = db.view("A")
                pin = db.pin(a)
                b = db.open("B", pin=pin)
                page = db.describe(a)[0][0]
                old = db.pool[:, page, :3].clone()
                self.assertEqual((len(old), db.refs[page], db.free), (12, 3, 7))
                # A failed candidate must never replace the live read path.
                with self.assertRaisesRegex(ValueError, "storage effect"):
                    db.rules = Rules("storage.mlir", CONTRACTS, text=EXTRA)
                self.assertFalse(engine.step([Work(b, (4,))], [0], decide=lambda *_: None))
                self.assertIs(db.view("A"), a)
                self.assertIs(db.view("B"), b)
                self.assertEqual((a.version, a.length, db.refs[page], db.free), (1, 3, 3, 7))
                self.assertTrue(torch.equal(db.pool[:, page, :3], old))
                expected = ref.store.snapshot(ref.store.view("A"))
                equal_slots(db.snapshot(a), expected)
                equal_slots(db.snapshot(b), expected)
                y = engine.step([Work(a, (7,))], [0])["A"]
                z = ref.step([Work(ref.store.view("A"), (7,))], [0])["A"]
                self.assertTrue(torch.equal(y, z))
                equal_slots(db.snapshot(db.view("A")), ref.store.snapshot(ref.store.view("A")))
                db.close(b)
                db.close(db.view("A"))
                db.unpin(pin)
                self.assertEqual(db.free, 8)

    def test_wrong_dynamic_address_and_alias_before_copy(self):
        source = delegated().replace("@read(%pool, %row, %address,", "@read(%pool, %row, %position,")
        db = PagedStore(self.model, 2, text=source)
        pool = torch.arange(16, dtype=torch.bfloat16)
        row = torch.full((2,), -1, dtype=pool.dtype)
        with self.assertRaisesRegex(ValueError, "illegal page address"):
            db.rules.gather((1,), 1, 2, pool, row)
        self.assertEqual(row.tolist(), [-1, -1])
        with self.assertRaisesRegex(ValueError, "alias"):
            db.rules.scatter((1,), 1, 2, pool, pool[:2])
        self.assertEqual(pool.tolist(), list(range(16)))

        # Distinct PyTorch storages can still cover overlapping external bytes.
        backing = bytearray(32)
        pool = torch.frombuffer(backing, dtype=torch.bfloat16)
        overlap = torch.frombuffer(backing, dtype=torch.bfloat16, count=2, offset=4)
        with self.assertRaisesRegex(ValueError, "alias"):
            db.rules.scatter((1,), 0, 2, pool, overlap)

    def test_no_copy_before_late_arithmetic_failure(self):
        bad = STORAGE.replace(COPY, COPY + """
    %zero = arith.constant 0 : index
    %bad = arith.divui %position, %zero : index""")
        db = PagedStore(self.model, 2, text=bad)
        row = torch.zeros(2, dtype=torch.bfloat16)
        pool = torch.ones(16, dtype=row.dtype)
        with self.assertRaisesRegex(ValueError, "division by zero"):
            db.rules.gather((1,), 0, 2, pool, row)
        self.assertEqual(row.tolist(), [0, 0])

    def test_guard_and_illegal_address(self):
        with self.assertRaisesRegex(ValueError, "pool capacity"):
            PagedStore(self.model, LIMIT)
        db = PagedStore(self.model, 3)
        with self.assertRaisesRegex(ValueError, "overflow"):
            db.rules.reserve(3, LIMIT)
        with self.assertRaisesRegex(ValueError, "outside page table"):
            db._transfer((), 0, 1, ())
        p = db._alloc(1)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            db._transfer(p, 0, 1, (), private=())
        with self.assertRaisesRegex(ValueError, "aliased"):
            db._transfer(p + p, 0, 1, ())
        with self.assertRaisesRegex(ValueError, "ABI mismatch"):
            PagedStore(self.model, 3, text=db.rules.text.replace("storage.reserve@1", "storage.reserve@2"))
        bad = PagedStore(self.model, 3, text=db.rules.text.replace("%base, %lane", "%base, %page"))
        with self.assertRaisesRegex(ValueError, "illegal page address"):
            Engine(self.model, store=bad).step([Work(bad.open("X"), (3, 4))], [0])
        self.assertEqual(bad.free, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
