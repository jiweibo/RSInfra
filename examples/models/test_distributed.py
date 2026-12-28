# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""No checkpoint needed. Rank failures use fresh private CPU processes."""

import socket
import struct
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import local_ranks
import torch
from distribution import MLIR, PATTERNS, DistributedPlan, Flight, Registry, entry
from engine_ir import Engine, Work
from import_model import FIXED, NeoX, config, shapes
from local_ranks import LocalRanks, receive, send, serve
from moe import MoE, fixture
from rank_ops import Block, Layers, pipeline_step
from state_ir import View
from torch.nn import functional as F


def model():
    raw = {
        **FIXED,
        "num_hidden_layers": 6,
        "tie_word_embeddings": False,
        "hidden_size": 128,
        "num_attention_heads": 4,
        "intermediate_size": 512,
        "vocab_size": 64,
        "rotary_emb_base": 10000,
        "rotary_pct": 0.25,
        "layer_norm_eps": 1e-5,
        "max_position_embeddings": 32,
    }
    gen = torch.Generator().manual_seed(21)
    return NeoX(
        raw,
        {k: (torch.randn(s, generator=gen) / 16).half() for k, s in shapes(config(raw)).items()},
    )


def reversed_plan(name):
    text = MLIR.read_text().replace("array<i64: 0, 1>", "array<i64: 1, 0>")
    text = (
        text.replace("array<i64: 0>", "FIRST")
        .replace("array<i64: 1>", "array<i64: 0>")
        .replace("FIRST", "array<i64: 1>")
    )
    for old, new in (
        ("0, 256, 512", "0, 129, 512"),
        ("0, 3, 6", "0, 1, 6"),
        ("0, 2, 3", "0, 1, 3"),
        ("0, 2, 6", "0, 5, 6"),
    ):
        text = text.replace(old, new)
    return DistributedPlan(name, text)


def duplicate_server(*args):
    # This runs in the spawned interpreter. Duplicate the real PP tail reply on the wire.
    def twice(channel, header, data, deadline):
        send(channel, header, data, deadline)
        if "scores" in data:
            send(channel, header, data, deadline)

    with patch.object(local_ranks, "send", twice):
        serve(*args)


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_contracts(self):
        for name in PATTERNS:
            plan = DistributedPlan(name)
            self.assertEqual(plan.layout.group, (0, 1))
            with self.assertRaisesRegex(ValueError, "no matching"):
                DistributedPlan(name, registry=Registry(replace(entry(name), source="other")))
            with self.assertRaisesRegex(ValueError, "no matching"):
                plan.match(9)

    def test_bad_partition_or_attachment(self):
        for name, old, new in (
            ("tp", "0, 256, 512", "0, 256, 511"),
            ("tp", "@post(%sum)", "@post(%work)"),
            ("tp", "cpu.partial_mlp", "cpu.layer_range"),
            ("tp", "host.wait", "host.post"),
            ("pp", "0, 3, 6", "0, 6, 6"),
            ("pp", "@post(%bridge)", "@post(%work)"),
            ("pp", "array<i64: 1>", "array<i64: 0>"),
            ("pp", "send_recv", "all_reduce.sum"),
            ("ep", "0, 2, 3", "1, 2, 3"),
            ("ep", "@post(%active)", "@post(%rows)"),
            ("ep", "all_to_allv.return", "all_to_allv.dispatch"),
            ("ep", "order = 2", "order = 1"),
            ("cp", "0, 2, 6", "0, -1, 6"),
            ("cp", "@wait(%q)", "@wait(%p)"),
            ("cp", "?x2x4xf32", "?x4x2xf32"),
            ("cp", "array<i64: 0, 1>", "array<i64: 1, 1>"),
            ("cp", "peers = array<i64: 0, 1>", "peers = array<i64: 1, 0>"),
        ):
            with self.subTest(name=name, old=old), self.assertRaises(ValueError):
                DistributedPlan(name, MLIR.read_text().replace(old, new))

    def test_uneven_reversed_tp(self):
        gen = torch.Generator().manual_seed(42)
        x, w, b, v, a = [
            torch.randn(s, generator=gen) / 8 for s in ((5, 128), (512, 128), (512,), (128, 512), (128,))
        ]
        plan = reversed_plan("tp")
        block = Block(plan.layout, x=x, up=w, bias=b, down=v, out=a)
        with LocalRanks(plan, simulate=True) as team:
            actual = plan.run(team, View("B"), len(x), block)
        expected = F.linear(F.gelu(F.linear(x, w, b)), v, a)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(actual, expected + a))
        shards = team.history[0]["phases"][0]["rank_results"]
        self.assertEqual(
            [(s["rank"], s["inputs"]["down"]) for s in shards],
            [(1, [128, 129]), (0, [128, 383])],
        )

    def test_ep_empty_and_nonempty(self):
        plan = reversed_plan("ep")
        weights = fixture("cpu")
        gate, up, down = weights.values()
        with LocalRanks(plan, simulate=True) as team:
            for x in (
                torch.tensor([[0.0, 3.0, 4.0, 1.0]]),
                torch.eye(4),
                torch.zeros(5, 4),
            ):
                block = Block(plan.layout, x=x, gate=gate, up=up, down=down)
                y = plan.run(team, View("B"), len(x), block)
                expected, ids, *_ = MoE()(x, weights)
                torch.testing.assert_close(y, expected, rtol=1e-6, atol=2e-6)
                self.assertTrue(torch.equal(ids.flatten(), block.ids))
        self.assertEqual(team.history[0]["phases"][1]["rank_results"][0]["inputs"]["rows"], [0, 4])

    def test_ep_repeated_slot(self):
        plan = DistributedPlan("ep")
        w = fixture("cpu")
        op = Block(
            plan.layout,
            x=torch.eye(4),
            gate=w["router.weight"],
            up=w["experts.up"],
            down=w["experts.down"],
        )
        with (
            LocalRanks(plan, simulate=True) as team,
            self.assertRaisesRegex(ValueError, "expert slot"),
            team.attempt(View("B"), 5),
        ):
            flight = Flight(plan.layout, team, op)
            flight.post().wait().post()
            original = op.assignments[0]
            team.outstanding[0]["slots"] = original.roll(1)
            flight.wait()
        self.assertFalse(hasattr(op, "result"))

    def test_cp_future_mask_and_order(self):
        plan = reversed_plan("cp")
        q, k, v = [torch.arange(24).reshape(6, 4).float() / 20 for _ in range(3)]
        with LocalRanks(plan, simulate=True) as team:
            op = Block(plan.layout, q=q, k=k, v=v)
            y = plan.run(team, View("B"), 6, op)
            expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.testing.assert_close(y, expected, rtol=1e-6, atol=2e-6)
            v[-1] += 2
            z = plan.run(team, View("B"), 6, Block(plan.layout, q=q, k=k, v=v))
            self.assertTrue(torch.equal(z[:-1], y[:-1]))
            self.assertFalse(torch.equal(z[-1], y[-1]))
            with self.assertRaisesRegex(ValueError, "expected CPU"):
                Block(plan.layout, q=q[:-1], k=k, v=v)

    def test_foreign_or_missing_ranks(self):
        plan = DistributedPlan("cp")
        with LocalRanks(plan, simulate=True) as team:
            values = torch.zeros(6, 4)
            block = Block(reversed_plan("cp").layout, q=values, k=values, v=values)
            with self.assertRaisesRegex(ValueError, "foreign rank"):
                plan.run(team, View("A"), 6, block)
            with (
                self.assertRaisesRegex(ValueError, "participant"),
                team.attempt(View("A"), 5),
            ):
                team.post(0, {0: {}})
            self.assertFalse(team.history[-1]["phases"])
            self.assertTrue(team.closed)

    def test_missing_wait_and_repeat(self):
        plan = DistributedPlan("cp")
        values = torch.zeros(6, 4)
        block = Block(plan.layout, q=values, k=values, v=values)
        with LocalRanks(plan, simulate=True) as team:
            with (
                self.assertRaisesRegex(ValueError, "unfinished"),
                team.attempt(View("A"), 5),
            ):
                flight = Flight(plan.layout, team, block)
                flight.post().wait()
                with self.assertRaisesRegex(ValueError, "consumed"):
                    flight.wait()
                flight.post()
            self.assertFalse(team.history[-1]["fenced"])

    def test_missing_collective_member_times_out(self):
        plan = DistributedPlan("cp")
        x = torch.ones(6, 4)
        op = Block(plan.layout, q=x, k=x.clone(), v=x.clone())
        posted = []

        def omit(channel, header, data, deadline):
            rank = header[0][-1]
            if rank == 0:
                send(channel, header, data, deadline)
                posted.append(rank)

        with LocalRanks(plan) as team, patch.object(local_ranks, "send", omit):
            with self.assertRaises(TimeoutError):
                plan.run(team, View("B"), 6, op, timeout=1)
            self.assertEqual(posted, [0])
            self.assertFalse(team.history[-1]["phases"])
            self.assertFalse(hasattr(op, "kv"))
            self.assertTrue(team.closed and not team.processes)
            self.assertEqual(set(team.exits), {0, 1})

    def test_truncated_frame_deadline(self):
        a, b = socket.socketpair(socket.AF_UNIX)
        with a, b:
            a.sendall(struct.pack("!II", 3, 0) + b"[")
            with self.assertRaises(TimeoutError):
                receive(b, time.monotonic() + 0.05)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = model()

    def setUp(self):
        self.plan = DistributedPlan("pp")
        self.engine = Engine(self.model)
        self.store = self.engine.store
        self.work = Work(self.store.open("A"), (4, 5, 6))

    def run_step(self, team, **kwargs):
        return pipeline_step(self.plan, team, self.engine, self.work, **kwargs)

    def check_released(self, team):
        self.assertTrue(team.closed)
        self.assertFalse(team.processes or team.active or self.store._busy)
        self.assertIsNone(team.outstanding)
        self.assertEqual(set(team.exits), {0, 1})
        self.assertTrue(all(code is not None for code in team.exits.values()))
        self.assertTrue(all(channel.fileno() == -1 for channel in team.channels.values()))

    def check_rollback(self, team, before=None):
        self.check_released(team)
        self.assertIs(self.store.view("A"), self.work.view)
        self.assertFalse(team.history[-1]["fenced"])
        self.assertFalse(self.engine.history[-1]["published"])
        snapshot = self.store.snapshot(self.work.view)
        if before is None:
            self.assertFalse(any(t.numel() for t in snapshot))
        else:
            for a, b in zip(before, snapshot, strict=True):
                self.assertTrue(torch.equal(a, b))
        self.assertFalse(self.engine._objects)

    def test_actual_pipeline_reversed_split_and_cancel(self):
        self.plan = reversed_plan("pp")
        ref = Engine(self.model)
        expected = ref.step([Work(ref.store.open("A"), self.work.tokens)], range(3))
        with LocalRanks(self.plan) as team:
            actual = self.run_step(team)
            self.assertTrue(torch.equal(actual["A"], expected["A"]))
            view = self.store.view("A")
            before = self.store.snapshot(view)
            for a, b in zip(before, ref.store.snapshot(ref.store.view("A")), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual((view.version, view.length), (1, 3))
            phases = team.history[-1]["phases"]
            self.assertEqual([p["exchange"] for p in phases], ["send_recv", "complete"])
            first, last = [p["rank_results"][0] for p in phases]
            self.assertEqual((first["rank"], last["rank"]), (1, 0))
            self.assertIn("gpt_neox.embed_in.weight", first["inputs"])
            self.assertNotIn("gpt_neox.embed_in.weight", last["inputs"])
            self.assertNotIn("k1", first["inputs"])
            self.assertNotIn("k0", last["inputs"])
            self.assertEqual((len(first["tensors"]), len(last["tensors"])), (3, 11))
            with self.assertRaisesRegex(ValueError, "stale"):
                self.run_step(team)
            self.assertEqual(team.serial, 1)
            self.work = Work(view, (2,))
            # Invalidate the lease after the first rank has completed but before sending the bridge.
            original = team.wait

            def cancel(i):
                values = original(i)
                if i == 0:
                    self.store.cancel(view)
                    self.assertIn("A", self.store._busy)
                return values

            with (
                patch.object(team, "wait", cancel),
                self.assertRaisesRegex(ValueError, "stale decision"),
            ):
                self.run_step(team)
            self.assertTrue(team.history[-1]["fenced"])
            current = self.store.view("A")
            self.assertEqual((current.epoch, current.version, current.length), (2, 1, 3))
            for a, b in zip(before, self.store.snapshot(current), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertFalse(self.store._busy)
            self.work = Work(current, (2,))
            self.run_step(team)
            self.assertEqual(self.store.view("A").version, 2)
            self.assertEqual(team.history[-1]["view"], ["A", 2, 1, 3])
        self.check_released(team)
        self.assertEqual(team.exits, {0: 0, 1: 0})

    def test_duplicate_final_result_on_wire(self):
        with (
            patch.object(local_ranks, "serve", duplicate_server),
            LocalRanks(self.plan) as team,
        ):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                self.run_step(team)
            self.assertEqual(len(team.history[-1]["phases"]), 2)
            self.check_rollback(team)

    def test_timeout_after_first_stage(self):
        self.engine.step([self.work], [2])
        self.work = Work(self.store.view("A"), (3,))
        before = self.store.snapshot(self.work.view)
        dropped = []

        def drop(channel, header, data, deadline):
            if header[3] == 1:
                dropped.append(header[3])
            else:
                send(channel, header, data, deadline)

        with LocalRanks(self.plan) as team, patch.object(local_ranks, "send", drop):
            with self.assertRaises(TimeoutError):
                self.run_step(team, timeout=2)
            self.assertEqual(dropped, [1])
            self.check_rollback(team, before)
        # A fresh ordinary Engine invocation can reuse the prefix after drain.
        self.engine.step([self.work], [0])
        self.assertEqual(self.store.view("A").version, 2)

    def test_rank_error_propagates(self):
        original = Layers.input

        def damaged(op, site, rank):
            packet = original(op, site, rank)
            if site == "last":
                del packet["k3"]
            return packet

        with LocalRanks(self.plan) as team, patch.object(Layers, "input", damaged):
            with self.assertRaisesRegex(RuntimeError, "rank 1 failed with KeyError"):
                self.run_step(team)
            self.check_rollback(team)

    def test_rollback_incomplete_and_nan(self):
        for damage in ("missing", "nan"):
            with (
                self.subTest(damage=damage),
                LocalRanks(self.plan, simulate=True) as team,
            ):
                original = team.wait

                def tamper(index, original=original, damage=damage):
                    values = original(index)
                    if index == 1:
                        if damage == "missing":
                            del values[1]["v5"]
                        else:
                            values[1]["k4"].fill_(torch.nan)
                    return values

                with (
                    patch.object(team, "wait", tamper),
                    self.assertRaisesRegex(ValueError, "incomplete|nonfinite"),
                ):
                    self.run_step(team)
                self.assertIs(self.store.view("A"), self.work.view)
                self.assertFalse(self.store._busy)

    def test_wrong_reply_identity(self):
        with LocalRanks(self.plan, simulate=True) as team:
            team.channels[0] = socket.socket(socket.AF_UNIX)
            with (
                self.assertRaisesRegex(ValueError, "stale"),
                team.attempt(self.work.view, 3),
            ):
                stale = team.header(0, 0)
                stale[2] = ["A", 2, 0, 0]
                with patch.object(local_ranks, "receive", return_value=(stale, {})):
                    team.reply(0, 0)


if __name__ == "__main__":
    unittest.main()
