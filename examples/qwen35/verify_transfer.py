# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0018. Spawn an independent Decode process and compare with local synchronous execution."""

import argparse
import json
import multiprocessing
import os
from pathlib import Path

import torch
from engine_ir import Engine, Work
from generate import device_info
from hf_import import REVISION, load
from lora import TARGET, AdapterStore, fixture
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from streams import streamed
from transfer import PlacedStore, Receiver, Route, Sender, pack, unpack
from verify import check
from verify_engine import compare, compare_slots, difference
from verify_lora import expect_error

PROMPT = ((248045, 846, 198), (3710, 369))


def install(db, version=1):
    return db.install("red", version, TARGET, 2, 1.0, *fixture(db.model.c, 17 if version == 1 else 31, 2))


def step(s, ids):
    result = s.step([Work(s.store.view("A"), ids)], [len(ids) - 1])["A"]
    trace = s.history[-1]
    check(
        trace["calls"] == 1 and len(trace["sites"]) == 101 and len(trace["updates"]) == 48,
        "missing model work",
    )
    return result


def observation(s, scores):
    # Test-only reverse channel. Positional labels do not use the transfer's mapping by role.
    h = s.current("A")
    tensors = {str(i): t.cpu().contiguous() for i, t in enumerate(s.store.snapshot(h.view))}
    if scores is not None:
        tensors["logits"] = scores.cpu().contiguous()
    return pack({"length": h.view.length, "token": h.prediction, "cuts": h.cuts}, tensors)


@torch.inference_mode()
def decode(path, device, conn):
    torch.set_num_threads(4)
    model = PackedModel(*load(path, device), lora=True)
    db = PlacedStore(model, 16, Route(), "decode")
    session = Session(Plan(streamed(model, db)))
    red, other = install(db), install(db, 2)
    conn.send_bytes(db.instance.encode("ascii"))
    origin = conn.recv_bytes().decode("ascii")
    sink = Receiver(session, red, origin)
    grant = ack = None
    counts = {"prepare": 0, "install": 0, "dropped_ack": 0}
    token = None
    with conn:
        while True:
            message = conn.recv_bytes()
            op, data = message[:1], message[1:]
            if op == b"P":
                if not counts["prepare"]:
                    expect_error(
                        lambda data=data: Receiver(session, other, origin).prepare(data), "incompatible"
                    )
                    expect_error(lambda data=data: sink.prepare(data[:-1]), "bad packet")
                    check(db.free == 16, "bad packet occupied pages")
                reply = sink.prepare(data)
                counts["prepare"] += 1
                check(not db._current and not session.ledger, "private state escaped")
            elif op in (b"L", b"I"):
                grant = data
                ack = sink.install(grant)
                counts["install"] += 1
                if op == b"L":
                    counts["dropped_ack"] += 1
                    # The transport returns a test fault marker without the receipt.
                    reply = b"LOST"
                else:
                    reply = ack
            elif op == b"C":
                token = sink.claim(ack)
                expect_error(lambda ack=ack: sink.claim(ack), "claimed")
                h = session.current("A")
                check(token == h.prediction and h.view.epoch == 2 and h.view.version == 2, "bad frontier")
                session.remember("A")
                check(session.lookup(h.tokens, h.cuts, adapter=red) is not None, "missing restored prefix")
                check(session.lookup(h.tokens, h.cuts, adapter=other) is None, "cross-version hit")
                session.clear()
                pages = len(db.describe(h.view))
                reply = observation(session, None)
            elif op == b"D":
                scores = step(session, (token,))
                token = session.current("A").prediction
                # A severely delayed duplicate cannot reset a frontier that already advanced.
                current = db.view("A")
                check(
                    sink.install(grant) == ack and db.view("A") is current, "late duplicate rewound state"
                )
                reply = observation(session, scores)
            elif op == b"X":
                publications = sum(e[0] == "install" for e in db.events)
                check(publications == 1 and model.calls == 2, "duplicate publish or prefix recomputation")
                db.close(db.view("A"))
                db.release(red)
                db.release(other)
                check(db.free == 16 and not db.reserved and not db._readers, "target leak")
                conn.send_bytes(
                    json.dumps(
                        {
                            **counts,
                            "pid": os.getpid(),
                            "published": publications,
                            "pages": pages,
                            "layout": db.layout[:2],
                            "free": db.free,
                            "calls": model.calls,
                            "adapter": red.digest,
                            "model": model.digest,
                        }
                    ).encode()
                )
                return
            else:
                raise ValueError("unknown test command")
            conn.send_bytes(reply)


class Link:
    def __init__(self, conn, sender):
        self.conn, self.sender = conn, sender

    def exchange(self, command, data=b""):
        self.conn.send_bytes(command + data)
        check(self.conn.poll(600), "decode response timeout")
        return self.conn.recv_bytes()

    def prepare(self, packet):
        self.size = len(packet)
        ready = self.exchange(b"P", packet)
        check(self.exchange(b"P", packet) == ready, "non-idempotent prepare")
        return ready

    def install(self, grant):
        check(self.exchange(b"L", grant) == b"LOST", "expected lost acknowledgment")
        db = self.sender.db
        count = db.model.calls
        expect_error(lambda: step(self.sender.s, (7,)), "overlapping writer")
        expect_error(self.sender.cancel, "cannot revoke grant")
        check(db.model.calls == count and db.free == 14, "source lost its fence or retention")
        return self.exchange(b"I", grant)


def compare_observation(reply, oracle, reference):
    row, values = unpack(reply)
    h = oracle.current("A")
    check(row == {"length": h.view.length, "token": h.prediction, "cuts": list(h.cuts)}, "history")
    slots = tuple(values.pop(str(i)).to(oracle.model.device) for i in range(48))
    compare_slots(slots, oracle.store.snapshot(h.view), "local continuation")
    if reference is not None:
        actual = values.pop("logits").to(oracle.model.device)
        compare(actual, reference, "decode logits")
        check(actual.argmax().item() == row["token"], "decode readout")
        row["logits"] = difference(actual, reference)
    check(not values, "unexpected test payload")
    return {**row, "slots": 48}


@torch.inference_mode()
def prefill(path, device, conn, output):
    route = Route()
    model = PackedModel(*load(path, device), lora=True)
    db = PlacedStore(model, 16, route, "prefill")
    src = Session(Plan(streamed(model, db)))
    # The synchronous control retains its own history in the original layout.
    local = AdapterStore(model, 16)
    oracle = Session(Plan(Engine(model, store=local)))
    a, b = install(db), install(local)
    src.open("A", adapter=a)
    oracle.open("A", adapter=b)
    pre = []
    for ids in PROMPT:
        actual, reference = step(src, ids), step(oracle, ids)
        compare(actual, reference, "prefill logits")
        compare_slots(db.snapshot(db.view("A")), local.snapshot(local.view("A")), "prefill state")
        check(src.current("A").prediction == oracle.current("A").prediction, "prefill token")
        pre.append(
            {
                "length": db.view("A").length,
                "token": actual.argmax().item(),
                "slots": 48,
                "logits": difference(actual, reference),
            }
        )
    old = db.view("A")
    pages = len(db.describe(old))
    fixed = db._current["A"][1].fixed
    conn.send_bytes(db.instance.encode("ascii"))
    destination = conn.recv_bytes().decode("ascii")
    sender = Sender(src, destination)
    link = Link(conn, sender)
    ack = route.move("A", sender, link)
    check(sender.retire(ack) == ack and not src.ledger and db.free == 16, "source cleanup")
    expect_error(lambda: db.open("A", adapter=a), "retired")
    expect_error(lambda: db.snapshot(old), "stale")
    db.release(a)
    # No other clients or pins in this isolated source. Reuse every released byte before Decode reads.
    db.pool.zero_()
    for t in fixed:
        if t is not None:
            t.zero_()
    db.synchronize()
    restored = compare_observation(link.exchange(b"C"), oracle, None)
    post = []
    for _ in range(2):
        scores = step(oracle, (oracle.current("A").prediction,))
        post.append(compare_observation(link.exchange(b"D"), oracle, scores))
    stats = json.loads(link.exchange(b"X"))
    check(stats.pop("pid") != os.getpid(), "same process")
    check(stats["model"] == model.digest and stats["adapter"] == a.digest, "identity changed")
    check((pages, stats["pages"]) == (2, 3) and stats["layout"] == [2, "vk"], "wrong placement")
    local.close(local.view("A"))
    local.release(b)
    check(local.free == 16 and not db._busy, "remaining owner")
    evidence = {
        "revision": REVISION,
        "device": device_info() if device == "cuda" else "cpu",
        "independent_processes": True,
        "bytes": link.size,
        "model": model.digest,
        "source": {"pages": pages, "layout": db.layout[:2], "free": db.free, "overwritten": True},
        "target": stats,
        "prefill": pre,
        "restored": restored,
        "decode": post,
    }
    (output / "transfer.mlir").write_text(route.text)
    (output / "transfer.json").write_text(json.dumps(evidence) + "\n")
    print(device, "handoff", restored, "continuation", post, "target", stats, flush=True)


def run(path, device, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=decode, args=(path, device, child))
    worker.start()
    child.close()
    try:
        with parent:
            prefill(path, device, parent, output)
    finally:
        worker.join()
    check(worker.exitcode == 0, "decode process failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.device, args.output)
