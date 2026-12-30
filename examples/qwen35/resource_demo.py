# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0030. Exercise the real CPU paths. No checkpoint or CUDA runtime required."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import resources
import torch
from chunk_schedule import Chunks
from engine_ir import Work
from image_chunks import ChunkModel
from input_demo import picture
from lora import TARGET, AdapterStore, fixture
from media_budget import Budget, Cost
from packed_model import PackedModel, require
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from streams import streamed
from test_image import reduced
from test_packed_model import tiny
from test_storage import equal_slots


def rejected(action, reason):
    try:
        action()
    except ValueError as error:
        require(reason in str(error), str(error))
        return str(error)
    raise AssertionError("unexpected success")


def text():
    model = PackedModel(*tiny(), lora=True)
    db = AdapterStore(model, 8)
    plan = Plan(streamed(model, db))
    session = Session(plan)

    def install(version, seed):
        return db.install("red", version, TARGET, 2, 1.0, *fixture(model.c, seed, 2))

    old, new = install(1, 17), install(2, 31)
    a = session.open("A", adapter=old)
    b = session.open("B", adapter=new)

    def choose(item, _):
        if item.view is b:
            db.cancel(b)
            return None
        return 3

    out = session.step([Work(a, (1, 2, 3)), Work(b, (4,))], [2, 3], decide=choose)
    require(list(out) == ["A"] and not session.current("B").tokens, "cancelled B escaped")
    history = session.current("A")
    page = db._current["A"][1].table
    require(len(page) == db.refs[page[0].number] == 1, "expected one committed owner")
    saved = db.snapshot(history.view)
    bad = tuple(torch.zeros_like(t) for t in saved)
    refusal = rejected(lambda: db._transfer(page, 0, 3, bad, private=page), "exclusive write")
    equal_slots(saved, db.snapshot(history.view))
    require(session.current("A") is history, "changed history")
    session.remember("A")
    require(session.lookup(history.tokens, history.cuts, adapter=new) is None, "old prefix reused")
    db.close(history.view)
    rejected(lambda: db.release(old), "still pinned")
    session.clear()
    db.release(old)
    rejected(lambda: db.resolve(old), "stale")
    db.close(db.view("B"))
    db.release(new)
    require(db.free == 8 and not db._writers and plan._inflight is None, "leaked submission")
    return plan, {
        "rows": len(plan.engine.history[0]["frame"]["tokens"]),
        "readouts": plan.engine.history[0]["frame"]["readouts"],
        "visible": list(history.tokens),
        "versions": [old.version, new.version],
        "selectors": db.bindings[0]["ids"],
        "effects": plan.selected.effects,
        "completion": plan.traces[0]["dependencies"],
        "refused": refusal,
        "free_pages": db.free,
    }


def image():
    model = ChunkModel(*reduced())
    limit = Cost(256, 64 * 2 * model.c.hidden_size, 71, 192, 512)
    q = Chunks(model, Budget(limit, 16))
    db, pool = q.store, q.groups
    q.submit(db.open("A"), picture("A"))
    q.tick(available=replace(limit, language_rows=34))
    a = db.view("A")
    ticket = db.save(a)
    b = db.open("B", checkpoint=ticket)
    token = a.cursor.feature
    window = a.cursor.remaining
    require(window == (32, 64) and b.cursor.feature is token, "wrong feature branch")
    with pool.values.read(pool.owner, token.source, token, rows=window) as part:
        current = q.cancel(a)
        db.close(current)
        db.forget(ticket)
        blocked = rejected(lambda: pool.values.release(token), "busy feature")
        q.resume(b)
        scores = q.tick()["B"]
        require(db.view("B").cursor.feature is None, "retained completed feature")
        # The independent borrower is now the last reader. No cursor or checkpoint remains.
        rejected(lambda: q.evict(token), "busy feature")
        require(torch.equal(part, pool.values._live[token][1][32:64]), "changed projection")
    q.evict(token)
    live = db.view("B")
    require(model.encoder.calls == 1 and q.usage().feature_bytes == 0, "leaked feature or re-encode")
    return {
        "split": a.length,
        "window": window,
        "axes": a.cursor.next_axes,
        "refused": blocked,
        "continued": [live.length, live.cursor.next_position],
        "greedy": scores.argmax().item(),
        "encodes": model.encoder.calls,
        "after_bytes": q.usage().feature_bytes,
    }


def run(output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    plan, report = text()
    results = {"mode": "cpu", "text": report, "image": image()}
    for name, program in (
        ("resources", resources.policy().text),
        ("storage", (MLIR / "storage.mlir").read_text()),
        ("model", plan.model.text),
        ("bound", plan.bound.text),
        ("plan", plan.rules.text),
        ("step", plan.engine.text),
    ):
        (output / (name + ".mlir")).write_text(program)
    (output / "resources.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
