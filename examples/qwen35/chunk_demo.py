# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Replay RFC 0027 without weights. Inspect costs, cut history and request-local cursors."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from chunk_schedule import Chunks
from cross_attention import Block, CrossAttention
from image_chunks import ChunkModel
from image_model import Prompt
from media import Grid
from media_budget import Budget, Cost, cross_open, cross_step, cross_usage
from media_demo import scalar
from packed_model import require


def cross_demo(device="cpu"):
    cross = CrossAttention(device)
    budget = Budget(Cost(feature_bytes=1024, language_rows=7), 16)
    kv = torch.tensor([[1, 0, 1, 0]] * 32 + [[0, 1, 0, 2]] * 32, device=device, dtype=torch.float32)
    blocks = (Block(Grid(16, 16, 2), kv, 2, 10),)
    cross_open(budget, cross, "A", blocks)
    report = []
    for count in (7, 1):
        view = cross.view("A")
        q = torch.tensor([[1.0, 0.0]] * count, device=device, dtype=torch.float32)
        used, charge, out = cross_step(budget, cross, [(view, q)], range(count))
        expected = q.new_tensor([scalar(row, view.length + i, blocks) for i, row in enumerate(q.tolist())])
        torch.testing.assert_close(out["A"], expected, atol=2e-6, rtol=1e-6)
        require(
            used == Cost(feature_bytes=1024) and charge == Cost(language_rows=count), "wrong cross charge"
        )
        report.append(
            {
                "before": asdict(used),
                "reserved": asdict(charge),
                "after": asdict(cross_usage(cross)),
                "length": cross.view("A").length,
                "max_abs": (expected - out["A"]).abs().max().item(),
            }
        )
    cross.close(cross.view("A"))
    require(cross_usage(cross) == Cost(), "live memory after close")
    return report


def exercise(*, text=None, step=None):
    from test_image import reduced, sample
    from test_storage import equal_slots

    torch.set_num_threads(2)
    model = ChunkModel(*reduced())
    limit = Cost(16, 256, 8, 192, 96)
    s = Chunks(model, Budget(limit, 4, text=text), cap=4, text=step)
    db = s.store
    for key in ("A", "B"):
        s.submit(db.open(key), sample(key))
    s.tick()
    ticket = db.save(db.view("B"))
    token = db.view("B").cursor.feature
    require(token is db.view("A").cursor.feature, "group was not shared")
    s.tick(available=replace(limit, language_rows=3))

    def choose(item, scores):
        if item.view.seq == "B":
            s.cancel(item.view)
            return None
        return item.view.length + len(item.tokens)

    require(tuple(s.tick(decide=choose)) == ("A",) and db.view("B").length == 4, "cancel escaped")
    s.resume(db.view("B"))
    gold = s.tick()["B"]
    state = db.snapshot(db.view("B"))
    for key in ("A", "B"):
        db.close(db.view(key))
    s.resume(db.open("P", checkpoint=ticket))
    db.forget(ticket)
    raw = sample("R")
    s.submit(db.open("R"), replace(raw, tokens=(23, *raw.tokens[1:])))
    result = s.tick()
    require(torch.equal(result["P"], gold) and not len(result["R"]), "partial hit or early readout")
    equal_slots(state, db.snapshot(db.view("P")))
    s.tick()
    s.evict(token)
    s.submit(db.view("P"), Prompt((gold.argmax().item(),)))
    next_id = s.tick()["P"].argmax().item()
    for key in ("P", "R"):
        db.close(db.view(key))
    require(s.usage() == Cost() and model.encoder.calls == 1 and not s.waiting, "resource leak")
    return {
        "limit": asdict(limit),
        "rounds": s.rounds,
        "encodes": model.encoder.calls,
        "next": next_id,
        "released": asdict(s.usage()),
        "cross": cross_demo(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = exercise()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    for step in report["rounds"]:
        print(step["queue"], step["reserved"], step["published"], step["after"])
    print("encodes", report["encodes"], "next", report["next"], "cross", report["cross"])
