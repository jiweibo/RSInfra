# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0028. Two local owners, a reduced 24-layer fixture, no weights to download and no CUDA."""

import argparse
import json
from pathlib import Path

import torch
from cross_transfer import read_memory, send_memory
from image_chunks import ChunkModel
from image_model import Prompt
from image_plan import Decode, DecodeModel
from media_budget import Budget, Cost
from media_transfer import ImageReceiver, ImageRoute, ImageSender, Intent, Prefill
from packed_model import require
from test_image import reduced, sample
from test_storage import equal_slots

LIMIT = Cost(16, 256, 8, 192, 96)


def branch(model, route):
    p = Prefill(model, Budget(LIMIT, 4), route)
    db = p.store
    p.submit(db.open("cold"), sample("cold"))
    p.tick()
    db.close(db.view("cold"))
    p.submit(db.open("A"), sample("A"), readouts=(3, 7))
    free = Cost(0, 0, 4, 192, 96)
    p.tick(available=free)
    require(p.rounds[-1]["grants"][0][1] == "hit", "no feature hit")
    spec = Intent.issue("B", sample("B"), (4, 8), version=1)
    ticket = db.save(db.view("A"))
    p.tick(available=free)
    fork = db.open("B", checkpoint=ticket)
    db.forget(ticket)
    p.resume(fork)
    p.tick(available=free)
    p.evict(fork.cursor.feature)
    return p, spec


def exercise(text=None):
    torch.set_num_threads(2)
    route = ImageRoute(text)
    args = reduced()
    p, spec = branch(ChunkModel(*args), route)
    d = Decode(DecodeModel(*args), route, spec)
    sender = ImageSender(p, d.store.instance, spec)
    receiver = ImageReceiver(d, p.store.instance)
    ack = route.move("B", sender, receiver)
    first = receiver.claim(ack)
    view = d.store.view("B")
    equal_slots(p.store.snapshot(p.store.view("A")), d.store.snapshot(view))
    p.submit(p.store.view("A"), Prompt((first,)))
    actual = d.step(view, first)["B"]
    require(torch.equal(actual, p.tick()["A"]), "continuation mismatch")
    equal_slots(p.store.snapshot(p.store.view("A")), d.store.snapshot(d.store.view("B")))
    d.store.close(d.store.view("B"))
    p.store.close(p.store.view("A"))
    require(p.usage() == Cost() and d.store.free == 64, "live resources")
    before, memory, data = send_memory("cpu")
    return {
        "rounds": [r["grants"] for r in p.rounds],
        "encodes": [p.model.encoder.calls, d.model.encoder.calls],
        "restored": route.resume(d.extent, 0),
        "layout": d.store.layout[:2],
        "tokens": [first, actual.argmax().item()],
        "slots": len(d.model.schema),
        "submitted": d.plan.traces[-1]["submitted"],
        "cross": [before, *read_memory(route, "cpu", memory, data)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(exercise(), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as out:
            out.write(report + "\n")
    print(report)
