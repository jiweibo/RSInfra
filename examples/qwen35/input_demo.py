# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0029. Local CPU example with deterministic reduced weights and real ABI shapes for row counts."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from chunk_demo import cross_demo
from cross_attention import CrossAttention
from engine_ir import Engine, Work
from image_chunks import ChunkModel
from image_model import Picture, Prompt, Span, sha
from image_plan import Decode, DecodeModel
from lora import TARGET, AdapterStore, fixture
from media import Audio, Grid, Layout, Media, Video
from media_budget import Budget, Cost
from media_transfer import ImageReceiver, ImageRoute, ImageSender, Intent, Prefill
from packed_model import PackedModel, require
from rules import MLIR
from test_image import reduced
from test_packed_model import tiny
from test_storage import equal_slots
from vision import END, IMAGE, PROCESSOR, START

ENDS = (1, 10, 34, 58, 67, 71)


def picture(seq, value=1):
    raw = torch.full((256, 1536), float(value)).numpy().tobytes()
    span = Span(2, 66, (1, 16, 16), sha(raw), PROCESSOR)
    return Prompt((17, START, *((IMAGE,) * 64), END, 19, 20, 21, 22), (Picture(seq, 0, span, raw),))


def text(routed):
    model = PackedModel(*tiny(), lora=routed)
    if routed:
        db = AdapterStore(model, 16)
        red = db.install("red", 1, TARGET, 2, 1.0, *fixture(model.c, 17, 2))
        e = Engine(model, store=db)
        a = db.open("A", adapter=red)
    else:
        e = Engine(model)
        db = e.store
        a = db.open("A")
    items = [Work(a, (1, 2, 3)), Work(db.open("B"), (4,))]
    out = e.step(items, (2, 3), decide=lambda item, _: 3 if item.view.seq == "A" else None)
    lengths = [db.view(name).length for name in "AB"]
    require(list(out) == ["A"] and lengths == [3, 0], "cancelled row published")
    e.step([Work(db.view(name), (5,)) for name in "BA"], (1, 0, 1))
    positions = e.history[-1]["frame"]["positions"]
    require(positions == (0, 3), "mixed histories")
    return model, {"input": e.history[0]["frame"], "committed": lengths, "reordered": positions}


def image():
    args = reduced()
    model, route = ChunkModel(*args), ImageRoute()
    limit = Cost(256, 64 * model.c.hidden_size * 2, 71, 192, 512)
    p = Prefill(model, Budget(limit, 16), route)
    db = p.store
    p.submit(db.open("A"), picture("A"), readouts=tuple(k - 1 for k in ENDS))

    def run(name, ends):
        for end in ends:
            n = end - db.view(name).length
            result = p.tick(available=replace(limit, language_rows=n))[name]
            require(db.view(name).length == end, "wrong cut")
        return result

    run("A", ENDS[:3])
    mid = db.view("A")
    c = mid.cursor
    require(c.remaining == (32, 64) and c.next_axes == (2, 6, 2), "wrong partial image")
    ticket = db.save(mid)
    expected = run("A", ENDS[3:])
    p.resume(db.open("B", checkpoint=ticket))
    db.forget(ticket)
    require(torch.equal(run("B", ENDS[3:]), expected), "fork changed logits")
    p.evict(c.feature)
    spec = Intent.issue("B", picture("B"), ENDS, version=3)
    d = Decode(DecodeModel(*args), route, spec)
    sender = ImageSender(p, d.store.instance, spec)
    receiver = ImageReceiver(d, db.instance)
    first = receiver.claim(route.move("B", sender, receiver))
    view = d.store.view("B")
    equal_slots(db.snapshot(db.view("A")), d.store.snapshot(view))
    p.submit(db.view("A"), Prompt((first,)))
    got = d.step(view, first)["B"]
    frame = d.engine.history[-1]["frame"]
    require(frame["positions"] == (71,) and frame["axes"] == ((15, 15, 15),), "wrong continuation")
    require(not frame["image_rows"] and torch.equal(got, p.tick()["A"]), "unexpected re-encoding")
    equal_slots(db.snapshot(db.view("A")), d.store.snapshot(d.store.view("B")))
    resumed = d.store.view("B")
    db.close(db.view("A"))
    d.store.close(resumed)
    require(p.usage() == Cost() and d.store.free == 64, "live state")
    return (
        model,
        d.plan.bound.text,
        {
            "ends": ENDS,
            "branch": [mid.length, c.remaining, c.next_axes],
            "resume": [view.length, view.cursor.next_position],
            "after": [resumed.length, resumed.cursor.next_position],
            "encodes": [model.encoder.calls, d.model.encoder.calls],
            "slots": len(model.schema),
        },
    )


def descriptive():
    layout = Layout()
    report = {}
    for name, data in [
        ("video", Video(Grid(4, 6, 2), (0, 40000, 90000), 2)),
        ("audio", Audio(16000, 15680, 16000, 400, 160)),
    ]:
        # The digest identifies fixture metadata only. No decoded payload or read permission exists.
        item = Media("A", 0, "fixture.description@1", sha(repr(data).encode()), data)
        units, rows, _ = layout.describe(item)
        try:
            layout.describe(item, execute=True)
        except ValueError as exc:
            require(str(exc) == "no executable media backend", "wrong rejection")
            report[name] = {"units": units, "rows": rows, "execution": str(exc)}
        else:
            raise AssertionError("unexpected media execution")
    return report


def exercise(output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    plain, a = text(False)
    routed, b = text(True)
    model, bound, c = image()
    cross = CrossAttention()
    report = {"text": a, "lora": b, "image": c, "memory": cross_demo(), **descriptive()}
    report["consumers"] = {}
    for name, obj in [
        ("text", plain),
        ("lora", routed),
        ("encode", model.encoder),
        ("image", model),
        ("cross", cross),
    ]:
        (output / (name + ".mlir")).write_text(obj.text)
        report["consumers"][obj.entry.contract] = {
            key: edges for (role, key), edges in obj.uses.items() if role == "input"
        }
    (output / "bound.mlir").write_text(bound)
    (output / "segment.mlir").write_text((MLIR / "model-input.mlir").read_text())
    (output / "inputs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    r = exercise(parser.parse_args().output)
    print("committed", r["text"]["committed"], "reordered", r["lora"]["reordered"])
    print("image", r["image"])
    print("memory", [x["length"] for x in r["memory"]], r["video"], r["audio"])
