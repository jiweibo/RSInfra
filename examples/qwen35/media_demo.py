# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0026. Reproducible media layout and single-head reference without a checkpoint."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from cross_attention import Block, CrossAttention
from media import Audio, Grid, Media, Video
from packed_model import require


def scalar(q, position, blocks):
    # Request-local oracle with no packed indices, tensor mask or shared softmax.
    cells = [row for b in blocks if b.start <= position < b.end for row in b.memory.tolist()]
    if not cells:
        return q
    dots = [(q[0] * k0 + q[1] * k1) / math.sqrt(2) for k0, k1, _, _ in cells]
    weights = [math.exp(x - max(dots)) for x in dots]
    return [
        q[i] + math.fsum(w * r[2 + i] for w, r in zip(weights, cells, strict=True)) / math.fsum(weights)
        for i in range(2)
    ]


def exercise(device="cpu", *, media_text=None, text=None):
    block = CrossAttention(device, media_text=media_text, text=text)
    layout = block.layout

    def matrix(data):
        return torch.tensor(data, device=device, dtype=torch.float32)

    a = matrix([[1, 0, 1, 0]] * 32 + [[0, 1, 0, 2]] * 32)
    b = matrix([[0, 0, -2, 3]] * 32)
    c = matrix([[0, 1, 3, -1]] * 32)
    media = {
        "A": (Block(Grid(16, 16, 2), a, 2, 10),),
        "B": (Block(Grid(8, 16, 2), b, 0, 4), Block(Grid(8, 16, 2), c, 3, 9)),
    }
    for name, items in media.items():
        block.open(name, items)
    source = block.view("A").memory.source.media
    sizes = {
        "injection": asdict(layout.measure(7, source, 1024, 2, inject=True)),
        "cross": asdict(layout.measure(7, source, 4, 4, inject=False)),
    }
    descriptions = []
    for descriptor in (Video(Grid(4, 6, 2), (0, 40000, 90000), 2), Audio(16000, 15680, 16000, 400, 160)):
        sample = Media("demo", 0, "shape-only@1", "0" * 64, descriptor)
        size = layout.describe(sample)
        try:
            layout.describe(sample, execute=True)
        except ValueError as exc:
            require("no executable" in str(exc), "wrong unsupported diagnostic")
            descriptions.append({"layout": asdict(descriptor), "units": size, "rejected": str(exc)})
        else:
            raise AssertionError("accepted absent backend")
    results = []
    for order, length, aborted in (("AB", 7, ()), ("BA", 1, ("B",)), ("BA", 1, ())):
        work = []
        expected = {}
        for name in order:
            q = matrix(([[1, 0]] if name == "A" else [[0, 1]]) * length)
            view = block.view(name)
            work.append((view, q))
            expected[name] = [scalar(row, view.length + i, media[name]) for i, row in enumerate(q.tolist())]
        rows = tuple(range(2 * length - 1, -1, -1)) + (0,)
        out = block.step(work, rows, cancel=aborted)
        require(set(out) == set(order) - set(aborted), "cancelled output escaped")
        errors = {}
        for i, (old, _) in enumerate(work):
            seq = old.seq
            live = block.view(seq)
            require(
                live.memory is old.memory and live.length == old.length + (0 if seq in aborted else length),
                "wrong continuation",
            )
            if seq in aborted:
                require(
                    live.epoch == old.epoch + 1 and live.version == old.version, "cancelled memory changed"
                )
                continue
            gold = matrix([expected[seq][r - i * length] for r in rows if i * length <= r < (i + 1) * length])
            torch.testing.assert_close(out[seq], gold, atol=2e-6, rtol=1e-6)
            errors[seq] = (out[seq] - gold).abs().max().item()
        results.append(
            {"trace": block.history[-1], "values": {k: v.tolist() for k, v in out.items()}, "max_abs": errors}
        )
    for name in media:
        block.close(block.view(name))
    require(not block.features._live and not block._current, "memory leak")
    return {"extents": sizes, "structural": descriptions, "cross": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = exercise()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["extents"], report["structural"])
    for r in report["cross"]:
        print(r["trace"]["owners"], r["values"], r["max_abs"])
