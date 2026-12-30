# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0032. Rebuild both plans from typed inputs and rerun a fixed, weight-free CPU example."""

import argparse
from pathlib import Path

import torch
from engine_ir import Engine, Work
from lowering_evidence import archive, compare, encoded, observation, programs
from packed_binding import DEFAULT, UP_FIRST
from packed_model import PackedModel, require
from paged import PagedStore, storage
from plan import Plan
from prefix_spec import Session
from test_packed_model import tiny


def compile_plan(model, layout, impl, replay=None):
    text = storage(layout)
    state = step = None
    if replay is not None:
        # The family importer is authoritative for the Model. Never load code, weights,
        # native bindings or permissions from the archive.
        compare(replay, {"00-model.mlir": model.text, "01-layout.mlir": text})
        state = (replay / "00-state.mlir").read_text()
        step = (replay / "00-engine.mlir").read_text()
    db = PagedStore(model, 12, text=text)
    engine = Engine(model, program=step, store=db)
    plan = Plan(engine, state=state, implementation=impl)
    if replay is not None:
        compare(replay, programs(plan))
    return plan


def exercise(plan):
    s, db = Session(plan), plan.store
    a, b = s.open("A"), s.open("B")
    records, outputs = [], []

    def decide(item, scores):
        if item.view is b:
            db.cancel(b)
            return None
        return 3

    def run(name, work, rows, decide=None):
        result = s.step(work, rows, decide=decide)
        require(list(result) == [name], "wrong publication")
        record = observation(plan)
        expected = [f"layer{i}" for i in range(len(plan.model.c.layer_types))]
        require(record["private_returns"] == expected * len(work), "incomplete private stage")
        require(len(record["selected_returns"]) == 1 and not record["replays"], "expected eager return")
        records.append(record)
        h = s.current(name)
        outputs.append((result[name], *db.snapshot(h.view)))
        return h

    first = run("A", [Work(a, (1, 2, 3)), Work(b, (4,))], (2, 3), decide)
    require(db.view("B").length == 0, "cancelled B escaped")
    pin = s.remember("A")
    require(s.lookup(first.tokens, first.cuts)[1] is pin, "prefix miss")
    child, rest = s.branch("C", first.tokens, first.cuts)
    require(not rest and child.length == 3, "bad branch")
    last = run("C", [Work(child, (first.prediction,))], (0,))
    require(db.view("A") is first.view and last.view.length == 4, "lost prefix")
    s.clear()
    for seq in ("A", "B", "C"):
        db.close(db.view(seq))
    require(db.free == 12 and not db._writers, "resource leak")
    return records, outputs


@torch.inference_mode()
def run(output, replay=None):
    torch.set_num_threads(2)
    model = PackedModel(*tiny())
    variants = [("baseline", (4, "kv"), DEFAULT), ("candidate", (2, "vk"), UP_FIRST)]
    plans = [
        compile_plan(model, layout, impl, replay / name if replay else None)
        for name, layout, impl in variants
    ]
    baseline = None
    summary = {}
    for (name, layout, impl), plan in zip(variants, plans, strict=True):
        records, outputs = exercise(plan)
        if baseline is None:
            baseline = outputs
        for old, new in zip(baseline, outputs, strict=True):
            for a, b in zip(old, new, strict=True):
                require(a.dtype == b.dtype and torch.equal(a, b), "logits or logical state changed")
        archive(plan, output / name, records, replay=replay / name if replay else None)
        summary[name] = {
            "layout": layout,
            "selected": impl,
            "tokens": [row[0].argmax().item() for row in outputs],
            "slots": [len(row) - 1 for row in outputs],
            "committed": [row["published"] for row in records],
        }
    text = encoded(summary)
    if replay:
        compare(replay, {"summary.json": text})
    (output / "summary.json").write_text(text)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    print(encoded(run(args.output, args.replay)), end="")
