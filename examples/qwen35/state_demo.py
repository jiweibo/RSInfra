# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0031. Replay two accepted inputs, restore a checkpoint and specialize the recorded MLIR call."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import state_boundary as boundary
import torch
from engine_ir import Engine, Work
from iree.compiler import ir, passmanager
from packed_model import PackedModel, require
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from test_packed_model import tiny
from test_storage import equal_slots


def specialize(program, arguments, output):
    # A no-argument test harness around the real rule. No publication capability in either module.
    operands = []
    for i, value in enumerate(arguments):
        literal = str(value).lower() if type(value) is bool else f"{value} : index"
        operands.append(f"    %x{i} = arith.constant {literal}")
    before = program.rsplit("}", 1)[0].replace("func.func @recover", "func.func private @recover")
    before += (
        "  func.func @sample() -> (i1, i1, index) {\n"
        + "\n".join(operands)
        + """
    %exact, %replay, %end = func.call @recover(%x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7)
        : (index, index, index, index, i1, i1, i1, i1) -> (i1, i1, index)
    return %exact, %replay, %end : i1, i1, index
  }
}
"""
    )
    with ir.Context():
        m = ir.Module.parse(before)
        m.operation.verify()
        (output / "before.mlir").write_text(before)
        passmanager.PassManager.parse("builtin.module(inline,canonicalize,cse)").run(m.operation)
        m.operation.verify()
        (output / "after.mlir").write_text(str(m))
        *ops, ret = ir.SymbolTable(m.operation)["sample"].entry_block.operations
        require(all(op.operation.name == "arith.constant" for op in ops), "unfolded sample")
        x, y, end = (value.owner.attributes["value"].value for value in ret.operands)
        return bool(x), bool(y), end


@torch.inference_mode()
def exercise(output):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    model = PackedModel(*tiny())
    db = PagedStore(model, 12)
    session = Session(Plan(Engine(model, store=db)))
    control = Engine(model)
    base = tuple(range(8))
    session.step([Work(session.open("A"), base)], [7])
    reference = control.step([Work(control.store.open("ref"), base)], [7])["ref"]
    first = reference.argmax().item()
    parent = control.store.view("ref")
    fork = control.store.open("probe", branch=parent)
    second = control.step([Work(fork, (first,))], [0])["probe"].argmax().item()
    accepted = (first, second)
    expected = control.step([Work(parent, accepted)], [1])["ref"]
    draft = (*accepted, (expected.argmax().item() + 1) % model.c.vocab_size, 15)
    rule = boundary.policy()
    with patch.object(rule, "recover", wraps=rule.recover) as calls:
        t = session.trial("A", draft)
        require(t.tick() == "replay" and t.accepted == 2 and t.next_input is None, "wrong trial")
        require(db.view("A").length == 8 and t.tick() == "complete", "replay failed")
    (args,) = [call.args for call in calls.call_args_list if call.args[-1]]
    folded = specialize(rule.text, args, output)
    require(folded == rule.recover(*args) == (False, True, 10), "wrong specialization")
    h = session.current("A")
    require(torch.equal(t.scores, expected) and h.cuts == (8, 2), "wrong accepted readout")
    equal_slots(db.snapshot(h.view), control.store.snapshot(control.store.view("ref")))
    pin = session.remember("A")
    empty = session.open("R")
    restored = session.restore(empty, pin, h.tokens, h.cuts)
    require(session.restore(empty, pin, h.tokens, h.cuts) is restored, "duplicate recovery")
    session.clear()
    before = db.snapshot(h.view)
    equal_slots(before, db.snapshot(restored.view))
    ids = (restored.prediction,)
    actual = session.step([Work(restored.view, ids)], [0])["R"]
    expected = control.step([Work(control.store.view("ref"), ids)], [0])["ref"]
    require(torch.equal(actual, expected), "wrong next logits")
    equal_slots(db.snapshot(db.view("R")), control.store.snapshot(control.store.view("ref")))
    equal_slots(db.snapshot(h.view), before)
    db.close(db.view("R"))
    db.close(h.view)
    require(db.free == 12, "leaked pages")
    report = {
        "base": base,
        "draft": draft,
        "accepted": t.accepted,
        "operands": args,
        "result": folded,
        "cuts": h.cuts,
        "slots": len(model.schema),
        "restore_version": restored.view.version,
        "next_input": ids[0],
        "next_prediction": actual.argmax().item(),
        "free_pages": db.free,
    }
    (output / "state.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(exercise(parser.parse_args().output)))
