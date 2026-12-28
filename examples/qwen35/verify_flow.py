# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Issue 7. Verify the same packed model across all four new boundaries."""

import argparse
import json
import sys
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from itertools import pairwise
from pathlib import Path

import native
import torch
from engine_ir import Engine
from hf_import import REVISION
from packed_binding import DEFAULT, UP_FIRST, up_first
from packed_model import Frame
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from verify import check
from verify_engine import Audit, audit_entry, canonical, compare, compare_slots, hf_slots


def device_ids(ids, model):
    return torch.tensor([ids], device=model.device, dtype=torch.int64)


@contextmanager
def observe_returns():
    # Separate oracle for Python eager calls. No tracing claims about device-side graph replay.
    returned = Counter()
    codes = {native.mlp.__code__: DEFAULT, up_first.__code__: UP_FIRST}

    def watch(frame, event, value):
        if event == "return" and frame.f_code in codes and isinstance(value, torch.Tensor):
            returned[codes[frame.f_code]] += 1

    old = sys.getprofile()
    try:
        sys.setprofile(watch)
        yield returned
    finally:
        sys.setprofile(old)


@torch.inference_mode()
def run(path, device, directory, implementation=DEFAULT, replay=None):
    from check_flow import audit as check_evidence

    if replay is not None:
        previous = check_evidence(replay)
        check(
            previous["implementation"] == implementation and previous["device"] == device,
            "incompatible replay",
        )
    audit = Audit(path, device)
    model = audit.model
    db = PagedStore(model, 13)
    audit.store = db
    engine = Engine(model, store=db)
    source = (
        (MLIR / "plan.mlir").read_text().replace('rsi.impl = "torch.mlp"', f'rsi.impl = "{implementation}"')
    )
    plan = Plan(engine, text=source)
    plan.capture_trace(1, 2)
    session = Session(plan)
    observations = []
    execute = plan.step

    def measured(*args, **kwargs):
        with observe_returns() as calls:
            result = execute(*args, **kwargs)
        check(
            calls == Counter({DEFAULT: 23}) + Counter({implementation: 1}),
            "actual eager returns differ from plan",
        )
        observations.append(dict(calls))
        return result

    plan.step = measured
    s = session.scheduler
    checks = []

    def verify(seq, ids, rows, logits):
        checks.append({"seq": seq, **audit.reference(seq, ids, rows, logits)})

    def submit(seq, ids, kind="prefill", read=True):
        s.submit(db.view(seq), ids, kind=kind, read=read)
        offset = 0
        while s.waiting:
            out = s.tick()
            check(seq in out, "unexpected stall")
            frame = s.rounds[-1]["frame"]
            n = len(frame["tokens"])
            verify(seq, ids[offset : offset + n], list(frame["readouts"]), out[seq])
            offset += n
        check(offset == len(ids), "dropped input")

    session.open("A")
    submit("A", audit.a[:7])
    session.open("B")
    submit("B", audit.b[:32])
    b = db.view("B")
    before = db.snapshot(b)
    token = session.current("B").prediction
    s.submit(db.view("A"), audit.a[7:10])
    s.submit(b, (token,), kind="decode")

    def decide(item, scores):
        if item.view is b:
            db.cancel(b)
            return None
        return 10

    scores = s.tick(decide=decide)
    check(list(scores) == ["A"], "cancel failed")
    verify("A", audit.a[7:10], [2], scores["A"])
    compare_slots(db.snapshot(db.view("B")), before, "cancelled B")
    frame = s.rounds[-1]["frame"]
    check(
        (frame["segments"], frame["positions"], frame["readouts"]) == ((0, 3, 4), (7, 8, 9, 32), (2, 3)),
        "mixed frame",
    )
    # Read-only continuation probe outside the scheduler. It cannot publish or consume any reservation.
    ref, past = audit.references["B"]
    next_id = device_ids((token,), model)
    last, full = audit.single.extend(next_id, ref)
    oracle = audit.hf(input_ids=next_id, past_key_values=deepcopy(past), use_cache=True, logits_to_keep=1)
    recovered, delta = model.extend(Frame.pack(((token,),), (32,), (0,)), db.snapshot(db.view("B")))
    compare(recovered, last[0], "B resumed single")
    compare(recovered, oracle.logits[0], "B resumed HF")
    restored = [
        torch.cat([old, new], 0) if i in db.kv else new
        for i, (old, new) in enumerate(zip(before, delta, strict=True))
    ]
    compare_slots(restored, canonical(full.tensors), "B resumed single")
    compare_slots(restored, hf_slots(oracle.past_key_values), "B resumed HF")
    compare_slots(db.snapshot(db.view("B")), before, "read-only probe")
    a = db.view("A")
    parent = db.snapshot(a)
    session.remember("A")
    c, remaining = session.branch("C", audit.a[:11], (4, 3, 3, 1))
    check(c.length == 10 and len(remaining) == 1 and db.describe(c) == db.describe(a), "missing exact hit")
    audit.references["C"] = (audit.references["A"][0], deepcopy(audit.references["A"][1]))
    submit("C", remaining, "decode")
    compare_slots(parent, db.snapshot(a), "parent after COW")
    check(db.describe(db.view("C"))[-1] != db.describe(a)[-1], "tail not copied")
    # Construct two correct and two deliberately untrusted proposals from an independent single path.
    first = session.current("C").prediction
    base, past = audit.references["C"]
    predicted, state = audit.single.extend(device_ids((first,), model), base)
    second = predicted.argmax().item()
    predicted, _ = audit.single.extend(device_ids((second,), model), state)
    draft = (first, second, (predicted.argmax().item() + 1) % model.c.vocab_size, 42)
    original = db.snapshot(db.view("C"))
    trial = session.trial("C", draft)
    check(trial.tick() == "deferred" and s.rounds[-1]["grants"][0][-1] == "pages", "page shortage")
    db.close(db.view("B"))
    check(trial.tick(limit=3) == "deferred", "row shortage")
    check(trial.tick() == "replay" and trial.accepted == 2, "expected two accepted inputs")
    oracle = audit.hf(
        input_ids=device_ids(draft, model), past_key_values=deepcopy(past), use_cache=True, logits_to_keep=0
    )
    compare(trial.scores, oracle.logits[0], "trial predictions")
    compare_slots(original, db.snapshot(db.view("C")), "partial discard")
    check(trial.tick() == "complete", "missing replay")
    verify("C", draft[:2], [1], trial.scores)
    check(trial.next_input == checks[-1]["tokens"][0], "wrong correction")
    compare_slots(parent, db.snapshot(a), "parent after trial")
    check([r["free_after"] for r in s.rounds[-6:]] == [2, 1, 1, 9, 9, 8], "incorrect page recovery")
    submit("C", (trial.next_input,), "decode")
    submit("A", (session.current("A").prediction,), "decode")
    session.clear()
    for name in ("A", "C"):
        db.close(db.view(name))
    check(db.free == 13 and not db._pins and not db._busy, "leaked reservation")
    check(len(engine.history) == len(plan.traces) == 16 and model.calls == 17, "unexpected model calls")
    for record, trace in zip(engine.history, plan.traces, strict=True):
        f = record["frame"]
        audit_entry(record, [b - a for a, b in pairwise(f["segments"])], f["readouts"])
        check(
            record["model"] == model.digest and trace["calls"] == 1 and trace["backend"] == "torch-eager",
            "fallback",
        )
    check(
        plan.traces[10]["guard"] == "shape-or-capacity" and plan.traces[11]["guard"] == "trace-replay",
        "guards",
    )
    summary = {
        "format": "rsinfra.flow.v2",
        "implementation": implementation,
        "artifact": plan.bound.artifact,
        "bound": plan.bound.digest,
        "generation": model.generation,
        "revision": REVISION,
        "device": device,
        "model": model.digest,
        "engine": engine.digest,
        "steps": len(engine.history),
        "read_only_probes": 1,
        "committed": len(checks),
        "accepted": trial.accepted,
        "draft": draft,
        "correction": trial.next_input,
        "released": db.free,
        "rounds": len(s.rounds),
        "max_abs": max(x["single_last"]["max_abs"] for x in checks),
    }
    directory.mkdir(parents=True, exist_ok=False)
    for name, rules in (
        ("storage", db.rules),
        ("schedule", s.rules),
        ("plan", plan.rules),
        ("prefix-spec", session.rules),
    ):
        (directory / f"{name}.mlir").write_text(rules.text)
    (directory / "model.mlir").write_text(model.text)
    (directory / "binding.mlir").write_text(plan.selected.source)
    (directory / "bound.mlir").write_text(plan.bound.text)
    (directory / "flow.json").write_text(
        json.dumps(
            {
                **summary,
                "timeline": s.rounds,
                "observed_returns": observations,
                "checks": checks,
                "events": db.events,
                "traces": plan.traces,
                "execution": engine.history,
            }
        )
        + "\n"
    )
    check_evidence(directory)
    if replay is not None:
        check(
            json.loads((directory / "flow.json").read_text())
            == json.loads((replay / "flow.json").read_text()),
            "execution evidence changed on replay",
        )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--implementation", choices=(DEFAULT, UP_FIRST), default=DEFAULT)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.device, args.output, args.implementation, args.replay)
