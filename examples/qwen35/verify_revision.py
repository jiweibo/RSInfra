# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""Real checkpoint acceptance, cancellation, return and fallback controls for RFC 0013/0014."""

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import torch
from engine_ir import Engine
from packed_binding import DEFAULT, UP_FIRST, Registry, generate
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from verify import check
from verify_engine import Audit, compare_slots
from verify_flow import observe_returns, run


def reject(action, reason):
    try:
        action()
    except ValueError as exc:
        check(reason in str(exc), str(exc))
        return str(exc)
    raise AssertionError("unexpected acceptance of " + reason)


@torch.inference_mode()
def negative(path, device):
    audit = Audit(path, device)
    model = audit.model
    db = PagedStore(model, 13)
    audit.store = db
    engine = Engine(model, store=db)
    # A rejected registration must not execute anything. Rebind the verified default before launch.
    entry = generate(model, DEFAULT)
    error = reject(
        lambda: Plan(engine, registry=Registry(replace(entry, source="module {}"))), "unapproved"
    )
    check(model.calls == 0, "invalid source reached the model")
    plan = Plan(engine)
    bad = (MLIR / "prefix-spec.mlir").read_text().replace("eq, %draft", "ne, %draft")
    z = Session(plan, text=bad)
    s = z.scheduler
    a = z.open("A")
    ids = audit.a[:3]
    s.submit(a, ids)
    with observe_returns() as calls:
        scores = s.tick()["A"]
    check(calls == {DEFAULT: 24}, "fallback did not run the original adapters")
    records = [audit.reference("A", ids, [2], scores)]
    a = db.view("A")
    wrong = (z.current("A").prediction + 1) % model.c.vocab_size
    saved = db.snapshot(a)
    free = db.free
    missing = reject(lambda: s.submit(a, (wrong,), kind="trial"), "verified admission")
    trial = z.trial("A", (wrong,))
    count = model.calls
    mismatch = reject(trial.tick, "greedy decision")
    check(
        model.calls == count + 1 and trial.phase == "failed" and db.view("A") is a,
        "bad trial retried or published",
    )
    compare_slots(saved, db.snapshot(a), "failed speculative check")
    check(not z.pending and not db._busy and db.free == free, "trial leaked resources")

    def invalidate(item, selected):
        plan.registry.items[DEFAULT] = replace(entry, source="module {}")
        return item.view.length + len(item.tokens)

    count = model.calls
    s.submit(a, (wrong,), kind="decode")
    stale = reject(lambda: s.tick(decide=invalidate), "stale plan")
    check(model.calls == count + 1 and db.view("A") is a and db.free == free, "stale publish or retry")
    compare_slots(saved, db.snapshot(a), "stale binding")
    plan.registry.items[DEFAULT] = entry
    old = z.trial("A", (wrong,))
    check(old.tick(limit=0) == "deferred", "expected deferral")
    b = z.open("B")
    s.submit(b, audit.b[:3])
    fresh = s.cancel(a)
    check(fresh.epoch == 2 and fresh.version == 1 and z.current("A").view is fresh, "cancel history")
    reject(old.tick, "consumed trial")
    reject(lambda: s.cancel(a), "stale")
    before = model.calls
    outputs = s.tick()
    check(
        list(outputs) == ["B"]
        and db.view("B").version == 1
        and model.calls == before + 1
        and not s.waiting,
        "peer loss",
    )
    records.append(audit.reference("B", audit.b[:3], [2], outputs["B"]))
    compare_slots(saved, db.snapshot(fresh), "A after B")
    continuations = {name: (z.current(name).prediction,) for name in ("A", "B")}
    for name, ids in continuations.items():
        s.submit(db.view(name), ids, kind="decode")
    resumed = s.tick()
    for name, ids in continuations.items():
        records.append(audit.reference(name, ids, [0], resumed[name]))
        db.close(db.view(name))
    check(db.free == 13 and not db._busy and not z.pending, "incomplete release")
    return {
        "model": model.digest,
        "backend": device,
        "invalid_source": error,
        "actual_baseline": dict(calls),
        "no_ticket": missing,
        "wrong_predicate": mismatch,
        "old_trial": old.phase,
        "stale_after_scatter": stale,
        "peer_commits": 1,
        "released": db.free,
        "cases": records,
    }


@torch.inference_mode()
def suite(model, device, directory):
    directory.mkdir(parents=True, exist_ok=False)
    result = negative(model, device)
    (directory / "negative.json").write_text(json.dumps(result) + "\n")
    print("negative controls", result, flush=True)
    gc.collect()
    for name, implementation in (("baseline", DEFAULT), ("candidate", UP_FIRST)):
        run(model, device, directory / name, implementation)
        gc.collect()
    run(model, device, directory / "replay", UP_FIRST, directory / "candidate")
    gc.collect()
    legacy = Audit(model, device)
    legacy.exercise()
    legacy.export(directory / "continuous")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    suite(args.model, args.device, args.output)
