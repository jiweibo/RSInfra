# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0032. Same-cut real text execution, receipts, recovery and placement fences."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from cuda_plan import CudaPlan, Launch, decode_recipe
from engine_ir import Engine, Work
from hf_import import REVISION, specs
from lowering_evidence import archive, encoded, observation
from packed_binding import DEFAULT, UP_FIRST
from packed_model import PackedModel
from paged import PagedStore, storage
from plan import Plan
from prefix_spec import Session
from transfer import PlacedStore, Receiver, Route, Sender
from verify import check
from verify_engine import Audit, compare, compare_slots
from verify_flow import observe_returns
from verify_lora import expect_error


def restore(session, *, probe):
    db = session.store
    h = session.current("A")
    pin = session.remember("A")
    saved = db.snapshot(h.view)
    empty = session.open("R")
    refs = db.refs.copy()

    def install():
        return session.restore(empty, pin, h.tokens, h.cuts)

    def rejected():
        expect_error(lambda: session.branch("B", h.tokens, h.cuts), "rebound pool")
        expect_error(install, "rebound pool")
        check(db.view("R") is empty and db.refs == refs and "B" not in db._current, "restore escaped")
        check(session.current("R").view is empty and not session._restored, "stale restore receipt")

    if probe:
        original = db.pool
        with patch.object(db, "pool", original.view_as(original)):
            check(db.pool is not original and db.pool.data_ptr() == original.data_ptr(), "object probe")
            rejected()
        backing = original.detach()
        try:
            original.set_(torch.zeros_like(original))
            check(db.pool is original and db.pool.data_ptr() != backing.data_ptr(), "address probe")
            rejected()
        finally:
            original.set_(backing)
    check(session.lookup(h.tokens, h.cuts)[1] is pin, "expected prefix hit")
    restored = install()
    check(restored.view.version == 1 and restored.prediction == h.prediction, "bad checkpoint")
    compare_slots(db.snapshot(restored.view), saved, "restored")
    session.clear()
    return restored.view


def policy_probe(base, prompt):
    """Keep original Session.precision, even if a new local Plan accepts the new policy."""
    weights = dict(zip(specs(base.c), base.weights, strict=True))
    model = PackedModel(base.c, weights, lora=True)
    route = Route()
    src, dst = [PlacedStore(model, 8, route, role) for role in ("prefill", "decode")]
    a, b = [Session(Plan(Engine(model, store=db))) for db in (src, dst)]
    a.step([Work(a.open("A"), prompt)], [len(prompt) - 1])
    h = a.current("A")
    saved = src.snapshot(h.view)
    sender, receiver = Sender(a, dst.instance), Receiver(b, None, src.instance)
    original = torch.get_float32_matmul_precision()
    other = "highest" if original != "highest" else "medium"
    refused = []

    def reject(name, session, action):
        try:
            torch.set_float32_matmul_precision(other)
            check(torch.get_float32_matmul_precision() != original, "numeric policy did not change")
            rebound = Plan(session.engine)
            with patch.object(session, "plan", rebound):
                rebound.validate()
                expect_error(action, "stale numeric policy")
            refused.append(name)
        finally:
            torch.set_float32_matmul_precision(original)
        check(torch.get_float32_matmul_precision() == original, "policy not restored")

    reject("freeze", a, lambda: sender.freeze("A"))
    check(not src.frozen and not src._busy, "freeze escaped")
    packet = sender.freeze("A")
    reject("prepare", b, lambda: receiver.prepare(packet))
    check(not dst.inbox and not dst.reserved, "prepare escaped")
    ready = receiver.prepare(packet)
    reject("grant", a, lambda: sender.grant(ready))
    check(sender.phase == "frozen", "grant escaped")
    grant = sender.grant(ready)
    reject("install", b, lambda: receiver.install(grant))
    check(not dst._current and not b.ledger, "install escaped")
    ack = receiver.install(grant)
    reject("claim", b, lambda: receiver.claim(ack))
    check(receiver.claim(ack) == h.prediction, "wrong restored readout")
    sender.retire(ack)
    compare_slots(dst.snapshot(dst.view("A")), saved, "placement")
    dst.close(dst.view("A"))
    check(src.free == dst.free == 8 and model.calls == 1, "policy probe leaked or retried")
    return {"from": original, "requested": other, "refused": refused, "prediction": h.prediction}


def fault(plan, item, gpu):
    """Fail after the first replay or after eager staging. Never retry in this call."""
    db = plan.store
    before, free, state = plan.model.calls, db.free, db.snapshot(item.view)

    def stop(*args):
        raise ValueError("injected stop")

    with patch.object(Launch, "context", stop) if gpu else nullcontext():
        expect_error(lambda: plan.step([item], [0], decide=None if gpu else stop), "injected stop")
    row = observation(plan)
    check(row["abort"] and row["replays"] == int(gpu) and not row["published"], "unsafe retry")
    check(plan.model.calls == before + 1 and db.is_current(item.view), "unexpected model effect")
    check(db.free == free and not db._busy and not db._poisoned and not plan.fence, "drain failed")
    compare_slots(db.snapshot(item.view), state, "after abort")
    plan.release()
    return row


@torch.inference_mode()
def run(path, device, output, *, profile=False):
    torch.set_num_threads(4)
    gpu = device == "cuda"
    check(gpu or not profile, "CUDA profiling requires CUDA")
    audit = Audit(path, device)
    model, prompt = audit.model, audit.a[:3]
    first = audit.store = PagedStore(model, 12)
    other = PagedStore(model, 12, text=storage((2, "vk")))
    eager = Plan(Engine(model, store=first))
    alt = CudaPlan(Engine(model, store=other), implementation=UP_FIRST, recipe=decode_recipe(other))
    check(eager.stage.source == alt.stage.source and eager.engine.text == alt.engine.text, "different IR")
    sessions = Session(eager), Session(alt)
    logs = {eager: [], alt: []}
    checks = []

    def step(name, ids, graph):
        pair = []
        rows = [len(ids) - 1]
        for session in sessions:
            plan = session.plan
            view = session.open(name) if name == "A" else session.current(name).view
            replay = plan is alt and gpu and graph
            marker = "rsi.lowering.graph" if replay else "rsi.lowering.eager"
            with torch.cuda.nvtx.range(marker) if profile else nullcontext(), observe_returns() as calls:
                logits = session.step([Work(view, ids)], rows)[name]
            receipt = observation(plan)
            expected = {} if replay else {DEFAULT: 24} if plan is eager else {DEFAULT: 23, UP_FIRST: 1}
            check(calls == expected, f"actual adapter mismatch {calls}")
            check(receipt["replays"] == (len(plan.bridges) + 1 if replay else 0), "wrong replay count")
            check(receipt["calls"] == 1 and not receipt["abort"], "wrong model call count")
            check(
                receipt["private_returns"] == [f"layer{i}" for i in range(len(model.c.layer_types))],
                "writes",
            )
            if replay:
                check(receipt["waited"] and not receipt["selected_returns"], "invalid graph receipt")
            else:
                (hit,) = receipt["selected_returns"]
                check(hit["impl"] == plan.selected.id and hit["returned"], "wrong eager return")
            receipt["independent_returns"] = dict(calls)
            logs[plan].append(receipt)
            pair.append(logits)
        compare(*pair, "plan logits")
        compare_slots(first.snapshot(first.view(name)), other.snapshot(other.view(name)), "plan state")
        checks.append(audit.reference(name, ids, rows, pair[0]))
        return (pair[0].argmax().item(),)

    ids = step("A", prompt, False)
    restore(sessions[0], probe=True)
    view = restore(sessions[1], probe=False)
    audit.references["R"] = audit.references["A"]
    generation = alt.prepare(view)
    check((generation is not None) == gpu, "wrong capture capability")
    if gpu:
        saved = other.snapshot(view)
        for guard in ("not-captured", "address-changed"):
            moved = guard == "address-changed"
            with patch.object(alt.image, "rows", alt.image.rows.clone()) if moved else nullcontext():
                result = alt.step(
                    [Work(view, ids)],
                    [0],
                    generation=generation if moved else generation + 1,
                    decide=lambda *_: None,
                )
            receipt = observation(alt)
            check(not result and receipt["guard"] == guard and not receipt["replays"], "unsafe fallback")
            check(len(receipt["selected_returns"]) == 1 and other.is_current(view), "missing eager probe")
            compare_slots(other.snapshot(view), saved, "guard")
            logs[alt].append(receipt)
    if profile:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
    try:
        for _ in range(2):
            ids = step("R", ids, True)
    finally:
        if profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    logs[alt].append(fault(alt, Work(other.view("R"), ids), gpu))
    step("R", ids, False)
    for name, plan in (("baseline", eager), ("candidate", alt)):
        archive(plan, output / name, logs[plan])
        for seq in ("A", "R"):
            plan.store.close(plan.store.view(seq))
        check(plan.store.free == 12, "leaked pages")
    summary = {
        "revision": REVISION,
        "device": device,
        "checks": checks,
        "prefix": "hit",
        "rejected_pool": ["object", "address"],
        "policy": policy_probe(model, prompt),
    }
    (output / "summary.json").write_text(encoded(summary))
    print(encoded(summary), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    run(args.model, args.device, args.output, profile=args.profile)
