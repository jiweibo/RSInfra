# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0022. Follow one versioned prefix through verification, process handoff and decoding."""

import argparse
import json
import multiprocessing
import os
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from cuda_plan import CudaPlan, Image, stamp
from engine_ir import Engine, Work
from hf_import import REVISION, load
from iree.compiler import ir
from lora import TARGET, fixture
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from reference import load_reference
from rules import MLIR, Rules
from transfer import PlacedStore, Receiver, Route, Sender, content_digest, pack, unpack
from verify import check
from verify_engine import audit_entry, compare, compare_slots, difference, hf_slots
from verify_lora import direct, expect_error
from verify_transfer import Link, observation

PROMPT = (248045, 846, 198)
DRAFT = (220, 221)
FACTORS = {"red": (17, 2, 1.0), "blue": (29, 4, 0.5)}
FIELDS = [
    "semantic",
    "complete",
    "local",
    "installed",
    "permit",
    "live",
    "shape",
    "captured",
    "address",
    "version",
    "resolved",
]
RESULTS = ["direct", "copy", "write", "graph", "publish"]


def policy(text=None):
    sig = "(" + ", ".join(["i1"] * len(FIELDS)) + ") -> (i1, i1, i1, i1, i1)"
    rules = Rules("composition.mlir", {"classify": ("composition.classify@1", sig)}, text=text)
    for facts in product((False, True), repeat=len(FIELDS)):
        same, full, local, present, permit, live, *device, resolved = facts
        reusable = same and full
        write = reusable and present and permit and live
        expected = (
            reusable and local,
            reusable and not local,
            write,
            write and all(device),
            write and resolved,
        )
        check(rules.classify(*facts) == expected, f"unsafe composition {facts}")
    return rules


def decode_recipe(db):
    with ir.Context():
        m = ir.Module.parse((MLIR / "cuda-plan.mlir").read_text())
        attrs = ir.SymbolTable(m.operation)["prepare"].attributes
        attrs["rsi.page_rows"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), db.page_rows)
        attrs["rsi.bank_order"] = ir.StringAttr.get(db.bank_order)
        m.operation.verify()
        return str(m)


def install(db, name, version=1):
    seed, rank, scale = FACTORS[name]
    return db.install(name, version, TARGET, rank, scale, *fixture(db.model.c, seed, rank))


def record(session, name="A"):
    h = session.current(name)
    db = session.store
    return {
        "view": asdict(h.view),
        "ids": h.tokens,
        "cuts": h.cuts,
        "next": h.prediction,
        "pages": db.describe(h.view),
        "free": db.free,
        "state": content_digest(db.snapshot(h.view)),
    }


def static_image(plan, view, token):
    """CPU probe of the actual indirect reads and updates, with no CUDA objects or replay."""
    db = plan.store
    image = Image(plan, view)
    image.allocate()
    image.warm()
    state = db.snapshot(view)
    image.stage(view, torch.tensor([token]), torch.tensor([view.length]), state)
    image.outputs = image.forward(image.pool)
    scores, *updates = image.outputs
    slots = tuple(
        torch.cat((old, new)) if i in db.kv else new
        for i, (old, new) in enumerate(zip(state, updates, strict=True))
    )
    image.pins = image.direct()
    image.addresses = tuple(map(stamp, image.pins))
    image.handles = ()
    check(image.stable() and not image.ready and not image.graphs, "invalid host address probe")
    return image, scores, slots


def guard_cases(session, token, image, host):
    """Both discard probes start at exactly the same claimed view and independent page budget."""
    plan, db = session.plan, session.store
    before = record(session)
    view = db.view("A")
    work = (Work(view, (token,)),)
    results = []

    def probe(case, reason, gen):
        # Test a failed predicate before calling step. A CPU stand-in may never submit.
        check(plan.admit(work, (0,), gen) == reason, case)
        n = plan.model.calls
        out = plan.step(work, (0,), generation=gen, decide=lambda *_: None)
        trace = plan.traces[-1]
        check(
            not out and record(session) == before and db.view("A") is view and not db._busy, "probe published"
        )
        check(
            trace["submitted"] == 0
            and trace["backend"] == "torch-eager"
            and trace["graph_guard"] == reason
            and plan.model.calls == n + 1,
            "bad fallback",
        )
        results.append(
            {
                "case": case,
                "guard": reason,
                "input": token,
                "backend": trace["backend"],
                "submitted": trace["submitted"],
                "calls": trace["calls"],
                "published": False,
                "host_injection": host,
            }
        )

    # On CPU only the readiness bit is injected. Address stamps, eager calls, leases and
    # discards are real. The positive path below never observes this temporary image.
    with ExitStack() as overrides:
        if host:
            overrides.enter_context(patch.object(plan, "image", image))
            overrides.enter_context(patch.object(image, "ready", True))
        with patch.object(image, "rows", image.rows.clone()):
            check(not image.stable(), "row table move was not detected")
            probe("moved_table", "address-changed", plan.generation)
        check(image.stable(), "failed to restore binding")
        probe("wrong_generation", "not-captured", plan.generation + 1)
    return results


@torch.inference_mode()
def decode(path, device, conn):
    torch.set_num_threads(4)
    m = PackedModel(*load(path, device), lora=True)
    db = PlacedStore(m, 12, Route(), "decode")
    plan = CudaPlan(Engine(m, store=db), recipe=decode_recipe(db))
    d = Session(plan)
    red, blue = install(db, "red"), install(db, "blue")
    with conn:
        conn.send_bytes(db.instance.encode())
        origin = conn.recv_bytes().decode()
        sink = Receiver(d, red, origin)
        packet = conn.recv_bytes()
        meta, tensors = unpack(packet)
        kv = {k: v for k, v in tensors.items() if k.endswith((".k", ".v"))}
        check(len(kv) == 12 and len(tensors) == 48, "expected hybrid snapshot")
        faults = {}
        for name, fn, why in [
            ("kv_only", lambda: sink.prepare(pack(meta, kv)), "incomplete snapshot"),
            ("wrong_adapter", lambda: Receiver(d, blue, origin).prepare(packet), "incompatible"),
        ]:
            error = expect_error(fn, why)
            faults[name] = {"reason": error, "calls": m.calls, "visible": bool(d.ledger), "free": db.free}
            check(
                db.free == 12 and not db.reserved and not db.inbox and not d.ledger and not db._current,
                "invalid prepare allocated",
            )
        ready = sink.prepare(packet)
        error = expect_error(lambda: sink.install(ready), "bad grant")
        faults["ready_only"] = {"reason": error, "calls": m.calls, "visible": bool(d.ledger), "free": db.free}
        check(
            db.free == 10 and db.reserved == {"A"} and not d.ledger and not db._current and m.calls == 0,
            "private bytes escaped",
        )
        conn.send_bytes(ready)
        permit = conn.recv_bytes()
        ack = sink.install(permit)
        view = db.view("A")
        faults["unclaimed_graph"] = expect_error(lambda: plan.prepare(view), "unsupported placement")
        error = expect_error(lambda: d.step([Work(view, (220,))], [0]), "missing claim")
        faults["unclaimed_step"] = {
            "reason": error,
            "calls": m.calls,
            "visible": bool(d.ledger),
            "free": db.free,
        }
        check(db.view("A") is view and not m.calls and not db._busy, "launch before claim")
        conn.send_bytes(ack)
        check(conn.recv_bytes() == b"retired", "missing retirement")
        token = sink.claim(ack)
        faults["duplicate_claim"] = expect_error(lambda: sink.claim(ack), "claimed")
        check(token == 220 and d.current("A").cuts == (3, 1) and m.calls == 0, "wrong frontier")
        d.remember("A")
        check(
            d.lookup(PROMPT + (220,), (3, 1), adapter=red)
            and not d.lookup(PROMPT + (220,), (3, 1), adapter=blue),
            "wrong restored prefix owner",
        )
        initial = record(d)
        conn.send_bytes(observation(d, None))
        plan.prepare(view)
        host = device == "cpu"
        if host:
            check(plan.image is None, "CPU capture")
            image, static_scores, static_slots = static_image(plan, view, token)
        else:
            image = plan.image
            check(image.ready and image.stable() and len(image.graphs) == 7, "missing capture")
        negatives = guard_cases(d, token, image, host)
        steps = []
        for i in range(2):
            current = db.view("A")
            scores = d.step([Work(current, (token,))], [0])["A"]
            trace = plan.traces[-1]
            check(trace["calls"] == 1 and plan.active is None and plan.fence is None, "unfinished decode")
            if host:
                check(
                    trace["graph_guard"] == "not-captured"
                    and trace["submitted"] == 0
                    and trace["backend"] == "torch-eager",
                    "host replay",
                )
                audit_entry(d.history[-1], [1], [0])
                if not i:
                    compare(scores, static_scores, "static output")
                    compare_slots(db.snapshot(db.view("A")), static_slots, "static post-transfer KV")
            else:
                check(
                    trace["backend"] == "cuda-graph"
                    and trace["submitted"] == 7
                    and trace["contexts"] == 6
                    and trace["published"]
                    and not d.history[-1]["sites"],
                    "missing graph submission",
                )
            steps.append(
                {
                    "input": token,
                    "after": record(d),
                    "guard": trace["graph_guard"],
                    "backend": trace["backend"],
                    "submitted": trace["submitted"],
                    "effects": trace.get("effects", []),
                }
            )
            token = d.current("A").prediction
            conn.send_bytes(observation(d, scores))
        check(sum(event[0] == "install" for event in db.events) == 1 and m.calls == 4, "unexpected retry")
        plan.release()
        d.clear()
        db.close(db.view("A"))
        db.release(red)
        db.release(blue)
        check(db.free == 12 and not db._readers and not db._busy and not db.reserved, "decode leak")
        stats = {
            "pid": os.getpid(),
            "initial": initial,
            "layout": db.layout[:2],
            "model": m.digest,
            "adapter": red.digest,
            "bound": plan.bound.digest,
            "recipe": plan.recipe.text,
            "faults": faults,
            "guards": negatives,
            "steps": steps,
            "static_cpu": host,
            "calls": m.calls,
            "free": db.free,
            "events": db.events,
            "execution": d.history,
        }
        conn.send_bytes(json.dumps(stats).encode())


class Wire(Link):
    def prepare(self, packet):
        return self.exchange(b"", packet)

    def install(self, grant):
        p = self.sender.s
        h = p.current("A")
        n = p.model.calls
        self.error = expect_error(lambda: p.step([Work(h.view, (h.prediction,))], [0]), "overlapping writer")
        check(p.model.calls == n and p.current("A") is h, "revoked writer ran")
        return self.exchange(b"", grant)


def observations(rules, prefix, target, transfer, history):
    """Use independent MLIR predictions and separately recorded effects from the live run."""
    rows = []

    def case(label, effect, actual, evidence, **facts):
        check(facts.keys() <= set(FIELDS), "unknown requirement")
        inputs = {name: facts.get(name, False) for name in FIELDS}
        expected = dict(zip(RESULTS, rules.classify(*inputs.values()), strict=True))
        check(type(actual) is bool and actual == expected[effect], label)
        rows.append(
            {
                "case": label,
                "facts": inputs,
                "effect": effect,
                "expected": expected[effect],
                "actual": actual,
                "evidence": evidence,
            }
        )

    for name, hit in prefix.items():
        case("prefix " + name, "direct", hit, "lookup", semantic=name == "red", complete=True, local=True)
    valid = {"semantic": True, "complete": True}
    local = {**valid, "local": True, "installed": True}
    for idx, name, seq, live, resolved in [
        (1, "cancel", "C", False, True),
        (2, "partial", "A", True, False),
        (3, "accepted replay", "A", True, True),
    ]:
        row = history[idx]["published"][seq]
        case(
            name,
            "publish",
            row is not None,
            {"published": row},
            **local,
            permit=True,
            live=live,
            resolved=resolved,
        )
    case("source after grant", "write", history[-1]["calls"] > 0, "source lease", **local, live=True)
    restored = target["initial"]
    case(
        "layout",
        "copy",
        transfer["state"] == restored["state"]
        and len(transfer["pages"]) == 1
        and len(restored["pages"]) == 2,
        "4/kv to 2/vk and all logical slots",
        **valid,
    )
    for key in ("kv_only", "wrong_adapter", "ready_only", "unclaimed_step"):
        failure = target["faults"][key]
        case(
            key,
            "write",
            failure["calls"] > 0,
            failure,
            semantic=key != "wrong_adapter",
            complete=key != "kv_only",
            installed=key in ("ready_only", "unclaimed_step"),
            live=True,
        )
    claimed = {**valid, "installed": True, "permit": True, "live": True, "shape": True}
    for i, step in enumerate(target["steps"]):
        captured = not target["static_cpu"]
        facts = {**claimed, "captured": captured, "address": captured, "version": captured, "resolved": True}
        case(
            f"decode {i}",
            "publish",
            step["after"]["view"]["length"] == transfer["view"]["length"] + 1 + i,
            "view length",
            **facts,
        )
        case(f"submit {i}", "graph", step["submitted"] > 0, step["backend"], **facts)
    for probe in target["guards"]:
        case(
            probe["case"],
            "graph",
            probe["submitted"] > 0,
            probe,
            **claimed,
            captured=True,
            address=probe["case"] != "moved_table",
            version=probe["case"] != "wrong_generation",
        )
    return rows


@torch.inference_mode()
def prefill(path, device, conn, out):
    route = Route()
    model = PackedModel(*load(path, device), lora=True)
    db = PlacedStore(model, 12, route, "prefill")
    p = Session(Plan(Engine(model, store=db)))
    _, hf = load_reference(path, device)
    projection = hf.model.language_model.layers[0].mlp.up_proj.weight
    base = projection.clone()
    red, blue, red2 = install(db, "red"), install(db, "blue"), install(db, "red", 2)
    owners = {"red": red, "blue": blue, "base": None}

    def reference(ids, past=None):
        r = hf(
            input_ids=torch.tensor([ids], device=device),
            past_key_values=past,
            use_cache=True,
            logits_to_keep=0,
        )
        return r.logits[0], r.past_key_values

    work = [Work(p.open(name, adapter=owner), PROMPT) for name, owner in owners.items()]
    scores = p.step(work, (2, 5, 8))
    audit_entry(p.history[-1], [3, 3, 3], [2, 5, 8])
    roots = {}
    for name, owner in owners.items():
        weight = base
        if owner is not None:
            seed, rank, scale = FACTORS[name]
            weight = direct(base, *fixture(model.c, seed, rank), scale)
        projection.copy_(weight)
        compare(db.resolve(owner), weight, "independent LoRA")
        logits, past = reference(PROMPT)
        compare(scores[name], logits[-1:], name)
        compare_slots(db.snapshot(db.view(name)), hf_slots(past), name)
        roots[name] = record(p, name)
        if name == "red":
            original = past
            red_weight = weight
    projection.copy_(red_weight)
    check([r["next"] for r in roots.values()] == [220, 1, 3710], "different effective weights required")
    check(len({r["state"] for r in roots.values()}) == 3, "same state under different LoRA")
    check(torch.equal(db.resolve(red), db.resolve(red2)), "version control must keep identical bytes")
    pin = p.remember("red")
    lookup = {
        name: p.lookup(PROMPT, (3,), adapter=h) is not None for name, h in {**owners, "red2": red2}.items()
    }
    check(lookup == {"red": True, "blue": False, "base": False, "red2": False}, "prefix alias")
    expect_error(lambda: db.open("bad", pin=pin, adapter=blue), "incompatible prefix")
    for seq in ("C", "A"):
        branch, remaining = p.branch(seq, PROMPT, (3,), adapter=red)
        check(
            not remaining and db.describe(branch) == roots["red"]["pages"] and model.calls == 1,
            "prefix recompute",
        )
    # A sibling cancels at the decision point. It cannot invalidate the pinned parent.
    before = record(p, "C")
    cancelled = p.trial("C", DRAFT)
    check(cancelled.tick(cancel=True) == "cancelled" and cancelled.next_input is None, "cancel emitted")
    after = record(p, "C")
    check(
        after["view"]["epoch"] == before["view"]["epoch"] + 1
        and after["view"]["version"] == before["view"]["version"]
        and after["state"] == before["state"]
        and after["free"] == before["free"],
        "cancel published",
    )
    compare_slots(db.snapshot(db.view("C")), hf_slots(original), "cancel state")
    db.close(db.view("C"))
    start = record(p)
    trial = p.trial("A", DRAFT)
    check(trial.tick() == "replay" and trial.accepted == 1 and trial.next_input is None, "expected partial")
    expected, _ = reference(DRAFT, deepcopy(original))
    compare(trial.scores, expected, "two target rows")
    check(record(p) == start and p.history[-1]["published"] == {"A": None}, "partial suffix escaped")
    check(trial.tick() == "complete" and trial.next_input == 220, "replay lost correction")
    expected, past = reference(DRAFT[:1], deepcopy(original))
    compare(trial.scores, expected, "accepted-only replay")
    compare_slots(db.snapshot(db.view("A")), hf_slots(past), "replayed state")
    compare_slots(db.snapshot(db.view("red")), hf_slots(original), "pinned parent")
    transfer = record(p)
    check(
        transfer["ids"] == PROMPT + DRAFT[:1]
        and transfer["cuts"] == (3, 1)
        and transfer["pages"] != start["pages"],
        "wrong COW frontier",
    )
    check(model.calls == 4, "unexpected source execution")
    for row, n, reads in zip(p.history[1:], (2, 2, 1), ((0, 1), (0, 1), (0,)), strict=True):
        audit_entry(row, [n], reads)
    conn.send_bytes(db.instance.encode())
    check(conn.poll(600), "decode startup timeout")
    sender = Sender(p, conn.recv_bytes().decode())
    link = Wire(conn, sender)
    route.move("A", sender, link)
    check(sender.phase == "retired" and "A" not in p.ledger and model.calls == 4, "source not retired")
    compare_slots(db.snapshot(db.view("red")), hf_slots(original), "post-handoff parent")
    p.clear()
    for name in owners:
        db.close(db.view(name))
    for owner in (red, blue, red2):
        db.release(owner)
    check(db.free == 12 and not db._busy and not db._readers, "source leak")
    db.pool.zero_()
    db.synchronize()
    conn.send_bytes(b"retired")
    comparisons = []
    token = transfer["next"]
    for i in range(3):
        check(conn.poll(600), "decode observation timeout")
        row, values = unpack(conn.recv_bytes())
        if i:
            expected, past = reference((token,), past)
            actual = values.pop("logits").to(device)
            compare(actual, expected, "HF after PD")
            row["logits"] = difference(actual, expected)
            token = expected.argmax(-1).item()
        check(
            row["token"] == token and row["length"] == 4 + i and row["cuts"] == [3, 1] + [1] * i,
            "incorrect decode history",
        )
        snapshot = [values.pop(str(j)).to(device) for j in range(len(model.schema))]
        check(not values, "unknown slot in observation")
        compare_slots(snapshot, hf_slots(past), "HF after layout change")
        row["state"] = content_digest(snapshot)
        row["slots"] = len(snapshot)
        comparisons.append(row)
    check(conn.poll(600), "decode summary timeout")
    target = json.loads(conn.recv_bytes())
    check(
        target.pop("pid") != os.getpid()
        and target["model"] == model.digest
        and target["adapter"] == red.digest
        and target["bound"] == p.plan.bound.digest,
        "PD identity",
    )
    check(target["layout"] == [2, "vk"] and db.layout[:2] == (4, "kv"), "missing layout conversion")
    check(
        [row["state"] for row in comparisons]
        == [target["initial"]["state"], *(step["after"]["state"] for step in target["steps"])],
        "observation mismatch",
    )
    rules = policy()
    for name, text in (
        ("decode", target.pop("recipe")),
        ("handoff", route.text),
        ("composition", rules.text),
        ("bound", p.plan.bound.text),
        ("prefix", p.rules.text),
    ):
        (out / (name + ".mlir")).write_text(text)
    return {
        "format": "rsinfra.composition.v1",
        "device": device,
        "torch": torch.__version__,
        "revision": REVISION,
        "program": model.digest,
        "factors": FACTORS,
        "prompt": PROMPT,
        "draft": DRAFT,
        "roots": roots,
        "parameters": db.bindings,
        "versions": {n: asdict(h) for n, h in (("red", red), ("blue", blue), ("red2", red2))},
        "lookup": lookup,
        "cancel": [before, after],
        "trial": {"parent": start, "accepted": trial.accepted, "frontier": transfer},
        "source": {
            "layout": db.layout[:2],
            "events": db.events,
            "calls": model.calls,
            "execution": p.history,
            "rounds": p.scheduler.rounds,
            "free": db.free,
            "revoked": link.error,
        },
        "target": target,
        "hf": comparisons,
        "processes": 2,
        "rules": rules.digest,
        "matrix": observations(rules, lookup, target, transfer, p.history),
    }


def run(path, device, out, replay):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=decode, args=(path, device, child))
    process.start()
    child.close()
    try:
        with parent:
            data = prefill(path, device, parent, out)
    finally:
        process.join()
    check(process.exitcode == 0, "decode process failed")
    encoded = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    (out / "matrix.json").write_text(encoded)
    if replay is not None:
        check(encoded == (replay / "matrix.json").read_text(), "matrix changed on replay")
        for f in out.glob("*.mlir"):
            check(f.read_bytes() == (replay / f.name).read_bytes(), "program changed on replay")
    print(
        device,
        "cases",
        len(data["matrix"]),
        "tokens",
        [x["token"] for x in data["hf"]],
        "submissions",
        [x["submitted"] for x in data["target"]["steps"]],
        "replay",
        replay is not None,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    run(args.model, args.device, args.output, args.replay)
