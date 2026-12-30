# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "torchvision==0.26.0", "pillow==12.2.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0028. An injected prompt and an independent read-only memory cross a spawn boundary."""

import argparse
import json
import multiprocessing
import os
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import lowering_evidence
import torch
from cross_transfer import read_memory, send_memory
from cuda_plan import Image, Launch
from hf_import import REVISION, load
from image_chunks import ChunkModel
from image_model import Prompt
from image_plan import Decode, DecodeModel
from media_budget import Budget, Cost
from media_transfer import ImageReceiver, ImageRoute, ImageSender, Intent, Prefill
from reference import load_reference
from transfer import content_digest, pack, unpack
from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from verify import check
from verify_chunks import capture
from verify_engine import compare, compare_slots, difference, hf_slots
from verify_image import prepare, scene
from vision import PROCESSOR, load_vision

ENDS = (1, 10, 34, 58, 67, 71)


def refuse(fn, diagnostic):
    try:
        fn()
    except ValueError as exc:
        check(diagnostic in str(exc), str(exc))
        return str(exc)
    raise AssertionError(f"accepted {diagnostic}")


def receive(pipe):
    check(pipe.poll(600), "remote process timeout")
    return pipe.recv_bytes()


class Link:
    def __init__(self, pipe, sender):
        self.pipe, self.sender = pipe, sender

    def exchange(self, data):
        self.pipe.send_bytes(data)
        return receive(self.pipe)

    def prepare(self, packet):
        self.size = len(packet)
        self.ready = self.exchange(packet)
        return self.ready

    def install(self, permit):
        check(self.exchange(permit) == b"LOST", "expected lost ACK")
        sender = self.sender
        view = sender.history.view
        refuse(lambda: sender.s.submit(view, Prompt((1,))), "frozen")
        refuse(lambda: sender.s.cancel(view), "frozen")
        refuse(sender.cancel, "cannot revoke")
        check(sender.db.is_current(view) and sender.grant(self.ready) == permit, "source fence")
        return self.exchange(permit)


def observation(d, logits=None):
    # Test channel only. Index by reference order, independent of wire name and physical bank order.
    h = d.current("B")
    v = h.view
    values = {str(i): t.cpu().contiguous() for i, t in enumerate(d.store.snapshot(v))}
    if logits is not None:
        values["logits"] = logits.cpu().contiguous()
    return pack(
        {
            "length": v.length,
            "next": v.cursor.next_position,
            "cuts": v.cursor.cuts,
            "token": h.prediction,
            "epoch": v.epoch,
            "version": v.version,
        },
        values,
    )


def malformed(d, receiver, packet, alternate):
    header, tensors = unpack(packet)
    view = header["history"]["view"]
    check(len(tensors) == 48 and view["cursor"]["feature"] is None, "invalid image packet")
    errors = {}
    for key, value in [("weights", "0" * 64), ("vision_weights", "1" * 64), ("generation", 0)]:
        bad = deepcopy(header)
        bad["identity"][key] = value
        errors[key] = refuse(lambda bad=bad: receiver.prepare(pack(bad, tensors)), "incompatible")
    for key, value in [
        ("epoch", 0),
        ("next_axes", [71, 71, 71]),
        ("next_position", 71),
        ("cuts", [71]),
        ("blue", alternate.prompt.images[0].span.content),
    ]:
        bad = deepcopy(header)
        target = bad["history"]["view"]
        if key == "blue":
            target["cursor"]["spans"][0]["content"] = value
        elif key == "epoch":
            target[key] = value
        else:
            target["cursor"][key] = value
        errors[key] = refuse(lambda bad=bad: receiver.prepare(pack(bad, tensors)), "wrong image")
    del tensors["layer0.recurrent"]
    errors["missing"] = refuse(lambda: receiver.prepare(pack(header, tensors)), "incomplete snapshot")
    db = d.store
    check(
        not db.inbox and not db.reserved and not d.ledger and db.free == 64 and not d.model.calls,
        "admission leaked",
    )
    return errors


def dry_run(image, v, token):
    """Exercise the capture body on the CPU with the restored page table. No graph handles."""
    db = image.db
    old = db.snapshot(v)
    extra = (
        torch.tensor([[v.cursor.next_position]] * 3),
        torch.empty(0, dtype=torch.long),
        image.weights[0].new_empty((0, image.model.c.hidden_size)),
    )
    image.stage(v, torch.tensor([token]), torch.tensor([v.length]), old, extra)
    scores, *updates = image.forward(image.pool)
    return scores, tuple(
        torch.cat((a, b)) if i in db.kv else b for i, (a, b) in enumerate(zip(old, updates, strict=True))
    )


def fallback(d, v, token, reason, generation):
    db, p = d.store, d.plan
    state, free, before = db.snapshot(v), db.free, d.model.calls
    check(not d.step(v, token, generation=generation, decide=lambda *_: None), "guard probe escaped")
    t = p.traces[-1]
    check(
        t["graph_guard"] == reason
        and t["submitted"] == 0
        and t["backend"] == "torch-eager"
        and d.model.calls == before + 1
        and d.current("B").view is v
        and db.free == free,
        "wrong fallback",
    )
    compare_slots(db.snapshot(v), state, "guard discard")
    return {"guard": reason, "submitted": 0, "calls": t["calls"], "published": False}


def fail_and_recover(d, v, token, gpu, evidence):
    # After a side effect there is no automatic replay. A caller may explicitly resume
    # from the previous commit only after a successful drain and lease release.
    db, p = d.store, d.plan
    state, free, before = db.snapshot(v), db.free, d.model.calls

    def fault(*_):
        raise ValueError("injected failure")

    with patch.object(Launch, "context", fault) if gpu else nullcontext():
        refuse(lambda: d.step(v, token, decide=None if gpu else fault), "injected failure")
    t = p.traces[-1]
    check(
        t["submitted"] == int(gpu)
        and (not gpu or t["abort"] and not p.image.ready)
        and d.model.calls == before + 1
        and d.current("B").view is v
        and not db._busy
        and not p.fence
        and free == db.free
        and not d.engine.history[-1]["published"],
        "unsafe retry",
    )
    evidence.append(lowering_evidence.observation(p))
    compare_slots(db.snapshot(v), state, "after failure")
    p.release()
    scores = d.step(v, token)["B"]
    evidence.append(lowering_evidence.observation(p))
    row = p.traces[-1]
    check(row["backend"] == "torch-eager" and row["submitted"] == 0 and row["calls"] == 1, "recovery")
    return scores, {
        "at": "first segment" if gpu else "private stage",
        "submitted": t["submitted"],
        "calls": t["calls"],
        "published": False,
        "recovery": row["backend"],
    }


@torch.inference_mode()
def decode(path, config, device, output, intent, alternate, memory, pipe, profile, lowering=None):
    torch.set_num_threads(4)
    route, gpu = ImageRoute(), device == "cuda"
    m = DecodeModel(*load(path, device), *load_vision(path, config, device))
    d = Decode(m, route, intent)
    db, plan = d.store, d.plan
    with pipe:
        pipe.send_bytes(db.instance.encode())
        origin = receive(pipe).decode()
        receiver = ImageReceiver(d, origin)
        packet = receive(pipe)
        errors = malformed(d, receiver, packet, alternate)
        ready = receiver.prepare(packet)
        check(
            receiver.prepare(packet) == ready and not db._current and not d.ledger and db.free == 28,
            "prepare replay or private visibility",
        )
        errors["ready"] = refuse(lambda: receiver.install(ready), "bad grant")
        pipe.send_bytes(ready)
        grant = receive(pipe)
        ack = receiver.install(grant)
        pipe.send_bytes(b"LOST")
        check(receiver.install(receive(pipe)) == ack, "lost ACK changed result")
        pipe.send_bytes(ack)
        check(receive(pipe) == b"RETIRED", "source still live")
        view = db.view("B")
        errors["capture"] = refuse(lambda: plan.prepare(view), "unsupported placement")
        errors["unclaimed"] = refuse(lambda: d.step(view, d.current("B").prediction), "missing claim")
        token = receiver.claim(ack)
        errors["duplicate"] = refuse(lambda: receiver.claim(ack), "claimed")
        errors["wrong_input"] = refuse(lambda: d.step(view, token + 1), "wrong pending")
        check(not m.calls and view.epoch == 2 and db.layout[:2] == (2, "vk"), "bad initial ownership")
        initial_pages = len(db.describe(view))
        check(initial_pages == 36 and len(db.kv) == 12, "unexpected restored layout")
        initial = db.snapshot(view)
        pipe.send_bytes(observation(d))
        generation = plan.prepare(view)
        compare_slots(db.snapshot(view), initial, "capture modified prefix")
        guards = [fallback(d, view, token, "not-captured", plan.generation + 1)]
        evidence = [lowering_evidence.observation(plan)]
        if gpu:
            image = plan.image
            check(image.ready and len(image.graphs) == 7 and image.stable(), "missing physical capture")
            with patch.object(image, "extra", (image.extra[0].clone(), *image.extra[1:])):
                guards.append(fallback(d, view, token, "address-changed", generation))
                evidence.append(lowering_evidence.observation(plan))
        else:
            check(generation is None and plan.image is None, "unexpected device capture")
            image = Image(plan, view)
            image.allocate()
            image.warm()
        records, replies = [], []
        for i in range(3):
            view = db.view("B")
            if not gpu:
                static, slots = dry_run(image, view, token)
            if profile and i == 1:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            with torch.cuda.nvtx.range("rsi.image.submit") if gpu else nullcontext():
                scores = d.step(view, token, generation=generation)["B"]
            if profile and i == 2:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            t = plan.traces[-1]
            evidence.append(lowering_evidence.observation(plan))
            check(
                evidence[-1]["private_returns"] == [f"layer{j}" for j in range(len(m.c.layer_types))]
                and len(evidence[-1]["selected_returns"]) == int(not gpu),
                "wrong stage or eager binding evidence",
            )
            live = d.current("B")
            check(receiver.install(grant) == ack and d.current("B") is live, "late ACK rewound history")
            check(t["calls"] == 1 and not plan.fence and plan.active is None, "unfinished step")
            if gpu:
                check(
                    t["submitted"] == 7
                    and t["contexts"] == 6
                    and t["published"]
                    and t["effects"][-2:] == ["record", "wait"]
                    and not d.engine.history[-1]["sites"],
                    "incomplete replay",
                )
            else:
                compare(scores, static, "static logits")
                compare_slots(db.snapshot(live.view), slots, "static updates")
                check(t["backend"] == "torch-eager" and t["submitted"] == 0, "false CPU graph")
            frame = d.engine.history[-1]["frame"]
            check(
                frame["positions"] == (71 + i,)
                and frame["axes"] == ((15 + i,) * 3,)
                and not frame["image_rows"]
                and image.position.item() == 71 + i
                and image.extra[0].tolist() == [[15 + i]] * 3,
                "stale graph coordinates",
            )
            records.append(
                {
                    "input": token,
                    "frame": frame,
                    "token": live.prediction,
                    "backend": t["backend"],
                    "submitted": t["submitted"],
                    "guard": t["graph_guard"],
                    "effects": t.get("effects", []),
                    "pages": db.describe(live.view),
                }
            )
            token = live.prediction
            replies.append(observation(d, scores))
        scores, failure = fail_and_recover(d, db.view("B"), token, gpu, evidence)
        if lowering:
            lowering_evidence.archive(plan, lowering, evidence)
        replies.append(observation(d, scores))
        for data in replies:
            pipe.send_bytes(data)
        cross = read_memory(route, device, memory, receive(pipe))
        db.close(db.view("B"))
        installs = sum(e[0] == "install" for e in db.events)
        check(
            installs == 1
            and not m.encoder.calls
            and db.free == 64
            and not db._busy
            and not db.reserved
            and not db._readers
            and not d.ledger
            and not db._current,
            "duplicate install, encode or leak",
        )
        for name, text in [
            ("decode", plan.bound.text),
            ("plan", plan.rules.text),
            ("graph", plan.recipe.text),
            ("storage", db.rules.text),
            ("step", d.engine.text),
        ]:
            (output / (name + ".mlir")).write_text(text)
        pipe.send_bytes(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "layout": db.layout[:2],
                    "initial_pages": initial_pages,
                    "installs": installs,
                    "errors": errors,
                    "guards": guards,
                    "failure": failure,
                    "cross": cross,
                    "steps": records,
                    "encodes": m.encoder.calls,
                    "calls": m.calls,
                    "free": db.free,
                    "static_cpu": not gpu,
                    "bound": plan.bound.digest,
                    "recipe": plan.recipe.digest,
                    "capture": None
                    if not gpu
                    else {k: v for k, v in plan.preparation.items() if not k.endswith("_ms")},
                },
                allow_nan=False,
            ).encode()
        )


def prefill(path, config, device):
    model = ChunkModel(*load(path, device), *load_vision(path, config, device))
    tokenizer, hf = load_reference(path, device)
    pil = Qwen2VLImageProcessorPil.from_dict(json.loads(config.read_text()))
    processor = Qwen3VLProcessor(pil, tokenizer, Qwen3VLVideoProcessor())
    red = scene(256, (255, 0, 0))
    blue = scene(256, (0, 0, 255))
    raw, inputs = prepare(processor, "A", ["A", red, "The main color is"])
    other, _ = prepare(processor, "B", ["A", blue, "The main color is"])
    check(raw.tokens == other.tokens and raw.images[0].span != other.images[0].span, "weak image control")
    branch = replace(raw, images=(replace(raw.images[0], owner="B"),))
    intent, alternate = [Intent.issue("B", x, ENDS, version=3) for x in (branch, other)]
    gold = capture(hf, inputs, device)
    limit = Cost(256, 131072, 71, 192, 512)
    p = Prefill(model, Budget(limit, 16), ImageRoute())
    db = p.store
    cold = replace(raw, images=(replace(raw.images[0], owner="cold"),))
    p.submit(db.open("cold"), cold)
    scores = p.tick()["cold"]
    compare(scores, gold["whole"].logits[0], "cold logits")
    compare_slots(db.snapshot(db.view("cold")), hf_slots(gold.pop("whole").past_key_values), "cold")
    db.close(db.view("cold"))
    seen, checks, saved = {}, [], {}
    trace = p.engine._trace

    def collect(site, args, result):
        trace(site, args, result)
        if site == "image_injection":
            seen.update(features=args[2], rows=args[1], embedding=result)
        if site == "image_positions":
            seen.update(axes=args[0], trig=result)

    p.engine._trace = collect
    p.submit(db.open("A"), raw, readouts=[k - 1 for k in ENDS])
    ref = ticket = feature = None
    for name, start, ends in [("A", 0, ENDS), ("B", 34, ENDS[3:])]:
        if name == "B":
            fork = db.open("B", checkpoint=ticket)
            db.forget(ticket)
            check(fork.length == 34 and fork.cursor.feature is feature, "missing feature pin")
            check(fork.cursor.next_axes == (2, 6, 2) and fork.cursor.remaining == (32, 64), "bad fork")
            compare_slots(db.snapshot(fork), saved[34][1], "branch checkpoint")
            p.resume(fork)
        lo = start
        for hi in ends:
            seen.clear()
            scores = p.tick(available=replace(limit, patches=0, feature_bytes=0, language_rows=hi - lo))[
                name
            ]
            v = db.view(name)
            actual = db.snapshot(v)
            if name == "A":
                hf.model.rope_deltas = None
                ref = hf(
                    inputs_embeds=gold["embedding"][:, lo:hi].contiguous(),
                    position_ids=gold["axes"][:, :, lo:hi].contiguous(),
                    past_key_values=None if ref is None else ref.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                saved[hi] = ref.logits[0].clone(), tuple(t.clone() for t in hf_slots(ref.past_key_values))
            expected, state = saved[hi]
            compare(scores, expected, "same-cut HF readout")
            compare_slots(actual, state, "same-cut HF state")
            check(
                v.length == hi
                and v.cursor.readouts[-1] == (hi - 1,)
                and p.engine.history[-1]["frame"]["positions"] == tuple(range(lo, hi)),
                "causal history",
            )
            compare(seen["axes"], gold["axes"][:, 0, lo:hi], "axes")
            for a, b in zip(seen["trig"], gold["trig"], strict=True):
                compare(a, b[lo:hi], "rotary values")
            compare(seen["embedding"], gold["embedding"][0, lo:hi], "fused rows")
            a, b = min(64, max(0, lo - 2)), min(64, max(0, hi - 2))
            compare(seen["features"], gold["feature"][a:b], "feature interval")
            check(seen["rows"].tolist() == [i + 2 - lo for i in range(a, b)], "feature destinations")
            expected_axes = (
                tuple(gold["axes"][:, 0, hi].tolist()) if hi < 71 else (hi + gold["delta"].item(),) * 3
            )
            check(
                v.cursor.next_axes == expected_axes and scores.argmax().item() == expected.argmax().item(),
                "wrong continuation",
            )
            checks.append(
                {
                    "name": name,
                    "end": hi,
                    "rotary": expected_axes,
                    "feature": [a, b],
                    "slots": len(actual),
                    "state": content_digest(actual),
                    "token": scores.argmax().item(),
                    "logits": difference(scores, expected),
                }
            )
            if hi == 34:
                ticket, feature = db.save(v), v.cursor.feature
                check(
                    v.cursor.remaining == (32, 64) and v.cursor.next_axes == (2, 6, 2), "partial checkpoint"
                )
            lo = hi
    check(p.rounds[1]["grants"][0][1] == "hit" and model.encoder.calls == 1, "expected projection hit")
    p.evict(feature)
    check(p.usage().feature_bytes == 0 and not p.waiting, "retained image bytes")
    return p, intent, alternate, checks, hf, ref, gold["delta"]


def compare_reply(data, p, ref, i, local=None):
    row, values = unpack(data)
    db = p.store
    v = db.view("A")
    slots = tuple(values.pop(str(j)).to(p.model.device) for j in range(48))
    compare_slots(slots, db.snapshot(v), "same-cut local eager")
    compare_slots(slots, hf_slots(ref.past_key_values), "same-cut HF")
    check(
        row
        == {
            "length": 71 + i,
            "next": 15 + i,
            "token": ref.logits.argmax().item(),
            "cuts": list(v.cursor.cuts),
            "epoch": 2,
            "version": 3 + i,
        }
        and v.length == ref.past_key_values.get_seq_length() == 71 + i,
        "target history",
    )
    if i:
        actual = values.pop("logits").to(p.model.device)
        compare(actual, ref.logits[0], "HF decode logits")
        compare(actual, local, "local eager logits")
        row["logits"] = difference(actual, ref.logits[0])
    check(not values, "unknown result field")
    return {**row, "slots": len(slots), "state": content_digest(slots)}


@torch.inference_mode()
def run(path, config, device, output, *, profile=False, replay=None, lowering=None):
    check(not profile or device == "cuda", "profiling requires CUDA")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    p, intent, alternate, checks, hf, ref, delta = prefill(path, config, device)
    db, route = p.store, p.store.route
    first, memory, payload = send_memory(device)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    # Keep the existing spawn ABI when a previous-version decode peer reads the packet.
    args = (path, config, device, output, intent, alternate, memory, child, profile)
    worker = context.Process(target=decode, args=args if lowering is None else (*args, lowering))
    worker.start()
    child.close()
    try:
        with parent:
            destination = receive(parent).decode()
            parent.send_bytes(db.instance.encode())
            sender = ImageSender(p, destination, intent)
            link = Link(parent, sender)
            old, values = db._current["B"]
            ack = route.move("B", sender, link)
            check(sender.retire(ack) == ack and not db.is_current(old) and not db._busy, "source cleanup")
            # B has a private complete tuple after the branch. Overwrite only those retired tensors.
            for t in values:
                t.zero_()
            db.synchronize()
            restored = compare_reply(link.exchange(b"RETIRED"), p, ref, 0)
            replies = [receive(parent) for _ in range(4)]
            target = json.loads(link.exchange(payload))
            check(target.pop("pid") != os.getpid(), "expected another process")
    finally:
        worker.join(30)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    check(worker.exitcode == 0, "decode worker failed")
    continuation = []
    for i, data in enumerate(replies, 1):
        token = ref.logits.argmax().item()
        p.submit(db.view("A"), Prompt((token,)))
        local = p.tick()["A"]
        hf.model.rope_deltas = delta.clone()
        observed = []
        hook = hf.model.language_model.rotary_emb.register_forward_hook(
            lambda module, args, result, observed=observed: observed.append(args[1].clone())
        )
        try:
            ref = hf(
                input_ids=torch.tensor([[token]], device=device),
                use_cache=True,
                past_key_values=ref.past_key_values,
                logits_to_keep=1,
            )
        finally:
            hook.remove()
        check(observed[0].flatten().tolist() == [14 + i] * 3, "independent HF rotary positions")
        continuation.append({"input": token, **compare_reply(data, p, ref, i, local)})
    db.close(db.view("A"))
    check(p.usage() == Cost() and p.model.encoder.calls == 1, "re-encoding or source leak")
    (output / "handoff.mlir").write_text(route.text)
    report = {
        "device": device,
        "revision": REVISION,
        "processor": PROCESSOR,
        "processes": 2,
        "source": {
            "encodes": p.model.encoder.calls,
            "checks": checks,
            "rounds": p.rounds,
            "language_digest": db.base_digest,
            "vision_digest": db.vision_digest,
        },
        "transfer": {"bytes": link.size, "overwritten": True, "lost_ack": 1, "restored": restored},
        "target": target,
        "continuation": continuation,
        "cross_source": first,
    }
    (output / "bridge.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if replay:
        check(
            {f.name: f.read_bytes() for f in output.iterdir()}
            == {f.name: f.read_bytes() for f in replay.iterdir()},
            "replay changed",
        )
    print(
        device,
        "restored",
        restored,
        "next",
        [r["token"] for r in continuation],
        "submissions",
        [s["submitted"] for s in target["steps"]],
        "failure",
        target["failure"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--processor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--lowering", type=Path, help="Write stage IR and actual calls outside the wire archive")
    args = parser.parse_args()
    run(
        args.model, args.processor, args.device, args.output,
        profile=args.profile, replay=args.replay, lowering=args.lowering,
    )
