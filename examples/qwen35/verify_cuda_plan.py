# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0020. Measure real packed Engine steps with publication and compare every state slot."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch
from cuda_plan import CudaPlan, Image, Launch, elapsed
from engine_ir import Engine, Work
from generate import device_info
from hf_import import REVISION, load
from lora import TARGET, AdapterStore, fixture
from packed_model import PackedModel
from plan import Plan
from reference import load_reference
from transfer import storage
from verify import check
from verify_engine import compare, compare_slots, difference, hf_slots
from verify_lora import direct, expect_error

PROMPT = (248045, 846, 198)
PREFIXES = {"A": PROMPT, "B": (248045, 846, 199)}


def install(db, version):
    return db.install("red", version, TARGET, 2, 1.0, *fixture(db.model.c, 17, 2))


def one(plan, name, ids, **kwargs):
    view = plan.store.view(name)
    return plan.step([Work(view, ids)], [len(ids) - 1], **kwargs)[name]


def snapshot(plan, name):
    return plan.store.snapshot(plan.store.view(name))


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def check_replay(plan):
    trace = plan.traces[-1]
    check(
        trace["backend"] == "cuda-graph"
        and trace["submitted"] == 7
        and trace["contexts"] == 6
        and trace["published"]
        and trace["calls"] == 1
        and trace["effects"][-2:] == ["record", "wait"],
        "missing physical replay",
    )
    check(plan.fence is None and plan.active is None, "unfenced replay")
    check(not plan.engine.history[-1]["sites"], "unexpected eager invocation")


def benchmark(plans, token, device, repeat):
    # Identical parent and one token for every measured publication. Branch creation, correctness
    # checks and release stay outside the synchronized wall-clock interval.
    pairs = []
    for i in range(-4, repeat):
        times, results = {}, {}
        for key in (0, 1) if i % 2 == 0 else (1, 0):
            plan = plans[key]
            db = plan.store
            view = db.view("A")
            work = [Work(db.open("bench", branch=view, adapter=db.adapter(view)), (token,))]
            synchronize(device)
            start = perf_counter_ns()
            scores = plan.step(work, [0])["bench"]
            synchronize(device)
            times[key] = elapsed(start)
            if key:
                check_replay(plan)
            results[key] = scores, snapshot(plan, "bench")
            db.close(db.view("bench"))
        compare(results[0][0], results[1][0], "timed logits")
        compare_slots(results[0][1], results[1][1], "timed publication")
        pairs.append([times[0], times[1]])
    columns = list(zip(*pairs[4:], strict=True))
    centers = list(map(median, columns))
    mad = [median(abs(x - m) for x in col) for m, col in zip(centers, columns, strict=True)]
    return {
        "unit": "ms",
        "columns": ["eager", "graph"],
        "first": pairs[0],
        "warm": pairs[1:4],
        "pairs": pairs[4:],
        "median": centers,
        "mad": mad,
    }


def hf_oracle(path, device, plan):
    """Rebuild the two prefixes in an independent model after the benchmark has finished."""
    _, model = load_reference(path, device)
    up = model.model.language_model.layers[0].mlp.up_proj.weight
    up.copy_(direct(up, *fixture(plan.model.c, 17, 2), 1.0))
    caches = {}

    def check_step(name, ids, actual=None):
        result = model(
            input_ids=torch.tensor([ids], device=device),
            past_key_values=caches.get(name),
            use_cache=True,
            logits_to_keep=1,
        )
        caches[name] = result.past_key_values
        reference = hf_slots(caches[name])
        compare_slots(snapshot(plan, name), reference, name + " HF state")
        if actual is not None:
            compare(actual, result.logits[0], name + " HF logits")
            return {"logits": difference(actual, result.logits[0]), "slots": len(reference)}

    for name, prompt in PREFIXES.items():
        check_step(name, prompt)
    return check_step


def exercise(plans, device, oracle=None):
    test = plans[1]
    db = test.store
    token = 220
    steps = []
    if device == "cpu":
        # Exercise the exact static tensor path even without a CUDA device. No graphs or events.
        static = Image(test, db.view("A"))
        static.allocate()
        static.warm()
        table = static.rows.data_ptr()
    for name, ids in [("A", (token,)), ("A", (220,)), ("B", (369,)), ("A", (16,))]:
        if device == "cpu":
            view = db.view(name)
            old = snapshot(test, name)
            static.stage(view, torch.tensor(ids), torch.tensor([view.length]), old)
            logits, *writes = static.forward(static.pool)
            combined = tuple(
                torch.cat((x, y)) if i in db.kv else y
                for i, (x, y) in enumerate(zip(old, writes, strict=True))
            )
            check(static.rows.data_ptr() == table, "table moved")
        actual, expected = one(test, name, ids), one(plans[0], name, ids)
        compare(actual, expected, name + " logits")
        compare_slots(snapshot(test, name), snapshot(plans[0], name), name + " publication")
        trace = test.traces[-1]
        if device == "cpu":
            compare(logits, expected, "static logits")
            compare_slots(combined, snapshot(plans[0], name), "static updates")
            check(trace["submitted"] == 0 and trace["backend"] == "torch-eager", "false capture")
            trace["static_checked"] = True
        else:
            check_replay(test)
            check(
                test.image.rows[0].item() == trace["pages"][0][0] * db.page_rows, "stale page indirection"
            )
        steps.append(
            {
                "input": ids,
                "token": actual.argmax().item(),
                "length": db.view(name).length,
                "seq": name,
                "slots": 48,
                "trace": trace,
            }
        )
        if oracle is not None:
            steps[-1]["hf"] = oracle(name, ids, actual)
    if device == "cuda":
        check(steps[0]["trace"]["pages"][0][0] != steps[2]["trace"]["pages"][0][0], "same physical page")
    check([s["token"] for s in steps[:2]] == [220, 16], "stream baseline changed")
    return steps


def negative(plans, generation):
    control, test = plans
    db = test.store
    guards = {}

    def fallback(reason, *, name="A", ids=(7,), **kwargs):
        start = test.model.calls
        actual = one(test, name, ids, **kwargs)
        row = test.traces[-1]
        check(
            row["graph_guard"] == reason
            and row["backend"] == "torch-eager"
            and row["submitted"] == 0
            and test.model.calls == start + 1,
            "wrong fallback " + reason,
        )
        reference = one(control, name, ids)
        compare(actual, reference, reason)
        compare_slots(snapshot(test, name), snapshot(control, name), reason)
        guards[reason] = guards.get(reason, 0) + 1

    fallback("shape-or-capacity", ids=(2, 3))
    fallback("not-captured", generation=generation + 1)
    with patch.object(test.image, "rows", test.image.rows.clone()):
        fallback("address-changed")
    # Relocate the live pool with all bytes intact. Retain it after the write.
    db.pool = db.pool.clone()
    fallback("address-changed")
    test.release()
    test.prepare(db.view("A"))
    two = []
    for p in plans:
        handle = install(p.store, 2)
        p.store.open("new", adapter=handle)
        one(p, "new", PROMPT)
        two.append(handle)
    fallback("adapter-version", name="new")
    for p, handle in zip(plans, two, strict=True):
        p.store.close(p.store.view("new"))
        p.store.release(handle)
    other = AdapterStore(test.model, 8, text=storage((2, "vk")))
    layout = CudaPlan(Engine(test.model, store=other))
    other.open("X")
    one(layout, "X", PROMPT)
    one(layout, "X", (3,))
    check(layout.traces[-1]["graph_guard"] == "graph-layout", "layout fallback")
    other.close(other.view("X"))
    guards["layout"] = True
    view = db.view("A")
    calls = test.model.calls
    with patch.dict(test.registry.items, {}, clear=True):
        guards["registry"] = expect_error(lambda: one(test, "A", (7,)), "stale plan")
    db.cancel(view)
    guards["writer"] = expect_error(lambda: test.step([Work(view, (7,))], [0]), "stale")
    check(test.model.calls == calls, "unauthorized launch")
    committed = db.view("A")
    previous, free = snapshot(test, "A"), db.free
    with patch.object(Launch, "context", side_effect=ValueError("after first launch")):
        guards["failure"] = expect_error(lambda: one(test, "A", (7,)), "after first launch")
    trace = test.traces[-1]
    check(
        test.model.calls == calls + 1
        and trace["submitted"] == 1
        and trace["abort"]
        and not test.image.ready
        and db.view("A") is committed
        and free == db.free
        and not db._busy,
        "retried or published",
    )
    compare_slots(snapshot(test, "A"), previous, "failed step")
    guards["partial"] = trace
    return guards


def profile(plan):
    counts = []
    # One warm replay outside the Nsight Systems range, then exactly two measured steps.
    one(plan, "A", (220,))
    check_replay(plan)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for token in (220, 16):
            with torch.cuda.nvtx.range("rsi.plan.submit"):
                one(plan, "A", (token,))
                check_replay(plan)
                counts.append(plan.traces[-1]["submitted"])
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    return counts


@torch.inference_mode()
def run(path, device, output, repeat, trace_only, *, hf=False):
    output.mkdir(parents=True, exist_ok=False)
    model = PackedModel(*load(path, device), lora=True)
    control, test = (AdapterStore(model, 16) for _ in range(2))
    plans = (Plan(Engine(model, store=control)), CudaPlan(Engine(model, store=test)))
    handles = []
    for plan in plans:
        handle = install(plan.store, 1)
        handles.append(handle)
        for name, prompt in PREFIXES.items():
            plan.store.open(name, adapter=handle)
            scores = one(plan, name, prompt)
            if name == "A":
                check(scores.argmax().item() == 220, "wrong prompt")
    graph = plans[1]
    before = snapshot(graph, "A")
    generation = graph.prepare(test.view("A"))
    compare_slots(before, snapshot(graph, "A"), "capture must be private")
    report = {
        "device": device_info() if device == "cuda" else "cpu",
        "revision": REVISION,
        "model": model.digest,
        "plan": graph.rules.digest,
        "recipe": graph.recipe.digest,
        "adapter": handles[1].digest,
        "preparation": graph.preparation,
    }
    print("prepare", graph.preparation, flush=True)
    if trace_only:
        report["profiled_launches"] = profile(graph)
    else:
        if device == "cuda":
            report["timing"] = benchmark(plans, 220, device, repeat)
            print("timing", report["timing"], flush=True)
        report["steps"] = exercise(plans, device, hf_oracle(path, device, graph) if hf else None)
        print("steps", [s["token"] for s in report["steps"]], flush=True)
        if device == "cuda":
            report["guards"] = negative(plans, generation)
    graph.release()
    for plan, handle in zip(plans, handles, strict=True):
        for name in ("A", "B"):
            plan.store.close(plan.store.view(name))
        plan.store.release(handle)
        check(plan.store.free == 16 and not plan.store._busy, "leaked pages")
    (output / "cuda-plan.mlir").write_text(graph.recipe.text)
    (output / "plan.mlir").write_text(graph.rules.text)
    (output / "cuda-plan.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace-only", action="store_true")
    mode.add_argument(
        "--hf", action="store_true", help="Also check both histories against Transformers after timing"
    )
    args = parser.parse_args()
    check(
        args.repeat >= 4 and args.repeat % 2 == 0 and (not args.trace_only or args.device == "cuda"),
        "need even repeat >= 4 and CUDA for profiling",
    )
    torch.set_num_threads(4)
    run(args.model, args.device, args.output, args.repeat, args.trace_only, hf=args.hf)
