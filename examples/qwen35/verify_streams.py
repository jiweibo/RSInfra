# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0017. Observe the streams at actual page copies and model invocation."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from engine_ir import Engine, Work
from generate import device_info
from hf_import import REVISION, load
from lora import TARGET, AdapterStore, fixture
from packed_model import PackedModel
from plan import Plan
from prefix_spec import Session
from streams import streamed
from verify import check
from verify_engine import compare, compare_slots, difference


def observed_step(session, ids):
    db, model, engine = session.store, session.model, session.engine
    runner = engine._run
    gpu = model.device.type == "cuda"
    streams = runner.streams
    if gpu:
        check(len({s.cuda_stream for s in streams.values()}) == 2, "expected distinct CUDA streams")
    seen, waits = [], []
    transfer, extend = db._transfer, model.extend

    def observe(site, lane):
        if gpu:
            check(torch.cuda.current_stream(model.device) == streams[lane], "wrong device stream")
        seen.append(site)

    def copy(table, start, end, values, *, private=None):
        if end > start:
            observe("gather" if private is None else "scatter", "s0")
        return transfer(table, start, end, values, private=private)

    def invoke(*args, **kwargs):
        observe("extend", "s1")
        return extend(*args, **kwargs)

    def wait(stream, event):
        for previous in runner.active.events:
            if previous.handle is event:
                check(stream != streams[previous.stream], "unexpected same-stream wait")
                waits.append(previous.producer)
        return wait_event(stream, event)

    with ExitStack() as scope:
        scope.enter_context(patch.object(db, "_transfer", copy))
        scope.enter_context(patch.object(model, "extend", invoke))
        if gpu:
            wait_event = torch.cuda.Stream.wait_event
            scope.enter_context(patch.object(torch.cuda.Stream, "wait_event", wait))
        scores = session.step([Work(db.view("A"), ids)], [len(ids) - 1])["A"]
    row = engine.history[-1]
    check(row["ops"] == ["pack", "acquire", "invoke", "stage", "await", "finish"], "bad host order")
    plan = session.plan.traces[-1]
    check(plan["submission"] == row["generation"] and list(plan["dependencies"]) == row["dependencies"], "plan")
    check(row["calls"] == 1 and len(row["sites"]) == 101 and len(row["updates"]) == 48, "bad dispatch")
    check(not gpu or waits == ["acquire", "invoke"], "missing physical event wait")
    check(seen[-2:] == ["extend", "scatter"], "missing invocation or write")
    return scores, {
        "observed": seen,
        "cuda_waits": waits,
        "edges": row["dependencies"],
        "generation": row["generation"],
        "calls": row["calls"],
        "sites": len(row["sites"]),
    }


@torch.inference_mode()
def run(path, device, output):
    model = PackedModel(*load(path, device), lora=True)
    output.mkdir(parents=True, exist_ok=False)
    control, test = AdapterStore(model, 8), AdapterStore(model, 8)
    sync = Session(Plan(Engine(model, store=control)))
    trial = Session(Plan(streamed(model, test)))
    handles = []
    for s in (sync, trial):
        h = s.store.install("red", 1, TARGET, 2, 1.0, *fixture(model.c, 17, 2))
        s.open("A", adapter=h)
        handles.append(h)
    check(handles[0].digest == handles[1].digest, "different adapters")
    ids = (248045, 846, 198)
    steps = []
    for i in range(3):
        expected = sync.step([Work(control.view("A"), ids)], [len(ids) - 1])["A"]
        actual, record = observed_step(trial, ids)
        compare(actual, expected, "synchronous logits")
        compare_slots(test.snapshot(test.view("A")), control.snapshot(control.view("A")), "stream state")
        token = actual.argmax().item()
        check(token == expected.argmax().item() and (not i or "gather" in record["observed"]), "readout")
        record.update(token=token, length=test.view("A").length, slots=48, logits=difference(actual, expected))
        steps.append(record)
        ids = (token,)
    for db, h in zip((control, test), handles, strict=True):
        db.close(db.view("A"))
        db.release(h)
        check(db.free == 8 and not db._busy, "stream resource leak")
    evidence = {
        "revision": REVISION,
        "device": device_info() if device == "cuda" else "cpu",
        "mode": "cuda-events" if device == "cuda" else "host-protocol",
        "model": model.digest,
        "adapter": handles[0].digest,
        "engine": trial.engine.digest,
        "steps": steps,
    }
    (output / "streams.mlir").write_text(trial.engine.text)
    (output / "streams.json").write_text(json.dumps(evidence) + "\n")
    print(evidence["mode"], [r["token"] for r in steps], [r["cuda_waits"] for r in steps], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.device, args.output)
