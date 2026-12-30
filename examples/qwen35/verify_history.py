# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""One cold row, two different histories, then growth and reordering in one text graph bucket."""

import argparse
import json
from pathlib import Path

import torch
from cuda_plan import CudaPlan, Image
from engine_ir import Engine, Work
from executor import Executor
from hf_import import load
from packed_model import PackedModel
from paged import PagedStore
from reference import load_reference
from verify import check
from verify_engine import canonical, compare, compare_slots, difference, hf_slots


@torch.inference_mode()
def run(path, device, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = load(path, device)
    legacy = Executor(*model)
    m = PackedModel(*model)
    db = PagedStore(m, 16)
    p = CudaPlan(Engine(m, store=db))
    _, hf = load_reference(path, device)
    history, baseline, records = {}, {}, []
    for seq in "ABC":
        db.open(seq)
    cold = db.view("C")
    try:
        p.prepare(cold)
    except ValueError as exc:
        check("history" in str(exc), "wrong empty-prefix diagnostic")
    else:
        raise AssertionError("accepted an empty decode prefix")
    check(p.admit([Work(cold, (32,))], (0,), None) == "shape-or-capacity", "empty replay")

    def step(groups, image=None):
        work = [Work(db.view(name), ids) for name, ids in groups]
        rows, end = [], 0
        for item in work:
            end += len(item.tokens)
            rows.append(end - 1)
        if image and device == "cpu":
            (item,) = work
            v = item.view
            before = db.snapshot(v)
            image.stage(v, torch.tensor(item.tokens), torch.tensor([v.length]), before)
            static, *delta = image.forward(image.pool)
            slots = tuple(
                torch.cat((x, y)) if j in db.kv else y
                for j, (x, y) in enumerate(zip(before, delta, strict=True))
            )
        scores = p.step(work, rows)
        trace, frame = p.traces[-1], p.engine.history[-1]["frame"]
        check(
            trace["calls"] == 1 and trace["submitted"] == (7 if image and device == "cuda" else 0),
            "wrong backend",
        )
        if image:
            check(image.valid == work[0].view.length + 1, "stale effective length")
            check(image.position.item() == work[0].view.length and image is (p.image or image), "stale row")
        result = {
            "past": frame["past_splits"],
            "backend": trace["backend"],
            "guard": trace["graph_guard"],
            "submitted": trace["submitted"],
            "steps": [],
        }
        for name, ids in groups:
            x = torch.tensor([ids], device=device)
            ref = hf(input_ids=x, past_key_values=history.get(name), use_cache=True, logits_to_keep=1)
            history[name] = ref.past_key_values
            old, baseline[name] = legacy.extend(x, baseline.get(name))
            state = db.snapshot(db.view(name))
            compare(old[0], ref.logits[0], "batch-one text")
            compare_slots(canonical(baseline[name].tensors), hf_slots(history[name]), "batch-one state")
            compare(scores[name], ref.logits[0], "packed text")
            compare_slots(state, hf_slots(history[name]), "packed text state")
            if image and device == "cpu":
                compare(static, scores[name], "static text logits")
                compare_slots(slots, state, "static text updates")
            result["steps"].append(
                {
                    "owner": name,
                    "input": ids,
                    "length": db.view(name).length,
                    "token": scores[name].argmax().item(),
                    "slots": len(state),
                    "logits": difference(scores[name], ref.logits[0]),
                }
            )
        print(result, flush=True)
        records.append(result)

    step([("A", (32, 13))])
    step([("B", (17, 19, 22))])
    step([("A", (32,)), ("C", (32,)), ("B", (32,))])
    check(records[-1]["past"] == (0, 2, 2, 5), "missing cold middle segment")
    p.prepare(db.view("A"))
    image = p.image
    if device == "cpu":
        image = Image(p, db.view("A"))
        image.allocate()
        image.warm()
    check(image is not None, "missing static plan")
    for name in "ACBACAA":
        step([(name, (32,))], image)
    p.release()
    for name in "ABC":
        db.close(db.view(name))
    check(db.free == 16, "leaked text pages")
    (output / "history.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.device, args.output)
