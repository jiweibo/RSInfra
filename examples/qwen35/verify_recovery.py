# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0031. Compare an accepted cut, local checkpoint install and continuation to HF."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from engine_ir import Engine, Work
from hf_import import REVISION
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from state_boundary import policy
from verify import check
from verify_engine import Audit, compare, compare_slots


@torch.inference_mode()
def run(path, device, output):
    torch.set_num_threads(4)
    audit = Audit(path, device)
    model = audit.model
    db = audit.store = PagedStore(model, 16)
    session = Session(Plan(Engine(model, store=db)))
    base = session.open("A")
    prompt = audit.a[:8]
    logits = session.step([Work(base, prompt)], [7])["A"]
    checks = [audit.reference("A", prompt, [7], logits)]
    h = session.current("A")
    before = db.snapshot(h.view)
    cache, past = audit.references["A"]
    ids = [h.prediction]
    for _ in range(2):
        prediction, cache = audit.single.extend(torch.tensor([[ids[-1]]], device=device), cache)
        ids.append(prediction.argmax().item())
    draft = (*ids[:2], (ids[2] + 1) % model.c.vocab_size, 42)
    for allow in (False, True):
        trial = session.trial("A", draft, can_replay=allow)
        check(trial.tick() == ("replay" if allow else "rejected") and trial.accepted == 2, "wrong decision")
        check(session.current("A") is h and trial.next_input is None, "premature publication")
        compare_slots(db.snapshot(h.view), before, "discard")
    probe = audit.hf(
        input_ids=torch.tensor([draft], device=device), past_key_values=deepcopy(past), use_cache=True
    )
    compare(trial.scores, probe.logits[0], "trial rows")
    check(trial.tick() == "complete", "missing replay")
    checks.append(audit.reference("A", draft[:2], [1], trial.scores))
    parent = session.current("A")
    check(
        parent.cuts == (8, 2)
        and parent.view.version == h.view.version + 1
        and parent.prediction == trial.next_input,
        "wrong replay receipt",
    )
    saved = db.snapshot(parent.view)
    pin = session.remember("A")
    empty = session.open("R")
    restored = session.restore(empty, pin, parent.tokens, parent.cuts)
    refs = db.refs.copy()
    check(
        session.restore(empty, pin, parent.tokens, parent.cuts) is restored and db.refs == refs,
        "duplicate recovery",
    )
    check(restored.view.version == 1 and restored.prediction == parent.prediction, "wrong restore")
    session.clear()
    compare_slots(db.snapshot(restored.view), saved, "installed checkpoint")
    audit.references["R"] = audit.references["A"]
    token = (restored.prediction,)
    actual = session.step([Work(restored.view, token)], [0])["R"]
    checks.append(audit.reference("R", token, [0], actual))
    compare_slots(db.snapshot(parent.view), saved, "parent after continuation")
    check(session.engine.history[-1]["frame"]["positions"] == (10,), "wrong next position")
    db.close(parent.view)
    db.close(db.view("R"))
    check(db.free == 16 and not db._pins and not db._writers, "retained pages")
    result = {
        "revision": REVISION,
        "device": device,
        "rule": policy().digest,
        "draft": draft,
        "accepted": trial.accepted,
        "cuts": parent.cuts,
        "next": trial.next_input,
        "restore_version": restored.view.version,
        "checks": checks,
        "free_pages": db.free,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "recovery.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.device, args.output)
