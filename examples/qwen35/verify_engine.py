# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "transformers==5.14.1", "tokenizers==0.22.2", "safetensors==0.8.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes"]
# ///
"""RFC 0008. Audit the actual packed step against independent batch-one and HF execution."""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import torch
from engine_ir import Engine, Work
from executor import Executor
from generate import device_info, encode
from hf_import import REVISION, load
from packed_model import PackedModel
from reference import PROMPTS, load_reference
from state_ir import stage_module
from verify import check
from verify_decode import same


def canonical(values):
    """Convert batch-one [1, heads, past, width] to the RFC 0006 ragged layout."""
    return tuple(t[0].transpose(0, 1) if i % 8 >= 6 else t for i, t in enumerate(values))


def hf_slots(past):
    values = []
    for i, layer in enumerate(past.layers):
        if i % 4 == 3:
            values.extend((layer.keys, layer.values))
        else:
            values.extend((layer.conv_states[0], layer.recurrent_states[0]))
    return canonical(values)


def compare(a, b, where):
    check(a.shape == b.shape and a.dtype == b.dtype and a.device == b.device, f"{where} type mismatch")
    same(a, b, where)
    check(torch.isfinite(a).all().item(), f"{where} nonfinite")


def compare_slots(actual, expected, where):
    check(len(actual) == len(expected) == 48, "incomplete snapshot")
    for j, (a, b) in enumerate(zip(actual, expected, strict=True)):
        compare(a, b, f"{where} slot {j}")


def difference(a, b):
    e = (a.float() - b.float()).abs()
    return {"max_abs": e.max().item(), "different": e.count_nonzero().item()}


def audit_entry(record, lengths, readouts):
    check(record["ops"] == ["pack", "acquire", "invoke", "stage", "finish"], "missing engine op")
    check(record["calls"] == 1, "expected exactly one model call")
    sites = {name: (x, y) for name, x, y in record["sites"]}
    check(len(sites) == len(record["sites"]) == 101, "incomplete or duplicated model sites")
    t, r = sum(lengths), len(readouts)
    check(sites["embedding"] == ((t,), (t, 1024)), "wrong embedding frame")
    for i in range(24):
        mixer = "full_attention" if i % 4 == 3 else "linear_attention"
        for role in ("input_norm", mixer, "post_norm", "mlp"):
            check(sites[f"decoder.layers[{i}].{role}"] == ((t, 1024), (t, 1024)), f"split layer {i}")
    check(sites["readout"] == ((t, 1024), (r, 1024)), "bad gather shape")
    check(sites["tied_head"] == ((r, 1024), (r, 248320)), "bad head shape")
    check(len(record["updates"]) == 48, "incomplete updates")


class Audit:
    def __init__(self, path, device):
        self.device = device_info() if device == "cuda" else "cpu"
        c, w = load(path, device)
        self.model = PackedModel(c, w)
        self.engine = Engine(self.model)
        self.store = self.engine.store
        self.single = Executor(c, w)
        tok, self.hf = load_reference(path, device)
        self.a, self.b = [tuple(encode(tok, p, device)[0].tolist()) for p in PROMPTS[1:]]
        self.references = {}
        self.steps = []
        self.cross_cut = {}

    def reference(self, seq, ids, rows, logits):
        # Each oracle has its own history and only sees committed input chunks for this sequence.
        cache, past = self.references.get(seq, (None, None))
        x = torch.tensor([ids], device=self.model.device)
        last, cache = self.single.extend(x, cache)
        hf = self.hf(input_ids=x, past_key_values=past, use_cache=True, logits_to_keep=0)
        past = hf.past_key_values
        self.references[seq] = cache, past
        compare(last, hf.logits[:, -1:], seq + " single/HF last")
        compare(logits, hf.logits[0, rows], seq + " packed/HF selected")
        view = self.store.view(seq)
        check(view.length == cache.length == past.get_seq_length(), f"{seq} wrong length")
        real = self.store.snapshot(view)
        compare_slots(real, canonical(cache.tensors), seq + " packed/single")
        compare_slots(real, hf_slots(past), seq + " packed/HF")
        tokens = logits.argmax(-1).tolist()
        check(tokens == hf.logits[0, rows].argmax(-1).tolist(), seq + " token mismatch")
        return {
            "rows": rows,
            "tokens": tokens,
            "slots": len(real),
            "length": view.length,
            "selected": difference(logits, hf.logits[0, rows]) if rows else None,
            "single_last": difference(last, hf.logits[:, -1:]),
        }

    def run(self, name, chunks, rows, *, cancel=None, fail=None):
        print("STEP", name, [len(ids) for _, ids in chunks], rows, flush=True)
        work = [Work(self.store.view(seq), ids) for seq, ids in chunks]
        originals = {x.view.seq: self.store.snapshot(x.view) for x in work if fail or x.view.seq == cancel}

        def decide(item, scores):
            v = item.view
            if v.seq == cancel:
                self.store.cancel(v)
                if fail != "stale decision":
                    return None
            if fail == "injected failure":
                raise ValueError(fail)
            if fail == "missing exact prefix":
                return v.length + 2
            return v.length + len(item.tokens)

        try:
            outputs = self.engine.step(work, rows, decide=decide)
        except ValueError as error:
            if fail is None or fail not in str(error):
                raise
            outputs = {}
            check(not self.engine.history[-1]["published"], "partial publication on error")
        else:
            check(fail is None, "expected failure was not raised")
        record = self.engine.history[-1]
        record.update(name=name, rejected=fail, checks={})
        self.steps.append(record)
        if not fail:
            audit_entry(record, [len(x.tokens) for x in work], rows)
        for x, (l, r) in zip(work, pairwise(record["frame"]["segments"]), strict=True):
            seq = x.view.seq
            view = self.store.view(seq)
            if fail or seq == cancel:
                check(
                    seq not in outputs and view.version == x.view.version and view.length == x.view.length,
                    "discarded sequence advanced",
                )
                check(view.epoch == x.view.epoch + int(seq == cancel), "wrong epoch")
                compare_slots(self.store.snapshot(view), originals[seq], seq + " discard")
                record["checks"][seq] = {"unchanged_slots": 48, "view": asdict(view)}
            else:
                check(
                    view.version == x.view.version + 1 and view.epoch == x.view.epoch, "wrong publication"
                )
                record["checks"][seq] = self.reference(
                    seq, x.tokens, [i - l for i in rows if l <= i < r], outputs[seq]
                )
        return outputs

    def seed(self, a, b):
        self.store.open(a)
        self.store.open(b)
        self.run(a + "-prefix", [(a, self.a[:8])], [])
        old = self.run(b + "-prefix", [(b, self.b[:32])], [31])
        return (old[b][0].argmax().item(),)

    def exercise(self):
        self.store.open("full")
        full = self.run("prefill", [("full", self.a[:11])], [10])["full"]
        before = self.store.snapshot(self.store.view("full"))
        fixed = (full[0].argmax().item(),)
        nxt = self.run("decode", [("full", fixed)], [0])["full"]
        self.run("decode-again", [("full", (nxt[0].argmax().item(),))], [0])
        self.store.open("chunk")
        self.run("chunk-first", [("chunk", self.a[:8])], [])
        chunk = self.run("chunk-rest", [("chunk", self.a[8:11])], [2])["chunk"]
        after = self.store.snapshot(self.store.view("chunk"))
        continuation = self.run("chunk-next", [("chunk", fixed)], [0])["chunk"]
        self.cross_cut = {
            "logits": difference(full, chunk),
            "next": difference(nxt, continuation),
            "tokens": [full.argmax().item(), chunk.argmax().item()],
            "slots": {
                j: difference(x, y)
                for j, (x, y) in enumerate(zip(before, after, strict=True))
                if not torch.equal(x, y)
            },
        }
        self.store.open("new")
        self.store.open("old")
        seed = self.run("old-prefix", [("old", self.b[:32])], [31])
        mixed = self.run(
            "mixed-new", [("new", self.a[:5]), ("old", (seed["old"].argmax().item(),))], [4, 5]
        )
        self.run("mixed-new-next", [(k, (v.argmax().item(),)) for k, v in mixed.items()], [0, 1])

        for label, rows in [
            ("mixed", [2, 3]),
            ("reorder", [3, 0]),
            ("repeat", [3, 2, 2, 0]),
            ("empty", []),
            ("cancel", [2, 3]),
        ]:
            a, b = label + "-A", label + "-B"
            token = self.seed(a, b)
            work = [(a, self.a[8:11]), (b, token)]
            if label == "reorder":
                work.reverse()
            out = self.run(label, work, rows, cancel=b if label == "cancel" else None)
            if label == "mixed":
                expected = out[a], out[b]
            if label == "reorder":
                compare(out[a], expected[0], "reordered A")
                compare(out[b], expected[1], "reordered B")
            if label == "repeat":
                compare(out[a][0], out[a][1], "repeated row")
            # B resumes from 32 after cancellation. Use the same next input on the other paths.
            self.run(
                label + "-next",
                [(a, self.a[11:12]), (b, token if label == "cancel" else self.b[33:34])],
                [0, 1],
            )
        token = self.seed("X", "Y")
        work = [("X", self.a[8:11]), ("Y", token)]
        self.run("failure", work, [2, 3], fail="injected failure")
        self.run("stale", work, [2, 3], cancel="Y", fail="stale decision")
        self.run("trial-four", [("X", self.a[8:12])], [3], fail="missing exact prefix")
        self.run("replay-two", [("X", self.a[8:10])], [1])
        self.run("resume", [("X", self.a[12:13]), ("Y", token)], [0, 1])

    def export(self, path):
        check(
            len(self.steps) == self.model.calls and all(s["calls"] == 1 for s in self.steps), "entry count"
        )
        check(
            all(s["model"] == self.model.digest and s["engine"] == self.engine.digest for s in self.steps),
            "model or step changed",
        )
        path.mkdir(parents=True, exist_ok=False)
        for name, text in [
            ("model", self.model.text),
            ("engine", self.engine.text),
            ("state", stage_module(self.model.c)),
        ]:
            (path / (name + ".mlir")).write_text(text)
        check(
            hashlib.sha256((path / "model.mlir").read_bytes()).hexdigest() == self.model.digest,
            "model digest",
        )
        summary = {
            "revision": REVISION,
            "device": self.device,
            "model": self.model.digest,
            "engine": self.engine.digest,
            "calls": self.model.calls,
            "cross_cut": self.cross_cut,
        }
        (path / "results.json").write_text(json.dumps({**summary, "steps": self.steps}) + "\n")
        print(json.dumps(summary))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit = Audit(args.model, args.device)
    audit.exercise()
    audit.export(args.output)


if __name__ == "__main__":
    main()
