# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0007. Typed staging projection and a synchronous, single-owner state store."""

import argparse
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from pathlib import Path

import model_ir
import resources
import state_boundary as boundary
import torch
from packed_model import check_slots, require, slot_specs


def stage_module(c, *, generic=False):
    """Use generic ODS syntax for the Python binder. Preserve legacy checkpoint ABIs."""
    args, body, results, types = ["%segments: tensor<?xi32>"], [], [], []
    schema = model_ir.schema(c)
    for i in range(len(c.layer_types)):
        group = f"layer{i}"
        names = [f"%x{i}", f"%y{i}", f"%v{i}", f"%w{i}"]
        slots = schema[2 * i : 2 * i + 2]
        pair = [slot.type(True) for slot in slots]
        roles = [slot.role for slot in slots]
        for name, ty, role in zip(names[:2], pair, roles, strict=True):
            args.append(f'{name}: {ty} {{rsi.state = "{group}.{role}"}}')
        view, lease, delta = [f'!rsi.{t}<"{group}">' for t in ("view", "lease", "delta")]
        args.extend([f"{names[2]}: {view}", f"{names[3]}: {lease}"])
        mode = slots[0].mode
        require(mode == slots[1].mode, "inconsistent state pair")
        operands = ", ".join(["%segments", *names])
        signature = ", ".join(["tensor<?xi32>", *pair, view, lease])
        if generic:
            body.append(
                f'    %d{i} = "rsi.stage_pair"({operands}) {{update = #rsi.update<"{mode}">}}'
                f" : ({signature}) -> {delta}"
            )
        else:
            body.append(
                f'    %d{i} = rsi.stage_pair({operands}) #rsi.update<"{mode}"> as ({signature}) -> {delta}'
            )
        results.append(f"%d{i}")
        types.append(delta)
    result_types = ", ".join(types)
    contract = 'rsi.contract = "qwen35.stage@1"'
    if generic and c.kv_dtype != "f32":
        require(c.kv_dtype == "bf16", "packed stage requires BF16 KV")
        contract = f'rsi.contract = "state.packed@1", rsi.layers = {len(types)} : i64'
    elif c.kv_dtype == "f32":
        require(all(s.mode == "append" for s in schema), "expected KV-only projection")
        contract = (
            f'rsi.contract = "state.kv@1", rsi.layers = {len(types)} : i64, '
            f'rsi.heads = {c.num_key_value_heads} : i64, rsi.width = {c.head_dim} : i64'
        )
    return (
        "module {\n  func.func @stage(\n      "
        + ",\n      ".join(args)
        + f') -> ({result_types}) attributes {{{contract}}} {{\n'
        + "\n".join(body)
        + f"\n    return {', '.join(results)} : {result_types}\n  }}\n}}\n"
    )


@dataclass(frozen=True, eq=False)
class View:
    seq: str
    epoch: int = 1
    version: int = 0
    length: int = 0


class Store:
    """One host owner and one stream. Committed tensors never escape through the public API."""

    def __init__(self, model):
        self.model = model
        self._issuer = model
        self.slots = boundary.names(model)
        # Only the plain contiguous Store opens text directly. Paged Session and
        # image stores already retain their own committed histories.
        self._text = {}
        self._current = {}
        self._busy = set()
        self._poisoned = False
        self._empty = tuple(
            torch.zeros(shape, dtype=dtype, device=model.device) for shape, dtype in slot_specs(model.c, 1, 0)
        )

    def open(self, seq, *, branch=None):
        require(type(seq) is str and seq and seq not in self._current, "duplicate or empty sequence")
        values = self._values(branch) if branch is not None else self._empty
        prefix = boundary.Boundary(self._text_identity(), (), (), (0,))
        if branch is not None and branch.length:
            prefix = self.checkpoint(branch)
        view = View(seq, length=branch.length if branch is not None else 0)
        self._text[seq] = prefix
        self._current[seq] = (view, values)
        return view

    def _text_identity(self):
        return (
            self.model.digest,
            self.model.generation,
            self.model.contract,
            torch.get_float32_matmul_precision(),
        )

    def checkpoint(self, view):
        """Inspect a committed dense checkpoint. Only the actual view can authorize a branch."""
        values = self._values(view)
        require(view.seq in self._text, "not a dense text checkpoint")
        check_slots(self.model.c, self.model.device, values, 1, view.length)
        saved = self._text[view.seq]
        expected = replace(saved, identity=self._text_identity(), position=(view.length,))
        saved.check(self.slots, view.length, expected=expected, ready=not self._poisoned)
        return saved

    def complete(self, end):
        exact, _, _ = boundary.resolve(
            self.slots,
            boundary.terminal(self.slots, end),
            0,
            end,
            same=self.slots == boundary.names(self.model),
            ready=not self._poisoned,
            readout=True,
        )
        return exact

    def view(self, seq):
        return self._current[seq][0]

    def is_current(self, view):
        # A closed or reopened sequence no longer owns this queue entry.
        current = self._current.get(view.seq) if isinstance(view, View) else None
        return current is not None and current[0] is view

    def _check_view(self, view):
        require(self.model is self._issuer, "foreign state issuer")
        self.model.check_identity()
        require(not self._poisoned, "device completion failed")
        require(self.is_current(view), "stale or foreign snapshot")
        if view.seq in self._text:
            require(self._text[view.seq].identity == self._text_identity(), "stale text binding")
        live = self.view(view.seq)
        resources.permit("state", view.epoch, live.epoch, 0, view.length, live.length)

    def _values(self, view):
        self._check_view(view)
        return self._current[view.seq][1]

    def snapshot(self, view):
        return tuple(v.clone() for v in self._values(view))

    def cancel(self, view):
        # Invalidate the attempt. The owner may explicitly resume the old prefix under a new epoch.
        contents = self._values(view)
        new = replace(view, epoch=view.epoch + 1)
        self._current[view.seq] = (new, contents)
        return new

    def synchronize(self):
        require(not self._poisoned, "device completion failed")
        if self.model.device.type == "cuda":
            try:
                torch.cuda.current_stream(self.model.device).synchronize()
            except BaseException:
                self._poisoned = True
                raise

    def acquire(self, views, frame):
        return Batch(self, tuple(views), frame)


def storage_ids(tensors):
    return [t.untyped_storage().data_ptr() for t in tensors if t.numel()]


class Batch:
    """Owns a single invocation from reservation through per-sequence resolution."""

    def __init__(self, store, views, frame):
        self.store, self.views, self.frame = store, views, frame
        self._active = self._used = False
        self._pending = None
        self._deltas = {}
        self._text = {}
        self._ready = False
        self.workspace = self.lowered_stage = None

    def __enter__(self):
        require(not self._active and not self._used, "consumed reservation")
        self.frame.validate(self.store.model.c)
        self._names = {v.seq for v in self.views}
        require(
            len(self._names) == len(self.views) and self._names.isdisjoint(self.store._busy),
            "duplicate or overlapping writer",
        )
        for view in self.views:
            self.store._check_view(view)
        require(
            tuple(accumulate((v.length for v in self.views), initial=0)) == self.frame.past_splits,
            "frame does not match committed lengths",
        )
        try:
            self._bases = tuple(self.store._values(v) for v in self.views)
        except BaseException:
            # __exit__ will not run if a gather fails while entering the context.
            self.store.synchronize()
            raise
        self.store._busy.update(self._names)
        self._active = True
        return self

    def __exit__(self, *exc):
        # A failed launch may still have enqueued work. Retain its references through the fence.
        try:
            if not self.store._poisoned:
                self.store.synchronize()
        finally:
            if self.store._poisoned:
                self.store._retained = self
        if self.store._poisoned:
            return
        self._deltas.clear()
        self._text.clear()
        self._pending = self._bases = self._inputs = self._parameters = None
        self._active, self._used = False, True
        self.store._busy.difference_update(self._names)

    def _join(self, phase, values):
        # Only paged batches get scratch. A contiguous Store retains its output tensors.
        if self.workspace is not None:
            buffer = self.workspace(phase, values)
            if buffer is not None:
                return torch.cat(values, 0, out=buffer)
        return torch.cat(values, 0)

    def extend(self, *, trace=None, execute=None):
        require(self._active and not self._used, "missing or consumed lease")
        for view in self.views:
            self.store._check_view(view)
        self._used = True
        # cat always creates private input storage, including for a single sequence.
        self._inputs = tuple(self._join("input", values) for values in zip(*self._bases, strict=True))
        self._parameters = ()
        options = {} if execute is None else {"execute": execute}
        if self.store.model.lora:
            require(hasattr(self.store, "parameters"), "missing adapter store")
            self._parameters = options["parameters"] = self.store.parameters(self.views)
            self.store.check_parameters(self.views, *options["parameters"])
        scores, self._pending = self.store.model.extend(self.frame, self._inputs, trace=trace, **options)
        return scores, self._pending

    def stage(self, pending):
        handles = self._prepare(pending)
        self.store.synchronize()
        self._ready = True
        return handles

    def _private_values(self, i, pending):
        segments = self.frame.segments
        lo, hi = segments[i : i + 2]
        values = []

        def emit(mode, ranges, *updates):
            require(ranges is segments, "foreign segments")
            for new in updates:
                j = len(values)
                require(
                    j < len(pending) and pending[j] is new and self.store.model.schema[j].mode == mode,
                    "misrouted private update",
                )
                if mode == "append":
                    values.append(self._join("staging", (self._bases[i][j], new[lo:hi])))
                else:
                    values.append(new[i : i + 1].clone())

        if self.lowered_stage is None:
            # Standalone Engine / contiguous reference.
            for slot, new in zip(self.store.model.schema, pending, strict=True):
                emit(slot.mode, segments, new)
        else:
            result = self.lowered_stage(emit, segments, *pending)
            require(result is emit and len(values) == len(pending), "incomplete private writes")
        return tuple(values)

    def _prepare(self, pending):
        # The streamed entry records its last device event after *all* private copies.
        require(
            self._active and pending is not None and pending is self._pending, "foreign or consumed result"
        )
        self._pending = None
        model = self.store.model
        check_slots(model.c, model.device, pending, len(self.views), len(self.frame.tokens))
        reads = (
            self._inputs + model.weights + self._parameters + tuple(t for base in self._bases for t in base)
        )
        if hasattr(self.store, "pool"):
            reads += (self.store.pool,)
        resources.fresh(pending, reads)
        deltas = []
        for i, (view, (l, r)) in enumerate(zip(self.views, pairwise(self.frame.segments), strict=True)):
            self.store._check_view(view)
            resources.permit(
                "private",
                view.epoch,
                self.store.view(view.seq).epoch,
                view.length,
                view.length + r - l,
                model.c.max_position_embeddings,
                write=True,
                exclusive=view.seq in self.store._busy,
            )
            values = self._private_values(i, pending)
            end = view.length + r - l
            if view.seq in self.store._text:
                base = self.store._text[view.seq]
                self._text[view] = replace(
                    base,
                    tokens=base.tokens + self.frame.tokens[l:r],
                    cuts=base.cuts + (r - l,),
                    position=(end,),
                )
            check_slots(model.c, model.device, values, 1, end)
            deltas.append((object(), (view, end, tuple(values))))
        self._deltas = dict(deltas)
        return tuple(self._deltas)

    def recovery(self, view, delta, target, *, readout, replay=False):
        require(self._active and delta in self._deltas, "unknown or consumed delta")
        owner, end, _ = self._deltas[delta]
        require(owner is view, "cross-sequence delta")
        # _prepare checked every declared tensor before issuing this particular delta.
        schema = self.store.slots
        return boundary.resolve(
            schema,
            boundary.terminal(schema, end),
            view.length,
            target,
            same=self.store.is_current(view) and schema == boundary.names(self.store.model),
            ready=self._ready and not self.store._poisoned,
            readout=readout,
            replay=replay,
        )

    def validate(self, view, delta, keep_until):
        require(self._active and delta in self._deltas, "unknown or consumed delta")
        require(self._ready, "unconfirmed device completion")
        owner, end, _ = self._deltas[delta]
        require(owner is view, "cross-sequence delta")
        if keep_until is None:
            return
        self.store._check_view(view)
        require(type(keep_until) is int and view.length < keep_until <= end, "outside lease")
        exact, _, _ = self.recovery(view, delta, keep_until, readout=True)
        require(exact and keep_until == end, "missing GDN checkpoint, discard and replay accepted inputs")

    def finish(self, view, delta, keep_until):
        self.validate(view, delta, keep_until)
        _, end, values = self._deltas.pop(delta)
        if keep_until is None:
            return None
        updated = self.advance(view, end)
        if view in self._text:
            self.store._text[view.seq] = self._text[view]
        self.store._current[view.seq] = (updated, values)
        return updated

    def advance(self, view, end):
        return replace(view, version=view.version + 1, length=end)


if __name__ == "__main__":
    from hf_import import config
    from test_import import fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(stage_module(config(fixture())))
