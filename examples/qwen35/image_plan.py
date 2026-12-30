"""RFC 0028. Destination-only single-row lowering of the actual image @extend."""

from dataclasses import replace

import model_ir
import torch
from cuda_plan import CudaPlan
from engine_ir import Engine
from image_model import ImageEngine, ImageFrame, ImageModel, ImageWork
from iree.compiler import ir
from media_transfer import Head, ImageRoute, identity
from packed_binding import SEGMENTED
from packed_model import PackedEntry, require, validate_tokens
from paged import PagedBatch, PagedStore
from rules import MLIR
from transfer import Placement, content_digest


class DecodeModel(ImageModel):
    def extend(self, frame, states, *, trace=None, execute=None, parameters=()):
        require(
            type(frame) is ImageFrame
            and len(frame.tokens) == 1
            and not frame.rows
            and not parameters
            and execute is not None,
            "expected bound image continuation",
        )
        # ImageModel.extra_inputs still checks the cursor and supplies axes and two empty tensors.
        return PackedEntry.extend(self, frame, states, trace=trace, execute=execute)


class DecodeBatch(PagedBatch):
    def advance(self, view, end):
        # Called only by finish, after synchronization, decision and live-view checks.
        (cursor,) = self.frame.cursors
        new = replace(super().advance(view, end), cursor=cursor)
        owner = self.store.owner
        require(owner.prediction is not None, "missing decode prediction")
        owner.ledger[view.seq] = Head(new, owner.prediction)
        return new


class DecodeStore(Placement, PagedStore):
    image_cursor = True

    def __init__(self, model, pages, route, owner):
        require(type(model) is DecodeModel and type(route) is ImageRoute, "wrong image placement")
        super().__init__(model, pages, route, "decode")
        self.owner = owner
        self._readers, self._owners = {}, {}  # RFC 0018 reservations. Only base parameters here.
        self.vision_digest = content_digest(model.encoder.weights)

    def open(self, *args, **kwargs):
        raise ValueError("only install may open a decode view")

    def adapter(self, view):
        self._check_view(view)
        require(self._owners[view.seq] is None, "unexpected image adapter")
        return None

    def authorized(self, view):
        self._check_view(view)
        item = self.arrivals.get(view.seq)
        return bool(
            item
            and item.published
            and item.claimed
            and view.epoch == item.history.view.epoch + 1
            and self.owner.current(view.seq).view is view
            and self.adapter(view) is item.adapter
            and identity(self.owner, item.binding["executors"][0]) == item.binding
        )

    def check_input(self, view, tokens):
        require(self.authorized(view), "missing claim or stale owner")
        validate_tokens(self.model.c, tokens)
        require(tokens == (self.owner.current(view.seq).prediction,), "wrong pending input")
        length, pos, keep = self.owner.coordinates(view)
        require((view.length, view.cursor.next_position, keep) == (length, pos, 0), "wrong image cursor")

    def check_inputs(self, view, ids, positions, axes, rows, features):
        # Validate the real bound arguments outside capture, before the first replay.
        self.check_input(view, tuple(ids.tolist()))
        require(
            all(
                t.device == self.model.device and t.dtype == torch.long
                for t in (ids, positions, axes, rows)
            )
            and positions.tolist() == [view.length]
            and axes.tolist() == [[view.cursor.next_position]] * 3
            and rows.shape == (0,)
            and features.shape == (0, self.model.c.hidden_size)
            and features.dtype == torch.bfloat16
            and features.device == self.model.device,
            "invalid static image inputs",
        )

    def acquire(self, views, frame):
        (view,) = views
        (work,) = frame.items
        require(work is self.owner.active and work.view is view, "foreign decode lease")
        self.check_input(view, work.tokens)
        frame.check(self.model)
        return DecodeBatch(self, (view,), frame)

    def cancel(self, view):
        self._check_view(view)
        new = replace(view, epoch=view.epoch + 1)
        self._current[view.seq] = new, self._current[view.seq][1]
        self.owner.ledger.pop(view.seq, None)
        return new  # Terminal: neither a delayed ACK nor the old claim can open another writer.

    def close(self, view):
        super().close(view)
        self.owner.ledger.pop(view.seq, None)
        del self._owners[view.seq]


class DecodeEngine(Engine):
    frame_type = ImageEngine.frame_type
    _pack = ImageEngine._pack


def specialize(layout, capacity):
    """Edit only binding attributes and the guard limit on private copies of RFCs 0011 and 0020."""
    require(type(capacity) is int and 1 <= capacity <= 128, "invalid image graph capacity")
    with ir.Context(), ir.Location.unknown():
        plan = ir.Module.parse((MLIR / "plan.mlir").read_text())
        table = ir.SymbolTable(plan.operation)
        (dispatch,) = [op for op in table["plan"].entry_block.operations if "rsi.bind" in op.attributes]
        for key, value in [
            ("impl", SEGMENTED),
            ("symbol", "segment_mlp"),
            ("operator", "qwen35.packed.segment_mlp@1"),
        ]:
            dispatch.attributes["rsi." + key] = ir.StringAttr.get(value)
        (limit,) = [
            op
            for op in table["guard"].entry_block.operations
            if op.operation.name == "arith.constant" and op.attributes["value"].value == 64
        ]
        limit.attributes["value"] = ir.IntegerAttr.get(ir.IndexType.get(), capacity)
        recipe = ir.Module.parse((MLIR / "cuda-plan.mlir").read_text())
        attrs = ir.SymbolTable(recipe.operation)["prepare"].attributes
        attrs["rsi.model"] = ir.StringAttr.get(model_ir.IMAGE_ENTRY)
        attrs["rsi.bank_order"] = ir.StringAttr.get(layout[1])
        for key, value in [("capacity", capacity), ("page_rows", layout[0])]:
            attrs["rsi." + key] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
        plan.operation.verify()
        recipe.operation.verify()
        return str(plan), str(recipe)


class ImagePlan(CudaPlan):
    image_cursor = True

    def __init__(self, engine, capacity):
        require(type(engine) is DecodeEngine and type(engine.store) is DecodeStore, "image decode only")
        text, recipe = specialize(engine.store.layout, capacity)
        super().__init__(engine, text=text, recipe=recipe)

    def supports_placement(self, view):
        return self.store.authorized(view)

    def admit(self, work, readouts, generation):
        require(len(work) == 1 and readouts == (0,), "single image continuation only")
        item = work[0]
        self.store.check_input(item.view, item.tokens)
        return super().admit(work, readouts, generation)


class Decode:
    """Single host owner. Plan binding is local. Capture requires an installed, claimed view."""

    def __init__(self, model, route, intent, *, pages=64, capacity=128):
        self.model = model
        self.expected, self.extent = intent.validate(model, route)
        self.ledger = {}
        self.active = self.prediction = None
        self.store = DecodeStore(model, pages, route, self)
        self.engine = DecodeEngine(model, store=self.store)
        self.plan = ImagePlan(self.engine, capacity)

    def current(self, seq):
        h = self.ledger.get(seq)
        require(h is not None and self.store.is_current(h.view), "stale decode history")
        return h

    def coordinates(self, view):
        return self.store.route.resume(self.extent, view.length - self.expected.length)

    def step(self, view, token, *, generation=None, decide=None):
        require(self.active is None, "busy image decoder")
        self.active = ImageWork(view, (token,))

        def resolve(item, scores):
            require(item is self.active and torch.isfinite(scores).all().item(), "invalid decode result")
            self.prediction = scores.argmax().item()
            keep = view.length + 1 if decide is None else decide(item, scores)
            if keep is not None:
                self.store.check_input(view, item.tokens)
            return keep

        try:
            return self.plan.step((self.active,), (0,), generation=generation, decide=resolve)
        finally:
            self.active = self.prediction = None
