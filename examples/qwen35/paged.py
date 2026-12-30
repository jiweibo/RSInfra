"""RFC 0009. Physical paged K/V with explicit gather/scatter and private GDN replacements."""

from dataclasses import dataclass, replace
from itertools import pairwise

import resources
import torch
from iree.compiler import ir, passmanager
from packed_model import require
from rules import LIMIT, MLIR, Rules
from state_boundary import Pin
from state_ir import Batch, Store, View

TRANSFER = "(memref<?xindex>, index, index, memref<?xbf16>, memref<?xbf16>) -> ()"
STORAGE = {
    "page_rows": ("storage.layout@1", "() -> index"),
    "reserve": ("storage.reserve@1", "(index, index) -> (index, index)"),
    "scatter": ("storage.scatter@1", TRANSFER),
    "gather": ("storage.gather@1", TRANSFER),
}


def storage(layout):
    """Specialize the existing scatter/gather program, including its page address calculation."""
    rows, order = layout
    with ir.Context():
        module = ir.Module.parse((MLIR / "storage.mlir").read_text())
        fn = ir.SymbolTable(module.operation)["page_rows"]
        fn.attributes["rsi.bank_order"] = ir.StringAttr.get(order)
        constant, _ = fn.entry_block.operations
        constant.attributes["value"] = ir.IntegerAttr.get(ir.IndexType.get(), rows)
        module.operation.verify()
        return str(module)


PASSES = "builtin.module(inline,canonicalize,cse)"


def lower_storage(module, rows, order):
    # Arbitrary rules can contain a trapping *unused* expression. Restrict DCE to
    # the known arithmetic and one checked copy in each transfer of this template.
    if str(module) != storage((rows, order)):
        return "checked-interpreter"
    passes = passmanager.PassManager.parse(PASSES)
    passes.enable_verifier(True)
    passes.run(module.operation)
    return PASSES


@dataclass(frozen=True)
class Page:
    number: int
    generation: int


@dataclass(frozen=True)
class Image:
    table: tuple[Page, ...]
    fixed: tuple


class PagedStore(Store):
    """One page number addresses all declared K/V banks. Storage is fixed at binding."""

    image_cursor = False

    def __init__(self, model, pages, *, text=None):
        require(
            (model.contract == "qwen35.image_extend@1") == self.image_cursor,
            "image cursor requires a compatible store",
        )
        super().__init__(model)
        self.rules = Rules("storage.mlir", STORAGE, text=text, transform=lower_storage)
        self.page_rows = self.rules.page_rows()
        self.bank_order = self.rules.bank_order
        self.kv = tuple(i for i, slot in enumerate(model.schema) if slot.mode == "append")
        require(self.kv and all(model.schema[i].dtype == "bf16" for i in self.kv), "BF16 KV required")
        if self.bank_order == "vk":
            self.kv = tuple(i ^ 1 for i in self.kv)
        self.width = model.c.num_key_value_heads * model.c.head_dim
        self.layout = (self.page_rows, self.bank_order, self.width, self.kv)
        require(
            type(pages) is int and 0 < pages <= LIMIT // (self.page_rows * self.width * 2 * len(self.kv)),
            "pool capacity",
        )
        self.pool = torch.empty(
            (len(self.kv), pages, self.page_rows, self.width), dtype=torch.bfloat16, device=model.device
        )
        self._pool = (self.pool, self.pool.data_ptr())
        self._writers = {}
        self._pages = [None] * pages
        self.refs = [0] * pages
        self.generation = [0] * pages
        self.events = []
        self._pins = {}
        self._epochs = {}
        self.on_invalidate = None

    def validate_layout(self):
        require(
            self.layout == (self.page_rows, self.bank_order, self.width, self.kv)
            and self.page_rows == self.rules.page_rows()
            and self.bank_order == self.rules.bank_order
            and self.pool.shape == (len(self.kv), len(self.refs), self.page_rows, self.width)
            and self.pool.dtype == torch.bfloat16
            and self.pool.device == self.model.device
            and self.pool.is_contiguous(),
            "storage layout mismatch",
        )

    @property
    def free(self):
        return self.refs.count(0)

    def cost(self, length, rows):
        require(
            type(rows) is int
            and rows > 0
            and 0 <= length < length + rows <= self.model.c.max_position_embeddings,
            "capacity",
        )
        self.validate_layout()
        tail, count = self.rules.reserve(length, rows)
        require(
            tail == length % self.page_rows
            and count == (tail + rows + self.page_rows - 1) // self.page_rows,
            "incompatible page rule",
        )
        return count

    def _alloc(self, count, *, interval=None):
        require(not self._poisoned and count <= self.free, "insufficient pages")
        pages = []
        for _ in range(count):
            n = self.refs.index(0)
            self.generation[n] += 1
            self.refs[n] = 1
            self._pages[n] = Page(n, self.generation[n])
            pages.append(self._pages[n])
        issued = tuple(pages)
        if interval is not None:
            # The exact tuple, not a list of page numbers, carries a one-shot reservation.
            self._writers[id(issued)] = (issued, interval)
        return issued

    def _validate(self, page):
        n = page.number
        require(
            0 <= n < len(self.refs)
            and self.refs[n] > 0
            and self._pages[n] is page
            and page.generation == self.generation[n],
            "stale physical page",
        )
        return n

    def _ref(self, table, delta):
        if delta < 0:
            self._writers.pop(id(table), None)
        for page in table:
            self.refs[self._validate(page)] += delta

    def describe(self, view):
        image = super()._values(view)
        return [(self._validate(p), p.generation) for p in image.table]

    def pin(self, view, *, checkpoint=None):
        image = super()._values(view)
        require(self._complete_image(image, view.length), "incomplete prefix")
        token = Pin(checkpoint)
        self._ref(image.table, 1)
        self._pins[token] = (image, view.length)
        return token

    def covers(self, token, length):
        """Validate the pinned allocation and actual replacement tensors before a hit."""
        if token not in self._pins:
            return False
        image, size = self._pins[token]
        return size == length and self._complete_image(image, length)

    def _check_pool(self):
        self.validate_layout()
        require(
            not self._poisoned and self.pool is self._pool[0] and self.pool.data_ptr() == self._pool[1],
            "unavailable or rebound pool",
        )

    def _complete_image(self, image, length):
        # A cache hit or local restore may publish without issuing a gather first.
        self._check_pool()
        if len(image.fixed) != len(self.model.schema):
            return False
        rows = (length + self.page_rows - 1) // self.page_rows
        if len(image.table) != rows or len({self._validate(p) for p in image.table}) != rows:
            return False
        for i, (value, expected) in enumerate(zip(image.fixed, self._empty, strict=True)):
            if i in self.kv:
                if value is not None:
                    return False
            elif not (
                isinstance(value, torch.Tensor)
                and value.shape == expected.shape
                and value.dtype == expected.dtype
                and value.device == expected.device
            ):
                return False
        return self.complete(length)

    def _restore(self, view, pin):
        # The Session checked the requested inputs and the effective parameter binding.
        self._check_view(view)
        require(not view.length and not view.version and view.seq not in self._busy, "busy restore target")
        require(pin in self._pins and pin.checkpoint is not None, "unknown checkpoint")
        image, length = self._pins[pin]
        require(self.covers(pin, length), "incomplete checkpoint")
        restored = replace(view, version=1, length=length)
        self._ref(image.table, 1)
        self._current[view.seq] = (restored, image)
        return restored

    def unpin(self, token):
        require(token in self._pins, "stale reader")
        self.synchronize()
        image, _ = self._pins.pop(token)
        self._ref(image.table, -1)

    def open(self, seq, *, branch=None, pin=None):
        require(
            type(seq) is str and seq and seq not in self._current and not self._poisoned, "invalid sequence"
        )
        require(pin is None or branch is None, "ambiguous prefix")
        if pin is not None:
            require(pin in self._pins, "stale reader")
            image, length = self._pins[pin]
            require(self.covers(pin, length), "incomplete prefix")
        elif branch is not None:
            image, length = super()._values(branch), branch.length
            require(self._complete_image(image, length), "incomplete branch")
        else:
            image, length = Image((), self._empty), 0
        self._ref(image.table, 1)
        view = View(seq, epoch=self._epochs.get(seq, 1), length=length)
        self._current[seq] = (view, image)
        return view

    def close(self, view):
        image = super()._values(view)
        require(view.seq not in self._busy, "in-flight owner")
        self.synchronize()
        self._ref(image.table, -1)
        del self._current[view.seq]
        self._epochs[view.seq] = view.epoch + 1
        if self.on_invalidate is not None:
            self.on_invalidate(view, None)

    def cancel(self, view):
        # Store.cancel would materialize a contiguous snapshot through _values.
        image = super()._values(view)
        new = View(view.seq, view.epoch + 1, view.version, view.length)
        self._current[view.seq] = (new, image)
        if self.on_invalidate is not None:
            self.on_invalidate(view, new)
        return new

    def _protected(self):
        yield self.pool
        yield from self.model.weights
        for _, image in self._current.values():
            yield from (v for v in image.fixed if v is not None)
        for image, _ in self._pins.values():
            yield from (v for v in image.fixed if v is not None)

    def _transfer(self, table, start, end, values, *, private=None):
        self._check_pool()
        require(0 <= start <= end <= len(table) * self.page_rows, "outside page table")
        ids = tuple(self._validate(p) for p in table)
        require(len(set(ids)) == len(ids), "aliased physical pages")
        write = private is not None
        if write:
            grant = self._writers.get(id(private))
            require(
                grant is not None
                and grant[0] is private
                and grant[1] == (start, end)
                and start % self.page_rows == 0
                and table[start // self.page_rows :] == private
                and len(table) == (end + self.page_rows - 1) // self.page_rows
                and all(self.refs[p.number] == 1 for p in private),
                "no exclusive write lease",
            )
            for i, page in enumerate(private):
                rows = min(self.page_rows, end - start - i * self.page_rows)
                resources.permit(
                    "private",
                    page.generation,
                    self.generation[page.number],
                    0,
                    rows,
                    self.page_rows,
                    write=True,
                    exclusive=True,
                )
            del self._writers[id(private)]
        elif end > start:
            # Gather destinations are fresh even when distinct storage objects wrap the same bytes.
            resources.fresh((values[i] for i in self.kv), self._protected(), "illegal gather alias")
        for bank, index in enumerate(self.kv):
            pool = self.pool[bank].view(-1)
            for pos in range(start, end):
                row = values[index][pos].view(-1)
                require(row.numel() == self.width and row.dtype == torch.bfloat16, "KV row ABI")
                (self.rules.scatter if write else self.rules.gather)(ids, pos, self.width, pool, row)

    def _values(self, view):
        image = super()._values(view)
        values = list(image.fixed)
        for i in self.kv:
            values[i] = self._empty[i].new_empty((view.length, *self._empty[i].shape[1:]))
        self._transfer(image.table, 0, view.length, values)
        return tuple(values)

    def acquire(self, views, frame):
        return PagedBatch(self, tuple(views), frame)


class PagedBatch(Batch):
    """Allocation and committed reads use the same immutable base until resolve."""

    def __enter__(self):
        super().__enter__()
        self.private = {}
        try:
            for view, (l, r) in zip(self.views, pairwise(self.frame.segments), strict=True):
                first = view.length - view.length % self.store.page_rows
                self.private[view] = self.store._alloc(
                    self.store.cost(view.length, r - l), interval=(first, view.length + r - l)
                )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _prepare(self, pending):
        handles = super()._prepare(pending)
        st = self.store
        for handle in handles:
            view, end, values = self._deltas[handle]
            base = Store._values(st, view)
            whole = view.length // st.page_rows
            private = self.private[view]
            table = base.table[:whole] + private
            # Copy the committed portion of a partial tail too. No in-place published writes.
            st._transfer(table, whole * st.page_rows, end, values, private=private)
            fixed = tuple(None if i in st.kv else t for i, t in enumerate(values))
            self._deltas[handle] = view, end, Image(table, fixed)
            st.events.append(("stage", view.seq, view.length, end, [p.number for p in private]))
        return handles

    def validate(self, view, delta, keep_until):
        super().validate(view, delta, keep_until)
        if keep_until is not None:
            st = self.store
            previous = Store._values(st, view)
            table = self._deltas[delta][2].table
            private = self.private[view]
            require(
                st._complete_image(self._deltas[delta][2], keep_until)
                and table == previous.table[: view.length // st.page_rows] + private
                and id(private) not in st._writers
                and all(st.refs[st._validate(p)] == 1 for p in private),
                "unconfirmed private pages",
            )
            for page in previous.table:
                st._validate(page)

    def finish(self, view, delta, keep_until):
        st = self.store
        if keep_until is not None:
            previous = Store._values(st, view)
        updated = super().finish(view, delta, keep_until)
        if updated:
            # Whole pages retain their original reference. The old partial tail loses one owner.
            del self.private[view]
            st._ref(previous.table[view.length // st.page_rows :], -1)
        st.events.append(("commit" if updated else "discard", view.seq, keep_until))
        return updated

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.store._poisoned:
            return
        for pages in self.private.values():
            self.store._ref(pages, -1)
        self.private.clear()
