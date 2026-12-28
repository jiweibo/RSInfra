"""RFC 0009. Physical paged K/V with explicit gather/scatter and private GDN replacements."""

from dataclasses import dataclass
from itertools import pairwise

import torch
from packed_model import require
from rules import LIMIT, Rules
from state_ir import Batch, Store, View

PAGE = 4
TRANSFER = "(memref<?xindex>, index, index, memref<?xbf16>, memref<?xbf16>) -> ()"
STORAGE = {
    "reserve": ("storage.reserve@1", "(index, index) -> (index, index)"),
    "scatter": ("storage.scatter@1", TRANSFER),
    "gather": ("storage.gather@1", TRANSFER),
}


@dataclass(frozen=True)
class Page:
    number: int
    generation: int


@dataclass(frozen=True)
class Image:
    table: tuple[Page, ...]
    fixed: tuple


class PagedStore(Store):
    """One page number addresses a bundle of all 12 K/V rows. Storage is fixed at binding."""

    def __init__(self, model, pages, *, text=None):
        super().__init__(model)
        self.rules = Rules("storage.mlir", STORAGE, text=text)
        self.width = model.c.num_key_value_heads * model.c.head_dim
        self.kv = tuple(
            i for i in range(len(self._empty)) if model.c.layer_types[i // 2] == "full_attention"
        )
        require(
            type(pages) is int and 0 < pages <= LIMIT // (PAGE * self.width * 2 * len(self.kv)),
            "pool capacity",
        )
        self.pool = torch.empty(
            (len(self.kv), pages, PAGE, self.width), dtype=torch.bfloat16, device=model.device
        )
        self.refs = [0] * pages
        self.generation = [0] * pages
        self.events = []
        self._pins = {}
        self._epochs = {}
        self.on_invalidate = None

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
        tail, count = self.rules.reserve(length, rows)
        require(
            tail == length % PAGE and count == (tail + rows + PAGE - 1) // PAGE, "incompatible page rule"
        )
        return count

    def _alloc(self, count):
        require(not self._poisoned and count <= self.free, "insufficient pages")
        pages = []
        for _ in range(count):
            n = self.refs.index(0)
            self.generation[n] += 1
            self.refs[n] = 1
            pages.append(Page(n, self.generation[n]))
        return tuple(pages)

    def _validate(self, page):
        n = page.number
        require(
            0 <= n < len(self.refs) and self.refs[n] > 0 and page.generation == self.generation[n],
            "stale physical page",
        )
        return n

    def _ref(self, table, delta):
        for page in table:
            self.refs[self._validate(page)] += delta

    def describe(self, view):
        image = super()._values(view)
        return [(self._validate(p), p.generation) for p in image.table]

    def pin(self, view):
        image = super()._values(view)
        token = object()
        self._ref(image.table, 1)
        self._pins[token] = (image, view.length)
        return token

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
        elif branch is not None:
            image, length = super()._values(branch), branch.length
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

    def _transfer(self, table, start, end, values, *, private=None):
        require(0 <= start <= end <= len(table) * PAGE, "outside page table")
        ids = tuple(self._validate(p) for p in table)
        require(len(set(ids)) == len(ids), "aliased physical pages")
        write = private is not None
        if write:
            for page in table[start // PAGE : (end + PAGE - 1) // PAGE]:
                require(page in private and self.refs[page.number] == 1, "no exclusive write lease")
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
                self.private[view] = self.store._alloc(self.store.cost(view.length, r - l))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def stage(self, pending):
        handles = super().stage(pending)
        st = self.store
        for handle in handles:
            view, end, values = self._deltas[handle]
            base = Store._values(st, view)
            whole = view.length // PAGE
            private = self.private[view]
            table = base.table[:whole] + private
            # Copy the committed portion of a partial tail too. No in-place published writes.
            st._transfer(table, whole * PAGE, end, values, private=private)
            fixed = tuple(None if i in st.kv else t for i, t in enumerate(values))
            self._deltas[handle] = view, end, Image(table, fixed)
            st.events.append(("stage", view.seq, view.length, end, [p.number for p in private]))
        st.synchronize()
        return handles

    def finish(self, view, delta, keep_until):
        st = self.store
        if keep_until is not None:
            previous = Store._values(st, view)
        updated = super().finish(view, delta, keep_until)
        if updated:
            # Whole pages retain their original reference. The old partial tail loses one owner.
            del self.private[view]
            st._ref(previous.table[view.length // PAGE :], -1)
        st.events.append(("commit" if updated else "discard", view.seq, keep_until))
        return updated

    def __exit__(self, *exc):
        super().__exit__(*exc)
        for pages in self.private.values():
            self.store._ref(pages, -1)
        self.private.clear()
