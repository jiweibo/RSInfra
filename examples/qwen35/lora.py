"""RFC 0016. In-memory adapter resources for one versioned packed parameter site."""

import hashlib
import math
from dataclasses import dataclass
from itertools import pairwise

import model_ir
import resources
import torch
from hf_import import specs
from packed_model import require
from paged import PagedStore
from torch.nn import functional as F

TARGET = model_ir.UP_WEIGHT
NUMERIC = "fp32-merge-bf16-linear@1"


@dataclass(frozen=True, eq=False)
class Adapter:
    name: str
    version: int
    target: str
    rank: int
    scale: float
    digest: str


def fixture(c, seed, rank):
    """Synthetic signs, not trained. CPU generator and dyadic factors for exact outer-product checks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def signs(rows, cols):
        return (2 * torch.randint(0, 2, (rows, cols), generator=gen) - 1).float() / 8

    return signs(rank, c.hidden_size), signs(c.intermediate_size, rank)


def check_inputs(indices, weights, batch, c, device):
    require(
        indices.device.type == "cpu" and indices.shape == (batch,) and indices.dtype == torch.int32,
        "expected one i32 index per segment",
    )
    require(
        weights.ndim == 3
        and weights.shape[1:] == (c.intermediate_size, c.hidden_size)
        and weights.device == device
        and weights.dtype == torch.bfloat16
        and weights.is_contiguous(),
        "wrong effective weight table",
    )
    require(all(0 <= i <= len(weights) for i in indices.tolist()), "invalid adapter index")


def project(x, weight):
    """Called once for each effective segment, including the base weight for selector zero."""
    return F.linear(x, weight)


def lora_mlp(x, gate, up, down, segments, indices, weights):
    projected = []
    for (left, right), index in zip(pairwise(segments.tolist()), indices.tolist(), strict=True):
        require(0 <= index <= len(weights), "invalid adapter index")
        weight = up if index == 0 else weights[index - 1]
        projected.append(project(x[left:right], weight))
    return F.linear(F.silu(F.linear(x, gate)) * torch.cat(projected, dim=0), down)


class AdapterStore(PagedStore):
    """Pin an immutable adapter version for each live sequence and each cached snapshot."""

    def __init__(self, model, pages, **options):
        require(model.lora, "requires packed parameter ABI")
        super().__init__(model, pages, **options)
        self._versions = {}
        self._table = {}
        self._owners = {}
        self._readers = {}
        self.bindings = []
        names = tuple(specs(model.c))
        self._base = model.weights[names.index(TARGET)]

    def install(self, name, version, target, rank, scale, a, b):
        self.model.check_identity()
        require(
            type(name) is str and name and type(version) is int and version > self._versions.get(name, 0),
            "expected a new adapter version",
        )
        require(type(target) is str and target == TARGET, "unsupported adapter target")
        require(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), "expected tensor factors")
        out, hidden = self._base.shape
        require(
            type(rank) is int
            and 1 <= rank <= min(out, hidden, 64)
            and a.shape == (rank, hidden)
            and b.shape == (out, rank),
            "invalid adapter rank or shape",
        )
        require(
            type(scale) is float and math.isfinite(scale) and 0 < abs(scale) <= 2**16,
            "invalid adapter scale",
        )
        require(
            all(
                t.device.type == "cpu"
                and t.dtype == torch.float32
                and t.is_contiguous()
                and torch.isfinite(t).all().item()
                for t in (a, b)
            ),
            "invalid adapter factor",
        )
        # The model and loader own the weights. External factor mutation cannot change the snapshot.
        with torch.inference_mode(False), torch.no_grad():
            a, b = a.detach().clone(), b.detach().clone()
            content = hashlib.sha256(
                repr(
                    (self.model.digest, self.model.generation, name, version, target, rank, scale, NUMERIC)
                ).encode()
            )
            for tensor in (a, b):
                content.update(tensor.numpy().tobytes())
            product = b.to(self.model.device) @ a.to(self.model.device)
            merged = (self._base.float() + product * scale).bfloat16().contiguous()
            require(
                torch.isfinite(merged).all().item() and not torch.equal(merged, self._base),
                "empty or nonfinite update",
            )
            content.update(self._base.detach().view(torch.uint8).cpu().numpy().tobytes())
            content.update(merged.view(torch.uint8).cpu().numpy().tobytes())
        handle = Adapter(name, version, target, rank, scale, content.hexdigest())
        self._table[handle] = (merged, merged._version, merged.data_ptr(), version)
        self._versions[name] = version
        return handle

    def _protected(self):
        yield from super()._protected()
        yield from (entry[0] for entry in self._table.values())

    def resolve(self, handle):
        """Return a diagnostic copy. No mutable table entry escapes through this method."""
        return self._weight(handle).clone()

    def _weight(self, handle):
        self.model.check_identity()
        if handle is None:
            return self._base
        require(type(handle) is Adapter and handle in self._table, "stale or foreign adapter")
        weight, version, address, issued = self._table[handle]
        # A still-pinned revision can outlive the newest version of the same name.
        resources.permit("adapter", handle.version, issued, 0, weight.nbytes, self._base.nbytes)
        require(weight._version == version and weight.data_ptr() == address, "effective weight changed")
        return weight

    def release(self, handle):
        require(handle is not None, "cannot release base weights")
        self._weight(handle)
        require(
            handle not in self._owners.values() and handle not in self._readers.values(),
            "adapter still pinned",
        )
        self.synchronize()
        del self._table[handle]

    def open(self, seq, *, branch=None, pin=None, adapter=None):
        self._weight(adapter)
        if branch is not None:
            require(self.adapter(branch) is adapter, "incompatible branch weights")
        if pin is not None:
            require(pin in self._readers and self._readers[pin] is adapter, "incompatible prefix weights")
        view = super().open(seq, branch=branch, pin=pin)
        self._owners[seq] = adapter
        return view

    def adapter(self, view):
        require(view.seq in self._owners and self.view(view.seq) is view, "stale adapter view")
        handle = self._owners[view.seq]
        self._weight(handle)
        return handle

    def _check_view(self, view):
        super()._check_view(view)
        self.adapter(view)

    def _restore(self, view, pin):
        require(
            pin in self._readers and self._readers[pin] is self.adapter(view), "incompatible prefix weights"
        )
        return super()._restore(view, pin)

    def pin(self, view, *, checkpoint=None):
        handle = self.adapter(view)
        pin = super().pin(view, checkpoint=checkpoint)
        self._readers[pin] = handle
        return pin

    def unpin(self, pin):
        super().unpin(pin)
        del self._readers[pin]

    def close(self, view):
        super().close(view)
        del self._owners[view.seq]

    def check_parameters(self, views, indices, table):
        check_inputs(indices, table, len(views), self.model.c, self.model.device)
        live = tuple(self.adapter(view) for view in views)
        expected = tuple(handle for handle in self._table if handle in live)
        require(len(table) == len(expected), "adapter table cardinality")
        resources.fresh((table,), (self._base, *(self._weight(h) for h in expected)), "adapter table alias")
        for view, idx in zip(views, indices.tolist(), strict=True):
            owner = self.adapter(view)
            require(
                (idx == 0 and owner is None) or (idx > 0 and expected[idx - 1] is owner),
                "wrong segment owner",
            )
        for handle, weight in zip(expected, table, strict=True):
            require(torch.equal(weight, self._weight(handle)), "wrong materialized parameter")

    def parameters(self, views):
        # Table order follows the live catalog, independently of batch order. Exclude unused versions.
        selected = tuple(self.adapter(v) for v in views)
        handles = tuple(h for h in self._table if h in selected)
        weights = (
            torch.stack([self._weight(h) for h in handles])
            if handles
            else self._base.new_empty((0, *self._base.shape))
        )
        ids = tuple(0 if h is None else handles.index(h) + 1 for h in selected)
        self.bindings.append(
            {"sequence": [v.seq for v in views], "ids": ids, "table": [h.digest for h in handles]}
        )
        return torch.tensor(ids, dtype=torch.int32, device="cpu"), weights
