"""RFC 0030. Check the issuer's facts, never mint a resource from its description."""

from functools import cache
from types import MappingProxyType

from iree.compiler import ir
from model_input import require
from rules import Rules

CONTRACTS = {
    "access": ("resource.access@1", "(index, index, index, index, index, i1, i1, i1) -> i1"),
    "borrow": ("resource.borrow@1", "(memref<?xi8>, index, index, memref<?xi8>) -> ()"),
}
# Closed v1 ABI. A replacement may change the algorithm, never the issuer or its maximum authority.
ABI = {
    "weight": ("model", "model", "byte", "shared", "read"),
    "adapter": ("catalog", "version", "byte", "shared", "read"),
    "feature": ("cache", "producer", "row", "shared", "read"),
    "state": ("store", "epoch", "row", "shared", "read"),
    "private": ("store", "allocation", "row", "exclusive", "write"),
    "workspace": ("plan", "submission", "byte", "exclusive", "write"),
}


@cache
def policy(text=None):
    rules = Rules("resources.mlir", CONTRACTS, text=text)
    with ir.Context():
        module = ir.Module.parse(rules.text)
        table = ir.SymbolTable(module.operation)
        attrs = table["access"].attributes
        keys = ("owner", "generation", "unit", "borrow", "access")
        require("rsi.resources" in attrs, "missing resource declarations")
        declarations = attrs["rsi.resources"]
        require(isinstance(declarations, ir.DictAttr) and len(declarations) == len(ABI), "resource ABI")
        rights = {}
        for name, spec in ABI.items():
            require(name in declarations and isinstance(declarations[name], ir.DictAttr), "resource ABI")
            record = declarations[name]
            require(
                len(record) == len(keys)
                and all(k in record and isinstance(record[k], ir.StringAttr) for k in keys)
                and tuple(record[k].value for k in keys) == spec,
                f"invalid resource declaration for {name}",
            )
            rights[name] = record["access"].value
        rules.rights = MappingProxyType(rights)
    return rules


def permit(kind, issued, current, first, last, extent, *, write=False, exclusive=False, rules=None):
    rules = policy() if rules is None else rules
    require(kind in rules.rights, "unknown resource")
    writable = rules.rights[kind] == "write"
    ok = rules.access(issued, current, first, last, extent, write, writable, exclusive)
    # The inlineable rule cannot elevate the authority of a caller or expand a live interval.
    require(
        ok
        and issued == current > 0
        and first <= last <= extent
        and write == writable
        and (not write or exclusive),
        f"stale, out of range or unauthorized {kind} access",
    )


def span(tensor):
    """Physical byte interval, including storage_offset. Bound strided reads conservatively."""
    if not tensor.numel():
        return None
    first = tensor.data_ptr()
    n = (
        tensor.numel()
        if tensor.is_contiguous()
        else 1 + sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride(), strict=True))
    )
    require(first and n > 0, "unsupported resource layout")
    return (str(tensor.device), first, first + n * tensor.element_size())


def fresh(writes, reads, reason="illegal state alias"):
    """Reject W/W and R/W overlap, even with distinct storage wrappers over the same bytes."""
    ranges = []
    for write, tensors in ((True, writes), (False, reads)):
        for t in tensors:
            interval = span(t)
            if interval:
                require(not write or t.is_contiguous(), reason)
                ranges.append((*interval, write))
    device = None
    for target, start, end, write in sorted(ranges):
        if target != device:
            device, read_end, write_end = target, 0, 0
        require(start >= write_end and (not write or start >= read_end), reason)
        if write:
            write_end = end
        else:
            read_end = max(read_end, end)


def role(field):
    if field.role == "input":
        return "feature" if field.name in ("features", "read_only_memory") else None
    roles = {"weight": "weight", "state": "state", "parameter": "adapter"}
    require(field.role in roles, "unsupported resource role")
    return roles[field.role]


def model_reads(entry):
    """RFC 0029 field roles are the compatibility mapping, including both fusion forms."""
    rights = policy().rights
    for field in entry.inputs + entry.resources:
        if kind := role(field):
            require(rights[kind] == "read", f"invalid model access to {kind}")
    require(all(not f.update or rights["private"] == "write" for f in entry.results), "invalid update")


def effects(model, site):
    """Join formal resource fields to the actual SSA operand positions at a selected site."""
    rights = policy().rights
    uses = []
    for field in model.entry.inputs + model.entry.resources:
        if kind := role(field):
            for consumer, index in model.uses[field.role, field.name]:
                if consumer == site:
                    uses.append((index, kind, rights[kind]))
    return tuple(sorted(uses))
