"""A stateless, deterministic top-2 MoE block. All rows execute selected experts only."""

from itertools import pairwise
from pathlib import Path

import torch
from import_model import lower, require
from iree.compiler import ir
from torch.nn import functional as F

MLIR = Path(__file__).resolve().parents[1] / "mlir" / "moe.mlir"
SHAPES = {"router.weight": (3, 4), "experts.up": (3, 6, 4), "experts.down": (3, 4, 6)}


def route(x, gate):
    logits = F.linear(x, gate)
    require(torch.isfinite(logits).all().item(), "nonfinite router scores")
    ids = logits.argsort(dim=1, descending=True, stable=True)[:, :2]
    return ids, logits.gather(1, ids).softmax(1)


def partition(x, ids):
    require(ids.dtype == torch.int64 and ids.device == x.device and ids.shape == (len(x), 2), "router shape")
    require(
        ((ids >= 0) & (ids < 3)).all().item() and (ids[:, 0] != ids[:, 1]).all().item(), "invalid assignments"
    )
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    counts = flat.bincount(minlength=3)
    splits = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return x[order // 2], splits, order


def combine(active, order, mass):
    require(
        order.dtype == torch.int64 and order.ndim == 1 and order.device == active.device, "bad permutation"
    )
    require(mass.dtype == active.dtype == torch.float32 and mass.device == active.device, "bad routing mass")
    require(len(active) == 2 * len(mass) and mass.shape[1:] == (2,), "wrong expert output count")
    require(
        torch.equal(order.sort().values, torch.arange(len(active), device=active.device)), "bad permutation"
    )
    require(
        (mass >= 0).all().item() and torch.allclose(mass.sum(1), mass.new_ones(len(mass))), "bad routing mass"
    )
    ordered = torch.empty_like(active).index_copy_(0, order, active)
    return (ordered.reshape(len(mass), 2, 4) * mass[..., None]).sum(1)


class MoE:
    def __init__(self, text=None):
        self.text = MLIR.read_text()
        adapters = {
            "torch.route": route,
            "torch.partition": partition,
            "torch.experts": self.experts,
            "torch.combine": combine,
        }
        with ir.Context():
            m = ir.Module.parse(self.text if text is None else text)
            m.operation.verify()
            # Accept only this expansion. Check the independent operand and return dependencies too.
            fn = ir.SymbolTable(m.operation)["moe"]
            values = list(fn.arguments)
            *ops, ret = fn.entry_block.operations
            for op, name, kind, indices in zip(
                ops,
                ("route", "partition", "experts", "combine"),
                ("stable_top2", "partition", "gelu", "combine"),
                ((0, 1), (0, 4), (6, 7, 2, 3), (9, 8, 5)),
                strict=True,
            ):
                decl = ir.SymbolTable(m.operation)[name]
                require(
                    op.operation.name == "func.call"
                    and op.attributes["callee"].value == name
                    and op.attributes["rsi.site"].value == name
                    and decl.attributes["rsi.contract"].value == f"moe.{kind}@1"
                    and decl.attributes["rsi.impl"].value == "torch." + name
                    and list(op.operands) == [values[i] for i in indices],
                    f"MoE dependency at {name}",
                )
                values.extend(op.results)
            require(list(ret.operands) == [values[i] for i in (10, 4, 5, 7, 8)], "MoE result wiring")
            require(str(m) == str(ir.Module.parse(self.text)), "unexpected MoE contract")
            self.run = lower(m, "moe", adapters)

    def experts(self, batch, splits, up, down):
        bounds = splits.tolist()
        require(
            len(bounds) == 4 and bounds[0] == 0 and bounds[-1] == len(batch) and bounds == sorted(bounds),
            "bad expert splits",
        )
        result = []
        for i, (a, b) in enumerate(pairwise(bounds)):
            if a != b:
                result.append(F.linear(F.gelu(F.linear(batch[a:b], up[i])), down[i]))
                self.calls.append((i, b - a))
        return torch.cat(result)

    @torch.inference_mode()
    def __call__(self, x, weights):
        self.calls, self.sites = [], []
        require(x.ndim == 2 and x.shape[1] == 4 and len(x) > 0, "invalid rows")
        require(weights.keys() == SHAPES.keys(), "bad expert manifest")
        for name, shape in {**SHAPES, "input": x.shape}.items():
            t = x if name == "input" else weights[name]
            require(
                t.shape == shape
                and t.dtype == torch.float32
                and t.device == x.device
                and torch.isfinite(t).all().item(),
                f"bad {name}",
            )
        out = self.run(x, *(weights[k] for k in SHAPES), trace=lambda name, *_: self.sites.append(name))
        require(torch.isfinite(out[0]).all().item(), "nonfinite expert output")
        return out


def fixture(device):
    weights = {
        name: ((torch.arange(torch.Size(shape).numel()).reshape(shape) * 5 % 23 - 11).float() / 16).to(device)
        for name, shape in SHAPES.items()
    }
    weights["router.weight"] = torch.eye(3, 4, device=device)
    return weights
