"""Native CPU rank kernels and host redistribution for examples/mlir/distributed.mlir."""

from types import SimpleNamespace

import torch
from import_model import EMBED, HEAD, NeoX, attention, require, rope, shapes
from moe import combine, route
from torch.nn import functional as F

# Narrow, untied Pythia ABI. One sequence, all current rows read out.
CONFIG = {
    "hidden_size": 128,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "head_dim": 32,
    "rotary_dim": 8,
    "rotary_emb_base": 10000,
    "layer_norm_eps": 1e-5,
    "intermediate_size": 512,
    "tie_word_embeddings": False,
}


def checked(value, shape, dtype=torch.float32):
    require(
        value.device.type == "cpu" and value.dtype == dtype and tuple(value.shape) == shape,
        f"expected CPU {dtype} {shape}",
    )
    require(torch.isfinite(value).all().item(), "nonfinite packet")
    return value


def stage(lo, hi, data):
    """Only local weights and local layers' KV arrive at this endpoint."""
    c = SimpleNamespace(**CONFIG)
    x = F.embedding(data["tokens"], data[EMBED]) if lo == 0 else data["hidden"]
    angles = rope(c, data["positions"])
    rows = torch.tensor([0, len(x)], dtype=torch.int32)
    past = torch.tensor([0, len(data[f"k{lo}"])])
    output = {}

    def pair(path):
        return data[path + ".weight"], data[path + ".bias"]

    def norm(x, path):
        return F.layer_norm(x, (c.hidden_size,), *pair(path), c.layer_norm_eps)

    for i in range(lo, hi):
        prefix = f"gpt_neox.layers.{i}."
        y, k, v = attention(
            c,
            norm(x, prefix + "input_layernorm"),
            rows,
            past,
            data[f"k{i}"],
            data[f"v{i}"],
            *angles,
            *pair(prefix + "attention.query_key_value"),
            *pair(prefix + "attention.dense"),
        )
        output[f"k{i}"], output[f"v{i}"] = k, v
        z = F.linear(
            norm(x, prefix + "post_attention_layernorm"),
            *pair(prefix + "mlp.dense_h_to_4h"),
        )
        x = (F.linear(F.gelu(z), *pair(prefix + "mlp.dense_4h_to_h")) + y) + x
    if hi == c.num_hidden_layers:
        output["scores"] = F.linear(norm(x, "gpt_neox.final_layer_norm"), data[HEAD])
    else:
        output["hidden"] = x
    return output


@torch.inference_mode()
def compute(site, bounds, data):
    lo, hi = bounds
    if site in ("first", "last"):
        return stage(lo, hi, data)
    if site == "partial":
        z = F.gelu(F.linear(data["x"], data["up"], data["bias"]))
        return {"y": F.linear(z, data["down"])}
    if site == "bias":
        return {"y": data["sum"] + data["bias"]}
    if site == "local_kv":
        return {"kv": torch.stack((data["k"], data["v"]), 1)}
    if site == "causal":
        k, v = data["kv"].unbind(1)
        future = torch.arange(len(k))[None, :] > torch.arange(lo, hi)[:, None]
        scores = (data["q"] @ k.T) * 0.5
        return {"y": scores.masked_fill(future, -torch.inf).softmax(-1) @ v}
    if site == "route":
        ids, mass = route(data["x"], data["gate"])
        return {"rows": data["x"].repeat_interleave(2, 0), "ids": ids, "mass": mass}
    if site == "experts":
        ids = data["ids"]
        require(((lo <= ids) & (ids < hi)).all().item(), "foreign expert")
        result = torch.empty_like(data["rows"])
        for expert in range(lo, hi):
            selected = ids == expert
            if selected.any():
                z = F.linear(data["rows"][selected], data["up"][expert - lo])
                result[selected] = F.linear(F.gelu(z), data["down"][expert - lo])
        return {"y": result, "slots": data["slots"]}
    require(site == "combine", "unknown rank kernel")
    return {"y": combine(data["active"], data["order"], data["mass"])}


class Block:
    """TP, CP and EP are independent pure operators. They never acquire a State lease."""

    def __init__(self, layout, **data):
        self.layout, self.data = layout, data
        name = layout.name
        require(name in ("tp", "ep", "cp"), "unsupported block")
        self.rows = t = len(data["q" if name == "cp" else "x"])
        specs = {
            "tp": {
                "x": (t, 128),
                "up": (512, 128),
                "bias": (512,),
                "down": (128, 512),
                "out": (128,),
            },
            "cp": {k: (6, 4) for k in ("q", "k", "v")},
            "ep": {"x": (t, 4), "gate": (3, 4), "up": (3, 6, 4), "down": (3, 4, 6)},
        }[name]
        require(data.keys() == specs.keys(), "invalid block inputs")
        for key, shape in specs.items():
            checked(data[key], shape)
        mid = (t + 1) // 2
        self.tokens = dict(zip(layout.group, ((0, mid), (mid, t)), strict=True))

    def input(self, site, rank):
        d = self.data
        lo, hi = self.layout.bounds(rank)
        if site == "partial":
            return {
                "x": d["x"],
                "up": d["up"][lo:hi],
                "bias": d["bias"][lo:hi],
                "down": d["down"][:, lo:hi],
            }
        if site == "bias":
            return {"sum": self.total, "bias": d["out"]}
        if site == "local_kv":
            return {"k": d["k"][lo:hi], "v": d["v"][lo:hi]}
        if site == "causal":
            return {"q": d["q"][lo:hi], "kv": self.kv}
        a, b = self.tokens[rank]
        if site == "route":
            return {"x": d["x"][a:b], "gate": d["gate"]}
        if site == "experts":
            slots = self.assignments[rank]
            return {
                "rows": self.routed[slots],
                "ids": self.ids[slots],
                "slots": slots,
                "up": d["up"][lo:hi],
                "down": d["down"][lo:hi],
            }
        require(site == "combine", "unexpected block phase")
        take = (self.order >= 2 * a) & (self.order < 2 * b)
        return {
            "active": self.active[take],
            "order": self.order[take] - 2 * a,
            "mass": self.mass[a:b],
        }

    def exchange(self, name, replies):
        t = self.rows
        if name == "all_reduce.sum":
            left, right = [checked(v["y"], (t, 128)) for v in replies.values()]
            self.total = left + right
        elif name == "all_gatherv":
            parts = []
            for rank, reply in replies.items():
                lo, hi = self.layout.bounds(rank)
                parts.append(checked(reply["kv"], (hi - lo, 2, 4)))
            self.kv = torch.cat(parts)
        elif name == "all_to_allv.dispatch":
            for rank, reply in replies.items():
                a, b = self.tokens[rank]
                ids = checked(reply["ids"], (b - a, 2), torch.int64)
                require(
                    ((ids >= 0) & (ids < 3)).all().item() and (ids[:, 0] != ids[:, 1]).all().item(),
                    "invalid route",
                )
                checked(reply["mass"], (b - a, 2))
                checked(reply["rows"], (2 * (b - a), 4))
            self.routed, self.ids, self.mass = [
                torch.cat([v[k] for v in replies.values()]) for k in ("rows", "ids", "mass")
            ]
            self.ids = self.ids.flatten()
            self.assignments = {}
            for rank in self.layout.group:
                lo, hi = self.layout.bounds(rank)
                self.assignments[rank] = torch.where((lo <= self.ids) & (self.ids < hi))[0]
        elif name == "all_to_allv.return":
            for rank, reply in replies.items():
                slots = self.assignments[rank]
                actual = checked(reply["slots"], (len(slots),), torch.int64)
                require(torch.equal(actual, slots), "expert slot mismatch")
                checked(reply["y"], (len(slots), 4))
            self.order = torch.cat([v["slots"] for v in replies.values()])
            require(
                torch.equal(self.order.sort().values, torch.arange(2 * t)),
                "lost or duplicate slot",
            )
            self.active = torch.cat([v["y"] for v in replies.values()])
        else:
            require(name == "complete", "unexpected exchange")
            if self.layout.name == "tp":
                left, right = [checked(v["y"], (t, 128)) for v in replies.values()]
                require(torch.equal(left, right), "replica mismatch")
                self.result = left
            else:
                pieces = []
                for rank, reply in replies.items():
                    a, b = self.tokens[rank] if self.layout.name == "ep" else self.layout.bounds(rank)
                    pieces.append(checked(reply["y"], (b - a, 4)))
                self.result = torch.cat(pieces)


def slots(lo, hi):
    return [f"{kind}{layer}" for layer in range(lo, hi) for kind in ("k", "v")]


class Layers:
    def __init__(self, layout, model, tokens, positions, args):
        self.rows = len(tokens)
        self.layout, self.model, self.tokens, self.positions = (
            layout,
            model,
            tokens,
            positions,
        )
        names = shapes(model.c)
        self.weights = dict(zip(names, args[: len(names)], strict=True))
        self.past = dict(zip(slots(0, 6), args[len(names) :], strict=True))
        self.pending = {}

    def input(self, site, rank):
        lo, hi = self.layout.bounds(rank)
        first = site == "first"
        packet = {"tokens": self.tokens} if first else {"hidden": self.hidden}
        packet["positions"] = self.positions
        for key, value in self.weights.items():
            if key.startswith("gpt_neox.layers."):
                include = lo <= int(key.split(".")[2]) < hi
            else:
                include = first == (key == EMBED)
            if include:
                packet[key] = value
        packet.update({key: self.past[key] for key in slots(lo, hi)})
        return packet

    def exchange(self, name, replies):
        ((rank, data),) = replies.items()
        t = len(self.tokens)
        local = slots(*self.layout.bounds(rank))
        first = name == "send_recv"
        key = "hidden" if first else "scores"
        require(data.keys() == {*local, key}, "incomplete or foreign layer result")
        for slot in local:
            require(slot not in self.pending, "duplicate KV")
            self.pending[slot] = checked(data[slot], (t, 4, 32))
        if first:
            self.hidden = checked(data[key], (t, 128))
        else:
            scores = checked(data[key], (t, self.model.c.vocab_size))
            self.result = (scores, *(self.pending[s] for s in slots(0, 6)))


def pipeline_step(plan, team, engine, work, *, decide=None, timeout=30):
    """Bind only the model invocation. The original Engine still stages and publishes all KV."""
    model = engine.model
    require(
        plan.layout.name == "pp"
        and isinstance(model, NeoX)
        and model.device.type == "cpu"
        and all(getattr(model.c, k) == v for k, v in CONFIG.items()),
        "unsupported pipeline model",
    )
    rows = len(work.tokens)

    def execute(tokens, positions, segments, readouts, splits, *args, trace):
        require(
            segments.tolist() == [0, rows]
            and splits.tolist() == [0, work.view.length]
            and readouts.tolist() == list(range(rows)),
            "unsupported pipeline frame",
        )
        operation = Layers(plan.layout, model, tokens, positions, args)
        result = plan.run(team, work.view, rows, operation, timeout=timeout)
        # Drain both ranks first. A cancelled attempt cannot lend its outputs to staging.
        require(engine.store.is_current(work.view), "stale decision")
        trace("pp.extend", (tokens,), result)
        return result

    return engine.step([work], range(rows), decide=decide, _bound=execute)
