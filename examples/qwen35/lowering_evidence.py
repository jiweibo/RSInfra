"""RFC 0032. Reproducible stage dumps. No handles, pointers, tensors or timings."""

import json
from pathlib import Path

from iree.compiler import ir
from packed_binding import sha
from packed_model import require


def programs(plan):
    plan.validate()
    files = {
        "00-model.mlir": plan.model.text,
        "00-state.mlir": plan.stage.source,
        "00-engine.mlir": plan.engine.text,
        "01-layout.mlir": plan.store.rules.text,
        "02-storage.mlir": plan.store.rules.lowered,
        "03-private.mlir": plan.stage.text,
        "04-plan.mlir": plan.rules.text,
        "05-bound.mlir": plan.bound.text,
    }
    if hasattr(plan, "recipe"):
        files["06-graph.mlir"] = plan.recipe.text
    return files


def calls(text, name):
    """Only actual func.call ops own stable call sites. Never key a join by printed SSA number."""
    with ir.Context():
        module = ir.Module.parse(text)
        module.operation.verify()
        symbols = ir.SymbolTable(module.operation)
        result = {}
        for op in symbols[name].entry_block.operations:
            if op.operation.name != "func.call":
                continue
            site = op.attributes["rsi.site"].value
            symbol = op.attributes["callee"].value
            decl = symbols[symbol].attributes
            require(site not in result, f"duplicate site in @{name}")
            record = {"callee": symbol, "contract": decl["rsi.contract"].value}
            if "rsi.impl" in decl:
                record["impl"] = decl["rsi.impl"].value
            for key in ("effect", "stream"):
                if "rsi." + key in op.attributes:
                    record[key] = op.attributes["rsi." + key].value
            if name == "stage_private":
                record["banks"] = list(op.attributes["rsi.banks"])
                record["results"] = list(op.attributes["rsi.results"])
            result[site] = record
        return result


def origins(plan, files):
    before = calls(plan.model.text, "extend")
    after = calls(plan.bound.text, "extend")
    require(list(before) == list(after), "lost model site")
    stage = calls(plan.stage.text, "stage_private")
    with ir.Context():
        model = ir.Module.parse(plan.bound.text)
        fn = ir.SymbolTable(model.operation)["extend"]
        *_, ret = fn.entry_block.operations
        for record in stage.values():
            sources = []
            for k in record["results"]:
                value = ret.operands[k]
                producer = value.owner
                sources.append(
                    {
                        "slot": fn.res_attrs[k]["rsi.state"].value,
                        "site": producer.attributes["rsi.site"].value,
                        "result": list(producer.results).index(value),
                    }
                )
            record["from"] = sources
    result = {
        "schema": "lowering@1",
        "stages": [{"file": name, "sha256": sha(text)} for name, text in files.items()],
        "entry": plan.model.contract,
        "precision": plan.precision,
        "generation": plan.model.generation,
        "target": plan.selected.target,
        "artifact": plan.bound.artifact,
        "layout": plan.store.layout,
        "passes": plan.store.rules.pipeline,
        "fields": [{"role": k, "name": n, "uses": uses} for (k, n), uses in plan.model.uses.items()],
        "step": calls(plan.engine.text, "step"),
        "extend": {site: {"source": before[site], "bound": after[site]} for site in before},
        "stage_private": stage,
        "plan": calls(plan.rules.text, "plan"),
    }
    if hasattr(plan, "recipe"):
        for name in ("prepare", "submit"):
            result[name] = calls(plan.recipe.text, name)
    return result


def observation(plan):
    """Read one invocation, including partial calls on failure. NEVER expand a planned trace."""
    require(plan.last_execution is not None, "no execution")
    trace, row, writes = plan.last_execution
    require(trace is plan.traces[-1] and trace["bound"] == plan.bound.digest, "foreign trace")
    graph = trace["backend"] == "cuda-graph"
    aborted = trace.get("abort", False) or "abort" in trace.get("events", ())
    frame = row.get("frame", {})
    return {
        "bound": trace["bound"],
        "backend": trace["backend"],
        "guard": trace.get("graph_guard"),
        "generation": trace.get("generation"),
        "views": [{k: v[k] for k in ("seq", "epoch", "version", "length")} for v in row["views"]],
        "frame": {k: frame[k] for k in ("positions", "segments", "readouts", "axes") if k in frame},
        "host_returns": row["ops"],
        "model_returns": [site for site, *_ in row["sites"]],
        "selected_returns": trace.get("returns", []),
        "private_returns": writes,
        "calls": row["calls"],
        "submit_returns": trace.get("effects", []),
        "replays": trace.get("submitted", 0) if graph else 0,
        "waited": "wait" in trace.get("effects", []) if graph else None,
        "abort": aborted,
        "quarantined": plan.store._poisoned,
        "published": {seq: view["length"] for seq, view in row["published"].items() if view},
    }


def encoded(data):
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def archive(plan, output, records, *, replay=None):
    files = programs(plan)
    files["origins.json"] = encoded(origins(plan, files))
    require(all(r["bound"] == plan.bound.digest for r in records), "foreign observations")
    files["execution.json"] = encoded(records)
    if replay is not None:
        compare(replay, files)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, text in files.items():
        (output / name).write_bytes(text.encode())


def compare(directory, files):
    for name, text in files.items():
        require((directory / name).read_bytes() == text.encode(), f"replay mismatch at {name}")
