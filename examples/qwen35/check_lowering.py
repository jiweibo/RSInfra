# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""Check lowering archives on a CPU. Consistency is not proof of device activity."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import model_ir
from engine_ir import verify_step
from iree.compiler import ir
from lowering_evidence import calls
from model_input import frame_type
from packed_binding import CATALOG, SITE, artifact_id, sha
from packed_model import require
from paged import STORAGE, lower_storage
from rules import Rules

STAGES = (
    "00-model",
    "00-state",
    "00-engine",
    "01-layout",
    "02-storage",
    "03-private",
    "04-plan",
    "05-bound",
)


def check_model(files, index):
    before = calls(files["00-model"], "extend")
    after = calls(files["05-bound"], "extend")
    require(list(before) == list(after) == list(index["extend"]), "site order changed")
    for site in before:
        require(
            index["extend"][site] == {"source": before[site], "bound": after[site]}, "wrong site origin"
        )
    with ir.Context() as ctx:
        model = ir.Module.parse(files["00-model"])
        bound = ir.Module.parse(files["05-bound"])
        table = ir.SymbolTable(bound.operation)
        fn, selected = table["extend"], table["mlp_selected"]
        attrs = selected.attributes
        impl = after[SITE]["impl"]
        require(
            after[SITE]["callee"] == "mlp_selected"
            and attrs["rsi.selected_site"].value == SITE
            and attrs["rsi.target"].value == index["target"]
            and attrs["rsi.artifact"].value == index["artifact"] == artifact_id(CATALOG[impl])
            and fn.attributes["rsi.contract"].value == index["entry"],
            "wrong selected adapter",
        )
        verify_step(
            ir.Module.parse(files["00-engine"]),
            index["entry"],
            frame_type=frame_type(images=index["entry"] == model_ir.IMAGE_ENTRY),
        )
        plan = ir.Module.parse(files["04-plan"])
        program = ir.SymbolTable(plan.operation)["plan"]
        (dispatch,) = [op for op in program.entry_block.operations if "rsi.bind" in op.attributes]
        require(
            [dispatch.attributes["rsi." + k].value for k in ("bind", "symbol", "operator", "impl")]
            == [SITE, before[SITE]["callee"], after[SITE]["contract"], impl],
            "wrong plan binding",
        )
        if "06-graph" in files:
            recipe = ir.Module.parse(files["06-graph"])
            attrs = ir.SymbolTable(recipe.operation)["prepare"].attributes
            require(
                (attrs["rsi.model"].value if "rsi.model" in attrs else model_ir.PACKED) == index["entry"]
                and [attrs["rsi.page_rows"].value, attrs["rsi.bank_order"].value] == index["layout"][:2],
                "incompatible graph recipe",
            )
        for arg, tags, field in zip(fn.arguments, fn.arg_attrs, index["fields"], strict=True):
            edges = []
            for use in arg.uses:
                owner = use.owner
                name = owner.attributes["rsi.site"].value if "rsi.site" in owner.attributes else owner.name
                edges.append([name, use.operand_number])
            require(
                tags["rsi." + field["role"]].value == field["name"] and sorted(edges) == field["uses"],
                "wrong field origin",
            )
        *operations, ret = fn.entry_block.operations
        for op in operations:
            if "rsi.site" in op.attributes and op.attributes["rsi.site"].value == SITE:
                op.attributes["callee"] = ir.FlatSymbolRefAttr.get(before[SITE]["callee"])
        selected.operation.erase()
        bound.operation.verify()
        require(str(bound) == str(model), "unexpected semantic change outside selected import")
        stage = calls(files["03-private"], "stage_private")
        require(list(stage) == list(index["stage_private"]), "missing private stage")
        private = ir.Module.parse(files["03-private"])
        write = ir.SymbolTable(private.operation)["stage_private"]
        require(
            write.attributes["rsi.contract"].value == "plan.stage@1"
            and write.attributes["rsi.bank_order"].value == index["layout"][1],
            "wrong private stage contract or layout",
        )
        *copies, done = write.entry_block.operations
        ticket, segments, *updates = write.arguments
        for i, op in enumerate(copies):
            require(
                op.operation.name == "func.call"
                and op.attributes["rsi.site"].value == f"layer{i}"
                and op.attributes["rsi.effect"].value == "write.private"
                and list(op.operands) == [ticket, segments, *updates[2 * i : 2 * i + 2]],
                "wrong private stage operands or ticket",
            )
            ticket = op.result
        require(list(done.operands) == [ticket], "wrong final staging ticket")
        ctx.allow_unregistered_dialects = True
        state = ir.Module.parse(files["00-state"])
        state.operation.verify()
        logical = ir.SymbolTable(state.operation)["stage"]
        *pairs, delta = logical.entry_block.operations
        require(
            logical.attributes["rsi.contract"].value == "state.packed@1"
            and len(pairs) == len(stage) == logical.attributes["rsi.layers"].value
            and len(ret.operands) == 2 * len(stage) + 1
            and list(delta.operands) == [p.result for p in pairs],
            "incomplete state chain",
        )
        banks = index["layout"][3]
        append = []
        for i, (site, record) in enumerate(stage.items()):
            pair, start = pairs[i], 4 * i + 1
            require(
                pair.operation.name == "rsi.stage_pair"
                and list(pair.operands) == [logical.arguments[k] for k in (0, *range(start, start + 4))],
                "wrong logical state operands",
            )
            mode = fn.res_attrs[2 * i + 1]["rsi.update"].value
            require(str(pair.attributes["update"]) == f'#rsi.update<"{mode}">', "wrong logical update")
            if mode == "append":
                append.append(i)
            record["from"] = []
            require(record["results"] == [2 * i + 1, 2 * i + 2], "wrong update index")
            for k, bank in zip(record["results"], record["banks"], strict=True):
                value = ret.operands[k]
                source = fn.res_attrs[k]
                slot = source["rsi.state"]
                require(
                    logical.arg_attrs[start + (k - 1) % 2]["rsi.state"]
                    == write.arg_attrs[k + 1]["rsi.state"]
                    == slot
                    and pair.operands[1 + (k - 1) % 2].type == value.type
                    and write.arguments[k + 1].type == value.type
                    and record["contract"] == "state." + mode + "@1"
                    and source["rsi.update"].value == mode
                    and record["impl"] == "host." + mode
                    and bank == (banks.index(k - 1) if k - 1 in banks else -1),
                    "wrong slot mapping",
                )
                record["from"].append(
                    {
                        "slot": slot.value,
                        "site": value.owner.attributes["rsi.site"].value,
                        "result": list(value.owner.results).index(value),
                    }
                )
            require(index["stage_private"][site] == record, "wrong update origin")
        order = (0, 1) if index["layout"][1] == "kv" else (1, 0)
        require(
            append == list(program.attributes["rsi.segments"])
            and banks == [2 * i + j for i in append for j in order],
            "wrong layout or graph segments",
        )
    return impl


def check_step(row, index, digest, impl):
    require(row["bound"] == digest and row["calls"] == 1, "wrong dispatch")
    graph = row["backend"] == "cuda-graph"
    require(graph or row["backend"] == "torch-eager", "unknown backend")
    if graph:
        require(
            index["target"] == "torch-cuda" and row["guard"] == "graph" and "submit" in index,
            "unsupported graph claim",
        )
        chain = list(index["submit"])
        actual = row["submit_returns"]
        require(
            actual == chain[: len(actual)] and not row["model_returns"] and not row["selected_returns"],
            "wrong submission or eager evidence",
        )
        require(
            row["replays"] == sum(s.startswith("segment.") for s in actual)
            and row["waited"] == ("wait" in actual),
            "wrong replay count or completion",
        )
        require(row["abort"] or actual == chain, "missing graph completion")
        require(type(row["generation"]) is int and row["generation"] > 0, "missing capture generation")
    else:
        require(
            row["replays"] == 0 and not row["submit_returns"] and row["waited"] is None,
            "eager execution cannot prove a graph launch",
        )
        require(row["model_returns"] == list(index["extend"]), "missing eager return")
        require(
            row["selected_returns"]
            == [
                {
                    "site": SITE,
                    "impl": impl,
                    "artifact": index["artifact"],
                    "rows": row["frame"]["segments"][-1],
                    "returned": True,
                }
            ],
            "wrong selected return",
        )
    if "independent_returns" in row:
        hits = {}
        if not graph:
            for records in index["extend"].values():
                if records["bound"]["contract"] == index["extend"][SITE]["bound"]["contract"]:
                    name = records["bound"]["impl"]
                    hits[name] = hits.get(name, 0) + 1
        require(hits == row["independent_returns"], "wrong independent adapter counts")
    host, writes = list(index["step"]), list(index["stage_private"]) * len(row["views"])
    if row["abort"]:
        require(
            not row["published"]
            and row["host_returns"] == host[: len(row["host_returns"])]
            and row["private_returns"] == writes[: len(row["private_returns"])],
            "bad abort record",
        )
    else:
        require(
            not row["quarantined"] and row["host_returns"] == host and row["private_returns"] == writes,
            "missing host or private completion",
        )
    frame = row["frame"]
    segments = frame["segments"]
    names = {v["seq"] for v in row["views"]}
    require(
        segments[0] == 0
        and segments[-1] == len(frame["positions"])
        and len(names) == len(row["views"]) == len(segments) - 1
        and names.issuperset(row["published"])
        and all(0 <= r < segments[-1] for r in frame["readouts"]),
        "invalid packed frame or publication",
    )
    for i, v in enumerate(row["views"]):
        start, stop = segments[i : i + 2]
        require(0 <= start < stop <= segments[-1], "wrong segment")
        end = v["length"] + stop - start
        require(list(frame["positions"][start:stop]) == list(range(v["length"], end)), "wrong position")
        require(row["published"].get(v["seq"], end) == end, "wrong visible cut")


def check(root):
    index = json.loads((root / "origins.json").read_bytes())
    rows = json.loads((root / "execution.json").read_bytes())
    require(index["schema"] == "lowering@1" and rows, "unsupported or empty archive")
    names = STAGES + (("06-graph",) if "submit" in index else ())
    files = {n: (root / (n + ".mlir")).read_text() for n in names}
    return verify(index, rows, files, files["01-layout"])


def verify(index, rows, files, layout):
    """Check a single snapshot. A read-only viewer supplies the local storage template."""
    require(index["schema"] == "lowering@1", "unsupported archive")
    require(layout == files["01-layout"], "unrecognized storage template")
    require(
        index["stages"] == [{"file": n + ".mlir", "sha256": sha(t)} for n, t in files.items()],
        "stage digest or order mismatch",
    )
    tool = os.getenv("RSI_OPT")
    if tool:
        for text in files.values():
            subprocess.run(
                [
                    tool,
                    "--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)",
                    "-o",
                    os.devnull,
                ],
                text=True,
                input=text,
                check=True,
            )
    storage = Rules("", STORAGE, text=layout, transform=lower_storage)
    require(
        storage.lowered == files["02-storage"]
        and storage.pipeline == index["passes"]
        and index["layout"][:2] == [storage.page_rows(), storage.bank_order],
        "wrong storage transform",
    )
    for name, symbol in [
        ("00-engine", "step"),
        ("04-plan", "plan"),
        ("06-graph", "prepare"),
        ("06-graph", "submit"),
    ]:
        if name in files:
            actual = calls(files[name], symbol)
            require(list(actual.items()) == list(index[symbol].items()), f"wrong @{symbol} mapping")
    impl = check_model(files, index)
    for row in rows:
        check_step(row, index, sha(files["05-bound"]), impl)
    return {
        "registered": bool(tool),
        "stages": len(files),
        "steps": len(rows),
        "adapter": impl,
        "completed_step_replays": sum(r["replays"] for r in rows if not r["abort"]),
        "aborted_step_replays": sum(r["replays"] for r in rows if r["abort"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="+")
    for directory in parser.parse_args().archive:
        print(directory.name, json.dumps(check(directory)))
