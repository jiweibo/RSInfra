"""RFC 0033. Read one lowering@1 snapshot, never import or run anything from its directory."""

import csv
import io
import json
import os
import stat
from types import SimpleNamespace

import model_ir
from check_lowering import STAGES, verify
from cuda_plan import Recipe
from hf_import import REVISION, config
from iree.compiler import ir
from packed_binding import SITE
from packed_model import require
from paged import storage
from plan import bind_plan
from rules import MLIR
from state_ir import stage_module
from test_import import fixture
from test_packed_model import tiny_config

# Bound memory and preserve integer identity through JSON.parse in the browser.
LIMIT = 2**53 - 1
GUARDS = {
    "placement",
    "graph-layout",
    "shape-or-capacity",
    "not-captured",
    "implementation",
    "foreign-capture",
    "adapter-version",
    "address-changed",
    "plan-guard",
}
ROW = {
    "bound",
    "backend",
    "guard",
    "generation",
    "views",
    "frame",
    "host_returns",
    "model_returns",
    "selected_returns",
    "private_returns",
    "calls",
    "submit_returns",
    "replays",
    "waited",
    "abort",
    "quarantined",
    "published",
}


def read(path, limit=2**20):
    # Only callers choose filenames. Never follow a link or block on a FIFO.
    require(stat.S_ISREG(path.lstat().st_mode), f"expected regular file {path.name}")
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
        data = f.read(limit + 1)
    require(len(data) <= limit, f"oversized {path.name}")
    return data.decode("utf-8")


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def integer(value):
    require(len(value) <= 17 and abs(int(value)) <= LIMIT, "unsafe JSON integer")
    return int(value)


def record(path):
    obj = json.loads(read(path, 8 << 20), object_pairs_hook=unique, parse_int=integer)
    # Also rejects non-finite floats and unpaired surrogate escapes.
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    return obj


def same(a, b):
    # Python would accept True == 1 and 0.0 == 0.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def number(value, minimum=0):
    return type(value) is int and minimum <= value <= LIMIT


def inspect_program(index, files, rows):
    """Use the repository's producer, binder, Recipe and verifier without constructing an engine."""

    def static(value):
        if isinstance(value, dict):
            return all(map(static, value.values()))
        if isinstance(value, list):
            return all(map(static, value))
        return type(value) in (str, int)

    require(static(index), "unknown origin field type")
    image = index["entry"] == model_ir.IMAGE_ENTRY
    require(image or index["entry"] == model_ir.PACKED, "unsupported model ABI")
    require(index["target"] in ("torch-cpu", "torch-cuda"), "unsupported target")
    require(
        index["precision"] in ("highest", "high", "medium") and number(index["generation"], 1),
        "unknown precision or model generation",
    )
    page, order, width, banks = index["layout"]
    require(number(page, 1) and page < 2**31 and order in ("kv", "vk"), "invalid layout")
    require(number(width, 1) and all(number(i) for i in banks), "invalid bank indices")
    # Accept the original template and its printed specialization. Never interpret archive rules.
    template = (MLIR / "storage.mlir").read_text()
    if (page, order) != (4, "kv") or files["01-layout"] != template:
        template = storage((page, order))
    full = config(fixture())
    full.max_position_embeddings = 262144
    for c in (full, tiny_config()):
        if model_ir.program(c, packed=True, images=image) == files["00-model"]:
            break
    else:
        raise ValueError("unrecognized Qwen3.5 program or ABI")
    require(files["00-state"] == stage_module(c, generic=True), "wrong state ABI")
    require(width == c.num_key_value_heads * c.head_dim, "wrong KV width")
    info = verify(index, rows, files, template)
    model = SimpleNamespace(
        c=c,
        text=files["00-model"],
        contract=index["entry"],
        lora=False,
        device=SimpleNamespace(type=index["target"].removeprefix("torch-")),
    )
    registry, binding, bridges, *_ = bind_plan(files["04-plan"], model)
    allowed = registry.items[binding[-1]].rows
    with ir.Context():
        module = ir.Module.parse(files["05-bound"])
        selected = ir.SymbolTable(module.operation)["mlp_selected"]
        require(list(selected.attributes["rsi.rows"]) == sorted(allowed or ()), "wrong adapter domain")
    recipe = Recipe(bridges, files["06-graph"], image=image) if "submit" in index else None
    require(not image or recipe is not None, "missing image recipe")
    check_history(index, rows, c.max_position_embeddings, allowed, recipe, image)
    return info, "0.8B" if c is full else "tiny"


def check_history(index, rows, maximum, allowed, recipe, image):
    """The input is a contiguous log per request incarnation. A new epoch starts a new history."""
    cursor = {}
    capture = 0
    for step, row in enumerate(rows):
        require(set(row) in (ROW, ROW | {"independent_returns"}), "unknown execution fields")
        require(
            all(type(row[k]) is list for k in ROW if k.endswith("_returns") or k == "views"),
            "invalid return sequence",
        )
        require(
            type(row["abort"]) is bool
            and type(row["quarantined"]) is bool
            and number(row["calls"])
            and number(row["replays"]),
            "invalid execution flags/counts",
        )
        require(not row["quarantined"] or step == len(rows) - 1, "reuse after quarantine")
        require(
            type(row["published"]) is dict and all(number(v) for v in row["published"].values()),
            "invalid publication",
        )
        frame, views = row["frame"], row["views"]
        fields = {"positions", "segments", "readouts"}
        require(set(frame) == fields | ({"axes"} if image else set()) and views, "wrong frame ABI")
        require(all(type(frame[k]) is list and all(map(number, frame[k])) for k in fields), "invalid frame")
        size = len(frame["positions"])
        require(size > 0 and (not allowed or size in allowed), "unsupported adapter rows")
        if image:
            require(
                size == 1 and frame["readouts"] == [0] and len(frame["axes"]) == 1,
                "single image decode row expected",
            )
            axes = frame["axes"][0]
            require(
                len(axes) == 3 and all(map(number, axes)) and len(set(axes)) == 1 and axes[0] < maximum,
                "invalid MRoPE axes",
            )
        for i, view in enumerate(views):
            require(set(view) == {"seq", "epoch", "length", "version"}, "wrong view fields")
            seq, epoch, length, version = (view[k] for k in ("seq", "epoch", "length", "version"))
            require(
                type(seq) is str and seq and number(epoch, 1) and number(length) and number(version),
                "invalid request identity or history",
            )
            count = frame["segments"][i + 1] - frame["segments"][i]
            require(length > 0 or not image, "image continuation requires history")
            require(length + count <= maximum, "position outside model context")
            rotary = frame["axes"][0][0] if image else length
            if seq in cursor:
                previous = cursor[seq]
                require(
                    epoch > previous[0] or previous == (epoch, length, version, rotary),
                    f"step {step}: stale epoch, history, version or rotary position",
                )
            published = seq in row["published"]
            advance = count if published else 0
            cursor[seq] = (epoch, length + advance, version + int(published), rotary + advance)
        require(row["host_returns"][:2] == ["pack", "acquire"], "model call before acquisition")
        graph = row["backend"] == "cuda-graph"
        fits = bool(
            recipe and size == 1 and frame["readouts"] == [0] and 0 < views[0]["length"] < recipe.capacity
        )
        if graph:
            require(
                fits and row["generation"] >= capture and type(row["waited"]) is bool,
                "invalid replay shape, capture or completion",
            )
            # CudaPlan.step invalidates the image on abort. Re-entry needs a new capture.
            capture = row["generation"] + int(row["abort"])
            if not row["waited"]:
                require(
                    row["host_returns"] == ["pack", "acquire"] and not row["private_returns"],
                    "host advanced before graph completion",
                )
        else:
            guard = row["guard"]
            require(
                row["generation"] is None and (guard in GUARDS if recipe else guard is None),
                "invalid eager fallback",
            )
            require(
                not recipe or guard == "placement" or (guard == "shape-or-capacity") != fits,
                "contradictory shape guard",
            )
            (hit,) = row["selected_returns"]
            require(hit["returned"] is True and number(hit["rows"]), "wrong adapter receipt")
        require(all(number(n, 1) for n in row.get("independent_returns", {}).values()), "invalid observer")
        if row["private_returns"]:
            require("invoke" in row["host_returns"], "private writes before invoke")
        if "stage" in row["host_returns"]:
            require(
                len(row["private_returns"]) == len(views) * len(index["stage_private"]), "incomplete stage"
            )
        require(not row["abort"] or "finish" not in row["host_returns"], "abort after finish")


def load(root):
    require(not root.is_symlink(), "linked archive directory")
    index = record(root / "origins.json")
    require(index["schema"] == "lowering@1", "expected lowering@1")
    require(
        ("submit" in index) == ("prepare" in index) == os.path.lexists(root / "06-graph.mlir"),
        "incomplete graph metadata",
    )
    names = STAGES + (("06-graph",) if "submit" in index else ())
    files = {n: read(root / (n + ".mlir")) for n in names}
    path = root / "execution.json"
    rows = []
    if os.path.lexists(path):
        rows = record(path)
        require(type(rows) is list and 0 < len(rows) <= 512, "empty or oversized execution log")
    info, shape = inspect_program(index, files, rows)
    return index, files, rows, info, shape


def csv_count(path, key, name, column):
    rows = csv.DictReader(io.StringIO(read(path)))
    (value,) = [row[column] for row in rows if row[key] == name]
    return int(value)


def media_trace(root, index, rows):
    """Only the trace_media.sh protocol identifies which invocations NVTX captured."""
    require(not (root / "probe").is_symlink(), "linked probe directory")
    bridge = record(root / "probe" / "bridge.json")
    target = bridge["target"]
    initial = bridge["transfer"]["restored"]
    capture = target["capture"]
    source = bridge["source"]["checks"][-1]
    steps = target["steps"]
    continuation = bridge["continuation"]
    digests = {s["file"]: s["sha256"] for s in index["stages"]}
    require(
        index["entry"] == model_ir.IMAGE_ENTRY
        and index["target"] == "torch-cuda"
        and bridge["revision"] == REVISION
        and bridge["device"] == "cuda"
        and target["recipe"] == digests["06-graph.mlir"]
        and target["bound"] == capture["bound"] == digests["05-bound.mlir"]
        and target["layout"] == index["layout"][:2]
        and target["encodes"] == 0
        and target["installs"] == 1
        and capture["effects"] == list(index["prepare"])
        and capture["sites"] == len(index["extend"])
        and capture["captured"] == sum(site.startswith("segment.") for site in index["submit"]),
        "foreign image trace",
    )
    require(
        len(rows) == target["calls"] == 7
        and len(steps) == 3
        and len(continuation) == 4
        and len(target["guards"]) == 2,
        "wrong trace_media invocation count",
    )
    require(
        source["state"] == initial["state"]
        and source["token"] == initial["token"]
        and source["end"] == initial["length"] == sum(initial["cuts"])
        and source["rotary"] == [initial["next"]] * 3
        and source["slots"] == initial["slots"] == 2 * len(index["stage_private"]),
        "incompatible restored history",
    )
    previous = initial
    seq = source["name"]
    for i, row in enumerate(rows):
        view = {k: previous[k] for k in ("epoch", "version", "length")}
        frame = row["frame"]
        require(
            same(row["views"], [dict(view, seq=seq)]) and same(frame["axes"], [[previous["next"]] * 3]),
            "handoff or rotary discontinuity",
        )
        if i < 2:
            guard = ("not-captured", "address-changed")[i]
            require(
                same(target["guards"][i], {"guard": guard, "calls": 1, "submitted": 0, "published": False})
                and row["guard"] == guard
                and not row["published"]
                and not row["abort"],
                "bad guard probe",
            )
            continue
        if i == 5:
            require(
                same(
                    target["failure"],
                    {
                        "at": "first segment",
                        "submitted": 1,
                        "calls": 1,
                        "published": False,
                        "recovery": "torch-eager",
                    },
                )
                and row["abort"]
                and not row["quarantined"]
                and row["submit_returns"] == ["update", "segment.0"]
                and row["generation"] == capture["generation"],
                "bad first-segment abort",
            )
            continue
        current = continuation[i - 2 if i < 5 else -1]
        require(
            not row["abort"]
            and current["input"] == previous["token"]
            and row["published"] == {seq: current["length"]}
            and current["next"] == previous["next"] + 1
            and current["version"] == previous["version"] + 1
            and current["epoch"] == previous["epoch"]
            and current["cuts"] == [*previous["cuts"], 1]
            and current["slots"] == initial["slots"],
            "bad committed continuation",
        )
        if i < 5:
            step = steps[i - 2]
            require(
                row["generation"] == capture["generation"]
                and step["backend"] == row["backend"] == "cuda-graph"
                and step["submitted"] == row["replays"] == capture["captured"]
                and step["guard"] == row["guard"]
                and step["effects"] == row["submit_returns"]
                and step["token"] == current["token"]
                and step["input"] == current["input"]
                and same(
                    step["frame"],
                    dict(frame, tokens=[step["input"]], past_splits=[0, previous["length"]], image_rows=[]),
                ),
                "mismatched image decode step",
            )
        else:
            require(row["backend"] == "torch-eager" and row["guard"] == "not-captured", "unexpected recovery")
        previous = current

    # verify_media_transfer.decode brackets exactly i=1,2, after the first formal step.
    return {**windows(root, rows, [3, 4]), "encodes": target["encodes"]}


def windows(root, rows, indices):
    """Join the aggregate only after the parent protocol has identified the exact steps."""
    observed = record(root / "observed.json")
    counts = [rows[i]["replays"] for i in indices]
    require(all(rows[i]["waited"] and not rows[i]["abort"] for i in indices), "incomplete window")
    kernels = observed["kernels_per_launch"]
    launches = csv_count(root / "stats_cuda_api_sum.csv", "Name", "cudaGraphLaunch", "Num Calls")
    spans = csv_count(root / "stats_nvtx_pushpop_sum.csv", "Range", ":rsi.image.submit", "Instances")
    require(
        spans == len(indices) == 2
        and launches == sum(counts) == len(kernels)
        and all(number(k, 1) for k in kernels)
        and kernels[: counts[0]] == kernels[counts[0] :]
        and number(observed["distinct_nodes"], 1)
        and observed["distinct_nodes"] <= sum(kernels[: counts[0]])
        and same(
            observed,
            {
                "runtime_launches": launches,
                "launches_per_range": counts,
                "kernels_per_launch": kernels,
                "graph_kernels": sum(kernels),
                "distinct_nodes": observed["distinct_nodes"],
                "same_nodes": True,
                "one_owner": True,
            },
        ),
        "inconsistent Nsight windows or activity counts",
    )
    return {
        "windows": indices,
        "kernels": [kernels[: counts[0]], kernels[counts[0] :]],
        "nodes": observed["distinct_nodes"],
    }


def project(root, *, trace=False, example=False):
    """Copy only the fields the viewer consumes. Never embed the enclosing bridge or profiler files."""
    require(not root.is_symlink(), "linked input directory")
    index, files, rows, info, shape = load(root / "lowering" if trace else root)
    profile = media_trace(root, index, rows) if trace else None
    labels = {}
    for row in rows:
        for view in row["views"]:
            key = view["seq"]
            if example:
                require(key in ("A", "B", "C", "R"), "unrecognized public fixture request")
            view["seq"] = labels.setdefault(key, key if example else f"Q{len(labels) + 1}")
        row["published"] = {labels[k]: length for k, length in row["published"].items()}
    sites = {s: dict(pair["source"], reads=[]) for s, pair in index["extend"].items()}
    for field in index["fields"]:
        for site, operand in field["uses"]:
            if site in sites:
                sites[site]["reads"].append([operand, field["role"], field["name"]])
    return {
        "shape": shape,
        "abi": index["entry"],
        "precision": index["precision"],
        "generation": index["generation"],
        "target": index["target"],
        "layout": index["layout"],
        "passes": index["passes"],
        "stages": {s["file"].removesuffix(".mlir"): s["sha256"] for s in index["stages"]},
        "ir": files,
        "sites": sites,
        "selected": SITE,
        "binding": index["extend"][SITE]["bound"],
        "artifact": index["artifact"],
        "writes": index["stage_private"],
        "effects": {k: v["effect"] for k, v in index["plan"].items()},
        "submit": list(index.get("submit", {})),
        "registered": info["registered"],
        "rows": rows,
        "profile": profile,
    }
