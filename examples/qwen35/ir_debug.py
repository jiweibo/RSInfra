# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.11.0", "iree-base-compiler==3.15.0", "iree-base-runtime==3.15.0", "ml-dtypes", "numpy"]
# ///
"""RFC 0033. Build a self-contained offline IR debugger. The included example needs only Python 3.9+."""

import argparse
import ast
import base64
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
UI = HERE.parent / "ir-debug"
EXAMPLE = "4f76d7f31b67e2d23e83e65ded1dd3def780fb26c6c1d9a03f582f1d3bf3d07e"

# Only these local symbols may supply source text. Never resolve paths from the data.
SYMBOLS = {
    "model_ir": ["program"],
    "packed_model": ["PackedModel.__init__", "mix", "segment_rms", "segment_mlp"],
    "native": ["rms", "positions", "attention", "delta", "mlp"],
    "image_model": ["inject", "mrope"],
    "engine_ir": ["Engine._finish"],
    "packed_binding": ["build", "up_first"],
    "plan": ["Plan._dispatch"],
    "lowering": ["lower_stage", "specialize_plan"],
    "state_ir": ["Batch._private_values", "stage_module"],
    "paged": ["PagedStore._transfer", "PagedBatch.finish", "lower_storage"],
    "cuda_plan": ["CudaPlan.admit", "CudaPlan.step", "Launch.segment", "Launch.wait"],
    "lowering_evidence": ["observation"],
    "lowering_demo": ["exercise"],
    "verify_media_transfer": ["fail_and_recover", "decode"],
}


def sources():
    result = {}
    for module, names in SYMBOLS.items():
        text = (HERE / (module + ".py")).read_text(encoding="utf-8")
        tree = ast.parse(text)
        for name in names:
            node = tree
            for part in name.split("."):
                (node,) = [item for item in node.body if getattr(item, "name", None) == part]
            result[module + "." + name] = {
                "location": f"examples/qwen35/{module}.py:{node.lineno}",
                "text": "\n".join(text.splitlines()[node.lineno - 1 : node.end_lineno]),
            }
    return result


def example_bytes(mixed, text, trace):
    """Rebuild the public projection from reviewed RFC 0032 artifacts, without paths or raw logs."""
    from debug_archive import project

    runs = [project(text / name, example=True) for name in ("candidate", "baseline")]
    runs += [project(mixed / "candidate", example=True), project(trace, trace=True, example=True)]
    return json.dumps(runs, separators=(",", ":"), allow_nan=False).encode()


def example():
    with gzip.open(UI / "example.json.gz", "rb") as f:
        data = f.read(4 << 20)
    if hashlib.sha256(data).hexdigest() != EXAMPLE:
        raise ValueError("example version or digest mismatch")
    return json.loads(data)


def checksum(text):
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def render(runs, *, bundled=False):
    return offline_page(UI, {"runs": runs, "example": bundled, "source": sources()})


def offline_page(ui, payload):
    # Escape HTML delimiters even inside an inert application/json script. The UI uses text nodes.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = (ui / "page.html").read_text(encoding="utf-8")
    script = (ui / "viewer.js").read_text(encoding="utf-8")
    style = (ui / "viewer.css").read_text(encoding="utf-8")
    return (
        template.replace("{{js-hash}}", checksum(script))
        .replace("{{css-hash}}", checksum(style))
        .replace("{{style}}", style)
        .replace("{{script}}", script)
        .replace("{{data}}", data)
    )


def export_ir(root, runs):
    """Export the exact inspected bytes, without opening paths from the manifest."""
    root.mkdir(parents=True)
    for i, run in enumerate(runs):
        dest = root / str(i)
        dest.mkdir()
        # Keys come from check_lowering.STAGES or the pinned, reviewed example.
        for stage, text in run["ir"].items():
            data = text.encode()
            if Path(stage).name != stage or hashlib.sha256(data).hexdigest() != run["stages"][stage]:
                raise ValueError("unexpected IR filename or contents")
            with (dest / (stage + ".mlir")).open("xb") as out:
                out.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, action="append", default=[], help="lowering@1 directory, repeatable"
    )
    parser.add_argument(
        "--media-trace", type=Path, help="trace_media.sh root, including probe and NVTX summaries"
    )
    parser.add_argument("--ir-dir", type=Path, help="also export the verified stage MLIR into a new directory")
    parser.add_argument("--output", type=Path, required=True, help="new HTML file")
    args = parser.parse_args()
    bundled = not (args.archive or args.media_trace)
    try:
        if bundled:
            runs = example()
        else:
            if len(args.archive) + bool(args.media_trace) > 8:
                raise ValueError("at most eight runs per report")
            from debug_archive import project

            runs = [project(root) for root in args.archive]
            if args.media_trace:
                runs.append(project(args.media_trace, trace=True))
        page = render(runs, bundled=bundled)
        if args.ir_dir:
            if args.output.exists():
                raise FileExistsError(args.output)
            export_ir(args.ir_dir, runs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(page)
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(f"{type(exc).__name__} {str(exc)[:240]!a}")
    print(f"{args.output} · {len(runs)} 份计划 · {sum(len(r['rows']) for r in runs)} 条执行记录")


if __name__ == "__main__":
    main()
