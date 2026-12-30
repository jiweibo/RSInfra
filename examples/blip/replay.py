"""Replay the measured BLIP scenario with the Python 3.9+ standard library."""

import argparse
import copy
import gzip
import hashlib
import json
import math
import re
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen35"))
from ir_debug import offline_page

EXAMPLE = "17cef7b5881669edd3a9c4576ec4c86e89f24d9402cd25bf430d6935d8c216be"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def read(path, *, bundled=False):
    with gzip.open(path, "rb") as f:
        data = f.read(1_048_577)
    require(len(data) <= 1_048_576, "oversized BLIP receipt")
    if bundled:
        require(hashlib.sha256(data).hexdigest() == EXAMPLE, "unrecognized BLIP example")
    return json.loads(data, object_pairs_hook=unique)


def structure(report):
    """Hold this scenario and ABI fixed. Accept different CPU rounding, not a different lineage."""
    data = copy.deepcopy(report)

    def digest(value):
        require(re.fullmatch("[0-9a-f]{64}", value), "invalid tensor digest")
        return "sha256"

    def number(value):
        require(type(value) in (int, float) and math.isfinite(value), "invalid measurement")
        return 0

    images = data["images"]
    require(
        images["A"]["memory"] != images["B"]["memory"] and data["last_logit_delta"] > 0,
        "missing image contrast",
    )
    data["last_logit_delta"] = number(data["last_logit_delta"])
    # Actual byte comparisons against Transformers run only in verify_blip.py.
    # Here repeated observations of the same cut must be internally identical.
    computed, committed = {}, {}
    for step in data["steps"]:
        for i, v in enumerate(step["views"]):
            seq = v["seq"]
            source = "A" if seq == "R" else seq
            require(step["memory"][i] == images[source]["memory"], "memory routed to another request")
            step["memory"][i] = source
            check = step["checked"][seq]
            target = v["length"] + step["frame"]["segments"][i + 1] - step["frame"]["segments"][i]
            key = (source, target)
            observed = (check["score"], check["logits"], check["cross"])
            require(computed.setdefault(key, observed) == observed, "different repeated calculation")
            key = (source, check["length"])
            require(
                committed.setdefault(key, check["self"]) == check["self"], "different repeated checkpoint"
            )
            check["logits"] = digest(check["logits"])
            check["score"] = number(check["score"])
            for field in ("cross", "self"):
                check[field] = list(map(digest, check[field]))
    for image in images.values():
        image["projections"] = list(map(digest, image["projections"]))
        for name in ("memory", "encoded"):
            image[name] = digest(image[name])
        for name, value in image["split"].items():
            require(
                value >= 0 and (name != "changed_self_slots" or type(value) is int and value <= 24),
                "invalid split",
            )
            image["split"][name] = number(value)
    for key, value in data["versions"].items():
        require(re.fullmatch(r"[0-9A-Za-z.+_-]{1,48}", value), "invalid package version")
        data["versions"][key] = value.split("+")[0]
    return json.dumps(data, sort_keys=True, allow_nan=False)


def replay(archive=None):
    sample = read(HERE / "example.json.gz", bundled=True)
    if archive is None:
        return sample
    current = read(archive / "example.json.gz")
    require(structure(current) == structure(sample), "different BLIP program, input, version or execution")
    for name, source in sample["ir"].items():
        with (archive / (name + ".mlir")).open("rb") as f:
            require(f.read(1_048_577) == source.encode(), "different stage " + name)
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local verify_blip.py output for the same scenario")
    parser.add_argument("--output", type=Path, required=True, help="new offline HTML file")
    parser.add_argument("--ir-dir", type=Path, help="new directory for the four embedded programs")
    args = parser.parse_args()
    try:
        data = replay(args.archive)
        page = offline_page(HERE, {"run": data, "bundled": args.archive is None})
        require(not args.output.exists(), "output already exists")
        if args.ir_dir:
            args.ir_dir.mkdir(parents=True)
            for name, source in data["ir"].items():
                require(
                    hashlib.sha256(source.encode()).hexdigest() == data["digests"][name],
                    "IR digest mismatch",
                )
                with (args.ir_dir / (name + ".mlir")).open("xb") as f:
                    f.write(source.encode())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(page)
    except (
        OSError,
        EOFError,
        zlib.error,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        parser.error(str(exc)[:240])
    print(args.output)


if __name__ == "__main__":
    main()
