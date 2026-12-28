"""Check a process-local Nsight Systems export from trace_decode.sh bindings.

Each NVTX range starts on a synchronized stream and ends after sampling the last
ID back to the CPU. This check counts device work, not Python capture calls.
"""

import argparse
import sqlite3
from pathlib import Path

KERNELS = {
    "torch": None,
    "triton": "rsi_decay_triton",
    "cuda": "rsi_state_decay",
    "iree": "decay_dispatch_0_elementwise_16x16384_f32",
    "split.update_readout@1": None,
    "fused.update_readout@1": "rsi_update_readout",
}


def audit(db):
    marks = db.execute("""
        SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
        WHERE n.end>n.start AND coalesce(n.text,s.value) LIKE 'rsi.binding.%'
        ORDER BY n.start
    """).fetchall()
    expected = {f"rsi.binding.{mode}.{name}" for mode in ("eager", "graph") for name in KERNELS}
    if len(marks) != len(expected) or {m[3] for m in marks} != expected:
        raise ValueError("expected one interval per mode and implementation")
    totals = {}
    for start, end, tid, label in marks:
        _, _, mode, name = label.split(".", 3)
        kernels = db.execute(
            """
            SELECT s.value, count(*), sum(coalesce(k.graphNodeId,0)!=0)
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.start>=? AND k.end<=? AND k.globalPid=? GROUP BY s.value
        """,
            (start, end, tid & ~0xFFFFFF),
        ).fetchall()
        (launches,) = db.execute(
            """
            SELECT count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id=a.nameId
            WHERE a.start>=? AND a.end<=? AND a.globalTid=? AND s.value LIKE '%GraphLaunch%'
        """,
            (start, end, tid),
        ).fetchone()
        graph = mode == "graph"
        custom = {n: (hits, nodes) for n, hits, nodes in kernels if n in KERNELS.values()}
        wanted = {KERNELS[name]: (54, 54 if graph else 0)} if KERNELS[name] else {}
        if not kernels or custom != wanted or launches != (21 if graph else 0):
            raise ValueError(f"{label}: received {custom} and {launches} graph launches")
        count = sum(n for _, n, _ in kernels)
        totals[mode, name] = count
        print(f"{label} kernels={count} graph_launches={launches} named_hits_and_nodes={custom}")
    for mode in ("eager", "graph"):
        delta = totals[mode, "split.update_readout@1"] - totals[mode, "fused.update_readout@1"]
        if delta != 3 * 18 * 2:
            raise ValueError(f"{mode} expected two fewer kernels per update, saw delta {delta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        audit(db)
