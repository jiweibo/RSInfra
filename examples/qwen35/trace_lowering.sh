#!/usr/bin/env bash
# Compare two eager and two graph steps, after capture and before fault injection.
set -euo pipefail
model=${1:?pass a pinned model directory}
out=${2:?pass a new directory}
mkdir "$out"
nsys=${NSYS:-nsys}
export TMPDIR
TMPDIR=$(mktemp -d /tmp/rsi-lowering.XXXXXXXX)
trap 'rm -rf -- "$TMPDIR"' EXIT
"$nsys" -v | tee "$out/version.txt"
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --kill=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$out/trace" python -u examples/qwen35/verify_lowering.py "$model" \
  --device cuda --output "$out/probe" --profile
"$nsys" export --type=sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep"
"$nsys" stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_pushpop_sum \
  --format csv --output "$out/stats" "$out/trace.sqlite"
python -c '
import json, sqlite3, sys
from pathlib import Path
out = Path(sys.argv[1])
records = json.loads((out / "probe/candidate/execution.json").read_bytes())
replays = [r["replays"] for r in records if r["waited"]]
with sqlite3.connect((out / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
    counts = db.execute("""
        SELECT coalesce(n.text,s.value), count(distinct CASE WHEN api.value LIKE "%GraphLaunch%"
            THEN r.correlationId END), count(k.start),
            sum(CASE WHEN k.graphNodeId != 0 THEN 1 ELSE 0 END)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid=n.globalTid
            AND r.start>=n.start AND r.end<=n.end
        JOIN StringIds api ON api.id=r.nameId
        LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId=r.correlationId
            AND k.globalPid=(r.globalTid & ~16777215)
        WHERE coalesce(n.text,s.value) IN ("rsi.lowering.graph", "rsi.lowering.eager")
        GROUP BY n.start,n.globalTid ORDER BY n.start
    """).fetchall()
print(json.dumps({"columns":["range","graph_launches","correlated_kernels","graph_kernels"],
                  "observed":counts}, indent=2))
if len(replays) != 2 or len(counts) != 4:
    raise SystemExit("missing windows")
for i, (label, launches, kernels, graph) in enumerate(counts):
    if i%2:
        if label != "rsi.lowering.graph" or launches != replays[i//2] or not graph:
            raise SystemExit("unconfirmed graph")
    elif label != "rsi.lowering.eager" or launches or not kernels or graph:
        raise SystemExit("unconfirmed eager")
' "$out" | tee "$out/observed.json"
