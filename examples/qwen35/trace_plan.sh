#!/usr/bin/env bash
# Two post-warmup @submit calls. No system sampling, process-tree CUDA tracing only.
set -euo pipefail
model=${1:?pass the snapshot directory}
output=${2:?pass a new output directory}
mkdir "$output"
nsys=${NSYS:-nsys}
scratch=$(mktemp -d /tmp/rsi-plan.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
"$nsys" -v | tee "$output/version.txt"
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-trace-scope=process-tree --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none \
  -o "$output/trace" python -u examples/qwen35/verify_cuda_plan.py "$model" \
  --device cuda --output "$output/probe" --trace-only
"$nsys" export --type=sqlite --output="$output/trace.sqlite" "$output/trace.nsys-rep"
"$nsys" stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_pushpop_sum \
  --format csv --output "$output/stats" "$output/trace.sqlite"
"${PYTHON:-python}" -c '
import json, sqlite3, sys
from pathlib import Path
out = Path(sys.argv[1])
with sqlite3.connect((out / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
    rows = db.execute("SELECT s.value, COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                      "JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE ? GROUP BY s.value",
                      ("%GraphLaunch%",)).fetchall()
    kernels = db.execute("SELECT COUNT(*), COUNT(DISTINCT graphNodeId) "
                         "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId != 0").fetchone()
print("Graph launches", rows, "kernel activities and distinct node IDs", kernels)
steps = json.loads((out / "probe/cuda-plan.json").read_text())["profiled_launches"]
if steps != [7, 7] or sum(n for _, n in rows) != 14 or not kernels[1]:
    raise SystemExit("profile and plan disagree")
' "$output" | tee "$output/observed.txt"
