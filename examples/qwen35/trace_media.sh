#!/usr/bin/env bash
# Profile exactly two post-warmup steps in the spawned image decoder. The sampler stays off.
set -euo pipefail
model=${1:?pass the snapshot directory}
processor=${2:?pass preprocessor_config.json}
out=${3:?pass a new directory}
mkdir "$out"
nsys=${NSYS:-nsys}
scratch=$(mktemp -d /tmp/rsi-image.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
"$nsys" -v | tee "$out/version.txt"
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-trace-scope=process-tree --cuda-graph-trace=node --kill=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out/trace" \
  python -u examples/qwen35/verify_media_transfer.py "$model" --processor "$processor" \
    --device cuda --output "$out/probe" --profile --lowering "$out/lowering"
"$nsys" export --type=sqlite --output="$out/trace.sqlite" "$out/trace.nsys-rep"
"$nsys" stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_pushpop_sum \
  --format csv --output "$out/stats" "$out/trace.sqlite"
python -c '
import json, sqlite3, sys
from pathlib import Path
out = Path(sys.argv[1])
report = json.loads((out / "probe/bridge.json").read_bytes())
steps = report["target"]["steps"][1:]
if [s["submitted"] for s in steps] != [7, 7] or report["target"]["encodes"]:
    raise SystemExit("unexpected image decode path")
with sqlite3.connect((out / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
    calls = db.execute("SELECT r.start,r.end,r.globalTid,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                       "JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE ? ORDER BY r.start",
                       ("%GraphLaunch%",)).fetchall()
    spans = db.execute("SELECT n.start,n.end,n.globalTid FROM NVTX_EVENTS n "
                       "LEFT JOIN StringIds s ON n.textId=s.id WHERE coalesce(n.text,s.value)=? "
                       "AND n.end>n.start ORDER BY n.start", ("rsi.image.submit",)).fetchall()
    kernels = db.execute("SELECT globalPid,start,end,graphNodeId,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL "
                         "WHERE graphNodeId != 0 ORDER BY start").fetchall()
observed = []
for a, b, tid in spans:
    observed.append(sum(a <= x and y <= b and owner == tid for x,y,owner,_ in calls))
# CUPTI stores the process portion in the high bits of globalTid. Match each graph
# launch to graph kernel activities in the very same process, then compare node sets.
nodes = [sorted(node for pid,_,_,node,correlation in kernels
                if correlation == cid and pid == (tid & ~0xffffff)) for _,_,tid,cid in calls]
summary = {"runtime_launches": len(calls), "launches_per_range": observed,
           "graph_kernels": len(kernels), "distinct_nodes": len({k[3] for k in kernels}),
           "kernels_per_launch": list(map(len, nodes)), "same_nodes": nodes[:7] == nodes[7:],
           "one_owner": len({k[0] for k in kernels}) == 1}
print(json.dumps(summary, indent=2))
if (len(calls) != 14 or observed != [7,7] or not all(nodes) or not summary["same_nodes"]
        or not summary["one_owner"] or sum(map(len, nodes)) != len(kernels)):
    raise SystemExit("image plan and physical launches disagree")
' "$out" | tee "$out/observed.json"
