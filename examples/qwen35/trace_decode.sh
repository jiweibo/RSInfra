#!/usr/bin/env bash
set -euo pipefail
mode=${1:?pass eager, graph or bindings}
case "$mode" in
    eager|graph|bindings) ;;
    *) echo 'Unknown trace mode' >&2; exit 2 ;;
esac
model=${2:?pass the snapshot directory}
nsys=${NSYS:-nsys}
# Use a private short socket path even when /tmp/nvidia belongs to another account.
scratch=$(mktemp -d /tmp/rsi-ns.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch"
output=$(mktemp -d "timeline-${mode}-XXXXXXXX")
"$nsys" --version | tee "$output/version.txt"
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --cuda-trace-scope=process-tree --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none \
    -o "$output/trace" python -u examples/qwen35/trace_decode.py "$model" \
    --mode "$mode" --output "$output/request.json"
"$nsys" export --type=sqlite --output="$output/trace.sqlite" "$output/trace.nsys-rep"
"$nsys" stats -r cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_pushpop_sum,cuda_kern_exec_sum \
    --format csv --output "$output/stats" "$output/trace.sqlite"
ls -lh "$output"
