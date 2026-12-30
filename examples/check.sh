#!/usr/bin/env bash
# Run from any directory. GPU mode expects a prepared environment and one allocated device.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-cpu} in
  cpu)
    python3 -I -S examples/blip/test_replay.py
    for test in mlir/check mlir/test_framework mlir/test_packed_extend models/test_models models/test_distributed blip/test_blip qwen35/test_import qwen35/test_packed_model qwen35/test_model_input qwen35/test_resources qwen35/test_image qwen35/test_media qwen35/test_chunks qwen35/test_media_transfer \
                qwen35/test_state_ir qwen35/test_state_transfer qwen35/test_lowering qwen35/test_ir_debug qwen35/test_storage qwen35/test_schedule qwen35/test_plan \
                qwen35/test_prefix_spec qwen35/test_safety qwen35/test_binding qwen35/test_core qwen35/test_streams qwen35/test_transfer qwen35/test_speculate qwen35/test_cuda_plan qwen35/test_matrix qwen35/test_lora qwen35/test_engine_ir \
                qwen35/test_flow qwen35/test_timeline qwen35/test_decay qwen35/test_fusion qwen35/test_rsi; do
      uv run --no-project --python 3.12 "examples/$test.py"
    done
    if [[ -n ${RSI_OPT:-} ]]; then
      uv run --no-project --python 3.12 examples/mlir/demo.py --rsi-opt "$RSI_OPT"
      for fixture in attend-append packed-extend stage-pair engine-step storage schedule plan private-stage prefix-spec lora-merge streams transfer speculate cuda-plan moe composition distributed model-input resources state-recovery image-layout media cross-attention media-schedule media-step media-transfer; do
        "$RSI_OPT" "examples/mlir/$fixture.mlir" \
          '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
      done
    fi
    ;;
  gpu)
    : "${MODEL:?Set MODEL to the absolute path of the pinned Qwen3.5-0.8B snapshot}"
    mkdir -p build
    out=$(mktemp -d build/gpu-XXXXXXXX)
    echo "Evidence directory $out"
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
    python examples/qwen35/verify_backends.py "$MODEL" --output "$out/backends"
    python examples/qwen35/verify.py "$MODEL" --output "$out/original"
    python examples/qwen35/verify_decode.py "$MODEL" --output "$out/graph.json"
    python examples/qwen35/verify_fusion.py "$MODEL" --device cuda --steps 96 --output "$out/fusion"
    python examples/check_gpu_results.py "$out/backends/results.json" "$out/original/results.json" \
      "$out/graph.json" "$out/fusion/result.json"
    ;;
  *) echo 'Usage: bash examples/check.sh [cpu|gpu]' >&2; exit 2 ;;
esac
