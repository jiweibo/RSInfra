# Qwen3.5 单行 Decode 的四后端候选

[模型与环境](../examples/qwen35/README.md) · [原有 Graph 和 Nsight Systems 分析](qwen35-decode.md)

## 验证范围

真实模型的入口为 `verify_backends.py`。它分别检查四种候选的构建、独立 stream、算子与整模回放，并按当前设备的实际计时选择。四种候选都已在单张 H20 上验证，计时与设备命中证据见 [RFC 0004](qwen35-implementations.md)。默认 eager 和分段 Graph 均可单独使用，只有显式指定 `--decay` 才启用这项实验。

## 调用点和绑定

`decoder.layers[*].linear_attention.state_decay` 对 18 层 Gated DeltaNet 共享一个单行实现。输入是连续 `FP32[1,16,128,128]` 的上一步递归状态和 `FP32[16]` 的每头衰减系数，结果为独立的同形张量。计算是 `out[0,h,k,v] = state[0,h,k,v] * scale[h]`。系数的指数运算、后续校正、状态提交都留在候选外，便于单独验证同一浮点乘法。

上轮 12 个 eager Decode 步的 `rsi.op.linear_attention` 共 216 个区间，每个固定 55 次 kernel 发射。按源码顺序和 kernel 类型定位 `exp` 后第一个 FP32 广播乘法，估计每次中位 2.624 µs，18 层合计每步平均 47.046 µs，占整组 1.990 ms 的约 2.36%。这是按旧 trace 的位置归因，缺少专属算子 NVTX，不能据此推断换后端的成本或收益。

[decay_ir.py](../examples/qwen35/decay_ir.py) 在原有已绑定 MLIR 副本上展开一次共享的 `@linear_attention` 函数，形成 `@decode_project → @decay → @decode_finish`。既有 Registry 按 `rsi.site`、契约、目标、签名和行数匹配，`Executor.lower` 从实际 MLIR 的 SSA 操作数生成调用。原 MLP 选型保留。只有单行入口被替换，其他行数继续走原始路径。

| 候选 | 编译与执行 |
|---|---|
| `torch` | 同一 MLIR 分解的 FP32 `torch.mul` 基线 |
| `triton` | [Triton kernel](../examples/qwen35/decay_triton.py) 首次运行时 JIT，按 head 读取系数 |
| `cuda` | [CUDA C++](../examples/qwen35/decay.cu) 用 NVCC `--cubin -lineinfo` 独立编译，经 CUDA Driver 启动 |
| `iree` | [linalg.generic](../examples/qwen35/decay.mlir) 由 IREE CUDA 后端生成 VMFB 和同一 dispatch 的 PTX。先用 `iree-run-module` 验证 VMFB，再把 PTX 加载到当前 CUDA context，直接在调用方 stream 上启动 |

[适配器](../examples/qwen35/decay_kernels.py) 用 PyTorch 分配和持有输入输出。CUDA 与 IREE 使用同一 Driver API 调用方式，加载不同的二进制、入口与发射参数。IREE 3.15.0 在实测环境下用 `sm_90` 或 `sm_90a` 缺少 GPU target 配置，故用 `sm_80` 前向兼容 PTX。该 PTX 内部 ABI 限当前固定编译产物，核对内容摘要后才传递三个设备指针，使用 2048 个 block、每 block 32 线程。编译输出改变会拒绝候选。整模路径没有调用独立 VM 的主机数组转换，也没有让 IREE 的私有 stream 接管 PyTorch 显存。

[选择器](../examples/qwen35/decay_backends.py) 从真实 prefill 后第一步收集 18 份输入，先检查分解前后 logits 与状态，再在副本上比对 FP64 乘后舍入到 FP32 的参考。检查结果别名、输入不变、布局与设备、独立 stream 和两组不同输入的实际 replay。校准发生在正式捕获前。不可用、编译失败、数值错误或不兼容的候选记录拒绝原因。自动选择按 eager 与 graph 各自的中位数，平局先保留 PyTorch。显式指定失败时回退并记录原因，无法建立安全基线则终止。真实生成前还用私有前缀试跑一步，检查完整 logits 与所有状态。此验证只面向仓库内可信候选，不能隔离恶意 kernel 或从设备上下文损坏中恢复。

## 复现命令

在已独占分配的一张 GPU 上复用[前一阶段环境](../examples/qwen35/README.md)，使 `nvcc`、`iree-compile`、`iree-run-module` 可用。Triton 使用与 PyTorch 匹配的版本，本次 H20 环境为 3.6.0。输出目录用每轮新建的临时目录。

```bash
out=$(mktemp -d)
python examples/qwen35/verify_backends.py "$MODEL" --output "$out/checked"
python examples/qwen35/generate.py "$MODEL" --decay auto --decode graph --artifacts "$out"
python examples/qwen35/generate.py "$MODEL" --decay cuda --decode eager --artifacts "$out"
python examples/qwen35/verify.py "$MODEL" --output "$out/original"
python examples/qwen35/verify_decode.py "$MODEL" --output "$out/graph.json"
```

[verify_backends.py](../examples/qwen35/verify_backends.py) 会分别强制验证四种绑定。通过的候选才进入整模比较。检查 22/37/80 行三组固定提示的 28 个 token、每步 logits、两个 mixer 及最终 48 个状态值。Graph 另检查 96 次跨桶连续重放。`checked/results.json` 分别记录注册、构建、stream、捕获验证、失败与回退、模型验证和原始时间。检查 `validation` 和 `selected` 确认实际后端，不能把回退路径算入候选。选择器的代价以 18 次真实形状调用一组，预热 5 轮后轮换计 32 轮，前后同步并折算每次微秒。Graph 组用固定缓冲一次重放 18 次 dispatch。整模用 37 行提示和相同绑定、前缀、token，预热 3 轮、轮换重复 12 轮。单步和从已分词输入生成到 EOS 的墙钟时间均单独报告。采集与准备成本不计入稳态。

本机 CPU 可运行的命令如下。权重按相同 SHA-256 检查，最后一项需要固定快照。CPU 的 IREE 适配器包含主机复制，专用于数值检查。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_decay.py
uv run --no-project --python 3.12 examples/qwen35/verify_decay_cpu.py "$MODEL"
```

本阶段没有做 kernel 调参。可在获得计数器访问的独占测试环境用 [profile_decay.py](../examples/qwen35/profile_decay.py) 对固定的第 0 层真实输入采一次 NCU。设置 `--clock-control none --cache-control none --profile-from-start off --set full -k regex:rsi_state_decay -c 1`，按次隔离 `harness`、`reports`、`analysis`。如计数器不可用，保留诊断并继续无 profiler 测量。[相邻子图的融合实验](qwen35-fusion.md) 保留独立的状态衰减绑定，先验证校正外积、状态相加与乘 Q 的联合实现。
