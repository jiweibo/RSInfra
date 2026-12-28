# Qwen3.5 单行 Decode 的递归状态校正与读出融合

[固定快照与依赖](../examples/qwen35/README.md) · [四后端状态衰减](qwen35-backends.md) · [原 Decode 实验](qwen35-decode.md)

**状态**　真实 Qwen3.5-0.8B 已在 Apple M5 和 NVIDIA H20 上通过逐步差分。CPU 的双输出 IREE dispatch 省掉一个完整的外积临时张量，未显示稳定加速。H20 通过单个 CUDA kernel 执行相同的三步运算。两种设备的实测与选择依据见 [RFC 0004](qwen35-implementations.md)。默认保持原实现。

## 重放入口

在仓库根目录执行，`MODEL` 指向[官方固定快照](../examples/qwen35/README.md#复现)。脚本会检查六份文件的 SHA-256。`verify_fusion.py` 根据 `--device` 使用本机 IREE 或 CUDA 适配器。每轮写入一个全新目录，若候选被拒绝则保留诊断并让验收失败。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_fusion.py
out=$(mktemp -d)
uv run --no-project --python 3.12 examples/qwen35/verify_fusion.py "$MODEL" \
  --device cpu --steps 96 --output "$out/cpu"
```

在已安装[模型依赖](../examples/qwen35/requirements.txt)的环境中，也可独立指定同一站点的实现。`--fusion` 未指定时，原始入口与 `--decay` 选型仍可单独使用。

```bash
python examples/qwen35/generate.py "$MODEL" --device cpu \
  --fusion split.update_readout@1 --artifacts "$out"
python examples/qwen35/generate.py "$MODEL" --device cpu \
  --fusion fused.update_readout@1 --artifacts "$out"
```

在已分配的一张 H20 上使用 Python 3.12、PyTorch CUDA、NVCC 及 IREE 环境，运行条件沿用[分段 Graph](qwen35-decode.md)。

```bash
python examples/qwen35/verify_fusion.py "$MODEL" --device cuda --steps 96 --output "$out/cuda"
python examples/qwen35/generate.py "$MODEL" --device cuda --decode graph \
  --fusion fused.update_readout@1 --artifacts "$out"
```

### RSI Agent 可记录的字段

[可执行的 RSI Agent](qwen35-rsi.md) 使用这一组记录选择变换方向。在已有 `build/fusion/confirmed/result.json` 和 `build/fusion/rounding.json` 时可传入 `--history build/fusion`，其余环境可直接使用随源码提供的观测摘要。

`result.json` 的 `candidate` 包含实现 ID、基线 ID、契约、站点、源文件摘要、行数、验证步数与目标。`selection` 记录实际绑定与拒绝原因。`cases` 记录固定输入和实际输出，`continuous` 保留连续步数和 replay 数，`timings` 保留交替原始样本。两个 `.mlir` 文件是各自实际绑定的全模型副本。独立生成命令另存 `selection.json`。Agent 复测时应对齐快照、payload 摘要、设备和实现绑定，核对进程退出码、`selection.selected`、用例与时序完整性。出现回退时不能把耗时归给请求的候选。

## 为什么选这三步

旧 H20 时间线包含 12 个 eager Decode 步，每步 18 个 `rsi.op.linear_attention`，每区间 55 个 kernel。按源码执行顺序和 kernel 名称推断，零起始编号 36–38 分别是校正外积、状态加法、乘 Q。这三步合计每个模型步约 103.51 µs，含前后校正与规约的 32–39 约 353.79 µs。完整 Gated DeltaNet 组的 1.99 ms 包括投影、卷积等其他工作。位置归因没有独立子图 NVTX，不代表可兑现的 GPU 收益。

令 `D` 为已衰减状态，`C` 为校正向量。`K、Q、V、C` 的形状为 `[1,16,128]`，`D、S、P` 为 `[1,16,128,128]`，全部是 FP32。每头独立，行轴是 key，列轴是 value。

```text
C = (V - sum_key(D * K[..., None])) * beta[..., None]

# 本次融合边界
O[k,v] = round32(K[k] * C[v])
S[k,v] = round32(D[k,v] + O[k,v])
P[k,v] = round32(S[k,v] * Q[k])

readout = sum_key(P)
```

- `@decay` 在边界之前，已有四种单算子绑定可以保留。校正向量依赖第一次规约，读出依赖新状态。两个 `sum_key` 都沿用原 PyTorch 实现，以保留累加顺序。读出之后的 BF16 舍入、归一化和门控也未改变。
- [fusion.py](../examples/qwen35/fusion.py) 在模型的 `@decode_finish` 内建立 `@correction → @update_readout → @readout_sum`。Registry 依据 `qwen35.update_readout_fp32@1`、站点、签名、设备和单行 guard 绑定。分解版实际执行 `@outer → arith.addf → @weight`。融合版的 `O` 只在标量或向量寄存器中使用。两个输出相互独立，不得覆盖四个输入。上层继续决定何时将新状态交给下个 step。
- [CPU MLIR](../examples/qwen35/update_readout.mlir) 用一个双输出 `linalg.generic`，通过 IREE `llvm-cpu`、`local-sync`、DLPack 交换张量。IREE 3.15.0 在 arm64 曾把普通 `mulf` 和 `addf` 收缩为带旧状态的 FMA。现在用 `math.fma(K,C,+0.0)` 明确先舍入外积，随后单独 `addf` 和 `mulf`。同路径比较使用 `torch.equal`，正负零按数值相等。该适配器依赖锁定版本的 DLPack buffer view 接口。
- [CUDA C++](../examples/qwen35/update_readout.cu) 每个线程计算一个元素，用 `__fmul_rn`、`__fadd_rn`、`__fmul_rn` 保持原舍入点。复用 CUDA Driver 适配器，PyTorch 分配输出，按当前 stream 发射。没有调参、修改时钟或采集 NCU。

## 验收和安全回退

`prepare` 在独立前缀上验证未融合分解，取 18 份真实输入副本校验形状、FP32、设备、连续性、64 字节对齐、输入不可变、结果有限和无输出重叠，再检查整模单步 logits 和全部缓存。CUDA Graph 模式还会跨 stream 测试更换输入后的重放，在私有前缀上检查整模重放。校验或构建失败时退回已经验证的分解，分解也不可用则保留原模型。Graph 准入失败退回 eager。运行中的设备故障不保证可恢复，不能悄悄重试已写入的真实请求。

[verify_fusion.py](../examples/qwen35/verify_fusion.py) 使用 22、37、80 行的三条固定提示，检查相同的 28 个 greedy token、每步 logits、第 0 层和第 3 层 mixer，以及每步两方案与最终 HF 的全部 48 个状态。长序列从 22 行追加相同的 96 个固定输入，两方案逐步对照，复查初态未变。该段验证连续状态，独立 HF 生成只针对前述三条提示。

子图计时以 18 层真实输入为一组，预热 5 轮、交替 32 轮。整模使用相同 37 行前缀，预热 3 轮、交替 12 轮，CPU 每轮各执行第一个 Decode 步。CUDA 验证脚本按每轮 15 步、逐次同步分别测 eager 和 7 段 Graph，另计从分词后输入到生成 EOS 的完整请求。单步耗时排除导入、首次编译、校准和采样。整段计时包含 prefill、采样和停止判断。子图计时包含调用和运行时交接。统计不能外推到服务、并发或不同设备。

### 本机两轮结果

以下为 Apple M5、PyTorch 2.11.0、Transformers 5.14.1 与 IREE 3.15.0 的 CPU 实测。PyTorch 使用 4 个线程，IREE 使用 `local-sync`。时间为中位数，单位 ms。

| 工作量 | 第一轮分解 | 第一轮融合 | 复测分解 | 复测融合 |
|---|---:|---:|---:|---:|
| 18 层子图一组 | 2.053 | 2.414 | 2.022 | 2.363 |
| 整模单步 Decode | 1133.391 | 1135.174 | 1136.227 | 1140.893 |

两次运行的子图中位耗时分别增加 17.63% 和 16.86%。整模单步分别增加 0.16% 和 0.41%，接近测量波动，不能判定有整模加速。两轮都通过 28 个 token 差分和额外 96 步连续状态检查。运行中保持原 PyTorch 求和次序。把旧状态直接合进外积 FMA 的变体在 18 层均有舍入差异，已被试跑拒绝并回退。要判断 CPU 端是否受 DLPack 交接、运行时调度或单线程执行影响，需要另外控制这些变量。

可另用对应版本的 IREE CLI 核对生成的 VMFB。`--print_device_statistics` 应显示 `dispatch count=1`，两个输出共 2,097,152 字节。未融合路径另有一个 1,048,576 字节外积张量，消除的是每次调用的临时张量，不等于降低了相同大小的整模峰值。

```bash
iree-run-module --device=local-sync --module="$out/cpu/update_readout.vmfb" \
  --function=update_readout --input=1x16x128x128xf32=1 --input=1x16x128xf32=2 \
  --input=1x16x128xf32=3 --input=1x16x128xf32=4 \
  --expected_output=1x16x128x128xf32=7 --expected_output=1x16x128x128xf32=28 \
  --print_device_statistics=true
```
