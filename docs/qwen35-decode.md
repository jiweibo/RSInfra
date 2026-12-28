# Qwen3.5-0.8B 的 CUDA Graph Decode

[模型、依赖与权重](../examples/qwen35/README.md) · [执行器](../examples/qwen35/executor.py) · [分段捕获](../examples/qwen35/decode_graph.py) · [回归](../examples/qwen35/verify_decode.py)

## 使用

在已分配的单张 CUDA 设备上运行，`MODEL` 指向固定快照。在仓库根目录执行。

```bash
python examples/qwen35/generate.py "$MODEL" --decode graph --buckets 64 128 \
  --prompt '请只用一句话回答：中国的首都是哪里？'
python examples/qwen35/verify_decode.py "$MODEL" --output graph-check.json
python examples/qwen35/bench_decode.py "$MODEL" --warmup 3 --repeat 12 --output abc.json
```

默认 `--decode eager` 保持原有函数式缓存，`static` 使用独立固定缓冲逐算子执行，`graph` 使用同样的静态缓存和分段 CUDA Graph。`--tune` 在建立 DecodeSession 前完成候选校准。基准和 nsys 两种模式均固定未校准的 `torch.mlp` 绑定，避免重新选型引入变量。一次性短请求建议保留默认，常驻模型可在完成选型后预热并复用同一个 session。

```python
from decode_graph import DecodeSession

decoder = DecodeSession(runner, "graph", buckets=(64, 128))
for capacity in decoder.buckets:
    decoder.prepare(capacity)  # 可选。未预建的桶在首次使用时准备。
for ids in requests:
    tokens = runner.generate(ids, max_new_tokens=20, eos_ids=eos, decoder=decoder)
print(decoder.counts, decoder.preparation)
```

代码沿用 `generate.py` 的 import 路径。每个 session 串行处理请求，绑定到建立它的 CUDA stream 和当前单行 MLIR 计划。切换权重、单行绑定或 stream 后应使用新 session。`begin(prefix)` 重置请求，`step(token)` 读取一个 int64 token，`snapshot()` 返回独立的有效状态副本。不要并发写入同一 session。

## 捕获边界

1. Prefill 仍调用 `Executor.extend`。`DecodeSession` 读取相同的已绑定 MLIR。只替换全注意力的 KV 存储和有效前缀读取，保留原 MLP、Gated DeltaNet、RoPE、归一化和共享词表头。首次准备在独立缓冲和 side stream 上预热三次，完成捕获后才装入请求前缀。捕获失败会明确报错。
2. 选择能容纳**追加后长度**的最小桶。RoPE 位置与 KV 写入索引来自同一设备张量。单步更新每个全注意力层的 K/V 槽位，18 层线性注意力的卷积历史和 FP32 递归矩阵也在图内更新。跨桶只迁移有效前缀，清空余量。超过最大桶后复制当前有效缓存，后续走原 eager，计入 `fallback_capacity`。
3. 首版对整桶做填充并把无效分数设为 `-inf`，在有效长度 28 时静态 eager 与完整图都出现 0.125 的 logits 最大绝对差。保留同路径零误差要求。现方案在 6 层全注意力各切一次，只把 `[0, length+1)` 的有效 K/V 交给原精确长度的打分、softmax 与 V 聚合。单行因果可见性由切片保证。每次 `step` 重放 7 段图，图外还保留 token 和位置写入、有效长度与桶选择、6 次结果衔接、返回 logits 副本以及推理循环中的采样、取回 ID 和停止判断。
4. `replay` 计完整单步，`cudaGraphLaunch` 计图段。回归覆盖 3 条固定提示共 28 个 token，其中 3 个由 prefill 预测，25 个由 Graph Decode 预测。逐步对照 eager、独立 HF 的 logits、两个 mixer 输出与最后 48 个有效状态。另从 22 行起逐步追加固定输入到 132 行，检查 106 次连续 replay 和 4 次显式回退、跨桶、无效输入、输出寿命以及顺序请求重置。长序列是强制输入一致性检查，独立 greedy 生成另测。

## 时间线复现

[采集脚本](../examples/qwen35/trace_decode.sh)需要 `nsys`，实测版本 2026.1.1。每次写入独立 `timeline-<mode>-XXXXXXXX`。只跟踪被启动进程树的 CUDA 与 NVTX，关闭 CPU 采样和上下文切换跟踪。权重、MLIR 绑定、Graph 初始化和两轮完整预热都在 `cudaProfilerStart` 前。窗口内固定 37 行提示，一次 prefill 和 12 个连续 greedy 步，每步含 `argmax` 及 `.item()`。

```bash
export NSYS=/path/to/nsys  # 已在 PATH 时可省略
bash examples/qwen35/trace_decode.sh eager "$MODEL"
bash examples/qwen35/trace_decode.sh graph "$MODEL"
# 替换为本次产生的两个目录名。分析只需标准库。
python examples/qwen35/analyze_decode.py "$EAGER_DIR/trace.sqlite" --output eager.json
python examples/qwen35/analyze_decode.py "$GRAPH_DIR/trace.sqlite" --output graph.json
python examples/qwen35/test_timeline.py
```

脚本保留 `.nsys-rep`、SQLite、请求与版本信息，以及 `cuda_api_sum`、`cuda_gpu_kern_sum`、`cuda_gpu_mem_time_sum`、`nvtx_pushpop_sum`、`cuda_kern_exec_sum` CSV。原始统计混合 prefill 与 decode。[SQLite 分析](../examples/qwen35/analyze_decode.py)只选 `rsi.decode.*`，按同一进程和主线程分步，合并重叠的 kernel、memcpy 和 memset 区间。`gpu_gap_us` 表示本进程没有记录到这些 GPU 活动的时间。`model_without_gpu_or_api_us` 还排除 CUDA API 区间，可能包含 Python、框架调度、线程抢占与采集开销。主机、API 与 GPU 会重叠，不能直接相加。节点级 tracing 明显影响 `cudaGraphLaunch`，仅用于归因。

## 无 profiler 的 H20 对照

单张共享 H20、BF16、batch 1，各路径预热三轮，按三种模式的六种排列各运行两次，每个样本使用 CUDA 同步前后墙钟。单步输入是同一批原始 eager 生成的 token，每轮从相同前缀开始。整段生成从 tokenized prompt 开始，包含 prefill、缓存装入、实际 greedy 采样与停止判断，排除分词、加载、校准与首次准备。下表为 `p50 / p95`，单位 ms，P95 采用最近秩，12 次生成的 P95 就是样本最大值。

| 输入 / 输出行数 | 模式 | 单步 Decode | 整段生成 |
|---|---|---:|---:|
| 37 / 16 | eager | 20.135 / 20.871 | 366.314 / 378.579 |
| 37 / 16 | static | 20.422 / 26.621 | 371.345 / 444.435 |
| 37 / 16 | graph | 4.828 / 4.887 | 135.182 / 139.361 |
| 80 / 9 | eager | 20.186 / 22.540 | 227.264 / 238.131 |
| 80 / 9 | static | 20.452 / 20.984 | 230.240 / 309.319 |
| 80 / 9 | graph | 4.835 / 4.880 | 104.732 / 108.128 |

共同 prefill 中位数分别为 62.088 和 65.225 ms。两档 Graph 首次准备分别为 143.187 和 128.919 ms，包含约 42 ms 的捕获，额外常驻 tensor 分配约 52.12 与 52.87 MiB。在这些固定提示上，静态缓存本身未降低单步延迟。分段 replay 将相同计算的逐步主机提交缩减为 7 次图提交与约 50 次普通发射。冷启动、共享 GPU 和不同实现绑定会改变收益。未验证并发服务、其他设备或更大桶。

## 从时间线选下一个优化目标

同一组 12 步，`analyze_decode.py` 从 `rsi.decode.*` 得到以下每步均值。表中时间单位为 ms，采集过程包括 NVTX 和 node 级追踪，性能判断使用上面的无 profiler 对照。

| 指标 | eager | graph |
|---|---:|---:|
| NVTX 步长 / 本进程 GPU 活动并集 | 34.075 / 3.911 | 6.735 / 4.116 |
| GPU 活动间隙占步长 | 88.52% | 38.88% |
| CUDA API 调用 / 其中发射类 | 4143 / 1978 | 127 / 57 |
| kernel / 其中图节点 | 1978 / 0 | 1978 / 1928 |
| 模型区间没有 GPU 活动或 CUDA API 的时间 | 21.008 | 0.233 |
| 主机准备未与 GPU 重叠时间 | 0.042 | 0.063 |
| 采样中的流同步次数 / 同步时长 | 1 / 0.013 | 1 / 0.635 |

`stats_cuda_api_sum.csv` 的 84 次 `cudaGraphLaunch` 对应每步 7 次，SQLite 显示其余 50 次为普通 kernel 发射。Graph 的流同步时间大部分与 GPU 工作重叠，只有约 0.122 ms 落在本进程 GPU 空隙中。不要把同步时长直接当作可消除开销。

按 eager 的 `rsi.op.*` 区间和 `correlationId`，每步 18 个 Gated DeltaNet 共 990 个 kernel，GPU 时长合计 1.990 ms。输入、MLP 前与最终 RMSNorm 共 490 个 kernel，合计 0.686 ms。MLP 144 个 kernel，合计 0.468 ms。后续先用独立实现对照 Gated DeltaNet 的更新与门控归一化，再评估残差加法与 RMSNorm 融合。任何改变 BF16 舍入顺序、FP32 递归状态或有效前缀可见性的候选都应先过差分回归。图外动态 attention 可评估长度感知的实现，先复测长度 28 的反例。
