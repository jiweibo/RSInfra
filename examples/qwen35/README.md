# Qwen3.5-0.8B 文本推理

静态图文输入沿用下文的固定快照。另取同一版本的 `preprocessor_config.json`，按 [RFC 0025 的 CPU 和单卡命令](../../docs/image-language.md#6-可复制的命令) 构图、执行和检查。原有文本 `@1`、`@2` 入口继续用于下面的验证。

[RFC 0033](../../docs/ir-debugging.md) 提供[单文件离线调试页面](../ir-debug/README.md)。从仓库根目录运行 `python3 -I -S examples/qwen35/ir_debug.py --output build/ir-debug.html` 即可直接查看示例，无需本地权重。已有阶段归档时，用 `uv run --no-project --python 3.12 examples/qwen35/ir_debug.py --archive "$ARCHIVE" --output build/local.html` 导入，重复 `--archive` 比较两份计划。

[RFC 0032](../../docs/lowering-pipeline.md) 跟踪 Model、State 和 Engine 程序到真实调用的转换。运行 `uv run --no-project --python 3.12 examples/qwen35/lowering_demo.py --output build/lowering-demo` 可得到两份布局和实现不同的计划。给新输出目录追加 `--replay build/lowering-demo` 可重建并逐步对照。另见[离线检查](check_lowering.py)、[真实文本](verify_lowering.py)和[图文交接](verify_media_transfer.py)。

[RFC 0031](../../docs/state-transfer.md) 说明前缀、快照分支、检查点恢复与跨进程交接。运行 `uv run --no-project --python 3.12 examples/qwen35/state_demo.py --output build/state-demo` 可从一次真实的 4 项试算中导出恢复调用变换前后的 MLIR 和结果。另见[无权重反例](test_state_transfer.py)与[真实模型恢复](verify_recovery.py)。

[RFC 0030](../../docs/resource-effects.md) 说明资源读写、借用与完成。运行 `uv run --no-project --python 3.12 examples/qwen35/resource_demo.py --output build/resource-demo` 可在新目录导出绑定前后的 MLIR 和一次 CPU 执行记录。[专项测试](test_resources.py)覆盖间接写入、视图别名、旧代次、分支、拒绝、恢复和工作区复用。

[RFC 0029](../../docs/model-input.md) 汇总模型入口、位置、读出和媒体的约束。[无权重 CPU 示例](input_demo.py)可导出文本、LoRA、视觉、独立记忆及绑定后的 MLIR，核对第 34 行分支与 `71/15` 续接。[专项测试](test_model_input.py)检查输入来源、换序和同型误接。

[RFC 0028](../../docs/media-transfer.md) 用 [media_transfer_demo.py](media_transfer_demo.py) 演示缩小模型的分支、交接与独立视觉记忆恢复。[verify_media_transfer.py](verify_media_transfer.py) 用真实权重在两个进程之间转换布局并续跑，[verify_history.py](verify_history.py) 检查同一桶内冷、热请求的实际历史。[复现命令](../../docs/media-transfer.md#7-复现和检查顺序)包括设备验证和独立的图文 Nsight Systems 采集。

[RFC 0027](../../docs/media-chunks.md) 给出五项资源预算与图文 Chunked Prefill。运行 [chunk_demo.py](chunk_demo.py) 可以在无权重环境重放七轮调度。[verify_chunks.py](verify_chunks.py) 对照固定 Qwen 权重、同切分 Transformers、取消和精确前缀恢复，见[复现命令](../../docs/media-chunks.md#7-复现与验收)。

[RFC 0026](../../docs/media-fusion.md) 提供预计算图片组与按请求读取视觉记忆的独立例子。原图文验证可以加 `--media` 和一个新的输出目录，详见[复现命令](../../docs/media-fusion.md#固定权重与独立参考)。

## 计划驱动的分段 CUDA Graph

[设备计划与验收口径](../../docs/cuda-plan.md) 使用下文固定的 `MODEL`。CPU 独立执行捕获用的静态算子并对照 eager。单卡命令要求真实捕获和完整的七段提交，另用 Nsight Systems 验证两个步骤的设备记录。加 `--hf` 可在计时结束后用另一份 Transformers 模型验算，需预留额外显存。使用新目录，把计时与采集分开。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_cuda_plan.py
uv run --no-project --python 3.12 examples/qwen35/verify_cuda_plan.py "$MODEL" --device cpu --output build/cuda-plan-cpu
python examples/qwen35/verify_cuda_plan.py "$MODEL" --device cuda --repeat 16 --hf --output build/cuda-plan-hf
bash examples/qwen35/trace_plan.sh "$MODEL" build/plan-trace
```

## 独立 Draft 与 Target

[通用推测执行](../../docs/speculation.md) 复用原 `Session.trial`。小分布测试独立验证修正采样。真实运行使用下文固定的 `MODEL`，分别记录给定草稿、真实 Qwen 候选和单项采样，输出目录需要尚未创建。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_speculate.py
uv run --no-project --python 3.12 examples/qwen35/verify_speculate.py "$MODEL" --device cpu --output build/spec-cpu
python examples/qwen35/verify_speculate.py "$MODEL" --device cuda --output build/spec-gpu
```

## 两进程交接

[Placement 与状态交接](../../docs/transfer.md) 使用同机 `spawn`，每个进程独立加载固定权重、建立参数表和分页池。按下文准备 `MODEL` 后在仓库根目录运行。需为两个模型副本和临时快照预留内存。CUDA 模式只暴露一张获分配的 GPU。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_transfer.py
uv run --no-project --python 3.12 examples/qwen35/verify_transfer.py "$MODEL" --device cpu --output build/pd-cpu
python examples/qwen35/verify_transfer.py "$MODEL" --device cuda --output build/pd-gpu
```

`transfer.mlir` 和 `transfer.json` 记录实际计划与对照结果。状态包只通过内存管道传输。使用新的输出目录。

## 设备完成依赖

[异步依赖](../../docs/streams.md) 用独立的 `engine.streams@1` 对照同步参考。CPU 跑协议，CUDA 在一张已分配的设备上观测两个流的实际读写和等待。按下文准备固定 `MODEL`，从仓库根目录使用新的输出目录。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_streams.py
uv run --no-project --python 3.12 examples/qwen35/verify_streams.py "$MODEL" --device cpu --output build/streams-cpu
python examples/qwen35/verify_streams.py "$MODEL" --device cuda --output build/streams-gpu
```

## 多适配器验证

[核心契约](../../docs/core-contracts.md) 与 [Multi-LoRA](../../docs/multi-lora.md) 复用本目录的模型和分页状态。测试适配器从固定种子生成，没有训练过。按下文准备固定 `MODEL` 和 MLIR 21.1.8 的 `rsi-opt`，从仓库根目录执行。每次运行使用新目录。

```bash
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_core.py
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_lora.py
uv run --no-project --python 3.12 examples/qwen35/verify_lora.py "$MODEL" --device cpu --output build/lora-cpu
python3.12 examples/qwen35/check_lora.py build/lora-cpu --rsi-opt build/native/rsi-opt
# 已准备环境且只暴露一张获分配的 GPU 时运行
python examples/qwen35/verify_lora.py "$MODEL" --device cuda --output build/lora-gpu
```

`model.mlir`、`bound.mlir`、`plan.mlir`、`engine.mlir` 与 `lora.json` 在请求运行后写入。分别检查基础语义、真正绑定、计划、入口版本和逐段证据。下方的 `verify_revision.py` 仍用于无适配器的 18 轮与 36 步回归。

## 复现审查修订

按下节准备环境和固定快照。先读 [RFC 0013](../../docs/rule-publication.md) 的发布判据和 [RFC 0014](../../docs/binding-evidence.md) 的实调验收矩阵。下列命令在仓库根目录执行，输出目录必须是新目录。

```bash
uv run --no-project --python 3.12 examples/qwen35/verify_revision.py "$MODEL" --device cpu --output build/revision-cpu
python3.12 examples/qwen35/check_evidence.py --flow build/revision-cpu/candidate
# 在准备好且已获分配的单卡环境中执行
python examples/qwen35/verify_revision.py "$MODEL" --device cuda --output build/revision-gpu
```

新入口分别保存 `negative.json`、`baseline/`、`candidate/`、`replay/`、`continuous/`。单独运行 `verify_flow.py` 时可选择 `--implementation torch.mlp.up_first@1`。`--replay` 指向先前同设备、同实现的 v2 目录，执行器会从可信源码重新绑定并核对结果。

[架构](../../README.md) · [HF 导入契约](../../docs/hf-import.md) · [原有 CPU 与方言实验](../mlir/README.md)

在 NVIDIA H20 上，`generate.py` 已用官方权重完成单请求 BF16 文本生成。输入 `请只用一句话回答：中国的首都是哪里？` 得到 `北京。`，输出 ID 为 `[98116, 1710, 248046]`，末项是 `<|im_end|>`。`verify.py` 另行加载 Transformers 模型作为独立参考。

单行 Decode 另有[四后端状态衰减候选](../../docs/qwen35-backends.md)，通过 `--decay` 显式启用。PyTorch、Triton、独立 CUDA 和 IREE 生成的 PTX 都已在 H20 上完成整模 eager 和分段 Graph 验证。

[校正与读出融合](../../docs/qwen35-fusion.md) 可通过 `--fusion fused.update_readout@1` 显式启用。CPU 实现使用 IREE 运行时，H20 实现由 NVCC 独立编译。两条路径的数值和计时分别记录在 [RFC 0004](../../docs/qwen35-implementations.md)。

[本机 RSI Agent](../../docs/qwen35-rsi.md) 从融合实验观测生成受限 Transform 配方，按严格数值和配对计时决定是否保留新绑定。运行 `uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" --output build/rsi/new-run`，每轮使用新目录。

[RFC 0005](../../docs/model-state-engine-ir.md) 用 [check_prefix.py](check_prefix.py) 验证单序列试算 4 行后只接受前 2 行的状态恢复。它对比从原快照重放和仅裁剪 KV 两种结果，分别检查 48 个状态及下一步 logits。该实验独立于 GPU 性能验收。

## 使用 Engine IR

[Model IR](../../docs/model-ir.md)、[State IR](../../docs/state-ir.md) 和 [Engine IR](../../docs/engine-ir.md) 共用同一个 24 层 `@extend`。完成下方的环境与固定快照准备后，可在仓库根目录执行以下命令。第一条以 16 行为上限分块，在第一个请求开始 Decode 时加入第二个请求。`--limit` 限制每条请求生成的 token 数。

```bash
uv run --no-project --python 3.12 examples/qwen35/run_engine.py "$MODEL" \
  --prompt '请只用一句话回答：中国的首都是哪里？' --prompt '1+1 等于几？' --chunk 16 --limit 3
uv run --no-project --python 3.12 examples/qwen35/verify_engine.py "$MODEL" --device cpu --output build/engine-cpu
python examples/qwen35/check_engine.py build/engine-cpu
```

在准备好的单卡环境中，用 `python examples/qwen35/verify_engine.py "$MODEL" --device cuda --output build/engine-gpu` 单独核对混合批，不需要编译新 kernel。验证命令要求新的输出目录。原有 `generate.py`、`check.sh gpu` 和下文 Graph 实验继续使用单请求路径。

## 复现四层贯穿用例

[存储](../../docs/storage.md)、[调度](../../docs/scheduling.md)、[执行计划](../../docs/execution-plan.md)与[前缀及试算](../../docs/prefix-spec.md)的验收从同一份模型生成 18 轮实际记录。先按下节准备固定权重，输出目录每次使用新名称。GPU 分支在已经分配单卡且安装了下节依赖的环境运行。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace
uv run --no-project --python 3.12 examples/qwen35/verify_flow.py "$MODEL" --output build/flow-cpu
python3.12 examples/qwen35/check_flow.py build/flow-cpu --rsi-opt build/native/rsi-opt
python examples/qwen35/verify_flow.py "$MODEL" --device cuda --output build/flow-gpu
```

`check_flow.py` 可省略 `--rsi-opt` 做纯记录检查。真实数据移动为页池与连续张量的复制，注意力仍读连续张量，Graph 表示按事件解释的计划。对照使用独立单请求执行器与 Transformers，核对结果、所有状态和续跑。当前没有混合批的性能结论。

## 复现

在仓库根目录执行。使用已分配的一张 GPU。脚本要求只暴露这一张卡，至少剩余 10 GiB，PyTorch allocator 上限设为该卡容量的 8%。该限制按 H20 设置。小显存设备需另行评估。

```bash
# 不需要权重或 GPU 的导入、形状与绑定测试
uv run --no-project --python 3.12 examples/qwen35/test_import.py

# 选有足够空间的用户目录。已有相同环境可直接激活。
R=$(mktemp -d "${WORK:-$HOME}/rsinfra-qwen35.XXXXXXXX")
uv venv --python 3.12 "$R/.venv"
source "$R/.venv/bin/activate"
uv pip install --torch-backend=cu130 -r examples/qwen35/requirements.txt
export MODEL="$R/model"
export XDG_CACHE_HOME="$R/cache"
rev=2fc06364715b967f1860aea9cf38778875588b17
hf download Qwen/Qwen3.5-0.8B config.json tokenizer_config.json tokenizer.json chat_template.jinja \
  model.safetensors.index.json model.safetensors-00001-of-00001.safetensors \
  --revision "$rev" --local-dir "$MODEL"
```

如果当前网络只能访问 ModelScope，可从 Qwen 官方仓库获取相同文件。以下命令使用空的 `$MODEL` 目录。导入器会核对固定的六份 SHA-256，若 `master` 已变化则拒绝加载。

```bash
mkdir -p "$MODEL"
for f in config.json tokenizer_config.json tokenizer.json chat_template.jinja \
         model.safetensors.index.json model.safetensors-00001-of-00001.safetensors; do
  test ! -e "$MODEL/$f" || exit 1
  curl -fsSL --retry 3 "https://modelscope.cn/models/Qwen/Qwen3.5-0.8B/resolve/master/$f" \
    -o "$MODEL/$f.part" && mv "$MODEL/$f.part" "$MODEL/$f" || exit 1
done
```

在 GPU 租约内运行，`CUDA_VISIBLE_DEVICES` 由分配环境设置。实测使用 CUDA 13 兼容库，其他机器遵循其驱动配置。四后端验收需要 `nvcc`、Triton、`iree-compile` 和 `iree-run-module`。`MODEL` 指向本机快照的绝对目录。

```bash
# 完整 GPU 验收，依次验证四后端、原始执行器、分段回放和融合。
bash examples/check.sh gpu
```

完整验收在 `build/gpu-*` 下新建证据目录，最后用 [check_gpu_results.py](../check_gpu_results.py) 核对结果。四个后端任一缺失、发生回退或缺少关键计时样本都会让该检查失败。只需要生成文本或测试单个功能时可分开执行。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
python examples/qwen35/generate.py "$MODEL" --tune --prompt '请只用一句话回答：中国的首都是哪里？'
python examples/qwen35/verify.py "$MODEL" --output evidence
python examples/qwen35/check_prefix.py "$MODEL" --device cuda
```

省略 `--tune` 直接运行基线。默认 Decode 仍为 eager。`--decode graph` 可复用单步 CUDA Graph，`--decode static` 提供相同缓冲布局的 eager 对照。详见 [Decode 时间线与分段捕获](../../docs/qwen35-decode.md)。

```bash
python examples/qwen35/generate.py "$MODEL" --decode graph --buckets 64 128
```

`evidence/model.mlir` 是导入结果，`bound-*.mlir` 是实际绑定结果，`results.json` 含版本、输入与输出 ID、分步误差、实际站点调用、候选拒绝理由和原始时间样本。在已[构建 rsi-opt](../mlir/README.md#构建独立的-rsi-opt) 的主机上可复核所有模块。

```bash
for f in evidence/*.mlir; do
  build/native/rsi-opt "$f" --rsi-verify-program -o /dev/null || exit 1
done
```

## 计算与实现选择

- [hf_import.py](hf_import.py) 读取 `text_config`、索引和 safetensors header，检查配置、键、形状、源 dtype、共享权重与快照身份。488 个张量中取 320 个文本参数，明确排除 153 个视觉和 15 个 MTP 张量。`embed_tokens.weight` 同时供输出头使用。按 HF 指定的 BF16 加载策略转换包含 `A_log` 和线性注意力 norm 在内的 36 个 FP32 参数。
- [model_ir.py](model_ir.py) 生成含 24 层的 `@extend`。输入是单个未填充序列、绝对位置、权重和 48 个状态张量，输出是最后一行 logits 和更新后的状态。18 层 Gated DeltaNet 使用 4 列卷积历史和 FP32 递归矩阵。6 层全注意力使用 8 个 Q 头、2 个 KV 头、256 维 head、64 维部分 RoPE、Q/K 归一化与逐头输出门。纯文本的三个 MRoPE 坐标相同。
- [executor.py](executor.py) 使用 IREE 的 MLIR bindings 分析具名调用、SSA 数据流和形状，绑定阶段把 `func.call`、`arith.addf`、`arith.mulf`、`tensor.concat` 转为固定调用计划。[native.py](native.py) 是 PyTorch 基线。可选 CUDA 和 IREE 适配器仅替换已通过校验的局部调用。`rsi-opt` 复核站点与标准 MLIR 结构。缓存直接用函数式张量传递，原 `rsi.attend_append` 的页租约和提交语义仍属独立实验。`extend(ids, cache)` 返回新缓存，`cache=None` 启动新请求。
- [Implementation Framework](../mlir/framework.py) 从真实 `rsi.site` 匹配契约、签名、目标和行数。基线执行独立的 gate、up 和 down 投影。`1 ≤ P ≤ 64` 时还能递归分解 MLP，在校准时通过 `@pack_gate_up` 合并权重，运行时一次投影取得 gate 和 up。随后可选整段 `SiLU × up` 适配器或 `SiLU` 与 MLIR `arith.mulf` 两个步骤。SiLU 先舍入 BF16。未校准行数与不匹配的分支使用兼容基线。
- 每层先用真实归一化输入核对门控与 MLP 输出，要求与基线逐元素一致，再以 CUDA Event 计整段 MLP。预热 3 次，轮换顺序测 9 次并同步，比较中位数。整模另做交替 A/B，路径各预热 2 次、重复 6 次，使用同步前后墙钟。模型调用包含 Python 调度，排除导入、选型、预打包、分词和采样。decode 重用同一个只读前缀，测单步调用。

## H20 验收结果

原 MLP 候选实验使用 Python 3.12.13、PyTorch 2.11.0+cu130、Transformers 5.14.1、IREE 3.15.0，HF eager attention 和 PyTorch Gated DeltaNet。此表仅改变 MLP 绑定，两条路径都使用 eager Decode。固定 chat template，`enable_thinking=False`，两端使用同一组输入 ID、EOS 和 greedy 策略。下表为一次共享设备运行的中位数，单位 ms。

| 输入行数 | 输出 token 数，含 EOS | prefill 基线 / 选型 | 单步 decode 基线 / 选型 |
|---:|---:|---:|---:|
| 22 | 3 | 63.679 / 63.675 | 20.164 / 20.258 |
| 37 | 16 | 63.341 / 63.458 | 20.217 / 20.063 |
| 80 | 9 | 66.399 / 66.619 | 20.203 / 20.164 |

[固定提示](reference.py)共生成 28 个与 HF 一致的 token。第 0 层线性注意力、第 3 层全注意力、每步 logits 和所有层最终缓存对同路径 HF 的最大绝对误差均为 0。25 次无缓存前缀重算和三次分段 prefill 也分别与对应 HF 调用一致。逐 token 递推用于 decode，prefill 使用 64 行分块三角递推。计算顺序和 BF16 舍入会影响跨路径比较。缓存与全量重算最大绝对差 0.40625，最小 cosine 0.999727，首选 token 全部一致。跨路径回归要求首选 token 一致、最大绝对差 ≤ 0.5、相对 L2 ≤ 0.04、cosine ≥ 0.999。同路径零误差针对上述固定环境和提示。

80 行 prefill 的 24 个调用均按守卫回退。单个 MLP 选型有局部收益，整模结果随样本波动，尚无稳定加速结论。当前范围限固定快照、单卡、单请求、纯文本。尚未验证长上下文、视觉、MTP、分页、批调度和服务吞吐。
