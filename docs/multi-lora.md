# RFC 0016 · Multi-LoRA 的动态参数与状态身份

[RFC 0017](streams.md) 和 [RFC 0018](transfer.md) 复用本版本的有效权重与分段数值契约，分别验证设备完成以及独立 Prefill、Decode 进程的状态转移。

**第一组 P0，可执行原型**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [核心契约](core-contracts.md) · [原始模型](model-ir.md) · [快照与前缀](prefix-spec.md) · [绑定和实调证据](binding-evidence.md)

## 1. 为什么模型之外的参数仍要进入契约

假设三个请求的 token、位置和基础模型完全相同，只有一个权重增量不同。第一次 MLP 之后的 hidden 会不同，随后每层的 K/V、卷积和递归状态都可能改变。把适配器名记在日志里，既不能改变计算，也不能判断两条请求是否能共享快照。这里以第 0 层 `up_proj` 为唯一目标，检验三个约束。

1. 一个 `@extend` 同时处理不同的有效参数。改变选择只改变本轮 SSA 实参，不重新导入 24 层模型。
2. 适配器属于只读参数，不能授予写权；消费了它的状态必须保留相应的身份。已处理的历史不可在原地换成另一种参数语义。
3. 计划声明、实际投影所读的矩阵、参考端的独立公式和下一步状态必须相互印证。

范围限定固定的 Qwen3.5-0.8B 文本路径、单宿主所有者、同步单流。示例适配器是可复现的非零测试矩阵，**未经训练**。没有实现 PEFT 文件导入、多个目标叠加、量化、专用低秩 kernel、异步卸载、跨设备交接或新 Graph 捕获。

## 2. 数学语义和资源声明

唯一目标为 `model.language_model.layers.0.mlp.up_proj.weight`，使用站点 `decoder.layers[0].mlp`。基础权重 W 以 `[out,in]` 连续存储。令 `I=1024`、`O=3584`、`r` 为低秩维度，`s` 为**最终乘数**。若外部来源使用 `alpha/r`，由加载者在交给本接口前换算。实现不再除一次 rank。

```text
W       : bf16[O,I]
A       : f32[r,I]
B       : f32[O,r]
D       = matmul_fp32(B,A)
W_eff   = bf16(f32(W) + s * D)
up_i    = linear_bf16(x_i, W_eff_i)
mlp(x)  = linear_bf16(silu(linear_bf16(x,gate)) * concat(up_i), down)
```

0 号选择直接使用 W。这里固定先合并权重再舍入的数值规则 `fp32-merge-bf16-linear@1`。在激活侧另算两个低秩乘法再相加可能引入不同的舍入，未经新契约及严格验证不能替换。[lora-merge.mlir](../examples/mlir/lora-merge.mlir) 用 `tensor.dim`、`linalg.matmul`、`linalg.generic`、`arith.extf` 和 `arith.truncf` 表达同一公式，可单独编译到 IREE CPU。主机加载器在模型所在设备用 PyTorch 合并。测试因子取可精确表示的二进制分数，便于用独立外积和核验。未证明任意因子在不同设备、规约或浮点设置下均可逐位互换。

| 字段 | 类型和约束 | 来源与消费者 |
|---|---|---|
| `name, version` | 非空名称、同名严格递增的正整数 | `AdapterStore.install` 生成不可变、按对象身份比较的句柄。旧版本可与新版本共存到最后一个读者退出 |
| `target, rank, scale` | 完整模型键去除固定语言模型前缀后的相对键，`1≤r≤min(I,O,64)`，有限的非零 float，`abs(s)≤65536` | 绑定时检查。64 是本原型的容量限制；无适配器走 0 号选择 |
| `a,b` | CPU FP32、连续、有限、精确匹配两个维度 | 复制后物化矩阵。原因子可释放或改变。合并后若非有限或舍入后与 W 完全相同，拒绝注册 |
| `digest` | Program、基础模型代际、名称、版本、目标、rank、scale、数值规则、因子内容、目标基础及有效权重字节的 SHA-256 | 用于证据比对。完整模型身份另含 checkpoint、其余权重及 Store。不能凭相同摘要伪造本地授权 |
| `adapter_ids` | `tensor<?xi32>`，长度 B，宿主连续段的选择编号 | `AdapterStore.parameters` 按工作项顺序构造。第 i 项只控制 `[segments[i],segments[i+1])` |
| `effective` | `tensor<?x3584x1024xbf16>`，首维 K 是本步用到的非空版本数 | 当前设备上的只读连续表，按存活目录次序去重。1 到 K 映射到 `effective[id-1]`，0 不占表项。编号不跨步复用 |

一个有效矩阵占 `3584×1024×2 = 7340032` 字节。当前保留每个版本的合并矩阵，调用前还要复制本步选中版本到表，额外占 `K×7340032` 字节。此方案让选择、所有权和数学参考易于检查，以内存和复制成本换取简单的 ABI。只保留 A/B 更节省常驻空间，但需要新的运行时参数布局、rank 分组及数值证明。

## 3. 可检查的 Model 与 Plan 连接

`PackedModel(c, weights)` 仍生成 `qwen35.packed_extend@1`。显式 `lora=True` 选择 `qwen35.packed_extend@2`，保留前 373 个输入和原 49 个返回值，在参数末尾追加上述选择向量及有效权重表。`rsi.parameter` 指明它为哪个已有 `rsi.weight` 提供受限特化。`engine.step@1` 的工作表、状态票据和结果 ABI 不变；`@invoke` 的 `rsi.model` 必须精确引用 v2，禁止把旧步骤硬接到新模型。

以下片段摘自 `verify_lora.py` 导出的 `model.mlir`。完整函数含 375 个参数。`%arg2` 是 `segments`，`%arg3` 是同型的 `readouts`，不能互换。`%arg10` 是基础上投影权重。`%arg373` 和 `%arg374` 不参加其他层的选择。

```mlir
%5 = call @segment_rms(%4, %arg8, %arg2) {rsi.site = "decoder.layers[0].post_norm"} : (tensor<?x1024xbf16>, tensor<1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
%6 = call @lora_mlp(%5, %arg9, %arg10, %arg11, %arg2, %arg373, %arg374) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>, tensor<?xi32>, tensor<?xi32>, tensor<?x3584x1024xbf16>) -> tensor<?x1024xbf16>
%7 = arith.addf %4, %6 : tensor<?x1024xbf16>
```

实际 Plan 的 `dispatch` 由 MLIR 属性绑定生成。

```mlir
%2 = call @event(%1) {rsi.bind = "decoder.layers[0].mlp", rsi.effect = "produce.updates", rsi.impl = "torch.lora_mlp", rsi.operator = "qwen35.packed.lora_mlp@1", rsi.site = "dispatch", rsi.symbol = "lora_mlp"} : (index) -> index
```

[Registry 绑定](../examples/qwen35/packed_binding.py) 检查 `Implementation` 的声明、目标、实际函数和辅助投影函数源码，复用 `materialize` 和 `lower`。`bound.mlir` 只将上述站点改为 `@mlp_selected`。`@lora_mlp` 内只对 up 投影逐段选择，gate、逐元素计算和 down 投影共用 T 行。其余 23 个 MLP 各一次处理 T 行。因果 mixer 沿用 RFC 0006 的段内处理，v2 的归一化也保留单段规约形状。每个逻辑模型站点仍只调用一次，不能将一次模型调用理解成只发射一个 kernel。

### 静态、绑定和运行时责任

| 阶段 | 拒绝条件 | 失败前后的可见状态 |
|---|---|---|
| MLIR verifier 与 [rsi-opt](../compiler/rsi-opt.cpp) | 形参类型、错误目标、重复或丢失选择向量、`segments` 误接、表形状或消费站点不符 | 无设备操作。`@2` 要求所有 49 个归一化调用消费同一段表 |
| `verify_model`、Registry、Engine | 模型版本不同，错误 `rsi.impl`、契约、权重连接或 `@invoke` 声明 | 拒绝绑定。旧的 `torch.mlp` 不能冒充动态参数实现 |
| `install`、`open` 与前缀查询 | 版本倒退、伪造句柄、非法因子、错误目标、快照所属参数不匹配 | 不改变旧资源。普通缓存未命中时可以从空历史重算；显式传错 pin 必须拒绝 |
| `Batch.extend`、`check_parameters` | 选择越界、维度或设备错误、表项数量不符、合法数字指向其他序列或矩阵错误 | 在调用模型之前中止并释放预留，不能用基础模型冒充候选 |
| `stage` 到 `finish` | 授权失效、引用冲突、取消、完成失败 | 仍按原规则逐序列一次提交全部 48 槽。取消保持原状态，已发射分支不自动重试 |

## 4. 身份、失效与回收

```mermaid
flowchart LR
  L[校验因子与合并] --> H[版本句柄]
  H --> A[每序列固定的只读引用]
  A --> T[按段构造编号和表]
  T --> F[执行及完成]
  F --> S[发布或丢弃]
  S --> K[完整前缀 pin]
  K --> B[同一版本的新读者]
  B --> T
  S --> C[关闭序列]
  K --> E[淘汰缓存]
  C --> R[无读者后释放]
  E --> R
```

- [Session](../examples/qwen35/prefix_spec.py) 的 `open(...,adapter=h)` 将版本固定在该序列上。工作项带原 view，重排按 view 反查句柄。取消递增 epoch，保留旧前缀和有效权重；旧回调及旧 view 失效。当前没有原地切换。要换版本必须关闭并在新 epoch 从空历史重建，或者命中新版本自己的完整快照。
- 快照兼容要求相同模型代际、权重实体、参数句柄、位置、切分、数值策略、布局、实现和状态契约。`remember`、`lookup`、`branch` 以及直接用 `pin` 打开快照均检查权重身份。`None` 只匹配无适配器。即使 A、B 的前几层或 K/V 偶然相等也不能绕过检查。目录只在当前 Store 有效，保守拒绝跨实例共享。
- `close` 与 `unpin` 分别释放序列和缓存读者。存在任一使用者时 `release` 必须失败，同名版本号释放后不能倒退。按步构造的表和编号由 Batch 保留到流完成并参加别名检查。当前只有同步单流。异步版本还须让参数表、页、产物和完成依赖一起延长到最后消费者。
- 本版动态表的基址和内容都可能改变，`capture_trace` 拒绝 v2，guard 返回 `dynamic-parameters`，真实执行为 eager。不能借用 v1 的 Graph。未来需要同时固定或更新基址、选择表、内容代际、布局与模型实例并验证完成次序。未来 PD 还须传递有效参数的完整身份、数值和切分历史，校验目的端兼容和完整 48 槽，再确认所有权。`adapter_ids`、本地对象和设备地址都不是跨主机身份。

## 5. 复核输入、执行及反例

[真实验收](../examples/qwen35/verify_lora.py) 使用固定 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`。三个请求都从 `[248045,846,198]` 开始。测试矩阵由 `torch.Generator(device="cpu").manual_seed(seed)` 先后产生 A 和 B，每项为 `(2×randint(0,2)−1)/8`。red v1 使用 seed 17、rank 2、scale 1；blue v1 使用 seed 29、rank 4、scale 0.5；red v2 使用 seed 31、rank 2、scale 1。基模型不变。这些输入专门用于观察参数影响，生成的文本和预测 ID 不代表质量。

| 步骤 | 顺序、段边界和编号 | 独立核对 |
|---|---|---|
| mixed | A、B、N，`[0,3,6,9]`，`[1,2,0]`，读 `[2,5,8]` | 同一前缀分别使用 red、blue、基础 W。对照上投影、末行、greedy ID 与 48 个状态 |
| reorder-cancel | N、B、A，`[0,1,2,3]`，`[0,2,1]` | 逐序列输入上次的预测。B 取消，旧长度为 3，epoch 变 2，无输出。N、A 独立推进到 4 |
| resume | B、F、N，`[0,1,2,3]`，`[2,1,0]` | B 从 3 继续；F 只读复用 A 的 red v1 前缀并追加同一输入，48 槽与已推进的 A 完全相同 |
| next | B、A、N，`[0,1,2,3]`，`[2,1,0]` | 分别输入 17、36、7，继续核对各自完整历史 |
| rebuild | 关闭 A 和 F 并淘汰旧 pin，A 用 red v2 重建，`[0,3]`，`[1]` | 拒绝旧句柄和跨版本命中，重新对照参考。最后关闭所有序列并释放适配器和 32 组页 |

验证者使用独立 `sum(outer(B[:,j],A[j,:]))` 计算有效权重，逐次观察真实 `project` 返回并核对它读取的权重、真实行数与矩阵乘法结果。每个序列的 HF 参考只改独立 HF 实例的第 0 层 up 投影，保持独立历史和同样切分。每个可见结果都逐元素检查 logits、贪心 ID、每个槽的 shape、dtype、有限值和数值。单独记录改变适配器后的差值，与参考误差分开。取消项核对原快照和下一步。独立 HF 调用在被测 `@extend` 之外。

[缩小模型测试](../examples/qwen35/test_lora.py) 还会保留正确标签和索引，故意让投影只用 W，确认结果退化到基线且无法通过有效权重的状态对照。其他负例覆盖合法范围内选错矩阵、无效编号、非法 rank、错误目标、非有限或空增量、伪造和过期引用。权重表被调换时模型调用次数为 0。验证者也检查 IREE CPU 独立编译的 `@merge` 与实际物化的 BF16 矩阵。`check_lora.py` 用固定测试输入检查归档的调用链、读出和版本。离线检查无法代替真实模型和独立数值重跑。

## 6. 实测与数值边界

使用 Python 3.12、PyTorch 2.11.0、Transformers 5.14.1、IREE 3.15.0。H20 运行 CUDA 13.0。以下两张表的语义不同，第一张是在固定输入下**改变参数**得到的差值，第二张是相同参数对照独立参考的误差。

| 同一输入上的比较 | CPU logits 最大绝对差 | H20 logits 最大绝对差 | 首步不同状态槽 |
|---|---:|---:|---:|
| red v1 对基础 W | 12.078125 | 12.1875 | 两端均 46/48 |
| blue v1 对基础 W | 2.599609375 | 2.6630859375 | 两端均 46/48 |
| red v1 对 blue v1 | 11.94921875 | 11.9453125 | 两端均 46/48 |
| red v2 重建对 red v1 | 9.875 | 9.8828125 | 此项只统计跨版本 logits，各版本另验各自的 48 槽 |

第 0 层先执行 GDN，再执行目标 MLP。第 0 层的两个槽不应被本次参数选择改变。两端首步实际差异均从第 1 层开始，槽号恰为 2 至 47。三个请求相对原上投影的最大绝对差在 CPU 上依次为 `1.001953125 / 0.6796875 / 0`，H20 上为 `1.001953125 / 0.67578125 / 0`。无适配器的 N 走原 W。

| 设备 | 首步 A / B / N 的 greedy ID | 12 次成功发布对 HF 的 logits 最大绝对差 | 每次发布的 48 槽 | 退出时空闲页 |
|---|---|---:|---|---:|
| CPU arm64 | 220 / 1 / 3710 | 0 | 全部逐元素相等 | 32/32 |
| NVIDIA H20 | 220 / 1 / 3710 | 0 | 全部逐元素相等 | 32/32 |

每个设备在五个步骤各调用一次模型。第一步 `T=9`，24 个 MLP 的输入均为 `[9,1024]`，包括一次实际 `lora_mlp` 和 23 次原生 MLP 返回。该次动态 MLP 内有 3 个实际上投影返回，各 3 行。步骤总计有 13 条序列尝试，12 次发布和一次 B 丢弃。取消后 B 的旧快照未变，续跑预测为 248046；同一 red v1 快照的分支 F 续跑预测为 220。另一次故意交换合法编号的尝试在发射前失败，不计入五步。

### 6.1 为什么 v2 还显式传段表给 RMSNorm

初版将不同序列直接平铺为 `[T,1024]` 做归一化。9 行混合输入在 CPU 通过，在 H20 的 N 上与独立 HF 发生了 `0.1875` 的末行 logits 最大差异，严格验证失败。逐站点追踪时，单独 3 行一致，6、9、12 行的首个分歧均在 `decoder.layers[2].post_norm`。只改变矩阵乘法的行分块没有消除分歧。

因此 v2 使用 `@segment_rms(x,weight,segments)`，在每个站点按段恢复 `[1,q,1024]` 的归约形状，再拼成 T 行。保留原始输入和数值门槛。最终验收额外固定该层实际 hidden 与权重，在同一设备上单独重算平铺和分段两种表达。H20 的 N 有 1 个 BF16 值不同，最大差 `0.001953125`；CPU 为 0。`lora.json` 的 `flat_rms_control` 记录该对照。证据定位到归一化的形状敏感性，未把差异归因于某个未追踪的底层 kernel。尚未证明任意形状或其他后端均可保持相等。

### 6.2 旧路径与兼容

原 v1 Model IR 摘要仍为 `4280a2653039643747783ef617b8720b6cd9c5cf46789eeaee87767bdda6aae3`。v2 的显式 ABI 使模型摘要变为 `c2258b65fe7d1742993d4adf81bd4b5e5660471620b64b4cc2211ed23e270166`。它在两个设备及五步之间不变，换版只改变运行时表。CPU 和 H20 的 `bound.mlir` 摘要分别以 `2c95b8adab2f` 和 `565df3c19aa1` 开头，设备目标不同。旧绑定、旧快照和旧捕获不能直接移入 v2。

本轮另用 [verify_revision.py](../examples/qwen35/verify_revision.py) 重跑无适配器的默认、`up_first`、独立重放各 18 轮及 36 步连续存储。按同设备同切分与旧结果对照。整段 11 行和 8+3 分块仍是不同计算条件，这项对比不能替代 Multi-LoRA 的同路径验证。所有结果均为正确性实验，不推断吞吐或端到端收益。

## 7. 复现与迁移

按[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)准备 MLIR 21.1.8，按[模型说明](../examples/qwen35/README.md#复现)设置 `MODEL`。在仓库根目录执行，验证输出要求新目录。`RSI_OPT` 未设置时会明确跳过依赖 C++ 的负例。

```bash
cmake --build build/native
ctest --test-dir build/native --output-on-failure
MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt" bash examples/check.sh cpu
uv run --no-project --python 3.12 examples/qwen35/verify_lora.py "$MODEL" --device cpu --output build/lora-cpu
python3.12 examples/qwen35/check_lora.py build/lora-cpu --rsi-opt build/native/rsi-opt
uv run --no-project --python 3.12 examples/qwen35/verify_revision.py "$MODEL" --device cpu --output build/base-cpu
# 以下命令使用已准备的单卡环境
python examples/qwen35/verify_lora.py "$MODEL" --device cuda --output build/lora-gpu
python examples/qwen35/verify_revision.py "$MODEL" --device cuda --output build/base-gpu
```

启用时只需在建模阶段使用 `PackedModel(c,weights,lora=True)`、`AdapterStore(model,pages)` 和对应的 `Plan(Engine(model,store=store))`。通过 `Session.open(seq,adapter=handle)` 指定序列归属。若只需要旧模型，不传 `lora`，原版导入和调用方保持兼容。升级计算规则、量化方式或支持多个目标时应逐项声明契约和独立参考，不能沿用当前的有效权重身份。
