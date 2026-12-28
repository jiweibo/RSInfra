# RFC 0006 · Model IR v1 与 Qwen3.5 文本导入

下文为保留的 `packed_extend@1`。显式开启 [RFC 0016](multi-lora.md) 的 `@2` 时，末尾追加段选择向量与有效上投影矩阵表，并保持分段归一化。`@1` 的签名与旧绑定继续可用。

[RFC 0014](binding-evidence.md) 补充导入时的配置冻结、权重代际、状态模式与计划副本。本文示例仍为未特化的模型入口。

**规范草案，有可执行实现**　[Issue #5](https://github.com/jiweibo/RSInfra/issues/5) · [Engine IR](engine-ir.md) · [State IR](state-ir.md) · [一步协议](model-state-engine-ir.md) · [编译与实现绑定](mlir-model-compiler.md) · [HF 导入契约](hf-import.md)

## 1. 目标和范围

[原入口](../examples/qwen35/executor.py) 限制 `B=1`，以缓存长度构造位置，只返回末行 logits。若为 prefill、decode 和混合批各复制一份 decoder，改一次权重映射就要证明多份程序一致。v1 将分段和读出放进一次 `@extend`，固定层语义与参数身份。策略可以改变帧或已验证的执行计划。一个模型版本只有一个 packed Program。

以下“必须”约束 `qwen35.packed_extend@1` 的导入形式。范围为固定版本的纯文本、因果、无填充路径。排除视觉、MTP、量化、训练、采样、分页、并行分片和自动执行任意仓库代码。构图复用 [model_ir.program](../examples/qwen35/model_ir.py)，新入口显式选 `packed=True`。旧入口、候选选型与单行 Graph 保留原有 ABI。

## 2. 模型程序与算子契约

- `builtin.module` 内的 `func.func @extend` 是模型。入口带 `rsi.contract` 和 `rsi.config`，后者记录上下文上限、RMSNorm epsilon 和 RoPE theta。结构维来自张量类型。唯一入口按固定层序展开，一个基本块，只允许已识别的 `func.call`、残差 `arith.addf` 和一次 `func.return`。v1 禁止递归、间接调用、数据依赖控制流和不透明写入。长度分支在适配器内部，生成循环在模型外。
- **层**由 `decoder.layers[i]` 路径及对应的 SSA 计算界定。**子图**由包含该计算的连续或闭合 use-def 区域界定。**算子**由签名、`rsi.contract`、数值和状态规则界定。例如 24 次 `@mlp` 共享定义，每个 `rsi.site` 唯一。`rsi.impl` 绑定具体原生实现，不能改变参数角色。允许在 Plan 副本上内联和融合，需保留站点来源和外部结果，重新检查副作用与数值。导入验证器只接受尚未变换的形式。
- 权重用 `rsi.weight` 和完整 checkpoint 键标记。`func` 符号解析算子，SSA 值承载层间数据依赖。SSA 名、行号和进程指针均不能用作长期 ID。外部加载的权重随模型存活，帧只活到本次依赖完成，状态按序列跨步存活。

下面摘自固定模型导出，展示共享 MLP、残差以及末端读出。片段省略了定义其他 SSA 值的行，完整文件由第 6 节命令生成。

```mlir
%6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
%7 = arith.addf %4, %6 : tensor<?x1024xbf16>
%147 = call @select(%146, %arg3) {rsi.site = "readout"} : (tensor<?x1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
%148 = call @head(%147, %arg5) {rsi.site = "tied_head"} : (tensor<?x1024xbf16>, tensor<248320x1024xbf16>) -> tensor<?x248320xbf16>
```

## 3. 入口与维度关系

输入按下表顺序，`B` 条序列、`T` 个新输入、`L` 个历史位置、`R` 个有序读出。每段连续且非空，一条序列在帧内只能出现一次。`?` 只表示动态维，相等关系另行校验。

| 参数序号 | 逻辑类型 | 必须满足的条件 |
|---|---|---|
| 0 `tokens` | `i64[T]` | `0 < T < 2³¹`，词表内文本 ID，排除视觉标记 |
| 1 `positions` | `i64[T]` | 第 i 段第 j 行为 `c_i + j`，只用它计算逻辑位置 |
| 2 `segments` | `i32[B+1]` | 从 0 严格递增到 T，差分为 `q_i` |
| 3 `readouts` | `i32[R]` | 各项在 `[0,T)`，允许空、乱序与重复，只控制返回行 |
| 4 `past_splits` | `i64[B+1]` | 从 0 非递减到 L，差分为 `c_i`，必须等于已提交长度，`c_i+q_i ≤ 262144` |
| 5–324 | 320 个只读 BF16 参数 | 名称、形状、顺序和共享关系与 `specs(c)` 一致 |
| 325–372 | 每层两个已提交状态 | GDN 首维 B，K/V 首维 L，按层号、角色绑定 |

唯一返回为 `bf16[R,248320]` 和按相同槽顺序排列的 48 个待处理结果。层 3、7、11、15、19、23 返回 **新增** K、V，各 `bf16[T,2,256]`，读取侧按 `past_splits` 切片，写入侧按 `segments` 切片。其余 18 层返回完整替换值 `bf16[B,6144,4]` 与 `f32[B,16,128,128]`。`rsi.state` 绑定角色名，结果另带 `rsi.update` 的 `append` 或 `replace`。权重和已提交状态不可由模型写入。返回张量不含发布权。

例如 `segments=[0,3,4]`、`past_splits=[0,8,40]` 时，第 3 行在第二段，对应位置 32，读历史张量中的 `[8,40)`。`readouts=[3,2,3]` 返回三行，第二段状态只推进一行。物理页号、复制地址和批内行号互不等价。本实现 `P=T`，未来 padding 需显式有效行映射并排除无效计算对归约和写入的影响。

## 4. 从 Hugging Face 到 MLIR

固定 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，以 Transformers 5.14.1 的 `modeling_qwen3_5.py` 为程序参考。[hf_import.py](../examples/qwen35/hf_import.py) 不执行远程源码。当前是经对照验证的族规则，任意 Python `forward` 的语义识别仍属后续工作。

1. `config` 检查 `Qwen3_5ForConditionalGeneration`、`qwen3_5_text`、词嵌入绑定、无 bias、门控、激活、RoPE、GDN 维度与 `layer_types`。`[linear_attention × 3, full_attention] × 6` 决定层序。`load` 核对六个文件的摘要，拒绝未经确认的配置或权重版本。
2. 对照 safetensors 索引与 header，检查分片、键、shape、源 dtype。488 个键中取 320 个 `model.language_model.*`，排除 153 个视觉和 15 个 MTP 参数。18 层各自的 `A_log`、线性注意力 norm 共 36 个 FP32 源权重按 HF BF16 加载策略转换。`embedding` 和 `tied_head` 必须引用同一个 `%arg5`，额外的独立 `lm_head.weight` 会被拒绝。参数采用连续的原始逻辑布局，线性权重为 `[out,in]`。
3. 对照 `Qwen3_5TextModel.forward` 构造 embedding、共享位置和 24 层调用。纯文本三轴位置相同。`Qwen3_5DecoderLayer` 对应 `input_norm → mixer → 残差 → post_norm → MLP → 残差`。RMSNorm 在 FP32 归约，乘 `1+weight` 后回到 BF16。MLP 的 `gate`、`up`、`down` 投影顺序固定，SiLU 在乘法前舍入 BF16。
4. 对照 `Qwen3_5Attention`，4096 行 Q 投影按头拆为 Q 与 gate，Q/K 归一化后应用 64 维部分 RoPE。每 4 个 Q 头映射到 1 个 KV 头。每行只能看到本段前缀和本段截至自身的新增 KV。输出应用 sigmoid 门和输出投影。`Qwen3_5GatedDeltaNet` 对应逐段卷积窗口、归一化 Q/K、FP32 衰减和递归校正、读出及输出门。保持 [native.py](../examples/qwen35/native.py) 的单行递归和多行分块路径。HF 的无历史单行可走分块路径，该切分需单独核对。
5. 对照 `Qwen3_5ForConditionalGeneration` 的 `logits_to_keep` 在最终归一化后选行。`R=0` 明确返回零行，避免将 Python 切片 `-0:` 误当成空集。输入和更新仍覆盖 T 行。

## 5. 检查、lowering 与版本

[verify_model](../examples/qwen35/packed_model.py) 先执行 MLIR verifier，再校验版本、参数、逐站点操作数、算子符号、类型、状态角色与返回连线。错误包括 `unsupported model schema`、`bad weight`、`invalid state declaration` 和 `unexpected operation or SSA inputs`。交换同型 K/V、gate/up 或把读出当段表可通过普通类型检查，必须在绑定前拒绝。`Frame.validate` 检查动态值，状态管理者另查身份和版本。纯形状无法证明无跨请求污染。

`PackedModel` 构造一次 Program，保存导出文本的 SHA-256，用 [lower](../examples/qwen35/executor.py) 从 MLIR SSA 生成固定宿主调用计划。算子在同一设备执行，边界向量 `segments`、`past_splits` 保留在 CPU。`mix` 只在有状态的调用内部遍历段，其他计算共享 T 行张量。与逐序列运行 24 层相比，该方案保留一次模型调用和共享的主干，代价是分段遍历及连续状态复制。导入 MLIR 无需另建 Python 图，也不要求整模生成设备代码。

程序摘要只标识本工具链导出的 IR。复现还需相同 checkpoint revision、依赖版本及绑定。数字打印变化可改变文本摘要。入口顺序、形状、更新方法或阶段可见性变化需要新主版本。未识别的版本、配置或导入禁止静默改用原入口。迁移时可先提供 `B=1`、`readouts=[T-1]`，把新增 KV 拼回历史，并用原执行器和 HF 双重对照。

## 6. 复现和证据边界

仓库根目录执行。按[环境说明](../examples/qwen35/README.md#复现)准备 `MODEL`，独立的 `rsi-opt` 按 [MLIR 构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)构建。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_import.py
uv run --no-project --python 3.12 examples/qwen35/test_packed_model.py
uv run --no-project --python 3.12 examples/qwen35/packed_model.py "$MODEL" --output build/packed.mlir
build/native/rsi-opt build/packed.mlir --rsi-verify-program -o /dev/null
```

前两项使用固定结构和缩小模型，覆盖合法调用、同型误接、错误 schema、动态边界、空与重复选行。后两项用真实权重导入并检查 373 个参数、49 个返回、101 个调用站点。通用 `rsi-opt` 验证标准 IR 和标记的调用，Python 检查本族的具体接线。实测 CPU 的 8+3 与 32+1 混合输入，两行末位预测分别与原执行器和同切分 HF 逐元素相同。单次导入成功不代表所有切分和设备数值等价。
