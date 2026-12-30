# RFC 0034 · 用 BLIP 验证独立视觉记忆和增量解码

[统一规范第六章](ir-specification.md#第六章--独立视觉记忆与真实-blip) · [离线示例](../examples/blip/README.md) · [代码与对照](../examples/blip/verify_blip.py) · [Issue #35](https://github.com/jiweibo/RSInfra/issues/35)

**已经实现并在 CPU 验证。** 输入同一句 `a picture of`，图 A 是白底红圆，图 B 是白底蓝方块。两个请求在 Prefill 后都预测 `a`，但末行 logits 的最大绝对差已达 `8.606175422668457`。再输入同一个 `a`，A 选出 `red`，B 选出 `blue`。如果只检查第一个词，就会漏掉最早的视觉差异。

第二个验证问题发生在丢弃之后。B 算出 `blue` 的那次调用如果没有发布，能否从 **4 行语言历史和原来的 577 行视觉记忆** 恢复？本例把 B 换到批首后丢弃这次更新，再让它和已经前进的 A、从 A 的旧提交点分支的 R 一起续跑。B 仍然输入 `a`，这次才提交到 5。五步中执行两次图像编码、五次 packed `@extend`，读出 18 行，发布 17 行。R 继承的 4 行不算新计算。

## 1. 选型、许可与可得性

候选必须有真实的图文权重、可重放的输入、可分开观察的视觉与语言状态，以及能够逐步返回缓存的独立参考。这里选用 [Salesforce/blip-image-captioning-base 固定快照](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/82a37760796d32b1411fe092ab5d4e227313294b)。它是针对英文图像描述训练的 ViT-B 和文本解码器。模型能力边界是图像描述，实验没有评估聊天或开放域问答质量。

| 核对项 | 证据与选择理由 |
|---|---|
| 可访问性与许可 | HF 公开元数据给出 `private=false`、`gated=false`，固定版本的[模型卡](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/82a37760796d32b1411fe092ab5d4e227313294b/README.md)标注 `bsd-3-clause`。另核对[原作者代码许可](https://github.com/salesforce/BLIP/blob/main/LICENSE.txt)。仓库只收录自主实现、生成图形的方法、摘要与 MLIR。使用或分发权重时请遵守上游许可 |
| 版本与字节 | HF `82a37760796d32b1411fe092ab5d4e227313294b`。这次 HF 主站直连超时，通过公开 HF 镜像核对元数据，从 [ModelScope 同名仓库](https://modelscope.cn/models/Salesforce/blip-image-captioning-base)的 `75c8e7ff57d4493074d701d08916d10f76706ab3` 取得文件并与 HF 文件清单比对。模型卡和 6 份配置或词表的 Git blob ID 与 HF 记录一致。`pytorch_model.bin` 共 `989820849` 字节，SHA-256 为 `d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767`，与两边发布值一致 |
| 真实结构 | [配置](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/82a37760796d32b1411fe092ab5d4e227313294b/config.json)中 `text_config.add_cross_attention=false`，但 `is_decoder=true`。Transformers 的 `BlipTextLayer` 依据后者构造 `crossattention`。核对全部 12 层权重后，再通过参考模型的 forward hook 确认每层实际返回、K/V 投影次数和两种缓存长度 |
| 硬件与参考 | 单进程 CPU FP32，可同时运行自主执行路径与 Transformers 5.14.1。后者有显式 `EncoderDecoderCache`。无需远端代码、外部图片、GPU 或受限模型 |

[Qwen3.5 已验收路径](media-transfer.md)将视觉特征注入语言序列，换同族参数规模无法检验独立记忆。合成[单头样例](../examples/qwen35/cross_attention.py)适合验证多区间可见性与空窗口，继续作为独立单测。BLIP 真实路径的所有语言行都可读本图全部 577 行，无任意可见窗口。两者的验证范围互补。

## 2. 权威定义与职责

从[统一导入器](../examples/models/import_model.py)的 `import_model(root)` 进入。`model_type=blip` 只分发给已知配置的 CPU 导入器。导入器核对配置、预处理器、词表和权重字节后，才对这份固定 `.bin` 的同一内存副本使用 `torch.load(weights_only=True, map_location="cpu")`。拒绝未知哈希、设备、LoRA、缺失或新增张量、错误类型、非有限参数、意外存储重叠及共享参数不一致。不能用下载目录名作为权重身份。

| 权威来源 | 负责的事实 | 明确边界 |
|---|---|---|
| [blip_family.py](../examples/blip/blip_family.py) 的 `FILES`、`manifest`、`entries`、`program` | 快照、权重名与形状、输入角色、状态 schema、两个入口的标准 MLIR 与调用顺序 | 支持这一个 captioning 检查点。小形状直接构造只用于单测 |
| [model_input.Entry](../examples/qwen35/model_input.py)、[Registry](../examples/mlir/framework.py)、[注册验证器](../compiler/verify-blip.inc) | 声明签名、角色、实际 use-def、记忆拆分实现、返回号与读写效果 | C++ 检查固定结构、操作数次序、资源标签、关键类型和外部调用。完整参数清单与原始逐条接线由 Python 在绑定前再次核对 |
| [executor.lower](../examples/qwen35/executor.py)、[blip_ops.py](../examples/blip/blip_ops.py) | 解释已绑定的 SSA，按 `rsi.impl` 调用显式 Torch 叶子，执行 `arith.addf` 与 `tensor.concat` | 无 HF 模型调用、Graph 捕获或整图原生编译。外部原语内部的张量运算受实现和差分测试约束 |
| [blip_runtime.py](../examples/blip/blip_runtime.py)、[Features](../examples/qwen35/media.py) | 编码、签发、共同前缀、按请求借读、重排和最后一个读者释放 | 单机单进程，图像与状态票据留在签发端 |
| [Engine](../examples/qwen35/engine_ir.py)、[Batch](../examples/qwen35/state_ir.py)、[lower_stage](../examples/qwen35/lowering.py) | 执行 `@step`、检查写许可、暂存、整批预检、按请求决定是否发布 | `state.kv@1` 在宿主解释。MLIR 中的 `index` 只是调用内的票据，不是地址 |
| [verify_blip.py](../examples/blip/verify_blip.py) 与 [replay.py](../examples/blip/replay.py) | 前者跑真实图文、比对独立参考并记录证据，后者只读取已完成的记录 | 离线页面无法认证来源或重新计算模型 |

### 参数分配

原始 PyTorch 字典有 **474 项**。`text_decoder.bert.embeddings.position_ids` 必须等于 `[0,512)` 的 int64 行向量。`cls.predictions.decoder.weight` 与词嵌入实际存储分离且逐元素相等。两个输出 bias 在本快照共享存储。验证两对值相等后只保留词嵌入和 `cls.predictions.bias`。MLIR 有 471 个权重实参，合计 223,971,644 个 FP32 元素。表中省略了部分共同前缀。

| 入口 | 参数来源与形状 | 数量 |
|---|---|---|
| `@encode` | `vision_model.embeddings` 的 `[1,1,768]` 分类向量、`[1,577,768]` 位置表和 `[768,3,16,16]` 卷积及偏置。每层两个 LayerNorm、合并 QKV `[2304,768]`、输出投影、`768 → 3072 → 768` MLP。末尾 `post_layernorm` | 150 个视觉参数 |
| `@encode` | `text_decoder.bert.encoder.layer.i.crossattention.self.{key,value}` 的 `[768,768]` 和 `[768]`。这 12 对投影只依赖已编码的图像，因此在此处计算 | 48 个参数，与上述合计 198 个、100,264,704 个元素 |
| `@extend` | `[30524,768]` 词表、`[512,768]` 学习位置、嵌入归一化。每层 self-attention 10 个参数，cross-attention 的 Q、输出及归一化 6 个，MLP 与归一化 6 个。最后 `transform` 和词表 bias 共 5 个 | 273 个、123,706,940 个元素。输出投影再次使用词嵌入的同一个 SSA 实参 |

## 3. 从输入到张量

### 两种不同的长度

`scene()` 使用 Pillow 在 `320 × 256` 白色 RGB 画布上，以同一外接框 `(55,23,265,233)` 绘制 `#e82328` 圆或 `#154aea` 方块。实验改变完整图片，颜色与形状同时改变，不能据此分别估计两种因素的贡献。`processor()` 以 bicubic 缩放到 `384 × 384`，按 RGB 做 `float64 × (1/255)`，转 FP32，按通道减均值 `(0.48145466, 0.4578275, 0.40821073)` 并除以标准差 `(0.26862954, 0.26130258, 0.27577711)`。对照 `BlipProcessor` 的 PIL 后端，比较整个 `[1,3,384,384]` 张量。运行时以规范化像素内容和形状识别图像。

视觉编码器用步长 16 的卷积得到 `24 × 24` 个 patch，按行展平，在第 0 行加 CLS，再加学习位置。12 层 pre-norm ViT 使用 12 个头，头宽 64。注意力与 GELU MLP 各带一次残差。最后一次 `post_layernorm` 产出 `[577,768]`。使用完整序列，不能只取池化后的 CLS。`ImageLayout.describe` 复用 `Grid(24,24,1)` 的 576 个 patch 计数，另外增加 CLS 这一行。通过 `Entry.measure` 和 `media.extent@1` 得到语言行数与位置增量均等于文本行数。

输入文本由固定 `tokenizer.json` 得到 `[101,1037,3861,1997,102]`。遵照该检查点的条件描述入口，将开头换成 BOS `30522`，移除末尾 SEP，得到 `[30522,1037,3861,1997]`。停止标记为 `sep_token_id=102`。这是实验调用方的输入与贪心停止规则，底层 `@extend` 接受通过校验的显式词元块。位置按历史长度查表，无旋转坐标。图像不能占用任何语言位置。

```mermaid
flowchart LR
  P[RGB 图像] --> V[ViT · 577 行]
  V --> M[逐层 K 和 V 投影]
  M --> F[只读视觉记忆]
  T[词元与学习位置] --> S[因果自注意力]
  K[已提交语言 KV] --> S
  S --> Q[跨注意力的查询]
  F --> X[读取本图的 577 行]
  Q --> X
  X --> D[MLP 与后续层]
  D --> H[共享词表与行选择]
  S --> U[私有语言 KV 追加]
  H --> C[决定是否发布]
  U --> C
```

### 每次调用看到什么

| 名称 | 形状与角色 | 使用规则 |
|---|---|---|
| `tokens`、`positions` | `i64[T]` | 段内绝对位置从已提交长度开始，末端不超过 512，拒绝 padding 和越界词元 |
| `segments`、`past_splits` | `i32[B+1]`、`i64[B+1]` | 分别划分当前语言行和旧语言 KV。两者起点均为 0。每段至少有一个新词元 |
| `readouts` | `i32[R]` | 全局语言行索引，允许重排。为了保存下一词，每段必须包含自己的末行。本实验对照全部行 |
| `read_only_memory` | `f32[M,18432]`，角色为只读 feature | `M=B×577`。第 i 段只读 `[577i,577(i+1))`。列按 `K0,V0,…,K11,V11` 排列，每块 768 列。即使两个请求共享来源，当前实现仍为各段复制一份输入 |
| `layeri.k`、`layeri.v` | 12 组共 24 个 `f32[L,12,64]` 输入 | `L=past_splits[-1]`。返回值 0 是 `f32[R,30524]`，返回值 `1+2i`、`2+2i` 是该层新增 `f32[T,12,64]` K、V。可见槽只随已提交语言长度增长 |

语言每层先算多头因果自注意力，当前 K/V 仅与同段的旧 K/V 拼接。若历史有 `p` 行，本段第 `j` 行只可看到列 `0…p+j`。下一子层对自注意力的输出做 Q 投影，交叉项为 `softmax(Q Kᵀ / √64) V`，K/V 取本图、本层投影。两种注意力都在输出投影及残差相加后执行 LayerNorm。接着执行 GELU MLP、残差和 LayerNorm。文本归一化的 ε 为 `1e-12`，视觉侧为 `1e-5`。读出头先做 dense、GELU、LayerNorm，再用共享词表和偏置得到全词表分数，最后按行选择。每段独立做线性运算和归约，便于保持与单请求参考相同的计算形状。

**存储代价按逻辑张量计算。** 编码结果 `577 × 768 × 4 = 1,772,544` 字节。当前常驻的视觉投影为 `577 × 18432 × 4 = 42,541,056` 字节每图。语言 KV 每新增一行增长 `24 × 12 × 64 × 4 = 73,728` 字节。第 7 行提交后为 `516,096` 字节。查询长度为 1 时仍需读取整组视觉记忆。这里用复制与摘要校验换取可检查性，没有将这些字节数换算成吞吐或峰值内存。

## 4. 绑定前后与实际执行

以下 MLIR 从第七节导出的四个文件逐行摘取，SSA 编号只在所在函数内有意义。完整函数保留每个权重名、类型、段和有序返回。`@encode` 与 `@extend` 的计算顺序由 MLIR 唯一给出，Python 传递值、验证资源并在叶子调用 Torch。Transformers 单独加载同一快照作为对照。

### 视觉投影和记忆拆分

`import.mlir` 中的视觉主干调用与第 0 层 K/V 投影如下。`%26#0`、`%26#1` 是最前面的两个列块。标准 `tensor.concat dim(1)` 依层号拼接全部 24 个结果。

```mlir
    %25 = call @vision_norm(%24, %arg197, %arg198) {rsi.site = "vision.output"} : (tensor<577x768xf32>, tensor<768xf32>, tensor<768xf32>) -> tensor<577x768xf32>
    %26:2 = call @project_kv(%25, %arg17, %arg18, %arg19, %arg20) {rsi.site = "memory.layers[0].project"} : (tensor<577x768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768x768xf32>, tensor<768xf32>) -> (tensor<577x768xf32>, tensor<577x768xf32>)
```

`@unpack_kv` 的唯一调用点是 `memory.unpack`。下列第一行来自 `import.mlir`，第二行来自 `bound.mlir`，二者分别属于不同模块。Registry 按契约、站点、符号、目标、类型和实际操作数 0 的 `feature/read` 权限匹配，`link` 在副本中加入唯一可用的原生实现。固定单图块为 577 行，整体首维随请求数变化。此处没有候选测速或自动调优。

```mlir
  func.func private @unpack_kv(tensor<?x18432xf32>) -> (tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>) attributes {rsi.contract = "blip.unpack_kv@1"}
  func.func private @unpack_kv(tensor<?x18432xf32>) -> (tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<?x768xf32>) attributes {rsi.contract = "blip.unpack_kv@1", rsi.impl = "torch.unpack_kv", rsi.native}
```

### 位置、自注意力和跨注意力

`bound.mlir` 中，`%arg5` 是获准读取的视觉矩阵。解包后的 `%0#0` 和 `%0#1` 只供第 0 层 cross-attention 使用。语言 K/V 旧值取自 `%arg279` 和 `%arg280`。`%5#0` 继续生成查询，另两个结果 `%5#1` 和 `%5#2` 对应函数返回号 1、2。把 `%0#0` 与 `%0#1` 交换仍能通过普通类型检查，专用检查会拒绝。

```mlir
    %1 = call @embed(%arg0, %arg6) {rsi.site = "embedding"} : (tensor<?xi64>, tensor<30524x768xf32>) -> tensor<?x768xf32>
    %2 = call @position(%arg1, %arg7) {rsi.site = "text_positions"} : (tensor<?xi64>, tensor<512x768xf32>) -> tensor<?x768xf32>
    %3 = arith.addf %1, %2 : tensor<?x768xf32>
    %4 = call @norm(%3, %arg2, %arg8, %arg9) {rsi.site = "input_norm"} : (tensor<?x768xf32>, tensor<?xi32>, tensor<768xf32>, tensor<768xf32>) -> tensor<?x768xf32>
    %5:3 = call @self_attention(%4, %arg2, %arg4, %arg279, %arg280, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19) {rsi.site = "decoder.layers[0].self_attention"} : (tensor<?x768xf32>, tensor<?xi32>, tensor<?xi64>, tensor<?x12x64xf32>, tensor<?x12x64xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768xf32>, tensor<768xf32>) -> (tensor<?x768xf32>, tensor<?x12x64xf32>, tensor<?x12x64xf32>)
    %6 = call @cross_attention(%5#0, %arg2, %0#0, %0#1, %arg20, %arg21, %arg22, %arg23, %arg24, %arg25) {rsi.site = "decoder.layers[0].cross_attention"} : (tensor<?x768xf32>, tensor<?xi32>, tensor<?x768xf32>, tensor<?x768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768x768xf32>, tensor<768xf32>, tensor<768xf32>, tensor<768xf32>) -> tensor<?x768xf32>
    %7 = call @mlp(%6, %arg2, %arg26, %arg27, %arg28, %arg29, %arg30, %arg31) {rsi.site = "decoder.layers[0].mlp"} : (tensor<?x768xf32>, tensor<?xi32>, tensor<3072x768xf32>, tensor<3072xf32>, tensor<768x3072xf32>, tensor<768xf32>, tensor<768xf32>, tensor<768xf32>) -> tensor<?x768xf32>
```

### 暂存和决定

`state.mlir` 使用已注册的 `rsi.stage_pair`。原有 `state.kv@1` 可按通用 ODS 语法打印，`lower_stage` 将这份程序的组、类型、顺序、租约和返回与 `@extend` 核对。下例的 `%x0`、`%y0` 必须分别绑定第 0 层 K、V。连续 FP32 存储直接按检查后的顺序调用 `write("append",...)`，每个请求都有自己的私有结果。带 BF16 页池的 `state.packed@1 → plan.stage@1` 保持原路径。

```mlir
    %d0 = "rsi.stage_pair"(%segments, %x0, %y0, %v0, %w0) {update = #rsi.update<"append">} : (tensor<?xi32>, tensor<?x12x64xf32>, tensor<?x12x64xf32>, !rsi.view<"layer0">, !rsi.lease<"layer0">) -> !rsi.delta<"layer0">
```

`engine.mlir` 的 `@step` 复用调用内票据和原有 `engine.stage@1`。帧的末项 `index` 对应这次请求集合的图像许可，宿主在 `MemoryFrame` 中保留实际对象。`memory.pack@1`、`memory.acquire@1`、`memory.invoke@1`、`memory.finish@1` 区分扩展帧和已有帧。`verify_step` 在绑定前检查每一个消费者。

```mlir
  func.func @step(%work: index, %rows: !rows) -> index attributes {rsi.contract = "engine.step@1"} {
    %frame = func.call @pack(%work, %rows) {rsi.site = "pack"} : (index, !rows) -> !frame
    %lease = func.call @acquire(%work, %frame) {rsi.site = "acquire"} : (index, !frame) -> index
    %scores, %writes = func.call @invoke(%frame, %lease) {rsi.site = "invoke"} : (!frame, index) -> (!scores, index)
    %ready = func.call @stage(%writes) {rsi.site = "stage"} : (index) -> index
    %result = func.call @finish(%work, %frame, %scores, %ready) {rsi.site = "finish"} : (index, !frame, !scores, index) -> index
    return %result : index
  }
```

## 5. 身份、缓存与计划复用

1. **签发和可见性。** `MemoryStore.open` 对输入像素运行 `@encode`，`Features._publish` 只接受有限、连续的 FP32 结果，生成私有副本。`Source` 记录绑定摘要、投影版本、生产代次、数值策略、媒体拥有者、顺序、处理器、像素摘要和网格。`Grant` 保留原始签发对象，按本地对象身份核验。`Features.check/read` 验证对象、来源、实际存储、版本、内容和范围，执行 `resource.access@1` 与 `resource.borrow@1`。跨段读取由实际分块阻止，没有构造含其他图片列的全局 softmax。
2. **进入一次调用。** `MemoryWork` 同时携带本次语言视图和图像特征票据。`CaptionEngine._pack` 先按 `Frame` 和 `model.segment@1` 建立真实段位置，逐段核对票据归属。`MemoryStore.acquire` 再核对完整有序许可，拒绝同批重复写者。`PackedEntry` 检查两侧参数代次、状态形状、结果与输入的物理别名。模型用 `entry.tensors` 按名取值，旧 KV 和新记忆分别拼接。
3. **发布。** `MemoryBatch` 对读出和增量做有限性检查。全部 12 组私有结果准备完毕后，按末行读出保存预测，核对共同终点、当前版本、原图和写权。`Engine._finish` 在逐请求发布前预检整批决定。丢弃不改可见长度、版本、旧 KV 或旧预测。只有已提交结果可以成为下次输入依据。允许显式传入其他合法文本作为继续输入，greedy 策略由验证调用方选择。
4. **分支和回收。** 仅凭相同提示或摘要不能命中。分支须提供仍有效的源视图、要恢复的 `Boundary` 和匹配的规范化像素。历史、切分、身份、预测、位置、图像来源与内容均须相符。`state.recover@1` 验证所有语言槽共同终点，视觉许可另由签发者核实。分支继承只读历史与原图许可，获得独立写者与版本 0。关闭 A 后，R 可以继续读取原图。最后一个分支关闭才释放该组特征。本原型没有自动检索全局前缀、导入任意外来特征或持久缓存。
5. **执行计划。** 允许改变批大小、段顺序、语言长度和同形状的实际图片。对新图需重新签发记忆，已有语言 KV 不能移接。模型绑定包含参数对象、地址、dtype、形状、步长、版本、代次、已绑定程序、叶子执行闭包、线程数与矩阵乘法策略。CPU autocast、换权重、换策略或绑定内容变化须拒绝复用。动态 `T/L/M/R` 不授予新的输入角色。固定维度、图像处理、层次、布局或精度变化需要新声明和重新验证。

## 6. 实测与反例

### 五个真实批次

下表中的长度均为该步决定后的可见语言行数。每个批次含一个 `@extend`，每层有一次 packed 跨注意力返回，Torch 实现按段计算。#01 的 B 虽有可比的计算结果，面向调用者返回的字典中只有 A。

| 步骤 | 批内顺序与位置 | 选出的下一词 | 提交后的长度与版本 |
|---|---|---|---|
| `#00` | A、B，各 `0…3` | 都是 `a` 1037 | A 4/v1，B 4/v1。此时从 A 建立 R 4/v0 |
| `#01` | B、A，`4,4` | B `blue` 2630，A `red` 2417 | B 丢弃，仍为 4/v1，待输入仍为 1037。A 5/v2 |
| `#02` | A、R、B，`5,4,4` | `circle` 4418、`red` 2417、`blue` 2630 | A 6/v3，R 5/v1，B 重试到 5/v2 |
| `#03` | B、A、R，`5,6,5` | `square` 2675、`[SEP]` 102、`circle` 4418 | B 6/v3，A 7/v4，R 6/v2。随后关闭 A |
| `#04` | R、B，`6,6` | 都是 `[SEP]` 102 | R 7/v3，B 7/v4。终止符没有再写入 KV |

以 `#02` 的 B 为例，`segments=[0,1,2,3]`，`past_splits=[0,5,9,13]`。它读取旧语言行 `[9,13)`，当前全局行 2 对应本请求位置 4，读到的图像块是 `[1154,1731)`。上一步 B 位于批首，使用的块是 `[0,577)`。内容身份不变，重试的 logits 与全部 12 个跨注意力输出相同。R 和 A 读同一份原图投影，但 R 的下一词与 A 在上一步的结果相同。`#04` 关闭最后一个读者后，特征表与活动视图均为空。

### 独立数值参考

[reference](../examples/blip/verify_blip.py) 独立构造 `BlipForConditionalGeneration`，要求没有缺失、多余或错形权重。分别调用上游 `vision_model` 和 `text_decoder`，令 `use_cache=True`，显式传回 `past_key_values`。每张图单独运行，以参考输出的 `argmax` 产生下一词。在 RSInfra 路径，下一词来自各自**已提交的**检查点。两端只共享快照、图形与对照条件。任何一端都没有调用 `generate`。上游使用 eager attention，模型 `eval`，两侧均为单线程 CPU FP32，矩阵乘法精度设为 `highest`。

- 预处理后像素逐元素相等。比较完整视觉输出 `[577,768]` 的连续字节 SHA-256。将 `cross_attention_cache` 各槽转为行优先顺序后，与借出的 24 块 `[577,768]` 逐元素比较。参考的各层 `key`、`value` 投影在同一张图的 4 次增量参考调用中各执行一次。RSInfra 记录两次编码，分支与后续调用均未触发重算。
- 在相同 `4+1+1+1` 切分下，按每个请求比较选中行的全部 `30524` 个 logits，包括被丢弃的计算。逐层比较 `crossattention` 模块返回的隐向量，包括残差与归一化。每次决定后比较 24 个可见语言 KV 槽、词元历史、切分、绝对位置、预测和视觉记忆摘要。对已发布请求再次比较实际返回的分数。要求形状、类型相同，值有限且 `torch.equal`，所有比较通过。
- **跨切分另测**。保持词元与图像相同，在 Transformers 中一次输入全部 7 行，与带缓存的分段结果比较。下表的差异来自这两个参考调用，不能当作 RSInfra 相对参考的误差，也不能据此省去检查点中的切分信息。

| 图像 | 末行 logits 最大绝对差 | 语言 KV 变化槽数 | KV 最大绝对差 |
|---|---:|---:|---:|
| A | `1.239776611328125e-5` | 24/24 | `5.4836273193359375e-6` |
| B | `1.049041748046875e-5` | 24/24 | `5.0067901611328125e-6` |

### 拒绝发生在哪一步

| 实验 | 检查位置与预期结果 |
|---|---|
| 对 A 传入 B 的票据、复制字段伪造票据 | `CaptionEngine._pack` 报 `wrong image grant`，整个批次无模型调用 |
| 用 B 的像素续跑 A，给 A 提供 B 的检查点，或写入位置 577 | `MemoryStore.open` 拒绝来源或边界不符，不创建 X，也不额外编码 |
| 伪造历史长度 577，复制当前视图，同批两次写 B，漏掉一个末行读出 | 分别在位置、视图、写者和读出检查失败。以上九个反例后，重新核对两个检查点与全部可见状态 |
| 改写私有缓存的一个 FP32 值，最后一个读者退出后使用旧票据 | `Features.check` 分别报告 `stale or corrupted feature`、`unknown or released feature`。两项在有效轨迹结束后运行，总计 11 项真实反例 |
| 将 K/V 对调、改读另一层或交换返回号 | [无权重测试](../examples/blip/test_blip.py) 在完整 ABI 上构造 14 份普通 MLIR 类型检查可接受的错误程序，逐一验证 Python 绑定和注册诊断。另测错误解包实现。小张量用例覆盖暂存后特征损坏、同批不发布、预期历史和权重代次变化 |

## 7. 从干净源码复现

### 无权重离线重放

在仓库根目录用 Bash 按顺序运行。第一组命令只依赖 Python 3.9+ 标准库。每次创建新目录，避免把旧记录混入这次复验。

```bash
mkdir -p build
out=$(mktemp -d "$PWD/build/blip-XXXXXXXX")
python3 -I -S examples/blip/replay.py --output "$out/blip.html" --ir-dir "$out/ir"
python3 -I -S examples/blip/test_replay.py
```

在本地打开 `blip.html`，按[三个检查步骤](../examples/blip/README.md)从丢弃记录追到重试、分支和回收。示例来自真实模型的 `blip.cpu@1`，含几何示意、公开固定提示 ID、版本、摘要、四份 MLIR、每步调用与拒绝原因。没有权重或原始日志。`replay.py` 对内置记录核对解压字节摘要，对同场景本地记录检查版本、程序、实参、提交、分支、图像路由、重复读出和重复历史。允许同版本不同 CPU 的有限数值及张量摘要不同。只读校验能发现内部冲突，无法证明一个自洽的外来记录确实运行过。真实对照须执行下文的验证器。

### 注册验证与无权重执行

准备 `uv`、Python 3.12、CMake、Ninja、C++17 和带开发头文件的 LLVM/MLIR 21.1.8，参见[构建说明](../examples/mlir/README.md#构建独立的-rsi-opt)。`MLIR_DIR` 指向 `lib/cmake/mlir`，`MLIR_OPT` 指向同版 `mlir-opt`。依赖已缓存时可设置 `UV_OFFLINE=1`。

```bash
cmake -S compiler -B "$out/native" -G Ninja -DMLIR_DIR="${MLIR_DIR:?set MLIR_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/native" -j2
export RSI_OPT="$out/native/rsi-opt"
ctest --test-dir "$out/native" --output-on-failure
for f in "$out"/ir/*.mlir; do
  "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
uv run --no-project --python 3.12 examples/blip/test_blip.py -v
bash examples/check.sh cpu
```

最后一行运行全套 CPU 检查，包含前述两组 BLIP 测试。没有 `RSI_OPT` 时，专项用例中的注册诊断会标记为跳过。`test_replay.py` 包含 16 组对本地副本的改写，以及重复 JSON 键、超限、IR 不同和 HTML 转义检查。浏览器自动核对可在生成页的开发者工具中运行 [test-viewer.js](../examples/blip/test-viewer.js)。本次对 320、390、768、820、1024、1360 像素六种宽度逐一检查了 12 个请求视图、144 个层视图、4 份完整程序和 11 项拒绝记录，另测方向键、点击、弹窗焦点与小屏。资源请求只有本地页面。

### 真实权重与独立参考

使用全新的本地目录。若已具备第一节的七个文件，直接把 `BLIP` 指向快照根目录，跳过下载。以下用上游公开固定版本，下载需要约 990 MB。导入器会检查所有文件的 SHA-256。模型和参考需要同时常驻内存，另有加载副本、视觉投影与注意力临时张量。

```bash
export BLIP="$out/checkpoint"
mkdir "$BLIP"
rev=82a37760796d32b1411fe092ab5d4e227313294b
for f in config.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt pytorch_model.bin; do
  curl -fLsS --retry 2 "https://huggingface.co/Salesforce/blip-image-captioning-base/resolve/$rev/$f" -o "$BLIP/$f"
done
```

本次下载用的等价地址为 `https://modelscope.cn/models/Salesforce/blip-image-captioning-base/resolve/75c8e7ff57d4493074d701d08916d10f76706ab3/$f`。替换 `curl` 的地址即可，保留同样的七个文件和导入校验。

[验证脚本](../examples/blip/verify_blip.py) 的依赖声明固定了 Torch 2.11.0、torchvision 0.26.0、Transformers 5.14.1、Pillow 12.2.0、Tokenizers 0.22.2、NumPy 2.6.0、safetensors 0.8.0 与 IREE 3.15.0。模型只从本地读取。首轮 `uv` 可能需联网准备 Python 依赖。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --no-project --python 3.12 examples/blip/verify_blip.py "$BLIP" --output "$out/real"
python3 -I -S examples/blip/replay.py --archive "$out/real" --output "$out/local.html"
for f in "$out"/real/*.mlir; do
  cmp "$f" "$out/ir/$(basename "$f")"
done
```

成功时依次打印四个阶段摘要、依赖版本、拒绝列表、两图差异、跨切分误差和五个批次。`$out/real` 包含 `import.mlir`、`bound.mlir`、`state.mlir`、`engine.mlir` 和 `example.json.gz`。每次使用新的输出路径。该场景复现失败时先检查权重版本、PIL 后端、精度、依赖和切分，再按首次失败的层或槽定位。不要放宽为只看生成文本。

## 8. 可移植范围和迁移

| 约束 | Qwen3.5 图文 | 本次 BLIP |
|---|---|---|
| 融合与位置 | 64 行特征注入，7 行文本构成 71 行 KV，下一三轴位置 15 | 独立的 577 行全可见记忆，4 行提示生成 4 行 KV，下一位置 4 |
| 可变状态 | 48 个槽，有 `append` 和 `replace`，需共同恢复 | 24 个 FP32 自注意力槽全部 `append`。独立投影必须另有有效只读许可 |
| 已验证复用 | 分页、候选、交接与计划归档见第四、五章 | 复用模型入口、段规则、媒体身份、读许可、写租约、边界、私有暂存和发布。仅对同进程已提交视图做显式分支 |
| 已验证执行 | 既有 CPU 和历史单卡记录分别见前章 | 这一个快照，每个请求一张图、CPU 单线程、无 padding、无 LoRA。没有 GPU、跨进程、分页、性能或多图质量结论 |

**替代方案。** 只保存 `[577,768]` 的编码结果可把持久特征缩小为当前的 1/24，但每次调用都要重新做逐层 K/V 投影。将视觉内容当成前缀词元会改变语言位置、因果可见性与参数来源。把记忆当成每步追加的状态也会产生错误的寿命和写权。本版本选择独立投影，便于直接核对上游两套缓存。未来可用受租约保护的分段视图减少复制，需先验证别名和最后读者完成，再讨论收益。

**版本迁移。** 新增 `blip.image_encode@1`、`blip.memory_extend@1` 与 `memory.*@1`，继承 `engine.step@1` 和 `state.kv@1` 的既有约束。`memory` 帧在原五项后附票据，和 `inject` 互斥。未修改旧 Qwen、NeoX、合成单头入口或 PD wire。`blip.cpu@1` 是这个实测场景的离线记录，使用第五章同一 HTML 封装，不能当作 `lowering@1` 计划或可安装的检查点。改变分辨率、视觉网格、CLS 处理、记忆布局、层数、注意力可见性、数值策略或词元约定时，须重新核对相应入口、绑定与参考。已有身份不匹配时，拒绝旧检查点，调用方可从原始图文重建。未来若改变字段、语义或恢复协议，需独立版本、迁移规则和拒绝测试。
