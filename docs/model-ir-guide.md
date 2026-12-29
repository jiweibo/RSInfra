# Model IR 设计指南 · 从 Hugging Face 到一次 `@extend`

**Model IR 固定一次增量推理的计算语义。** 给定新 token、各序列的已提交历史和模型权重，模型算完所有新行，按指定顺序返回部分行的 logits，同时交回各层的状态更新。常见的 Prefill 从空历史输入多行，Decode 在已有历史上追加一个生成的 token。两者都在延长前缀，因此可以共用一个 `@extend`，甚至在同一次调用中处理。

RSInfra 用 MLIR 的函数、张量类型和静态单赋值（SSA）把参数、层间依赖和算子结果写在同一份可验证的程序里。这样既能沿一条边追到权重来源，也能在副本上换实现，给后续变换和 lowering 保留结构。**Engine** 接受调度者选好的工作与读出行，组织一步执行。**Plan** 可以为具体调用点选择兼容的 Implementation。**State** 规定读写权限，**Runtime** 在设备工作完成后按序列发布或丢弃。组批、采样和提交策略都留在模型外。

```mermaid
flowchart TB
    subgraph build[构建与绑定]
        direction LR
        H[核对 HF 配置和权重] --> G[按模型族构造 MLIR]
        G --> V[校验接线并绑定实现]
    end
    subgraph run[每一步]
        direction LR
        F[组帧并取得历史和写权] --> X["调用一次 @extend"]
        X --> D[拆分更新并等待完成]
        D --> C[按序列发布或丢弃]
    end
    build -->|复用权重和执行函数| run
```

本文按 [RSInfra `5ef61bb`](https://github.com/jiweibo/RSInfra/tree/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff) 的纯文本、无填充、同步参考路径讲解。主例是 Qwen3.5-0.8B 的 `qwen35.packed_extend@1`，接口规范见 [RFC 0006](model-ir.md)。想边读边看生成文件，可先跑后文的「在 CPU 上生成完整 MLIR」。

## 先把两条历史装进四行

取 `verify_engine.py` 的 `mixed` 用例。A 的提示已处理 8 行，本次继续输入 3 行。B 已处理 32 行，本次输入上一步预测出的 `279`。`Frame.pack` 按 A、B 的顺序平铺。下标从 0 开始，区间左闭右开。

| 打包行 | `tokens` | 序列与段内行号 | `positions` | `segments` 给出的新行范围 | `past_splits` 给出的旧 KV 范围 | `readouts` 中的位置 |
|---:|---:|---|---:|---|---|---|
| 0 | 13 | A 第 0 行 | 8 | `[0,3)` | `[0,8)` | 跳过 |
| 1 | 357 | A 第 1 行 | 9 | `[0,3)` | `[0,8)` | 跳过 |
| 2 | 3618 | A 第 2 行 | 10 | `[0,3)` | `[0,8)` | 输出第 0 行 |
| 3 | 279 | B 第 0 行 | 32 | `[3,4)` | `[8,40)` | 输出第 1 行 |

`segments=[0,3,4]` 是新行数 `3、1` 的前缀和，`past_splits=[0,8,40]` 是历史长度 `8、32` 的前缀和。B 的旧 KV 在拼接张量里从 8 开始，长度为 `40−8=32`，所以它的新位置为 32。整批的 `positions=[8,9,10,32]`。在第 3 层注意力中，行 1 能看 A 的 8 行历史和新行 0、1，行 3 只能看 B 的 32 行历史和它自身。

`readouts=[2,3]` 只控制最后的选行。四行都经过 24 层，最后从 `[4,1024]` 取出 `[2,1024]` 送入输出头，得到 `[2,248320]`。两行 logits 各取最大值对应的 token ID，得到 `314、5926`。**本步提交的是已经输入的 token。** 两条都接受时，长度变为 11 和 33。这两个新预测还没写入历史。

同一脚本的 `cancel` 用例重建相同前缀，再用同一帧演示只发布 A。模型照常算两行分数。决策回调调用 `Store.cancel` 使 B 的旧视图失效，并返回 `None`。`Engine._finish` 只交付 A 的分数，`Batch.finish` 发布 A 的全部 48 槽、丢弃 B 的暂存。B 的 epoch 加一，版本、长度 32 和已提交张量不变。下一步位置为 `[11,32]`。单独返回 `None` 可以丢弃更新，递增 epoch 是 `cancel` 的作用。

> [全局 IR 导读](ir-guide.md) 的分页例子让 A 从 **7** 追加 3 行，A 最终长 10，`past_splits=[0,7,39]`。这里从 **8** 开始，A 最终长 11。两例的新行分段和选行相同，历史与位置不同。

## 同一个入口如何容纳四种调用

令 `B` 为段数，`T` 为新行总数，`L` 为历史总长度，`R` 为读出数。本例分别为 `2、4、40、2`。以下按真实参数顺序压缩展示签名。类型里的 `?` 仅表示该维运行时确定，表中相同字母代表需要额外核对的关系。

| 入口位置 | 逻辑形状与类型 | 本步的约束 |
|---|---|---|
| `%arg0` `tokens` | `i64[T]` | `0 < T < 2³¹`，词表内的文本 ID，排除保留的多模态 ID |
| `%arg1` `positions` | `i64[T]` | 一段历史长 `c`，新增 `q` 行，位置依次为 `c` 到 `c+q−1` |
| `%arg2` `segments` | `i32[B+1]` | 从 0 严格递增到 T，相邻差为 `q`。每条序列本步只出现一次 |
| `%arg3` `readouts` | `i32[R]` | 每项在 `[0,T)`，可空、重排、重复，保留给定顺序 |
| `%arg4` `past_splits` | `i64[B+1]` | 从 0 非递减到 L，相邻差为已提交长度 `c`，逐段满足 `c+q ≤ 262144` |
| `%arg5` 至 `%arg324` | 320 个只读 BF16 张量 | 按 checkpoint 键与槽位匹配，跨步复用 |
| `%arg325` 至 `%arg372` | 48 个历史张量 | 按层排列，每层一对。GDN 首维为 B，KV 首维为 L |
| 返回第 0 项 | `bf16[R,248320]` | 读出行的 logits，`R=0` 时仍返回零行张量 |
| 返回第 1 至 48 项 | 48 个待暂存张量 | 与历史槽同序，GDN 返回 B 组终态，KV 只返回 T 行增量 |

五个帧参数用 `rsi.input` 命名，状态输入和对应结果用 `rsi.state` 标出角色，例如 `layer3.k`。结果的 `rsi.update` 指定 `append` 或 `replace`。这些标记让读者能从一个返回值找到它更新的历史槽。

以下四种工作都使用这 373 个输入和 49 个返回值。改变的是帧中五个向量及对应的历史张量。表中每一轮都从打包行 0 重新编号。

| 工作 | 输入与 `positions` | `segments` | `past_splits` | `readouts` |
|---|---|---|---|---|
| Prefill | 从空历史输入 11 行，位置 0 至 10 | `[0,11]` | `[0,0]` | `[10]` |
| Decode | 上一步的预测作为 1 行输入，位置 11 | `[0,1]` | `[0,11]` | `[0]` |
| Chunked Prefill | 同一提示先输入 8 行再输入 3 行，位置 0 至 7、8 至 10 | `[0,8]` → `[0,3]` | `[0,0]` → `[0,8]` | `[]` → `[2]` |
| Mixed Batch | A 续 3 行、B 续 1 行，位置 8、9、10、32 | `[0,3,4]` | `[0,8,40]` | `[2,3]` |

第一块不取预测仍需推进状态。把混合批读出改成 `[3,2,2,0]` 会让 A 的第 2 行出现两次，A 仍只前进 3 行。复用同一份程序也不保证改变切分后逐位相等，后文给出整段 11 行与 8+3 的实测差异。

## 从 HF 快照到 24 层程序

### 配置决定算法，索引决定参数来源

`examples/models/import_model.py` 的 `import_model` 先读 `config.json`，按 `model_type` 分派到受支持的族规则。主例的 `verify_engine.Audit` 直接进入同一个 Qwen 加载器 `hf_import.load`。它不执行仓库中的 Python `forward`。

1. **确认语义。** 固定 [Qwen/Qwen3.5-0.8B `2fc0636` 的文件清单](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/hf_import.py#L8-L20)。`config` 核对架构、`text_config`、SiLU、无注意力偏置、输出门、共享词嵌入和部分旋转位置编码。`layer_types` 与 `full_attention_interval=4` 必须一致。每 3 层 Gated DeltaNet（GDN）后接 1 层 Full Attention，共 6 组。`rsi.config` 保存上下文上限、RMSNorm 的 epsilon 和 RoPE 的 theta。层序和张量宽度已体现在展开的程序里。
2. **核对权重。** `specs(c)` 生成有序的键和形状。`check_weights` 对照索引和 safetensors 头中的分片、键、形状及源类型，`verify_snapshot` 核对固定的六份文件。488 个键中只加载 320 个文本参数，排除 153 个视觉、15 个 MTP 参数。每个 GDN 层的 `A_log` 和 `linear_attn.norm.weight` 共 36 个 FP32 源张量也按 HF 的加载策略转为 BF16。运行时的递归状态仍用 FP32。
3. **把外部参数接到 SSA。** 例如 `model.language_model.layers.0.mlp.up_proj.weight` 在宿主表中去掉 `model.language_model.` 前缀，按 `specs` 的顺序成为第 6 个权重，即 `%arg10`。入口上的 `rsi.weight` 保留完整键。线性权重按 `[out,in]` 排列。`%arg5` 同时接 embedding 和输出头，额外的独立 `lm_head.weight` 会被拒绝。两个形状相同的权重是否共享由模型族规定。这里用同一个 SSA 值表达共享，不能从形状推断别名。
4. **绑定并持有。** `PackedModel` 冻结配置，核对键集合、形状、dtype、设备、连续布局，持有按顺序排列的权重引用。对权重而言，MLIR 文本记录类型和身份，实际数据随模型存活。`check_identity` 复核模型代际、张量对象、地址和可用的版本计数，可发现通常的原地修改。无版本计数的张量须由加载者保证不可变。模型文本的摘要无法证明内存里的权重字节未变。

### 四个计数从哪里来

| 统计对象 | 推导 |
|---|---|
| 24 层 | `6 × (3 + 1)`，18 层 GDN，层号 3、7、11、15、19、23 为 Full Attention |
| 320 个权重槽 | embedding 与末端 norm 共 2 个。每层 2 个 norm 加 3 个 MLP 权重，另有 GDN 的 9 个或注意力的 6 个。合计 `2 + 24×5 + 18×9 + 6×6` |
| 48 个状态槽 | `18×2` 个卷积窗与递归矩阵，`6×2` 个 K 与 V，按层各一对 |
| 101 个调用点 | embedding 和位置计算 2 个，每层有输入 norm、mixer、后置 norm、MLP，末端有 norm、选行、输出头。合计 `2 + 24×4 + 3`。另有 48 次 `arith.addf` |

## 沿 SSA 读一遍 `@extend`

**Model IR 和 Operator IR 共用一份 MLIR。** `model_ir.program(c, packed=True)` 在 `builtin.module` 中定义 `func.func @extend`。构建器遍历层表，直接生成一个基本块。逻辑上的「层」对应 `decoder.layers[i]` 路径标识的一组调用和两次残差加法。「子图」可以沿 SSA 的定义和使用关系圈出，例如从归一化输入到 MLP 后残差之间的计算。四次调用和两次残差加法都直接写在 `@extend` 里，层与子图不要求额外的函数边界。

先看生成的 `model.mlir` 第 158 行。下面各段都来自同一文件，只为排版折行，各段依赖所在模块的其他定义。

```mlir
func.func private @mlp(tensor<?x1024xbf16>, tensor<3584x1024xbf16>,
    tensor<3584x1024xbf16>, tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
    attributes {rsi.contract = "qwen35.packed.mlp@1", rsi.impl = "torch.mlp", rsi.native}
```

`@mlp` 是一个无函数体的私有声明，24 个调用点都引用它。`rsi.contract` 标识带版本的算子语义，`rsi.impl` 给出默认实现，`rsi.native` 表示由外部适配器提供。`rsi.site` 则标在每一次调用上，区分不同层。打印出的 `call` 对应 `func.call`。`%argN` 是函数形参，等号右边括号里是本次使用的值，左边是新定义的结果。数字由打印器分配，跨版本定位应看契约和站点。

### 第 0 层如何读入两条独立历史

`model.mlir` 第 3 至 6 行从 `@extend` 的开头走到第一个有状态算子。

```mlir
%0 = call @embed(%arg0, %arg5) {rsi.site = "embedding"}
    : (tensor<?xi64>, tensor<248320x1024xbf16>) -> tensor<?x1024xbf16>
%1:2 = call @rope(%arg1) {rsi.site = "text_positions"}
    : (tensor<?xi64>) -> (tensor<?x64xbf16>, tensor<?x64xbf16>)
%2 = call @rms(%0, %arg7) {rsi.site = "decoder.layers[0].input_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>) -> tensor<?x1024xbf16>
%3:3 = call @linear_attention(%2, %arg2, %arg4, %arg325, %arg326,
    %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19, %arg20)
    {rsi.site = "decoder.layers[0].linear_attention"}
    : (tensor<?x1024xbf16>, tensor<?xi32>, tensor<?xi64>, tensor<?x6144x4xbf16>,
    tensor<?x16x128x128xf32>, tensor<6144x1024xbf16>, tensor<6144x1x4xbf16>,
    tensor<2048x1024xbf16>, tensor<16x1024xbf16>, tensor<16x1024xbf16>,
    tensor<16xbf16>, tensor<16xbf16>, tensor<128xbf16>, tensor<1024x2048xbf16>)
    -> (tensor<?x1024xbf16>, tensor<?x6144x4xbf16>, tensor<?x16x128x128xf32>)
```

- `%0` 用四个 ID 查 `%arg5`，得到 `[4,1024]`。
- `%1:2` 中的 `2` 表示两个结果。位置向量产生 cos 和 sin 各 `[4,64]`，后面的注意力层会复用 `%1#0` 和 `%1#1`。
- `%2` 用第 0 层的 `%arg7` 做 RMSNorm。`native.rms` 用 FP32 计算 `x × rsqrt(mean(x²) + epsilon) × (1 + weight)`，再转回 BF16。
- `%3:3` 接收 `%2`、两张边界表、旧卷积窗和递归矩阵以及 9 个权重。`packed_model.mix` 按段取各自的 GDN 状态。`native.delta` 更新卷积窗，计算 Q/K/V、衰减与校正，A 的 3 行走 `chunked`，B 的 1 行走 `recurrent`，再门控投影。
- `%3#0` 是拼回的 `[4,1024]`。`%3#1` 是 `[2,6144,4]` 的 BF16 卷积窗，`%3#2` 是 `[2,16,128,128]` 的 FP32 矩阵。后两项各段只保留终态，结果标为 `replace`，随函数返回。

### 两次残差把第 0 层接到第 1 层

再读第 7 至 11 行。这里可以沿 `%4` 的两处使用看出残差跨过了哪些计算。

```mlir
%4 = arith.addf %0, %3#0 : tensor<?x1024xbf16>
%5 = call @rms(%4, %arg8) {rsi.site = "decoder.layers[0].post_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>) -> tensor<?x1024xbf16>
%6 = call @mlp(%5, %arg9, %arg10, %arg11) {rsi.site = "decoder.layers[0].mlp"}
    : (tensor<?x1024xbf16>, tensor<3584x1024xbf16>, tensor<3584x1024xbf16>,
    tensor<1024x3584xbf16>) -> tensor<?x1024xbf16>
%7 = arith.addf %4, %6 : tensor<?x1024xbf16>
%8 = call @rms(%7, %arg21) {rsi.site = "decoder.layers[1].input_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>) -> tensor<?x1024xbf16>
```

`%4` 把原输入 `%0` 与 mixer 输出相加。`%5` 归一化 `%4`。`%6` 按 gate、up、down 顺序接收三个矩阵。两个上投影各得到 `[4,3584]`，gate 上的 SiLU 先舍入到 BF16，和 up 逐元素相乘，再投影回 `[4,1024]`。`%7` 将结果加回 `%4`。下一层的 `%8` 直接读取 `%7`，换用自己的 `%arg21`。上一层的递归矩阵只供该层下次使用。

### 第 3 层怎样共享位置，又隔离 KV

第 23 至 25 行切换到 Full Attention。它和 GDN 对外都产生一个 hidden 和两个状态结果，状态的读写方式却不同。

```mlir
%20 = call @rms(%19, %arg49) {rsi.site = "decoder.layers[3].input_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>) -> tensor<?x1024xbf16>
%21:3 = call @full_attention(%20, %arg2, %arg4, %arg331, %arg332, %1#0, %1#1,
    %arg54, %arg55, %arg56, %arg57, %arg58, %arg59)
    {rsi.site = "decoder.layers[3].full_attention"}
    : (tensor<?x1024xbf16>, tensor<?xi32>, tensor<?xi64>, tensor<?x2x256xbf16>,
    tensor<?x2x256xbf16>, tensor<?x64xbf16>, tensor<?x64xbf16>, tensor<4096x1024xbf16>,
    tensor<512x1024xbf16>, tensor<512x1024xbf16>, tensor<256xbf16>, tensor<256xbf16>,
    tensor<1024x2048xbf16>) -> (tensor<?x1024xbf16>, tensor<?x2x256xbf16>, tensor<?x2x256xbf16>)
%22 = arith.addf %19, %21#0 : tensor<?x1024xbf16>
```

`%20` 归一化上一层的 `%19`。`%21:3` 取两张边界表、旧 K/V `%arg331` 和 `%arg332`、两个位置结果和 6 个权重。`mix` 按 `past_splits` 切出各段各自的旧 K/V，按 `segments` 切出新行及其 cos、sin。`native.attention` 把 Q 投影的 4096 维按头拆成查询和门。Q/K 归一化后旋转每头的前 64 维。8 个 Q 头分组共享 2 个 KV 头，每头 256 维。在段内做因果注意力，再施加 sigmoid 门和输出投影。

`%22` 只取 `%21#0` 加回残差。虽然 K/V 输入和输出的类型都写成 `tensor<?x2x256xbf16>`，输入各有 **40** 行，`mix` 从完整结果切出的 `%21#1` 和 `%21#2` 各有 **4** 行，标为 `append`。暂存时按新行区间给 A 追加 3 行、给 B 追加 1 行。

### 为什么最后只投影两行

第 149 至 151 行是最后三个调用点。

```mlir
%146 = call @rms(%145, %arg6) {rsi.site = "final_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>) -> tensor<?x1024xbf16>
%147 = call @select(%146, %arg3) {rsi.site = "readout"}
    : (tensor<?x1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
%148 = call @head(%147, %arg5) {rsi.site = "tied_head"}
    : (tensor<?x1024xbf16>, tensor<248320x1024xbf16>) -> tensor<?x248320xbf16>
```

`%146` 归一化第 23 层输出的四行。`%147` 用 `%arg3` 做 `index_select(0, ...)`，动态首维从 T 变成 R。`%148` 用最初的 `%arg5` 对这两行做线性投影。下一条 `return` 先交回 `%148`，再按层交回 `%3#1`、`%3#2` 等全部 48 个更新。只读两行省掉其余行的词表投影，之前的注意力和状态计算仍覆盖四行。

## 谁检查这份程序，谁让更新生效

| 检查位置 | 能发现什么 | 本例中的边界 |
|---|---|---|
| 标准 MLIR verifier | SSA 定义和使用、调用签名、返回类型 | 两个同型矩阵对调仍能通过类型检查 |
| 独立 `rsi-opt --rsi-verify-program` | 站点唯一性、参数角色、状态来源与返回顺序、共享关系 | 对调第 3 层 K/V 报 `state provenance mismatch for layer3.k`。对调第 0 层 gate/up 仍能通过这个 pass |
| `packed_model.verify_model` | Qwen 版本与配置、每个站点的符号、契约、实参顺序、槽名与更新方式 | 逐条对照未变换的规范展开，能拒绝同型 gate/up 接反。绑定路径直接运行这个 Python 检查，C++ 工具可另行复验 |
| 宿主 `Frame.validate`、`Store` 和 `Batch` | 位置、边界、读出范围、当前视图、已提交长度和唯一写者 | 只有拿到当前视图及本次写权，才能把历史与工作段配对。`Frame` 自身没有序列身份 |
| `PackedEntry.extend` 与执行函数 | 权重代际、输入输出槽的实际形状、类型与设备，多个结果的数目，logits 的尺寸 | `segments` 和 `past_splits` 留在 CPU。其余三个帧向量在模型设备。数值正确性另靠独立参考验证 |

### 从 MLIR 到实际调用

`PackedModel.__init__` 解析并验证程序，把 `torch.embed`、`torch.mlp` 等名字映射到张量函数。`executor.lower` 解析静态被调符号，给形参和中间 SSA 结果分配下标，生成固定的宿主执行函数。执行时按下标取参数，调用适配器，追加结果，再按 `return` 的下标取值。`verify_engine.py` 另外创建旧的单序列 `Executor` 和 Transformers 模型做对照。混合批本身走 `PackedModel` 的执行函数。

Qwen 基础入口只有一块直线代码，包含 `func.call`、残差 `arith.addf` 和 `func.return`。通用的 `lower` 还识别 `arith.mulf`、`tensor.concat`，会拒绝递归或不支持的操作。逐段遍历、单行或分块的选择在适配器内，生成循环在外层。这个执行器无法直接接收任意 Python 分支、间接调用、`scf.if` 或 `scf.for`。101 个调用点也不能用来推算设备 kernel 数。

**换一次绑定。** 连续存储主例使用默认实现。另一个 [绑定测试](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/test_binding.py#L78-L105) 在缩小模型上给 `decoder.layers[0].mlp` 分别选 `torch.mlp` 和 `torch.mlp.up_first@1`。`Plan` 匹配契约、站点、设备及行数，`packed_binding.build` 只在副本上把这一次调用改到 `@mlp_selected`。两个计划都有这个符号。实际返回记录显示，候选先算 up 再算 gate，保留 SiLU 的 BF16 舍入点，其余 23 层照旧。先输入 3 行再输入 1 行，两次的 logits 和全部槽逐元素相同。**改变独立投影的执行顺序**和**把两个权重接反**会有不同后果，后者把激活施加给了错误的投影。

### 从张量返回到可见状态

[RFC 0005 的逻辑接口](model-state-engine-ir.md) 用 `view` 表示已提交历史的只读视图，`lease` 表示本步独占的写权，`delta` 表示待验收的更新。早期的 [packed-extend.mlir](../examples/mlir/packed-extend.mlir) 仅投影了两组状态，`@layers` 和 `@head` 只有声明。本文追踪的完整 `@extend` 接收和返回张量，权限由 `engine-step.mlir` 的 `@step` 与宿主共同落实。

1. `pack → acquire` 以 `Work` 顺序生成帧。`Batch` 检查 `View(seq, epoch, version, length)` 是 Store 当前持有的对象，核对历史长度并占用写权。
2. `invoke → stage` 由 `Batch.extend` 逐槽拼接私有输入并调用一次模型。`Batch._prepare` 检查更新之间及与输入、权重、旧历史之间的存储别名。按段拼接新增 KV、复制 GDN 终态，等待完成后才允许消费每条序列的 delta。
3. `finish` 按段还原读出行，检查决策和视图，逐条发布整套状态或丢弃。若 A 只想接受 3 行中的前 2 行，当前 GDN 已吸收第 3 行，缺少对应终态。这个入口会拒绝部分发布，调用方可从原视图重放前 2 行。仅裁 KV 无法恢复 GDN。

`state_ir.stage_module` 还能单独生成带 `!rsi.view`、`!rsi.lease`、`!rsi.delta` 的 `@stage`，用 `rsi.stage_pair` 检查 24 组声明。实际暂存由宿主执行。分页路径另做 gather 和 scatter，注意力仍接收连续历史。把整个 `@extend` 自动转换成物理页操作、可执行的暂存程序和设备代码，仍需进一步的 lowering 与验证。

## 哪些条件能变，哪些需要换契约

### 换参数版本

基础 `@1` 的每一段都用同一组只读权重。启用 `PackedModel(..., lora=True)` 后，`qwen35.packed_extend@2` 保留前 373 个参数和 49 个返回值，追加两项。Engine 的 `@invoke` 同时引用新版模型契约。

| 追加参数 | 类型与用途 |
|---|---|
| `%arg373`，`adapter_ids` | `i32[B]`，每段一个编号。0 选基础矩阵，正数 `j` 选本步表中第 `j−1` 项 |
| `%arg374`，有效权重表 | `bf16[K,3584,1024]`，K 为本步用到的不同适配器版本数。`rsi.parameter` 指向第 0 层 `up_proj.weight` |

这版适配器只作用于第 0 层 MLP 的 up 投影。加载时先用 FP32 计算 `W + scale × (B_lora @ A_lora)` 再舍入为 BF16，`@lora_mlp` 按段取矩阵。49 个 RMSNorm 也显式传入段表，让各段保留独立归约的形状。换段顺序只需重排实参。适配器版本随序列与缓存快照固定，校验还涉及基础模型代际、切分和执行条件。编号只在本步有效，同一组 token 不能凭编号复用另一版本的前缀。

[Multi-LoRA 实验](multi-lora.md) 另用三段相同的 `[248045,846,198]`，编号 `[1,2,0]` 分别选 red、blue、基础权重，首步预测为 `220、1、3710`。这两个适配器是固定种子生成的测试矩阵，未经训练。它们能改变后续层的状态，因而有效权重身份必须参与缓存匹配。

### 换模型族

`import_model` 还接受受限的 `gpt_neox`。它和 Qwen 共用五个帧向量、`PackedEntry`、`Engine.step` 和按序列发布协议，内部接线由各自的构建器决定。真实 Pythia 的 `tie_word_embeddings=false` 要求加载独立输出头。`NeoX` 在转换 dtype 前还检查各源张量的起始地址互异，能发现把同一张量传给两个独立槽的情况。

| 对照项 | Qwen3.5-0.8B 文本 | Pythia-14m `neox.packed_extend@1` |
|---|---|---|
| 层与状态 | 24 层，GDN 与有门 GQA，48 槽 | 6 层全注意力，12 个 FP32 KV 槽 |
| 残差与 MLP | 串行残差，第二个 RMSNorm 读第一次相加的结果，SiLU 门控 | 两个有偏置的 LayerNorm 都读原始 `x`，GELU 分支与注意力按 `(MLP + Attention) + x` 合并 |
| 权重与输出 | 320 个 BF16 槽，共享 `%arg5`，先选行再投影 | 76 个 F16 源张量升到 FP32，`embed_out.weight` 独立，先投影再选行 |
| 可复用范围 | 基础与可选动态参数入口 | 29 个站点，连续 Store，未接入 Qwen 的 BF16 页池或 Multi-LoRA |

[跨模型验证](model-families.md) 使用真实 Pythia-14m `cf967c0`。CPU 上 5 次 packed 调用对应 8 次逐序列 HF 对照，全部读出与 12 槽的最大绝对差均为 0。独立的 [MoE 样例](../examples/mlir/moe.mlir) 用合成权重实跑三个专家的 top-2 路由、分组、按需调用和归并，没有导入完整 MoE checkpoint。当前真实导入只验证上述两个固定快照。增加模型族还需补齐配置语义、参数映射、状态规则和多步参考对照。

## 在 CPU 上生成完整 MLIR

从 [固定快照](https://github.com/jiweibo/RSInfra/tree/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff) 的仓库根目录用 Bash 和 [uv](https://docs.astral.sh/uv/) 运行。首次需联网获取 Python 3.12 和脚本依赖，或使用已有缓存。这里无需下载模型、安装 CUDA 或编译 `rsi-opt`。先用一条命令检查签名、误接、帧和缩小模型的真实张量运算，应看到 `Ran 4 tests` 和 `OK`。

```bash
uv run --no-project --python 3.12 examples/qwen35/test_packed_model.py
```

要看上文所读的完整文件，运行下面一段。`test_import.fixture()` 提供真实宽度和层序，另补上快照的上下文上限。构图只依赖配置和参数规格。脚本先保存正确程序，再尝试把第 0 层同型 gate/up 权重对调，最后试一次越界选行。

```bash
mkdir -p build
OUT=$(mktemp -d build/model-guide.XXXXXXXX)
uv run --no-project --python 3.12 --with torch==2.11.0 \
  --with iree-base-compiler==3.15.0 --with iree-base-runtime==3.15.0 \
  --with ml-dtypes --with numpy python -c '
import sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "examples/qwen35")
import model_ir
from hf_import import config
from iree.compiler import ir
from packed_model import Frame, verify_model
from test_import import fixture

c = config(fixture())
c.max_position_embeddings = 262144
text = model_ir.program(c, packed=True)
with ir.Context():
    m = ir.Module.parse(text)
    verify_model(c, m)
    fn = ir.SymbolTable(m.operation)["extend"]
    print(len(fn.arguments), len(fn.type.results), len(model_ir.find_ops(fn, "func.call")))
    Path(sys.argv[1]).write_text(text)
    bad = ir.Module.parse(text.replace("%arg9, %arg10", "%arg10, %arg9", 1))
    bad.operation.verify()
    try:
        verify_model(c, bad)
    except ValueError as error:
        print(error)

f = Frame.pack(((13, 357, 3618), (279,)), (8, 32), (2, 3))
f.validate(c)
print(f)
try:
    replace(f, readouts=(4,)).validate(c)
except ValueError as error:
    print(error)
' "$OUT/model.mlir"
sed -n '149,151p' "$OUT/model.mlir"
```

在 `sed` 打印末端三个调用之前，预期看到下面四行。

```text
373 49 101
unexpected operation or SSA inputs at decoder.layers[0].mlp
Frame(tokens=(13, 357, 3618, 279), positions=(8, 9, 10, 32), segments=(0, 3, 4), readouts=(2, 3), past_splits=(0, 8, 40))
invalid readout
```

首行依次为输入、结果和具名调用点个数。第二行来自 `verify_model`。同一段错误程序已经通过 `bad.operation.verify()`，问题出在这个站点的实参角色。第四行来自 `Frame.validate`，4 行输入的最大合法行号为 3。错误都在执行模型前发现。可在同一终端用 `sed -n '3,11p;23,25p' "$OUT/model.mlir"` 对照前面的层。这里生成的是程序结构，尚未执行真实权重。

### 可选的真实权重对照

按[快照说明](../examples/qwen35/README.md#复现)准备指定版本的六份文件，将 `MODEL` 设为其本地目录。CPU 验证需要能同时容纳推理模型与独立 Transformers 副本的内存。下列命令每次创建新目录。

```bash
mkdir -p build
OUT=$(mktemp -d build/model-guide.XXXXXXXX)
uv run --no-project --python 3.12 examples/qwen35/verify_engine.py "$MODEL" --device cpu --output "$OUT/engine"
uv run --no-project --python 3.12 examples/qwen35/check_engine.py "$OUT/engine"
```

`$OUT/engine/model.mlir` 是真实执行的入口。`results.json` 的 `steps` 中，按 `name` 找 `mixed`、`cancel` 和 `cancel-next`，检查 `frame`、`sites` 最后两项、`published` 和 `checks`。`check_engine.py` 复核保存的记录，数值对照由 `verify_engine.py` 实际运行。

- **本次 CPU 复验。** 在 `5ef61bb` 上，无权重示例与真实导出的 `model.mlir` 逐字节相同，SHA-256 以 `4280a2653039` 开头。36 次调用包含 3 次预期拒绝，共 45 次序列发布、6 次丢弃、38 行可见读出。相同设备、相同切分下，所选 logits 与 HF 逐元素相同，发布后的 48 槽与 HF 及独立单请求执行器逐槽相同。
- **历史设备证据。** [PR #6](https://github.com/jiweibo/RSInfra/pull/6) 的 [实验记录 `22b2cbd`](https://github.com/jiweibo/RSInfra/blob/22b2cbdb7b6f1ee523c2d3699105d35b1b274296/docs/engine-ir.md) 在 CPU 和单张 H20 上分别跑过同一套 36 步，模型摘要相同。整段 11 行与 8+3 的首个 greedy ID 都为 `314`，末行 logits 最大绝对差在 CPU 为 `0.1484375`，在 H20 为 `0.125`。分块会先把前 8 行归约进 FP32 递归矩阵，改变了后续浮点运算顺序。本次 CPU 复验重现了前一个差值，未重跑 H20。这些结果只覆盖给定输入与执行条件，不说明性能。

## 源码阅读顺序

链接固定在 `5ef61bb`。从头读可以复原模型的构建过程。只想跟一次调用时，从第 4 项的 `mixed` 开始，运行到 `invoke` 再看第 6、7 项。

| 顺序 | 文件与符号 | 重点 |
|---:|---|---|
| 1 | [`import_model.py · import_model`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/models/import_model.py#L293-L311) → [`hf_import.py · specs / load`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/hf_import.py#L84-L169) | 从模型族追到有序参数表 |
| 2 | [`model_ir.py · program`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/model_ir.py#L104-L219) | 先定签名，再创建声明、站点和 24 层 SSA 边 |
| 3 | [`packed_model.py · verify_model`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_model.py#L77-L208) → [`executor.py · lower`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/executor.py#L25-L87) | 看同型误接如何被拒绝，SSA 如何变成参数下标 |
| 4 | [`verify_engine.py · Audit.seed / exercise`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/verify_engine.py#L165-L227) | 找出 A 的 8 行前缀、B 的单行输入和取消分支 |
| 5 | [`engine_ir.py · Engine._pack 至 _finish`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/engine_ir.py#L145-L208) | 追踪一次调用的帧、预约、读出与决定 |
| 6 | [`state_ir.py · Batch`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/state_ir.py#L137-L231) → [`packed_model.py · PackedEntry.extend / PackedModel`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_model.py#L271-L370) | 在模型边界核对 48 个槽，返回后看各序列的版本怎样变化 |
| 7 | [`packed_model.py · mix`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/packed_model.py#L216-L232) → [`native.py · attention / delta / mlp`](https://github.com/jiweibo/RSInfra/blob/5ef61bb73e14aff00e702a9e6ce9ba3e0229e9ff/examples/qwen35/native.py#L37-L156) | 区分逐段读取的历史、拼回的新行与每段的终态 |
