# 用一次 3+1 混合批读懂 RSInfra IR

**两条请求共用一次前向计算，为什么最后只有 A 前进了？** 调度器给了四行计算额度，模型按要求读出两行预测。B 在验收时取消，只有 A 的三行进入可见历史。弄清谁决定这三个数，就能沿同一条路径读懂这里的 IR（中间表示）。

| 时间 | 读者要做的事 |
|---|---|
| 5 分钟 | 在本页算清四行的去向，区分模型、实现与请求的职责 |
| 15 分钟 | [跑到第 11 轮](ir-walkthrough.md#无权重跑到第-11-轮)，只改 B 的取消决定，再[换一次真实的 MLP 实现](ir-walkthrough.md#替换第零层的-mlp) |
| 源码深入 | 按[调用顺序](ir-walkthrough.md#源码导航)下断点，[用真实权重核对返回值](ir-walkthrough.md#用真实权重对账)，再[跟踪一次跨进程续跑](ir-walkthrough.md#跟踪一条-red-请求) |
| 独立复审 | 对照 [RFC 0003–0023 的实际职责](ir-system-review.md#21-份-rfc-的职责和效力)，看[五个反例](ir-system-review.md#反例与修订条件)各需要什么触发条件 |

示例固定在 [PR #19 的 `0d348c7`](https://github.com/jiweibo/RSInfra/tree/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83)。这里走 Qwen3.5-0.8B 文本执行器的同步分页路径。请求由验证程序提交，完整在线服务仍在设计中。

## 四行计算，两行预测，三行提交

[真实请求](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/reference.py#L10-L19)里，A 问盒里红蓝球的总数，B 问故事中自行车的颜色。程序先套用 [chat template 并分词](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/generate.py#L32-L42)，再取片段构造固定负载。A 已处理 7 个 token，还要输入 3 个。B 已处理 32 个，拿上一轮预测的 `279` 做一步 Decode。这里观察输入如何推进，未跑到两题的完整回答。

| 打包行 `r` | 请求 | 本次输入 ID | 序列内位置 `p` | 选这行做预测 | 私有 KV 页号、页内行 | 最后去向 |
|---:|---|---:|---:|---|---|---|
| 0 | A | 11316 | 7 | 否 | `(10,3)` | 提交 |
| 1 | A | 13 | 8 | 否 | `(11,0)` | 提交 |
| 2 | A | 357 | 9 | 是 | `(11,1)` | 提交并返回预测 |
| 3 | B | 279 | 32 | 是 | `(12,0)` | 取消，丢弃预测和更新 |

- **算几行**由获准的输入决定。`segments=[0,3,4]` 把新输入切成 `[0,3)` 和 `[3,4)`。`past_splits=[0,7,39]` 切的是拼接后的旧 KV，长度分别是 7 和 32。`positions=[7,8,9,32]` 让两个请求各自接着历史编号。
- **读几行**由 `readouts=[2,3]` 决定。下标指向打包行 `r`。两段都请求最后一行的预测，先选 hidden 行，再乘共享的词表权重。A 的前两行也算过，仍会更新状态。
- **提交几行**由各段的验收结果决定。[本轮回调](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L105-L129)给 A 返回绝对右端点 `10`，对 B 调用 `cancel` 并返回 `None`。宿主等私有写入完成、复核授权，再由 Store 按序列发布整组状态。调用者只拿到 A 的一行 logits。

| 请求 | 进入时 `(长度, version, epoch)` | 本步私有写权 | 退出时 `(长度, version, epoch)` | 若续跑，下一个位置 |
|---|---|---|---|---:|
| A | `(7,2,1)` | 页 10、11 和自己的固定状态副本 | `(10,3,1)` | 10 |
| B | `(32,8,1)` | 页 12 和自己的固定状态副本 | `(32,8,2)` | 32 |

A 先按 `4+3` 提交了两次，B 先按 `8×4` 提交了八次。每次发布，`version` 加一。`epoch` 区分同一请求的新旧写入资格。B 取消后旧写者失效，已有的 32 行还在。输出里的 `published.B = null` 只表示这一次没有发布。两条请求的本步写权都随作用域结束而释放。

这里 B **已经获准计算**，取消只让它的本步结果失效。[复审的反例 A](ir-system-review.md#反例与修订条件)里，B 仍在等待。A 的回调取消并关闭了 B，调度器随后清理延期队列时出错。对比这两例，就能看出状态已发布和调用者收到结果之间还有一步。

> **辨认样例**　这里是 [#8 的分页负载](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L105-L129)，A 从 7 到 10。[#6 的连续存储用例](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L202-L225)从 [8 行前缀](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L165-L170)开始，位置为 `[8,9,10,32]`，A 到 11。两者的 `segments` 和 `readouts` 恰好相同。无权重版沿用 #8 的边界，输入 ID 换成了 `[7,8,9,5]`。

## 请求走哪条路

虚线标出事先构建与绑定的依赖，实线沿着第 11 轮走。`@` 后是 MLIR 符号名。图中省略校验失败的退出分支，完整的[失败实验](ir-walkthrough.md#先预测再验证)另列。

```mermaid
flowchart TD
    HF["固定 HF 快照"] -.-> M["PackedModel 构建 @extend 并持有权重"]
    M -.-> P["Plan 绑定实现并检查本步条件"]
    R["Registry 候选与 plan.mlir"] -.-> P
    Q["Scheduler 选行和读出"] --> S["Session 核对历史"]
    S --> P
    P --> E["Engine 执行 @step，打包并向 Store 申请写权"]
    E --> X["调用已绑定的 @extend，得到预测和更新"]
    X --> D["私有暂存，完成后逐段验收"]
    D -->|A 通过| A["Store 发布长度 10"]
    D -->|B 取消| B["Store 丢弃更新，保留长度 32"]
```

在 [Plan 的守卫](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/plan.mlir#L23-L38)里，`T=4` 是新输入行数，`B=2` 是序列数，`R=2` 是读出数。这里的 `B` 表示批大小。两条序列碰巧各读一行，若只让 A 读出，就会是 `B=2`、`R=1`。

`@extend` 回答「给这些输入和历史，会算出什么」。`@step` 组织一次调用，处理谁可以写、哪些结果可见。`Plan` 把计算位置与具体实现连起来。

[plan.mlir 的绑定行](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/plan.mlir#L14-L16)指定在第零层的 `decoder.layers[0].mlp` 这个位置（site），用 `torch.mlp` 这个实现（Implementation）满足 `qwen35.packed.mlp@1` 契约（contract）。候选还要匹配符号、设备和实际行数。换掉 MLP 后，历史的读写规则仍由 Engine 和 Store 执行。

### 看懂第一段 MLIR

以下两行来自真实运行导出的 `$OUT/revision/baseline/model.mlir` 第 150–151 行，见[生成位置](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L213-L217)和[复现命令](ir-walkthrough.md#用真实权重对账)。节选依赖函数参数和前文定义，不能单独执行。

```mlir
%147 = call @select(%146, %arg3) {rsi.site = "readout"} : (tensor<?x1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
%148 = call @head(%147, %arg5) {rsi.site = "tied_head"} : (tensor<?x1024xbf16>, tensor<248320x1024xbf16>) -> tensor<?x248320xbf16>
```

1. `%146` 是最后一次归一化后的四行，`%arg3` 是 `[2,3]`。`?` 代表动态维度，输入与输出的 `?` 可以不同。`@select` 在此绑定到 `index_select`，得到 `[2,1024]` 的 `%147`。
2. `@head` 读取 `%147` 和嵌入权重 `%arg5`，产生 `[2,248320]` 的 `%148`。`%147` 只定义一次，后续直接使用，这就是 SSA（静态单赋值）。`rsi.site` 给调用位置起稳定名字，排查时搜 `readout` 比记住 `%147` 更可靠。

### 状态怎样跨过一次调用

每层有两个逻辑状态槽（**slot**），例如 `layer0.conv`、`layer0.recurrent`。这个模型每四层有三层 Gated DeltaNet（GDN）和一层完整注意力。按 [schema](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L66-L88) 数出 `18×2 + 6×2 = 48` 个槽。

| 哪些层 | 每层交回什么 | 本次怎么拆给 A、B |
|---|---|---|
| 6 个完整注意力层，编号 3、7、11、15、19、23 | 新的 K、V，各 `[4,2,256]`，按行追加 `append` | 各槽前三行给 A，末行给 B |
| 18 个 GDN 层 | 卷积窗 `[2,6144,4]`、FP32 递归态 `[2,16,128,128]`，整份替换 `replace` | 首维按序列分，A、B 各拿一份终态 |

**view** 标识一份已提交历史，Store 持有它对应的张量。**lease** 给一次调用私有写权。**delta** 是暂存后等待验收的一份结果。发布 A 时把 A 的 48 个槽一起换到新版本。只保留 KV 会丢失 GDN 对前面输入的记忆。

## 看到文件时怎样判断它做了什么

| 看到的东西 | 如何使用 | 它能回答的问题 |
|---|---|---|
| [逻辑模型与算子](model-ir.md) | `model_ir.program` 用标准 MLIR 操作和 `rsi.*` 属性描述张量、调用和状态。`executor.lower` 预先解析 SSA，运行时调用 Python 和 PyTorch | 哪些值流向哪个算子，哪些权重共享？ |
| [RSI 方言](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/compiler/RSI.td#L17-L51) | `rsi-opt` 静态验证真实类型和 `rsi.stage_pair` 等操作。[单组投影](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/stage-pair.mlir)与 Python 暂存协议分别验证 | 哪组状态能产生哪种更新？正式发布仍由宿主执行 |
| [可编译的算子样例](../examples/mlir/README.md) | Transform 对 `silu_mul` 分块，IREE 在 CPU 编译并运行闭合的张量计算 | 变换前后数值是否一致？这个独立样例没有编译整条混合批路径 |
| [计划](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/plan.mlir)和[调度规则](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/schedule.mlir) | 绑定器检查站点、依赖和作用域。[Rules](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rules.py#L182-L209) 让宿主解释受支持的 MLIR 子集。`guard` 用当前形状、地址等判断能否复用 | 哪个实现可用，哪些步骤能执行？重放时还要提供当前的权重、资源和输入 |
| [运行时对象](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L145-L170)和[物理 Buffer](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L35-L58) | `Work`、`Frame`、`View` 描述本步输入和身份。Store 分配页池和固定状态。`placement` 指明状态在哪个执行端、由谁持有 | 哪一行对应哪条历史，写进哪一页，谁能提交？ |
| [实验记录](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L215-L247) | `flow.json` 记录帧、返回、写页和发布。复验从源码重建计划并比较结果 | 那次运行到底发生了什么？记录本身不带张量，也不授予写权 |

## 按问题继续读

| 你想做什么 | 从哪个例子切入 | 再看契约 |
|---|---|---|
| 改 Kernel，确认目标站点真的用了它 | [替换第零层 MLP](ir-walkthrough.md#替换第零层的-mlp) | [实现与回退](qwen35-implementations.md)、[绑定证据](binding-evidence.md) |
| 查 KV 页错位、取消或前缀污染 | [手算位置 7 的地址](ir-walkthrough.md#从位置算到物理页) | [存储](storage.md)、[调度](scheduling.md)、[发布](rule-publication.md) |
| 理解 Multi-LoRA、Spec 和 PD 如何共用状态 | [从 red 前缀到 Decode](ir-walkthrough.md#跟踪一条-red-请求) | [动态参数](multi-lora.md)、[前缀与试算](prefix-spec.md)、[独立 Draft](speculation.md)、[交接](transfer.md) |
| 判断 Graph 到底有没有提交 | [区分三种 Graph 证据](ir-walkthrough.md#辨认-graph-证据) | [异步完成](streams.md)、[设备计划](cuda-plan.md)、[组合验收](feature-matrix.md) |
| 看另一类模型或 TP、PP、EP、CP | [两个 CPU rank 的边界](ir-walkthrough.md#换模型或切到两个-rank) | [跨模型导入](model-families.md)、[分布式执行](distributed-execution.md) |
