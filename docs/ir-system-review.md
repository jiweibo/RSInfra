# IR 体系复审 · 一步推理中，谁能让结果可见？

[Issue #20](https://github.com/jiweibo/RSInfra/issues/20) · 评审基线为 [PR #19 的完整树 `0d348c7`](https://github.com/jiweibo/RSInfra/tree/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83) · RFC 0003–0023

初次阅读建议先看 [5 分钟导读](ir-guide.md)，再做 [15 分钟无权重实验](ir-walkthrough.md)。已有运行结果时，可以按[源码导航](ir-walkthrough.md#源码导航)定位调用点，或直接查[各 RFC 的职责](#21-份-rfc-的职责和效力)和[复现附录](#复现附录)。

**建议先明确模型算什么、一步交给谁执行、满足什么条件才能发布。** 同一模型的 Prefill、Decode、混合批和试算可以共用一个 packed `@extend`。Plan 在副本上选择实现，Runtime 才能把一条序列的完整新状态换成下次可读的历史。下一步应先让执行帧、历史和写权始终相符，再扩大 Agent 能替换的范围。暂不需要为每种服务特性再建一种 IR。

三条路径均通过 CPU 独立对照。Qwen 的替代 MLP 真正执行了，LoRA 前缀移交给同机另一个进程后可以续跑，Pythia 分给两个 rank 计算后仍能一次发布全部槽。下面的反例集中在这些正例没有覆盖的边界。

| 本次最重要的发现 | 在什么条件下出现 | 实际后果 |
|---|---|---|
| **P1 · A　队列清理晚于提交** | 不改 IR，在 A 的决定回调中取消并关闭延期的 B | A 已发布却收不到结果，旧队首还会阻塞 C。若回调抛错，下一轮可能重复执行 A |
| **P1 · B　执行和记账读取了两份输入** | 不改 IR，回调在返回前复用调用方的 `work` 或 `readouts` 列表 | 错误的 token 历史可以命中真实快照，或将非末行预测交给下一次试算 |
| **P1 · C　读页规则可间接写已提交页** | 必须替换存储 MLIR，在 `@gather` 内增加到 `@scatter` 的调用 | 子序列丢弃、父视图未变，但父序列的 12 个 KV bank 都变了。原规则和合法内联版没有出现此问题 |
| **P2 · D　前缀查表的输入校验** | 用布尔值或浮点数查找已有整数 token 的前缀 | 热命中绕过冷执行的 token 类型检查 |
| **P2 · E　离线记录的一致性** | 只改离线记录中重放末行的一项预测 | 检查器仍接受与修正项矛盾的记录，实际模型状态未变 |

P1 表示应在依赖该接口或开放相关改写前修复，P2 表示应收紧输入或证据检查。没有证据将它们定为 P0。可直接查看[反例与修订条件](#反例与修订条件)或展开[复现附录](#复现附录)。

**审查口径。** 评审覆盖 #19 的完整快照，共 163 份文件。相对父提交 `3740916` 的增量只有五份。本次沿实际调用链核对五个预期。相同设备与切分下应能重建每个可见槽。取消或失败应保留同批及延期请求的正确行为。只读路径不能改变旧前缀。等价改写应保持决策。声称命中的实现应当有独立的实际调用证据。范围限可信适配器、每个 Store 一个宿主所有者。**源码**指冻结版本的静态路径，**实跑**与**反例**指本次 CPU 验证，**历史**指已有公开实验。推断和未测项另列。

## 先跟一批请求走一遍

把模型的一步计算看作函数 `@extend`。Model IR 描述整个函数，Operator 契约说明其中一次调用的含义，Implementation 可以继续分解算子，也可以绑定库函数或 Kernel。Engine IR 的 `@step` 负责一次调用前后的工作，不负责整个生成循环。例如 [run_engine.generate][run_engine.py-31-57] 在 Python 中选择下一批、处理停止条件，直接调用 Engine。下面的分页路径还经过 Session、Scheduler 和 Plan。

下图是据源码画出的控制与数据关系。实线是分页执行路径，虚线是独立检查。`@stage` 在两处出现，含义不同。

```mermaid
flowchart TB
    M["HF 导入模型 Program 与槽声明"] --> P["Plan 绑定 Registry 中的实现"]
    Q["Session 与 Scheduler"] -->|本轮 Work 和读出| P
    P -->|绑定有效，选定执行路径| E["Engine 执行 @step"]
    E -->|申请写权| S["Store 保管已提交快照"]
    S -->|只读历史| X["一次 packed @extend"]
    P -->|已绑定的模型副本| X
    E -->|帧| X
    X -->|分数与全部更新| R["暂存、等待、核对决定"]
    R -->|逐序列提交或丢弃| S
    S -->|新视图或原前缀| Q
    M -.-> V["类型化 @stage 投影交给独立 verifier"]
```

**实跑。** 用固定 `Qwen/Qwen3.5-0.8B`，显式选择 `torch.mlp.up_first@1`。下面是 [分页验收的第 11 轮][verify_flow.py-105-144]，A 从 7 行继续。[RFC 0008](engine-ir.md) 的另一组输入从 8 行开始。

```text
                         A 追加三行         B 追加一行
 tokens                [11316, 13, 357,       279]
 positions             [    7,  8,   9,        32]
 segments              [0, 3, 4]     本轮新行的边界
 past_splits           [0, 7, 39]    旧 KV 的边界
 readouts              [2, 3]        要预测的两行，索引指向本轮
```

按下面六步读源码，就能区分模型载入时、计划绑定时和每次调用时的决定。

1. **导入。** [hf_import.load][hf_import.py-134-169] 校验固定快照的六份文件、索引、参数名、形状和源类型，按显式 BF16 策略加载 320 个文本权重。[model_ir.program][model_ir.py-118-218] 建 `func.func @extend`。embedding 和输出头共用同一个 SSA 参数。v1 有 `5 + 320 + 48 = 373` 个输入，返回 logits 和 48 个更新。实际权重值不写入模型文本。
2. **绑定。** [bind_plan][plan.py-49-118] 用 `rsi.bind` 找 `decoder.layers[0].mlp`，核对站点、契约、目标和实现。`Registry` 提供候选，[packed_binding.build][packed_binding.py-80-144] 比对受信定义，在副本上克隆 `@mlp_selected`，只改这一处 callee。[executor.lower][executor.py-25-85] 按 SSA 槽解析实参和函数。在计划允许的目录内，切换 `rsi.impl` 会改变实际调用的函数，不能借同名 ID 执行任意源码。
3. **组批。** [Scheduler._select][schedule.py-73-123] 调用 `@grant` 与 `@read_count`，独立核对预算、页成本和不可拆分性。这轮有 4 行额度、3 组空闲页，每页 4 行。A 要复制已有的 3 行尾部，再写 3 行，需 2 组。B 需 1 组。`T=4` 是总新行数，`B=2` 是段数，`L=39` 是总历史行数，`R=2` 是读出数。`?` 不代表这些维度相等。
4. **执行。** [同步 `@step`][engine-step.mlir-19-26] 的 `pack → acquire → invoke → stage → finish` 驱动宿主调用。[Frame.validate][packed_model.py-38-74] 核对位置、边界和读出。`Batch` 独占各段写权，复制状态输入。[PackedEntry.extend][packed_model.py-289-320] 执行 Plan 传入的函数，未指定时使用原默认绑定。`segments` 和 `past_splits` 留在 CPU。[mix][packed_model.py-216-232] 按段隔离历史，末端先选行再投影。这里的 101 个站点只统计模型调用点，设备 kernel 需另计。
5. **暂存。** [Batch._prepare][state_ir.py-191-216] 检查来源、槽类型和存储别名。6 个全注意力层的 12 个 K/V 更新按新行区间切分并追加。18 个 GDN 层的卷积窗口与 FP32 递归矩阵共 36 槽，按段号取整份替换值。[PagedBatch][paged.py-232-266] 复用完整旧页、将部分尾页复制到私有页。这里 `engine.stage@1` 对应的 `host.stage` 是宿主入口，并未执行 ODS 投影。
6. **发布。** [Engine._finish][engine_ir.py-175-208] 分配读出、收齐决定、复核视图并等待完成。[Batch.finish][state_ir.py-218-231] 才把该序列的 `(view, 全部槽)` 一次换入 Store。A 的版本变为 3，长度 10，预测 248046。B 取消，epoch 增一，长度仍为 32，旧前缀可读，结果字典没有 B。之后 Session 根据执行结果追加 `History`。发布的原子性止于单条序列的 Store 快照，队列清理和输出交付各自还有失败点。

**下一轮为什么不能只截短 KV？** C 命中 A 的完整切分 `(4,3,3)`，写时复制后到 11 行。试算 `[314,220,17,42]`，只接受前两项。结束时的 GDN 终态已经见过被拒的后两项。这里没有长度为 13 的完整检查点，因此先丢弃四行结果，再从 11 行重放 `[314,220]`，一次发布到 13，预测 16 留到下一步输入。[实跑代码][verify_flow.py-145-182] 还核对了缺页、行额度延期、父序列不变与续跑。18 轮共 16 个调度步骤、15 次序列发布、另有 1 次只读探针，最后收回 13 组页。每个调度步骤都观察到 1 次 `up_first` 和 23 次原 MLP 返回。[独立 HF 和单请求对照][verify_engine.py-88-105] 在相同切分下逐次核对读出及 48 槽，最大绝对差为 0。

## 什么真的控制执行

**实跑对照。** 缩小的 24 层 CPU 模型，A 输入 `(2,5,7)`，B 输入 `(8,)`，读末行，8 组页。每次从空 Store 开始。比较真实返回、两条序列共 96 个可见槽、版本和余页，不以 Plan 标签作为判据。

| 只改一处 | 观察 | 这项信息的用途 |
|---|---|---|
| 原版与交换 `@grant` 中 `minui` 两个实参的版本 | 均执行 24 次默认 MLP，A、B 都到版本 1，余 6 组页，分数和全部槽相同 | [标量 SSA][schedule.mlir-7-25] 确实求值，等价改写不改变分配 |
| 只令 `%page_limited` 恒真 | 两条原因从 `ready` 变成 `pages`，其余同上 | 该位只影响这轮的理由记录。真正决定准入的是 `q`、页数和宿主复核 |
| `@read_count` 的普通读出改成 0 | `invalid read count`，模型调用 0，余 8 组页 | 受约束的建议不能改写请求的读出意图 |
| `host.finish` 改成 `host.discard` | 仍执行 24 次 MLP，无可见输出，两版本仍为 0，余 8 组页 | 步骤绑定确实改变可见效果 |
| 仅切换到 `torch.mlp.up_first@1` | 实际返回数变成 1 加 23，分数与 96 槽不变 | 计划在副本上替换了一处实现，函数返回与绑定一致 |

**验证层各自检查什么？** 交换某层同型 K/V，标准 MLIR 通过，项目 `rsi-opt` 和 Python 都拒绝。交换第 0 层同型 gate/up，或把同步 `@stage(%writes)` 接成 `@stage(%lease)`，标准工具和独立 pass 均通过，但 [verify_model][packed_model.py-193-208] 和 [verify_step][engine_ir.py-83-104] 分别拒绝。这里没有观测到错误执行。只跑其中一个 verifier 仍可能漏掉接线错误。

| 层次 | 当前实际范围 | 边界在哪里 |
|---|---|---|
| 静态投影 | [stage_module][state_ir.py-17-54] 从同一槽声明生成独立函数。固定 Qwen 为 97 个参数、24 个 delta。`canonicalize,cse` 前后仍有 24 次 `rsi.stage_pair`，对调第 3 层 K/V 会被拒绝 | [verifyStage][rsi-opt.cpp-133-187] 检查角色、效果、覆盖和唯一消费。[导出][verify_engine.py-236-250] 不构成 `@extend → @stage → 设备写` 的 conversion pass |
| 解释与绑定 | `executor.lower` 生成宿主调用计划。[rules.bind][rules.py-100-179] 解释有限位宽算术、直接调用与一维 MemRef 操作，实际通过 `narrow/copy_` 搬运数据 | MLIR 直接参与运行，整模仍由宿主编排。普通分页入口先 gather 连续历史再做 attention |
| 物理执行 | Torch 适配器执行算子，闭合纯张量区域可交 IREE。`engine.streams@1` 另传完成事件，[Flight 和 StreamStep][streams.py-39-132] 在 CUDA 上记录、等待、检查，异常先排空，不能确认则隔离 | CPU 只验证宿主协议。`plan.step@1` 的六个事件和 scratch 寿命用于校验模板，不分配实际工作区，不证明设备完成 |
| 可选设备计划 | 普通 [Plan.step][plan.py-243-292] 即使显示 `trace-replay`，仍走 eager。本次第 12、17、18 轮如此。另一个 [CudaPlan][cuda_plan.py-438-529] 才能选择真实提交 | [设备配方][cuda-plan.mlir-13-20] 默认容量 16，`@guard` 的上限为 64，旧单请求另用 64/128 两个桶 |

## 两条跨层路径

### 路径一　不同参数共享什么，交接后由谁发射

**实跑，Qwen `packed_extend@2`，同机 CPU 两进程。** [源端][verify_matrix.py-430-499] 一次送入三份 `[248045,846,198]`，red、blue、基础权重选择号为 `[1,2,0]`，各自末行预测 `220、1、3710`。选择号仅是本步索引。`@2` 追加两个形参，只有第 0 层 `up_proj` 用有效表，49 个 RMSNorm 调用按段处理。即使 red v2 矩阵与 red v1 逐元素相同，也不能命中 v1 的 pin。[AdapterStore][lora.py-159-220] 按真实句柄核对序列、pin 和表，Session 还要匹配 Program、布局、数值策略、token 与 cuts。

1. 同一 red 前缀分出两支。一支取消，另一支试算 `[220,221]`，仅重放首项，得到 `cuts=(3,1)`。此时已处理 4 行，**下一项恰好也是 220**，不能把它再算进长度。
2. [交接 MLIR][transfer.mlir-14-29] 驱动 `freeze → prepare → grant → install → retire`。`READY` 只说明私有写入完成。授权后源端不能自行取回写权。[Receiver.install][transfer.py-434-468] 复核许可、执行者、有效参数、页代次、独占性和回读内容，目标从 `4/kv` 的一组源页恢复到 `2/vk` 的两组本地页。安装使 epoch 从 1 到 2，内容版本仍为 1。重复许可只返回 ACK。
3. [claim][transfer.py-470-488] 单独领取首项，[PlacedStore.acquire][transfer.py-153-164] 检查首次 Decode 输入。未领取时快照已可见，模型调用仍为 0。只有[已领取的本地目标][cuda_plan.py-377-417] 才能为该交接准备新的图。不传源地址、事件或图。CPU `prepare` 返回空，正式两步为 eager，提交数 `0、0`。`220 → 16 → 13` 三个边界的 48 槽均与同切分 HF 相同，两端各收回 12 组页。另有[两个守卫负例][verify_matrix.py-122-170]在 CPU 上临时注入就绪标志，换表地址或传错代次均只执行一次 eager 并丢弃，未发射图。
4. [composition.classify][composition.mlir-1-21] **只做独立验收**。[验证程序][verify_matrix.py-515-559] 在收齐实际结果后才构造判据。2,048 个布尔组合验证逻辑。19 个观测每项核对一个效果。二者都不能代替运行时的许可与完成检查。

**历史，单张 H20。** [RFC 0022 的独立采集][feature-matrix.md-189-196] 将 14 次图提交定位到目标进程，两步各七段。另一项 [RFC 0020 单行实验][cuda-plan.md-140-157] 在 #16 复测中准备 280.460 ms，16 对同步稳态的 eager / Graph 中位数为 32.431 / 16.142 ms。[#18 运行时复查][cuda-plan.md-178-188]另外核对了四步 HF 和全部状态。它们不证明 PD 降低延迟、双流与图已经组合，或短请求有同样收益。本次没有执行 CUDA 或性能测试。

### 路径二　模型分工不等于交接写权

**实跑，CPU。** Pythia-14m 的 [普通入口][verify_models.py-31-98] 五次 packed 调用对应八次独立 HF 调用，读出和 12 个 FP32 KV 槽的最大绝对差为 0。另跑 [分布式验证][verify_distributed.py-123-175]，四种计划分别核对单进程模拟和真正的两个子进程。`rsi.group` 的**顺序**决定 `cuts` 归属，不按消息到达顺序拼接。`post → wait` 经 [Flight][distribution.py-206-247] 驱动。[LocalRanks.attempt][local_ranks.py-181-217] 另等两端最终确认，异常停用组。父进程通过本地 socket 转发，未调用 NCCL。

| 计划 | 实际范围及独立参考 | 本次结果 |
|---|---|---|
| PP | [pipeline_step][rank_ops.py-274-298] 替换一次模型调用，Pythia 的 6 层切为 3+3。父进程仍走原 `Engine` 和连续 Store | `3+1+2+1` 四次完整发布。7 行全词表和每次 12 槽相对 HF 最大绝对差为 0。父进程统一提交 |
| TP | Pythia 真实第 0 层 MLP，对照未切分 HF MLP | 最大绝对差约 `2.14e-7`，不发布请求状态 |
| EP | 合成三专家 top-2，对照标量参考，未导入完整 MoE 模型 | 三组最大绝对差约 `2.38e-7` |
| CP | 合成单头六位置，对照完整 causal SDPA | 最大绝对差约 `5.96e-8` |

PP 只分摊**本步计算**。PD 移交的是**已提交的前缀和后续写权**。这里既没有把 FP32 NeoX 接入 Qwen 的 BF16 页池，也没有证明四种并行可以嵌套或与 PD 跨机组合。

## 21 份 RFC 的职责和效力

下表按职责归类。定义与消费关系据源码，验证列中“历史”以外的运行结果均来自本次 CPU 复核。新旧能力的组合范围以实际验证为准。

### 模型、算子与状态

| RFC 与当前效力 | 权威定义与真实消费者 | 验证范围 |
|---|---|---|
| [0003](mlir-model-compiler.md)　仍是设计原则 | Model 与 Operator 是同一 MLIR 的不同粒度。`func` 声明契约，`Implementation` 描述候选，[框架][framework.py-188-304] 解析、展开、链接 | IREE CPU 可执行闭合的 SiLU 样例。decoder 样例只展示单层结构 |
| [0004](qwen35-implementations.md)　保留单请求实现，非 packed 默认值 | [decay_ir.variants][decay_ir.py-22-68] 和 `fusion.programs` 展开单行 GDN，旧 `Executor` 消费。0014 收紧行域 | CPU 分解、融合、回退。历史 H20 四后端与旧 `DecodeSession`，不能挪作 0020 的证据 |
| [0005](model-state-engine-ir.md)　保留先算后发布原则，接口由 0006–0008 细化 | [缩小样例](https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/packed-extend.mlir) 展示分段和选行。早期单序列执行器返回完整 KV，packed 接口只返回新增的 KV 行 | `test_packed_extend` 实跑选行和协议。历史只裁 KV 的反例仍约束 0012 的恢复 |
| [0006](model-ir.md)　当前 Qwen v1。0016 并列 v2 | [program][model_ir.py-104-155] 定帧、权重、状态角色与结果，`verify_model` 与 `PackedModel` 消费。0014 补[配置冻结和权重代际][packed_model.py-248-287] | 固定权重 24 层、101 站点。尚无通用 HF 图捕获 |
| [0007](state-ir.md)　所有权有效，介质由 0009 扩展 | [schema][model_ir.py-46-88] 生成有序槽，投影和 `Batch` 共用。类型化能力和宿主 view 分属静态投影与运行时 | Qwen 24 组投影，实际按序列检查与交换。0021 的 `state.kv@1` 另验 FP32 组 |
| [0021](model-families.md)　增加模型族，修订完整性谓词 | [import_model][import_model.py-293-311] 按显式结构分派。NeoX 要求规范展开，复用 `PackedEntry` 与 `Engine`。`prefix.longer@2` 读 Store 的 `complete`，允许各模型有不同的槽数 | 真实 Pythia 和 Qwen 分开验证，独立 [MoE 块][moe.py-50-118] 只验路由与归并 |

### 组批、计划与发布

| RFC 与当前效力 | 权威定义与真实消费者 | 验证范围 |
|---|---|---|
| [0008](engine-ir.md)　同步 `engine.step@1` 仍有效 | `@step` 定有限顺序，`verify_step` 检查票据，Engine 绑定宿主实现。0017 另开事件入口 | 混批、重排、空读出、取消。常驻服务循环仍待实现 |
| [0009](storage.md)　物理分页有效，布局以 0014 为准 | [storage.layout、reserve、offset][storage.mlir-3-24] 定页宽、顺序和地址。`PagedStore` 持有代次、页表与引用，`PagedBatch` 做写时复制 | 跨页、换宽、换 bank、丢弃。间接效果见 C |
| [0010](scheduling.md)　策略有效，授权由 0013 收紧 | `schedule.grant@2` 从 Store 接收页宽，`read_count@1` 建议读出数。`Scheduler` 才维护队列、计费和轮转 | 轮转与双预算延期。回调关闭延期项见 A |
| [0011](execution-plan.md)　保留模板和轨迹。0014 改实调，0020 加设备计划 | [plan.step@1][plan.mlir-3-22] 定事件链、站点与 scratch，`bind_plan` 校验，`Plan.choose` 用 `@guard` | 轨迹、寿命冲突和失配。模板本身没有发射图 |
| [0012](prefix-spec.md)　保留确定性前缀与重放 | `Session` 持有 token、切分、末预测和 pin。[Trial][prefix_spec.py-202-263] 消费 `compare/resolve`。0013 掌握发布判据 | 0、部分、全部接受与无重放能力。读出须含末行才有初始预测。输入一致性见 B、D |
| [0013](rule-publication.md)　取代早期规则位宽和试算准入 | [标量解释][rules.py-40-86] 按类型执行。Session 开票，[acceptance.verify][acceptance.py-30-63] 独立复算最长匹配、修正与端点 | 等价改写不误收，错误规则与无票据被拒。不覆盖任意 Python 回调 |
| [0014](binding-evidence.md)　取代仅看 ID 的绑定证据 | `Slot`、冻结配置、`storage.layout@1` 和受信目录分别管各自事实。`build` 特化，`verify_flow` 观察实调，`check_flow` 复核 v2 记录 | 换实际函数、坏来源、失效代际、十项离线负例。剩余证据缺口见 E |
| [0015](core-contracts.md)　跨层共同约束，不新增语法 | Program、Contract、Resource、Effect、Placement、Implementation 六个视角。[verifyResources][rsi-opt.cpp-216-282] 检查槽的生产者与所有者，`verifyEvents` 检查计划依赖，Store 复核本次授权 | 同型错接、共享头、模型换代与误接事件。不替代族 verifier 或运行时等待 |

### 可选功能与组合

| RFC 与当前效力 | 权威定义与真实消费者 | 验证范围 |
|---|---|---|
| [0016](multi-lora.md)　补充 `packed_extend@2`，保留 v1 | `AdapterStore.install` 物化有效矩阵，`parameters` 给出选择表，[lora_mlp][lora.py-60-66] 按段投影。状态绑定参数版本，号码只在批内使用 | 第 0 层的单个 up 投影，适配器由固定种子生成，未经训练 |
| [0017](streams.md)　补充 `engine.streams@1` | [事件 SSA][streams.mlir-20-33] 串起读、算、写和 `await`。`Flight` 解析流与具体事件 | CPU 验过期、重复、排空失败。[历史 H20][streams.md-101-110] 验每步两次真实跨流等待，不等于已证明重叠收益 |
| [0018](transfer.md)　补充逻辑状态交接 | `state.transfer@1` 管顺序，`qwen35.logical@1` 管载荷。`Route` 分派到 [Sender][transfer.py-245-308] 和 Receiver，端点掌握许可和去重 | 同机可信进程、布局转换、丢 ACK 与重试。无持久仲裁 |
| [0019](speculation.md)　扩展 0012，不替代 greedy | `spec.round@1` 定顺序，[Tree.paths][spec_ir.py-89-119] 取每条因果分支。`Speculator` 分离 Draft/Target，[复核、发布、消费][speculate.py-178-224] 分步完成 | 分支 greedy、单候选离散 top-4 抽样和回执去重。未验证树形随机采样，未完成回执不能交给 PD |
| [0020](cuda-plan.md)　补充实际图计划 | `graph.prepare@1`、`graph.submit@1` 由 [Recipe][cuda_plan.py-28-82] 绑定，`Image` 固定直接参数和地址，`Launch` 按段提交和等待 | CPU 静态计算及宿主异常注入。实际七段图、六处动态图外上下文只引用历史单卡证据 |
| [0022](feature-matrix.md)　组合验收，非新增调度器 | `composition.classify@1` 只供 [observations][verify_matrix.py-320-406] 比对。真实决策仍由前述接口分别执行 | red 分支、取消、部分重放、交接、领取、地址和捕获代次。CPU 上不把静态运算当作图 |
| [0023](distributed-execution.md)　补充有序组计划 | `plan.distributed@1` 定轴、组序、切分和交换。[DistributedPlan][distribution.py-187-219] 与 `LocalRanks` 消费。只有 PP 接入状态提交 | 两个本机 CPU rank，含缺员、超时与重复末包。多 GPU、原生集合及分布式 PD 未测 |

**版本校正。** [#10 的评审](ir-architecture-review.md) 冻结的是 #8 `2e5634b`。#12 的 `bc71909`、`33cc718` 已分别落地 0013、0014。本次用 `(2,5,7)` 后的预测 16 检验错误草稿 17，原式、`i1` 上与 `1+1` 异或的等价式、规范化后的式子均接受 0 项。把 `eq` 变为 `ne` 则在发布前拒绝。四者都保留版本 1、长度 3 及全部槽。普通等待取消和绑定换代的回归也通过。反例 A 还需要**在回调内关闭已延期的另一个请求**，这个条件超出了早期取消回归的覆盖范围。

## 哪些事实应该进 IR

改写前后，谁仍然需要理解这个事实？把检查所需的语义留在 IR，把只在一次执行中存在的授权留给持有者。

| 事实 | 建议保留或补齐的表示 | 不应由它证明的事 |
|---|---|---|
| 计算、形状和调用依赖 | 标准 `func`、`tensor`、`arith`、`linalg`、`scf`、`memref` 与 Transform。用 SSA 表达共享和先后。`rsi.site` 用语义路径，不用临时 SSA 编号 | `tensor<?x…>` 不保证轴相等或无别名。支配关系不证明设备已经完成 |
| 状态能力与更新语义 | 保留 [ODS][RSI.td-12-69] 的 `!rsi.view/lease/delta`、`#rsi.mask/update`、`rsi.attend_append/stage_pair`。`MemoryEffectOpInterface` 分别报告读 CommittedState、写 TentativeState。[程序 verifier][rsi-opt.cpp-115-187] 再查唯一消费与整组覆盖 | `rsi.update = "append"` 是模型结果上的普通属性，`#rsi.update<"append">` 才是已注册属性。二者同源，运行时的写权仍由 Store 授予 |
| 契约、角色与跨调用效果 | `rsi.contract`、`rsi.impl`、`rsi.effect`、`rsi.placement` 目前主要是标准属性加项目约定。固定直线模板可继续用 `func.call` 加 verifier。允许改写跨边界移动读写前，应能查询传递效果和别名。多个 pass 确需同一有限枚举时再加带校验的 Attr | 名为 `read.view` 不构成只读证明。同步 `@step` 的 `index` 仅索引本次对象表。其他计划也可用它串接宿主上下文，复制它无法获得 lease |
| 配置、实现域和实验 | 模型族维护一次槽模式和配置，生成 ABI、投影和运行时描述。Registry 管实现、来源、目标、行域。保留独立族检查和参考。实验记录保留实际返回、数值、失败、计时与版本 | Program 摘要无法证明权重内容。候选 ID、`selected` 和离线记录都不能授予调用或晋升许可 |
| 每步动态事实 | Runtime 保有当前 view、写者、页代次、pin、参数读者、真实地址、流、事件和许可。宿主掌握队列、预算、取消、重发和输出领取 | 不能把地址、页号、批内选择号或 CUDA 事件写成可迁移身份。同字段复制品不能恢复本地授权 |

**值得消除的重复。** 模型更新模式已经收敛到 `Slot`，布局宽度已由 `@page_rows` 传到调度。不要再加一份 JSON 图。还需收敛的是执行帧和 History 的两次解读、`@plan` 事件与真实 `@step` 的对应、跨调用的读写许可。保留 C++ 与 Python 对关键事实的独立反证。固定 Qwen 的 `qwen35.stage@1` 限 24 组，缩小混合模型能按 schema 运行并不使这份投影自动通用。不要静默放宽同名 ABI。

## Agent 到底可以替换什么

**能手工改写、有实际消费者、已有 Agent 自动提出并验证**是三个不同层次。比如旧版 [IREE 衰减后端][decay_kernels.py-48-80] 会独立验证 VMFB，再由 Driver 在模型流上发射同次编译、核过 ABI 的 PTX。此处有物理 Kernel，不代表整模由 IREE 执行，也不代表 Agent 已接管这条后端。

| 层 | 能读、生成或替换到哪里 | 验证与回退 |
|---|---|---|
| 模型与算子 | 导入器生成规范 Program。[纯张量框架][framework.py-277-358] 可读契约、递归展开、回放 Transform、导出闭包。Agent 的改写范围仍限于受支持的子图 | 固定族检查角色和接线，NeoX 只收同配置规范展开。缺合法基线就拒绝，不让 HF 运行未知代码 |
| 单请求 Kernel | 当前 [离线策略][rsi_policy.py-163-241] 读观测与失败，最多提出三次受限改写。只针对旧 CPU 单行 GDN `update_readout`，沿 head/key 分块。舍入反例永不晋升。0004 的 Torch、Triton、CUDA、IREE 衰减候选是另一条受信目录路径 | [实验][rsi_agent.py-254-314] 先验实际返回、独立参考和续跑，再比较成对计时。[门槛][rsi_policy.py-244-271] 为子图、整步中位数至少改善 5%、3%，分别至少赢 24/32、9/12。只切私有引用，复核失败退回 split |
| Packed 实现与计划 | 可显式选择目录内的第 0 层 MLP，或另建支持动态参数的 v2。Registry 只在[受信目录][packed_binding.py-40-68]中选择实现。现有 Agent 不生成这些 packed 绑定 | 绑定前查来源，调用前查实际行数，提交前复核代际。语义失配拒绝或显式重绑。仅图条件失配可先走兼容 eager，发射后不能换实现再跑一次 |
| 存储、策略、PD 与分布式 | 可以人工制作受限规则和模板变体，尚无 Agent 自动生成、独立准入并上线的通路。`@classify` 只能验收 | 提议者不能改 [独立接受判据][acceptance.py-30-63] 或取得写权。取消丢弃私有结果。完成未知隔离。已授权交接不能在源端自行回滚 |

**实跑与历史分开看。** [受控测试][test_rsi.py-154-205] 真实调用了 18 次生成实现，注入错误状态后又验证 18 次基线，计时样本是构造的。历史 [0014 实验][binding-evidence.md-156-158] 的 `head4` 通过数值验证但没有晋升。`--replay` 从可信代码重建并比较，无需执行归档二进制。不能据此认为已经支持在线发布或给在途请求更换计划。

## 反例与修订条件

### A · P1　关闭延期项会让本轮结果和队列分离

**前提与预期。** [入门示例](ir-guide.md#四行计算两行预测三行提交)中 B 已获批，取消后保留其历史，A 正常返回。本反例也不改实现或 IR，但改为让 A、B、C 各排三行，本轮额度为 3，只有 A 获批。A 的决定回调取消 B，随即关闭没有在途写者的 B。按 [调度退出约定][scheduling.md-46-51]，A 成功时应返回 A，失败时应报告原错。两种情况下都只留 C。

**实跑反例。** [PagedStore.close][paged.py-171-188] 删除当前项并通知 [Session._invalidate][prefix_spec.py-42-50]。它清理了 `waiting`，但 [Scheduler.tick][schedule.py-143-176] 仍从先前保存的 `deferred` 构造队列。第 165 行再查 B 抛 `KeyError`。此时 A 已是版本 1、长度 3，队列残留旧 A 和 C，下一轮报 `stale queued work`。若回调关闭 B 后另抛 `ValueError`，第 153 行同样访问 B，掩盖原错。此时 A 未发布，调用方再次 `tick` 会重新执行 A。只取消不关闭则 A、C 各成功一次。同步和 CPU 上的事件入口都能复现。

**修订与验收。** 让 Store 提供不因关闭而抛错的当前身份判断，或按失效通知后仍存活的请求对象筛选延期项。成功、异常及 `next` 记录使用同一份结果。覆盖只取消、关闭、关闭后同名重开、决定抛错四种组合，要求原异常可见，A 不被再次发射，C 只执行一次，页引用与可见版本相符。

### B · P1　回调复用输入会让历史与实际执行分叉

**前提与预期。** 直接调用 `Session.step`，给出普通列表。回调复用列表准备后续工作，不改 `Work`、权重或内部对象。即使调用方修改其容器，已执行的 token 与读出次序也应取自同一份快照。这里需要显式回调。普通调度测试没有这样复用输入。

**实跑反例。** [Plan.step][plan.py-243-249] 已固化元组，[Session.step][prefix_spec.py-73-109] 却在返回后重新遍历原容器。执行 `(2,5,7)` 时将 `work[0]` 换成相同长度的 `(1,4,8)`。`remember → branch` 对后者返回空余串，但状态与前者冷执行完全相同、与后者冷执行 **48 槽都不同**。再输入 7，命中分支预测 16，正确冷执行预测 28，logits 最大绝对差 `1.79296875`。

独立地，只把读出列表 `[0,2]` 在回调中倒序。实际两行首选为 `[58,16]`，History 却记 58，随后对 `(58,)` 的试算接受了 1 项。[独立判据][acceptance.py-39-51] 信任票据的首项预测，无法倒推它来自哪一行。改传一次性读出迭代器还会得到两行分数但记为无预测。

**修订与验收。** 在 Session 入口一次性固化两份序列，所有准入、计划、分段与记账都用它们。也可以由已验证的实际 Frame 派生记账信息。若不支持迭代器，须在发射前拒绝。回归要求绝不命中未执行的 `(1,4,8)`，末行仍为 16，草稿 58 接受 0 项，父子状态与冷执行一致。

### C · P1　存储规则检查没有沿调用链传递读写权限

**前提与预期。** 仅对传入 `PagedStore(text=...)` 的存储候选做变异，不改宿主。把 [原 `@gather`][storage.mlir-33-39] 的行复制保留，在返回前增加 `@scatter`，把刚读出的行写到同表的第 0 行。读取共享前缀不应获得任何写权。错误规则应在第一次写入之前被拒绝。

**实跑反例。** A 提交 `(2,5,7)` 并建立 pin，B 命中后输入 4，决定丢弃。A、B 的 view 都没变，空闲页仍为 7，但原页 12 个 bank 的第 0 行全被原第 2 行覆盖，合计改变 3,065 个元素。直接用变化前后的物理行和同一组固定槽重建输入，不再调用变异的 gather，给 A 续输入 7，预测从 16 变成 1。原版及其 `--inline --canonicalize` 版都不改旧页。错误版经同样内联后才在执行时被 `wrong copy effect` 拒绝。

**原因。** [PagedStore._transfer][paged.py-190-205] 只在宿主请求写入时检查独占性。[rules.bind][rules.py-123-175] 递归解析 `func.call`，每个被调函数重新按局部名字、形参和局部计数检查复制。于是外层一次读、内层一次写分别合法，根调用的只读约束却丢了。四个模块都通过独立 `rsi-opt`。这是**开放存储候选前的阻断项**，没有证据表明默认规则或当前 Agent 会生成这条调用。

**修订与验收。** 当前子集先禁止读写入口互调，只允许可证无复制效果的地址辅助函数。若要允许分解，绑定前按根调用汇总传递效果，每次访问都验证根表、原位置、方向、次数和实际私有写权。原式及等价变换仍应通过，违规调用不论是否内联都应在写前被拒。对照必须直接检查旧页字节、共享者的全部槽与下一步，不能只看版本号和余页。

### D · P2　前缀命中与冷执行的 token 域不一致

已有合法 `(1,)` 快照时，[Session.lookup / branch][prefix_spec.py-140-166] 校验切分，却直接用 Python 相等性比较 token。实跑中 `(True,)` 和 `(1.0,)` 都命中，返回长度 1、剩余空串。直接冷执行两者均在 [Frame.validate][packed_model.py-38-57] 报 `expected integers in tokens`。这说明错误输入在热路径被吞掉，不说明不同合法 ID 会相撞。建议在查表前复用严格整数、词表和文本标记检查。验收时冷热路径都应拒绝非法 ID、不建分支、不增加引用。合法 `(1,)` 仍命中。

### E · P2　离线记录可含相互冲突的预测

只复制本次 `flow.v2` 结果，将 `checks` 中 C 在长度 13 的唯一预测从 16 改成 17，保留 `correction=16` 以及下一轮输入 16。预期即使不运行模型，也能发现同一推测结果自相矛盾。[check_flow.audit][check_flow.py-126-132] 核对修正项与下一输入，却[只核对结果 token 数量][check_flow.py-233-243]。实跑仍通过。删掉该 token 或只改变 `correction` 则拒绝。

这是记录的一致性问题，**不改变已经算出的状态**。[实跑验收脚本中的逐值比较][verify_flow.py-166-175] 和 [从头重放的整份记录比较][verify_flow.py-240-246] 是另外两件事。建议只在已知消费关系处核实 `重放末预测 = correction = 下一输入` 并验类型和值域，不要把普通 prefill 强行解释为采样。原件必须通过，三种单字段变体都必须拒绝。

## 建议的演进顺序

1. **先修正确性，不改模型 ABI。** 先做 A、B，让真实调用、提交和宿主历史共用一次性输入。在允许存储改写前做 C。D、E 随同补齐。收紧后原来被接纳的非法输入、越权规则、矛盾记录会失败，应提供明确诊断，保留合法的等价改写测试。
2. **稳定逻辑契约，合并重复描述。** 稳定五个帧轴、槽角色和更新方式、逐序列完整发布、完成与回收先后、`contract + site + domain` 匹配。由同一声明产生模型、状态投影、布局与计划约束，保留独立 verifier。先逐站点核对 `@extend` 的结果和暂存 ABI，再谈直接 lowering。不把 Qwen 的 48、NeoX 的 12 或当前单一 MLP 站点写成全局常量。
3. **再版本化新的能力。** 改帧形参、槽顺序、可见性、数值切分或交接载荷要另立契约。已有 `qwen35.packed_extend@1/@2` 并存，`schedule.grant@2` 和 `prefix.longer@2` 则需要调用者与规则同时迁移。先双跑旧参考与新版本，比较实际返回、全部槽和下一步，再切新请求。旧请求排空后释放 pin 和旧计划。没有显式兼容证明就重建前缀、重绑实现、重新捕获，不能靠改摘要或复用地址迁移。
4. **最后扩大搜索域。** 先增加一个有独立参考、拒绝判据和明确回退的站点，再扩展到跨算子、跨流或跨 rank 重排。尚缺真实设备异常、跨主机授权恢复、多 GPU 通信和组合负载的独立证据。不能从当前 CPU 正例或一次单卡计时外推线上收益。

用下面三个问题自查。一个请求不读出 logits，是否仍能提交状态？两个 red 版本的矩阵完全相同，能否借用旧 pin？已经收到 `READY`，目标是否可以发射图？答案依次是**可以、不可以、不可以**。三问分别检验读出与更新、数值与身份、准备与授权的区别。

## 复现附录

<details>
<summary>环境、定向回归和真实权重对照</summary>

按[跟跑指南](ir-walkthrough.md#无权重跑到第-11-轮)取得固定提交，用新的 Bash 终端进入仓库根目录。按[工具链说明](../examples/mlir/README.md#构建独立的-rsi-opt)构建 `build/native/rsi-opt`，确保 `mlir-opt` 和 `ctest` 在 `PATH` 中。本次 CPU 环境为 arm64、Python 3.12.13、Torch 2.11.0、Transformers 5.14.1、IREE 3.15.0、MLIR 21.1.8。

只复现 A–D 时，完成以下准备即可，无需权重。`OUT` 是本附录独立使用的新目录。先用 `uv` 准备虚拟环境，再设置工具路径和 Python 模块搜索路径。

```bash
export OUT="$(mktemp -d)"
uv venv --python 3.12 "$OUT/venv"
source "$OUT/venv/bin/activate"
uv pip install torch==2.11.0 transformers==5.14.1 tokenizers==0.22.2 safetensors==0.8.0 \
  iree-base-compiler==3.15.0 iree-base-runtime==3.15.0 ml-dtypes numpy
```

```bash
export RSI_OPT="$PWD/build/native/rsi-opt"
export MLIR_OPT="$(command -v mlir-opt)"
export PYTHONPATH="$PWD/examples/qwen35:$PWD/examples/models:$PWD/examples/mlir"
export CUDA_VISIBLE_DEVICES=''
```

继续运行无权重回归与固定 MLIR 校验。

```bash
ctest --test-dir build/native --output-on-failure
for t in examples/{qwen35,models,mlir}/test_*.py; do python "$t" || exit 1; done
python examples/mlir/check.py
```

```bash
verify_ir() {
  for f in "$@"; do
    "$RSI_OPT" "$f" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null || return 1
  done
}
verify_ir examples/mlir/{attend-append,packed-extend,stage-pair,engine-step,storage,schedule,plan,prefix-spec,lora-merge,streams,transfer,speculate,cuda-plan,moe,composition,distributed}.mlir
```

真实权重对照需要先将 `MODEL` 和 `PYTHIA` 分别设为本地 [Qwen 快照](../examples/qwen35/README.md#复现)和 [Pythia 快照](model-families.md#6-复现与后续)的绝对路径。沿用上面的终端与 `verify_ir` 函数。只复现 E 时，准备 Qwen 并运行第一条 `python` 命令即可。

```bash
export HF_HUB_OFFLINE=1
python examples/qwen35/verify_flow.py "$MODEL" --device cpu --output "$OUT/flow" --implementation torch.mlp.up_first@1
python examples/qwen35/check_flow.py "$OUT/flow" --rsi-opt "$RSI_OPT"
python examples/qwen35/check_evidence.py --flow "$OUT/flow"
python examples/qwen35/verify_matrix.py "$MODEL" --device cpu --output "$OUT/matrix"
python examples/models/verify_models.py "$PYTHIA" --device cpu --output "$OUT/neox"
python examples/models/verify_distributed.py "$PYTHIA" --mode both --output "$OUT/ranks"
verify_ir "$OUT"/{flow,matrix,neox,ranks}/*.mlir
```

本次分组运行了同一批 25 个测试文件，合计 185 项通过。另有 CTest 1/1、五组 BF16、16 个固定 MLIR 输入和 16 个实跑导出通过。`check_evidence --flow` 的十项原有变体均被拒绝。没有运行完整性能搜索。数值相等只针对给定快照、设备、精度与输入切分。[历史的跨切分差异][binding-evidence.md-154-156] 说明不能把同一 token 串当作充分条件。

若只想复查各层判据，先读 [test_safety][test_safety.py-108-140]、[test_binding][test_binding.py-78-105] 和 [test_matrix][test_matrix.py-64-129]。重做文中的缩小模型 3+1 变体时，每次只在内存替换一个字段。可以用 `Scheduler(session, text=...)` 换 `schedule.mlir` 的 `minui` 顺序、`%page_limited` 或 `%ordinary`。用 `Engine(..., program=...)` 换 `engine-step.mlir` 的 `host.finish`。用 `Plan(engine, text=...)` 换 `plan.mlir` 的 `rsi.impl`。保持两条输入和 Store 初态不变，用 [observe_returns][verify_flow.py-34-49] 观察函数返回，不要把 `traces` 当作独立证据。

</details>

<details>
<summary>A–D · 无权重最小探针，均不改仓库文件</summary>

在上一节的虚拟环境和环境变量生效后，将公共准备段和任一项的 Python 代码依次放进同一个临时脚本，在仓库根目录用 `python` 执行。数据来自仓库的确定性 `tiny()`。打印的是受审版本的观察，修订后应按各节的验收条件判断。

```python
import os, subprocess, torch
from engine_ir import Engine, Work
from packed_model import Frame, PackedModel
from paged import PagedStore
from plan import Plan
from prefix_spec import Session
from rules import MLIR
from test_packed_model import tiny

torch.set_num_threads(1)
m = PackedModel(*tiny())

def fresh(text=None):
    return Session(Plan(Engine(m, store=PagedStore(m, 8, text=text))))

def run(fn):
    try:
        return list(fn())
    except (KeyError, ValueError) as exc:
        return type(exc).__name__, str(exc)
```

**反例 A**　 依次只取消、取消并关闭、再加一次决定异常。检查下一轮究竟执行了谁。

```python
for close, fail in [(False, False), (True, False), (True, True)]:
    s = fresh()
    q, db = s.scheduler, s.store
    for name in 'ABC':
        q.submit(s.open(name), (2, 5, 7))

    def decide(item, scores):
        new = q.cancel(db.view('B'))
        if close:
            db.close(new)
        if fail:
            raise ValueError('late choice')
        return 3

    print(run(lambda: q.tick(limit=3, decide=decide)), s.current('A').view.version,
          [x.work.view.seq for x in q.waiting], run(lambda: q.tick(limit=3)))
```

**反例 B**　 第一次复用工作表，第二次只改读出次序。

```python
s, ref = fresh(), fresh()
other = (1, 4, 8)
work = [Work(s.open('A'), (2, 5, 7))]

def reuse(item, scores):
    work[0] = Work(item.view, other)
    return 3

s.step(work, [2], decide=reuse)
s.remember('A')
b, rest = s.branch('B', other, (3,))
ref.step([Work(ref.open('R'), other)], [2])
r = ref.current('R').view
pairs = zip(s.store.snapshot(b), ref.store.snapshot(r), strict=True)
print(rest, sum(not torch.equal(x, y) for x, y in pairs))
y = s.step([Work(b, (7,))], [0])['B']
z = ref.step([Work(r, (7,))], [0])['R']
print(y.argmax().item(), z.argmax().item(), (y.float() - z.float()).abs().max().item())

s, rows = fresh(), [0, 2]
y = s.step([Work(s.open('A'), (2, 5, 7))], rows, decide=lambda *_: rows.reverse() or 3)
first, last = y['A'].argmax(-1).tolist()
t = s.trial('A', (first,))
print(first, last, s.current('A').prediction, t.tick(), t.accepted)
```

**反例 C**　 直接读取页池，不通过被测的 `gather` 观察旧页。`from_bank` 仅用于这条占一页的三行前缀。

```python
base = (MLIR / 'storage.mlir').read_text()
copy = next(l for l in base.splitlines() if 'memref.copy %src, %row' in l)
bad = base.replace(copy, copy + '''
    %zero = arith.constant 0 : index
    func.call @scatter(%table, %zero, %width, %pool, %row) : (memref<?xindex>, index, index, memref<?xbf16>, memref<?xbf16>) -> ()''')

def inline(text):
    return subprocess.check_output([os.environ['MLIR_OPT'], '--inline', '--canonicalize'],
                                   text=True, input=text)

for text in (base, inline(base), bad, inline(bad)):
    subprocess.run([os.environ['RSI_OPT'], '--rsi-verify-program', '-o', os.devnull],
                   text=True, input=text, check=True)
    s = fresh(text)
    db = s.store
    s.step([Work(s.open('A'), (2, 5, 7))], [2])
    a = db.view('A')
    s.remember('A')
    b, _ = s.branch('B', (2, 5, 7), (3,))
    page = db.describe(a)[0][0]
    before = db.pool[:, page, :3].clone()
    result = run(lambda: s.step([Work(b, (4,))], [0], decide=lambda *_: None))
    after = db.pool[:, page, :3]

    def from_bank(bank):
        slots = list(db._current['A'][1].fixed)
        for i, j in enumerate(db.kv):
            slots[j] = bank[i].clone().reshape(3, *m.schema[j].tail)
        scores, _ = m.extend(Frame.pack(((7,),), (3,), (0,)), tuple(slots))
        return scores.argmax().item()

    print(result, db.view('A') is a, db.free, (before != after).sum().item(),
          from_bank(before), from_bank(after))
```

**反例 D**　 同一值分别查表与直接计算。

```python
for token in (1, True, 1.0):
    s = fresh()
    s.step([Work(s.open('A'), (1,))], [0])
    s.remember('A')
    print(repr(token), s.branch('B', (token,), (1,)),
          run(lambda: s.step([Work(s.open('C'), (token,))], [0])))
```

</details>

<details>
<summary>E · 在临时副本上核对离线判据</summary>

先完成上面的 `verify_flow.py`，保留 `OUT` 和 `RSI_OPT`。这里只改临时目录中的副本，不重写实际验收结果。

```python
import json, os, shutil, tempfile
from pathlib import Path
from check_flow import audit

with tempfile.TemporaryDirectory() as tmp:
    folder = shutil.copytree(Path(os.environ['OUT']) / 'flow', Path(tmp) / 'copy')
    f = folder / 'flow.json'
    data = json.loads(f.read_text())
    row, = (r for r in data['checks'] if r['seq'] == 'C' and r['length'] == 13)
    assert row['tokens'] == [data['correction']] == data['timeline'][16]['frame']['tokens'] == [16]
    row['tokens'] = [17]
    f.write_text(json.dumps(data))
    print(audit(folder, os.environ['RSI_OPT'])['correction'], row['tokens'])
```

</details>

[run_engine.py-31-57]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/run_engine.py#L31-L57
[verify_flow.py-105-144]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L105-L144
[hf_import.py-134-169]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/hf_import.py#L134-L169
[model_ir.py-118-218]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L118-L218
[plan.py-49-118]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L49-L118
[packed_binding.py-80-144]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L80-L144
[executor.py-25-85]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/executor.py#L25-L85
[schedule.py-73-123]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/schedule.py#L73-L123
[engine-step.mlir-19-26]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/engine-step.mlir#L19-L26
[packed_model.py-38-74]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L38-L74
[packed_model.py-289-320]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L289-L320
[packed_model.py-216-232]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L216-L232
[state_ir.py-191-216]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L191-L216
[paged.py-232-266]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L232-L266
[engine_ir.py-175-208]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L175-L208
[state_ir.py-218-231]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L218-L231
[verify_flow.py-145-182]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L145-L182
[verify_engine.py-88-105]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L88-L105
[schedule.mlir-7-25]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/schedule.mlir#L7-L25
[packed_model.py-193-208]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L193-L208
[engine_ir.py-83-104]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/engine_ir.py#L83-L104
[state_ir.py-17-54]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/state_ir.py#L17-L54
[rsi-opt.cpp-133-187]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/compiler/rsi-opt.cpp#L133-L187
[verify_engine.py-236-250]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_engine.py#L236-L250
[rules.py-100-179]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rules.py#L100-L179
[streams.py-39-132]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/streams.py#L39-L132
[plan.py-243-292]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L243-L292
[cuda_plan.py-438-529]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L438-L529
[cuda-plan.mlir-13-20]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/cuda-plan.mlir#L13-L20
[verify_matrix.py-430-499]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L430-L499
[lora.py-159-220]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/lora.py#L159-L220
[transfer.mlir-14-29]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/transfer.mlir#L14-L29
[transfer.py-434-468]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/transfer.py#L434-L468
[transfer.py-470-488]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/transfer.py#L470-L488
[transfer.py-153-164]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/transfer.py#L153-L164
[cuda_plan.py-377-417]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L377-L417
[verify_matrix.py-122-170]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L122-L170
[composition.mlir-1-21]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/composition.mlir#L1-L21
[verify_matrix.py-515-559]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L515-L559
[feature-matrix.md-189-196]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/feature-matrix.md?plain=1#L189-L196
[cuda-plan.md-140-157]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/cuda-plan.md?plain=1#L140-L157
[cuda-plan.md-178-188]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/cuda-plan.md?plain=1#L178-L188
[verify_models.py-31-98]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/verify_models.py#L31-L98
[verify_distributed.py-123-175]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/verify_distributed.py#L123-L175
[distribution.py-206-247]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/distribution.py#L206-L247
[local_ranks.py-181-217]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/local_ranks.py#L181-L217
[rank_ops.py-274-298]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/rank_ops.py#L274-L298
[framework.py-188-304]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/framework.py#L188-L304
[decay_ir.py-22-68]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/decay_ir.py#L22-L68
[model_ir.py-104-155]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L104-L155
[packed_model.py-248-287]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L248-L287
[model_ir.py-46-88]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/model_ir.py#L46-L88
[import_model.py-293-311]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/import_model.py#L293-L311
[moe.py-50-118]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/moe.py#L50-L118
[storage.mlir-3-24]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/storage.mlir#L3-L24
[plan.mlir-3-22]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/plan.mlir#L3-L22
[prefix_spec.py-202-263]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L202-L263
[rules.py-40-86]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rules.py#L40-L86
[acceptance.py-30-63]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/acceptance.py#L30-L63
[rsi-opt.cpp-216-282]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/compiler/rsi-opt.cpp#L216-L282
[lora.py-60-66]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/lora.py#L60-L66
[streams.mlir-20-33]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/streams.mlir#L20-L33
[streams.md-101-110]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/streams.md?plain=1#L101-L110
[transfer.py-245-308]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/transfer.py#L245-L308
[spec_ir.py-89-119]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/spec_ir.py#L89-L119
[speculate.py-178-224]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/speculate.py#L178-L224
[cuda_plan.py-28-82]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/cuda_plan.py#L28-L82
[verify_matrix.py-320-406]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_matrix.py#L320-L406
[distribution.py-187-219]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/models/distribution.py#L187-L219
[RSI.td-12-69]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/compiler/RSI.td#L12-L69
[rsi-opt.cpp-115-187]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/compiler/rsi-opt.cpp#L115-L187
[decay_kernels.py-48-80]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/decay_kernels.py#L48-L80
[framework.py-277-358]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/framework.py#L277-L358
[rsi_policy.py-163-241]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rsi_policy.py#L163-L241
[rsi_agent.py-254-314]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rsi_agent.py#L254-L314
[rsi_policy.py-244-271]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rsi_policy.py#L244-L271
[packed_binding.py-40-68]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_binding.py#L40-L68
[test_rsi.py-154-205]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_rsi.py#L154-L205
[binding-evidence.md-156-158]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/binding-evidence.md?plain=1#L156-L158
[scheduling.md-46-51]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/scheduling.md?plain=1#L46-L51
[paged.py-171-188]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L171-L188
[prefix_spec.py-42-50]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L42-L50
[schedule.py-143-176]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/schedule.py#L143-L176
[plan.py-243-249]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/plan.py#L243-L249
[prefix_spec.py-73-109]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L73-L109
[acceptance.py-39-51]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/acceptance.py#L39-L51
[storage.mlir-33-39]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/mlir/storage.mlir#L33-L39
[paged.py-190-205]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/paged.py#L190-L205
[rules.py-123-175]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/rules.py#L123-L175
[prefix_spec.py-140-166]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/prefix_spec.py#L140-L166
[packed_model.py-38-57]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/packed_model.py#L38-L57
[check_flow.py-126-132]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/check_flow.py#L126-L132
[check_flow.py-233-243]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/check_flow.py#L233-L243
[verify_flow.py-166-175]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L166-L175
[verify_flow.py-240-246]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L240-L246
[binding-evidence.md-154-156]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/docs/binding-evidence.md?plain=1#L154-L156
[test_safety.py-108-140]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_safety.py#L108-L140
[test_binding.py-78-105]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_binding.py#L78-L105
[test_matrix.py-64-129]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/test_matrix.py#L64-L129
[verify_flow.py-34-49]: https://github.com/jiweibo/RSInfra/blob/0d348c78cbfbdcbb5696eef2baf1ac5ea0d5ae83/examples/qwen35/verify_flow.py#L34-L49
