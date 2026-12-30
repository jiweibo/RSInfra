# RSInfra IR Specification

[Issue #35](https://github.com/jiweibo/RSInfra/issues/35) 分阶段收拢已有 RFC。这里索引当前可以运行和检查的规则。历史 RFC 记录当时的实现与实验，新增章节按适用的入口版本说明继承和修订。章节编号不决定二进制兼容性。

## 从一次请求找定义

| 问题 | 当前规范与可执行边界 | 进度 |
|---|---|---|
| 模型接受什么，一行属于谁，哪些位置能读哪些特征 | [第一章 · Model IR 与输入，RFC 0029](model-input.md) · [入口声明](../examples/qwen35/model_input.py) · [段规则](../examples/mlir/model-input.mlir) · [消费点检查](../compiler/rsi-opt.cpp) | P0 第一项 |
| 哪一代权重、状态和特征可读，谁能写，何时完成 | [第二章 · Resource 与 Effect，RFC 0030](resource-effects.md) · [权限和特征读取](../examples/mlir/resources.mlir) · [实例检查](../examples/qwen35/resources.py) · [无权重运行](../examples/qwen35/resource_demo.py) | P0 第二项 |
| 哪些输入和状态足以从切点继续，谁能发布 | [第三章 · State Transfer，RFC 0031](state-transfer.md) · [恢复规则](../examples/mlir/state-recovery.mlir) · [共同终点](../examples/qwen35/state_boundary.py) · [无权重运行](../examples/qwen35/state_demo.py) | P0 第三项 |
| 同一语义可以如何执行，哪个调用真的返回、提交和发布了 | [第四章 · Lowering Pipeline，RFC 0032](lowering-pipeline.md) · [状态写入](../examples/mlir/private-stage.mlir) · [转换](../examples/qwen35/lowering.py) · [无权重重放](../examples/qwen35/lowering_demo.py) · [离线检查](../examples/qwen35/check_lowering.py) | P1 第一项 |

一次调用按 `模型族与版本 → 声明与绑定 → 冻结请求 → 切分与选行 → 计算和暂存 → 决定与发布` 阅读。[导读](ir-guide.md)和[跟跑](ir-walkthrough.md)说明为何计算、读出、提交可以分别是 4、2、3 行。第一章定义模型看得见的量。第二章约束每一步的资源使用。第三章用同一套完整性判据决定能否续跑。第四章规定如何把这些约束保留到执行计划、实际调用和发布记录中。

## 第二章 · Resource 与 Effect

[完整定义、程序和验收](resource-effects.md)适用于第一章六种入口、分页执行计划和媒体调度。`resource.access@1` 固定各角色的权限上限。使用者必须拿到签发者仍然承认的具体对象，核对身份、代次与半开区间，证明实际读写和完成顺序。描述相等不能授予访问权。

| 在哪里检查 | 允许的效果 | 失败如何处理 |
|---|---|---|
| 模型入口与 Registry | 读取本代权重、当前段获准的适配器、匹配来源的特征和已提交视图。更新作为新结果返回 | 未知调用、未声明的写、实际操作数与候选权限不符时拒绝 |
| Store 与 Scheduler | 读者可共享。写者必须持有本轮排他的私有区间。取消撤销本次写权，保留仍有读者的页、特征和前缀 | 在复制前查实际别名。在发布前核对整批决定、所有状态组与完成凭据。失败时保持原可见前缀 |
| Plan 与 Runtime | 工作区在同一提交内按生命周期复用。跨流等待生产者，完成后才能把资源交给下一次提交 | 资源不足时推迟或拒绝。异常先排空，无法确认完成时隔离并保留引用 |

第三章复用模型和来源身份、已提交的 `(seq, epoch, version, length)`、状态 schema、仍然存活的读者以及完成条件。地址、物理页、租约、事件和工作区只在原签发者内有效。接收端另行分配并验证资源。仅凭资源检查无法证明输入、位置和状态足以续跑。

## 第三章 · State Transfer

[完整定义、前后 IR 与复验](state-transfer.md)统一[前缀与试算](prefix-spec.md)、[跨进程交接](transfer.md)、[图文分块](media-chunks.md)和[图文续接](media-transfer.md)。**恢复到位置 p 的最小单位，是同一条序列在 p 处的全部模型状态。** 前缀身份包含输入、切分、参数、数值策略、位置与必要的媒体来源。实际证据还要覆盖本次尝试的所有槽、需要的读出和最后一次写入的完成。`state.recover@1` 接受宿主证明的共同区间并返回能否直接使用、是否要重放和目标终点。签发者保留实际的读写授权。

| 行为 | 权限与生效点 | 失败或重复时 |
|---|---|---|
| [Prefix Cache](../examples/qwen35/prefix_spec.py) | `lookup` 只借读已提交前缀，检查实际参数、身份、完整 pin 与切分 | 不兼容时未命中。损坏或过期的引用不能进入下一次计算 |
| [快照分支](../examples/qwen35/state_ir.py) | 新序列以 v0 继承只读历史，后续使用独立私有写区 | 取消父请求不会撤销其他有效读者。未满尾页写时复制 |
| [精确重放与恢复](../examples/qwen35/verify_recovery.py) | 部分接受时从仍有效的根重算接受切片，完整末态才发布。已提交的本地检查点可单次安装到本代空目标，版本为 1 | 不能重放时拒绝。相同安装可在目标推进前取回原回执。取消、关闭或重开使旧许可失效 |
| [PD 移交](../examples/qwen35/transfer.py) | 源冻结，目标私下重建，GRANT 交出唯一写权，安装时目标 epoch 加一。ACK 供源退休，`claim` 只领取一次 | 授权前可取消，授权后不能靠超时恢复源写权。重发许可只返回原 ACK |

实际输入区间右开，已经证明的可恢复终点区间闭合。当前执行只提供完整终点，不从追加操作推断任意中间位置可用。页号、指针、事件和 Graph 句柄只在本地有效，跨进程传输逻辑槽与必需的历史。目标重新分配并验证布局、地址、读者和计划。

## 三项 P0 联合验收清单

以下是本轮可复验的接口和实测范围。评审合入状态单独见 [#35](https://github.com/jiweibo/RSInfra/issues/35)。同端要求同设备、同模型、同参数、同切分。不同切分与参数的差异见[第三章第 8 节](state-transfer.md#8-联合回归记录)。

| 检查 | 三章需要同时成立的条件 | 本次证据 |
|---|---|---|
| [文本 3+1](../examples/qwen35/input_demo.py) | `segments=[0,3,4]`，读出 `[2,3]`。B 取消，只有 A 发布 | 无外部权重 CPU，文本与 LoRA 均计算 4 行、读出 2 行、提交 `[3,0]` |
| [借用与完成](../examples/qwen35/resource_demo.py) | 写者需要私有许可。最后一个读者退出并确认设备完成后才允许复用 | CPU 检查别名、迟到更新、隔离和代次。单卡双流三步记录 6 次跨流等待 |
| [8 行后试算 4 项接受 2 项](../examples/qwen35/verify_recovery.py) | 不能只裁 KV。丢弃 12 的私有结果，用 `[8,2]` 重放到 10。禁重放时保持 8 | CPU 与单卡在 8、10、11 各对照独立参考的选中 logits 与 48 槽。恢复版本 1，消费 248045 后预测 74455 |
| [图像内部 34 行](../examples/qwen35/image_chunks.py) | 保留 `[32,64)` 投影、下一组三轴 `(2,6,2)` 和剩余提示。该切点不能跨进程 | CPU 与单卡真实分支都续跑到 71。取消、失效读者与不完整移交的拒绝另有 CPU 用例 |
| [完整图文交接](../examples/qwen35/verify_media_transfer.py) | 同机两个进程。目标本地 `2/vk`，从 KV 71 和旋转位置 15 继续。ACK 丢失只安装一次 | CPU 与单卡的目标均零编码。`2438 → 13 → 561 → 1822`，故障未发布，显式恢复为 1829。CPU 与 #37 双向交接各 7 份产物一致 |
| [7 行查询与 64 行记忆](../examples/qwen35/cross_transfer.py) | 独立记忆仍需 1024 字节和可见窗口。恢复、取消和释放均不能混淆两种长度 | 合成 FP32 单头，CPU 与单卡跨进程，位置 7、8、9 可见 2、1、0 块。最大绝对差 `1.1920929e-7` |
| [纯 KV 模型](../examples/models/verify_models.py) | NeoX 声明 12 槽，子序列续写不改变父序列 | 真实 Pythia-14m CPU，原 8 个对照和新增分支的 logits、12 槽最大绝对差均为 0 |

**版本范围。** [无权重与真实模型复验](state-transfer.md#7-从干净源码复验)覆盖 308 项 Python、5 组 BF16、CTest 1/1、111 项预期拒绝。CPU 与单卡各有 61 份 Qwen 旧产物与 #37 同端相同。单卡使用 `d9b5dd7`。随后 `b413187` 把本地页池对象和地址检查提前到命中与安装前，`794fff3` 阻止文本交接时更换已绑定的数值策略。两项修正已在 CPU 复验，单卡文本和交接尚未重跑。最终验证器在本地回读设备归档。

### 可保持的接口

1. 模型族继续声明入口版本、字段、实际 SSA 消费者、位置和有序状态 schema。保留已有 `@extend`、`@encode`、`@cross` 入口。新模型按自己的角色与更新方式生成组。
2. 资源访问仍由 `resource.access@1`、ODS 效果和签发者共同约束。已提交读、私有写、借用、代次、最后一次使用完成与异常隔离都必须可检查。
3. `qwen35.stage@1`、`spec.resolve@1` 保持整段语义。新增 `state.recover@1` 只给出纯判定。保留 `state.transfer@1`、`media.resume@1`、两种 Qwen wire 与现有安装次序。Python 对象、缓存键的内部元组和物理页表不构成跨版本 ABI。

### P0 向 Lowering 交付的最小边界

| 需要保留 | 后续转换必须交还的证据 |
|---|---|
| 入口、字段与角色，段、位置、切分、读出和数值策略 | 函数及版本、实际调用点、输入输出的 use-def 和选中的实现。不能把形状相同视作角色相同 |
| 权限、效果、别名、存活期和跨流依赖 | 真实绑定与代次、允许的读写范围、发射与完成、回退发生在何时。完成未知时保留隔离信息 |
| 整条序列的共同边界、读出来源和唯一写者 | 槽覆盖、执行路径、私有结果和最终决定。允许折叠纯规则，必须保留授权、发布和回收次序 |

尚未支持从长试算直接安装内部状态、图片内部跨进程迁移、图文 LoRA、持久故障恢复、跨卡或跨机交接。视频音频仅有结构验证。独立记忆仍需第二种真实 VLM 检验。未对性能作结论。可视化和第二种真实 VLM 由 #35 单独安排。

## 第四章 · Lowering Pipeline

[RFC 0032](lowering-pipeline.md) 的适用入口是 Qwen3.5 packed Plan。语义程序按第一章命名输入和输出，按第二章保留授权和完成顺序，按第三章保留已提交边界。一次 Lowering 可以改变实现、布局和本地提交方式。每个目标都要重新核验自己的真实资源。

| 必须核对的关系 | 产物与消费者 |
|---|---|
| `@extend` 返回值与 `state.packed@1` 逐槽一致，`@step` 的票据有序 | [lower_stage](../examples/qwen35/lowering.py) 生成 `plan.stage@1`。每次 [Batch](../examples/qwen35/state_ir.py) 按请求执行私有写入。只有完成与授权均成立才允许发布 |
| 布局变换保留物理位置与检查语义 | [PagedStore](../examples/qwen35/paged.py) 解释规范化后的地址与复制程序。已识别模板才使用标准 Pass，其他允许的程序保留算术检查 |
| 选型、绑定和实际调用可以分别复核 | [Plan](../examples/qwen35/plan.py) 核对事件、工作区和能力。绑定副本只替换选定站点。[CudaPlan](../examples/qwen35/cuda_plan.py) 在首段提交前复查本地捕获 |
| 发射与可见状态可以分别复核 | [归档](../examples/qwen35/lowering_evidence.py) 的 `lowering@1` 用阶段摘要、调用点和结果号连接实际返回、回放计数与发布。物理活动另取 [Nsight 证据](../examples/qwen35/trace_media.sh)。已提交的工作失败时中止，确认排空才能显式从旧边界重试 |

[复现步骤](lowering-pipeline.md#7-可复现实验)和[验收边界](lowering-pipeline.md#8-验收结果和证据边界)区分注册验证、宿主转换、CPU 对照和设备实测。

## 如何判定符合

1. 查函数的 `rsi.contract`、精确签名和参数角色。版本、模型族或能力未知时拒绝绑定。`rsi.site` 定位语义调用点，临时 SSA 编号只在当前打印中有效。
2. 静态检查要同时覆盖类型和 use-def。宿主按当前请求、资源和设备检查动态维、身份与权限。通过其中一项不能替代另一项。
3. 结果按同模型、同权重、同设备、同切分对照。独立报告结构检查、合成参考、真实执行和未覆盖范围。[验证总览](rsi-validation.md)保留早期实验条件。

[体系复审](ir-system-review.md)与 [RFC 0024](step-consistency.md) 配套阅读。
