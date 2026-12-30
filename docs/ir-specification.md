# RSInfra IR Specification

[Issue #35](https://github.com/jiweibo/RSInfra/issues/35) 分阶段收拢已有 RFC。这里索引当前可以运行和检查的规则。历史 RFC 记录当时的实现与实验，新增章节按适用的入口版本说明继承和修订。章节编号不决定二进制兼容性。

## 从一次请求找定义

| 问题 | 当前规范与可执行边界 | 进度 |
|---|---|---|
| 模型接受什么，一行属于谁，哪些位置能读哪些特征 | [第一章 · Model IR 与输入，RFC 0029](model-input.md) · [入口声明](../examples/qwen35/model_input.py) · [段规则](../examples/mlir/model-input.mlir) · [消费点检查](../compiler/rsi-opt.cpp) | P0 第一项 |
| 哪一代权重、状态和特征可读，谁能写，何时完成 | [第二章 · Resource 与 Effect，RFC 0030](resource-effects.md) · [权限和特征读取](../examples/mlir/resources.mlir) · [实例检查](../examples/qwen35/resources.py) · [无权重运行](../examples/qwen35/resource_demo.py) | P0 第二项 |
| 哪些输入和状态足以从切点继续 | [前缀与试算](prefix-spec.md)、[跨进程交接](transfer.md)、[图文分块](media-chunks.md)、[图文续接](media-transfer.md) | 沿用分项规则，统一 State Transfer 待验收 |

一次调用按 `模型族与版本 → 声明与绑定 → 冻结请求 → 切分与选行 → 计算和暂存 → 决定与发布` 阅读。[导读](ir-guide.md)和[跟跑](ir-walkthrough.md)说明为何计算、读出、提交可以分别是 4、2、3 行。第一章定义模型看得见的量。第二章约束每一步的资源使用。跨端安装与恢复继续使用原协议。

## 第二章 · Resource 与 Effect

[完整定义、程序和验收](resource-effects.md)适用于第一章六种入口、分页执行计划和媒体调度。`resource.access@1` 固定各角色的权限上限。使用者必须拿到签发者仍然承认的具体对象，核对身份、代次与半开区间，证明实际读写和完成顺序。描述相等不能授予访问权。

| 在哪里检查 | 允许的效果 | 失败如何处理 |
|---|---|---|
| 模型入口与 Registry | 读取本代权重、当前段获准的适配器、匹配来源的特征和已提交视图。更新作为新结果返回 | 未知调用、未声明的写、实际操作数与候选权限不符时拒绝 |
| Store 与 Scheduler | 读者可共享。写者必须持有本轮排他的私有区间。取消撤销本次写权，保留仍有读者的页、特征和前缀 | 在复制前查实际别名。在发布前核对整批决定、所有状态组与完成凭据。失败时保持原可见前缀 |
| Plan 与 Runtime | 工作区在同一提交内按生命周期复用。跨流等待生产者，完成后才能把资源交给下一次提交 | 资源不足时推迟或拒绝。异常先排空，无法确认完成时隔离并保留引用 |

后续 State Transfer 可复用模型和来源身份、已提交的 `(seq, epoch, version, length)`、状态 schema、仍然存活的读者以及完成条件。地址、物理页、租约、事件和工作区只在原签发者内有效。接收端另行分配并验证资源。仅凭资源检查无法证明输入、位置和状态足以续跑。

## 如何判定符合

1. 查函数的 `rsi.contract`、精确签名和参数角色。版本、模型族或能力未知时拒绝绑定。`rsi.site` 定位语义调用点，临时 SSA 编号只在当前打印中有效。
2. 静态检查要同时覆盖类型和 use-def。宿主按当前请求、资源和设备检查动态维、身份与权限。通过其中一项不能替代另一项。
3. 结果按同模型、同权重、同设备、同切分对照。独立报告结构检查、合成参考、真实执行和未覆盖范围。[验证总览](rsi-validation.md)保留早期实验条件。

[体系复审](ir-system-review.md)与 [RFC 0024](step-consistency.md) 配套阅读。Lowering、可视化和第二个真实 VLM 仍是 #35 后续工作。
