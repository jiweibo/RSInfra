# RSInfra IR Specification

[Issue #35](https://github.com/jiweibo/RSInfra/issues/35) 分阶段收拢已有 RFC。这里索引当前可以运行和检查的规则。历史 RFC 记录当时的实现与实验，新增章节按适用的入口版本说明继承和修订。章节编号不决定二进制兼容性。

## 从一次请求找定义

| 问题 | 当前规范与可执行边界 | 进度 |
|---|---|---|
| 模型接受什么，一行属于谁，哪些位置能读哪些特征 | [第一章 · Model IR 与输入，RFC 0029](model-input.md) · [入口声明](../examples/qwen35/model_input.py) · [段规则](../examples/mlir/model-input.mlir) · [消费点检查](../compiler/rsi-opt.cpp) | P0 第一项 |
| 哪一代权重、状态和特征可读，谁能写，何时完成 | [核心契约](core-contracts.md)、[异步完成](streams.md)、[一致性](step-consistency.md)、[媒体](media-fusion.md) | 沿用分项规则，统一 Resource 与 Effect 待验收 |
| 哪些输入和状态足以从切点继续 | [前缀与试算](prefix-spec.md)、[跨进程交接](transfer.md)、[图文分块](media-chunks.md)、[图文续接](media-transfer.md) | 沿用分项规则，统一 State Transfer 待验收 |

一次调用按 `模型族与版本 → 声明与绑定 → 冻结请求 → 切分与选行 → 计算和暂存 → 决定与发布` 阅读。[导读](ir-guide.md)和[跟跑](ir-walkthrough.md)说明为何计算、读出、提交可以分别是 4、2、3 行。第一章定义前五步中模型看得见的量。发布和迁移继续使用原 Store、Plan 和协议。

## 如何判定符合

1. 查函数的 `rsi.contract`、精确签名和参数角色。版本、模型族或能力未知时拒绝绑定。`rsi.site` 定位语义调用点，临时 SSA 编号只在当前打印中有效。
2. 静态检查要同时覆盖类型和 use-def。宿主按当前请求、资源和设备检查动态维、身份与权限。通过其中一项不能替代另一项。
3. 结果按同模型、同权重、同设备、同切分对照。独立报告结构检查、合成参考、真实执行和未覆盖范围。[验证总览](rsi-validation.md)保留早期实验条件。

[体系复审](ir-system-review.md)与 [RFC 0024](step-consistency.md) 配套阅读。Lowering、可视化和第二个真实 VLM 仍是 #35 后续工作。
