# RSInfra：可持续自优化的推理引擎

[RSInfra IR Specification](docs/ir-specification.md) 汇总可运行的规范。[RFC 0034 · BLIP 独立视觉记忆](docs/blip-memory.md)展示同一句提示换图后，为什么第一词相同、下一词不同，以及丢弃一次 Decode 后怎样从旧位置重试。运行 `python3 -I -S examples/blip/replay.py --output build/blip.html`，打开[双图实测示例](examples/blip/README.md)，无需权重或联网。

[RFC 0033 · 离线 IR 调试](docs/ir-debugging.md) 从 `layer3.k` 追到物理区，比较两份 MLP 计划，逐步查看取消、Graph 发射和显式恢复。运行 `python3 -I -S examples/qwen35/ir_debug.py --output build/ir-debug.html`，直接打开生成的 HTML。[上手示例](examples/ir-debug/README.md)只需 Python 标准库，无需权重、GPU 或联网。

[RFC 0032 · Lowering Pipeline](docs/lowering-pipeline.md) 跟踪同一份语义 IR 的两种计划，说明如何核对选中的 MLP、私有状态写入与真实设备调用。可用[无权重示例](examples/qwen35/lowering_demo.py)重放，或用[离线检查器](examples/qwen35/check_lowering.py)复核阶段和来源。

[RFC 0031 · 状态交接与恢复](docs/state-transfer.md)通过一次试算 4 项、只接受 2 项的实例，说明哪些状态能恢复、何时重放、谁有权继续写。参见[三项 P0 联合验收清单](docs/ir-specification.md#三项-p0-联合验收清单)。

[RFC 0030 · Resource 与 Effect](docs/resource-effects.md) 从两个问题说明执行时的权限检查。已提交的页只剩一个持有者时，谁能写入？原请求取消后，哪一个读者决定特征何时可以回收？

[RFC 0029 · Model IR 与多模态输入](docs/model-input.md)从同一批 64 行特征出发，说明模型怎样区分 71 行注入和 7 行查询，以及如何检查输入和真实 SSA 消费者。

**第一次读 IR**　同一批请求算了四行、读出两行，为什么只提交三行？从 [5 分钟导读](docs/ir-guide.md)开始，再用 [15 分钟在 CPU 上跟跑](docs/ir-walkthrough.md)，无需下载模型。沿[源码导航](docs/ir-walkthrough.md#源码导航)追到提交点后，读 [#19 的体系复审](docs/ir-system-review.md)，了解哪些条件会让状态、历史和输出不一致。

[RFC 0028 · 图文请求的跨进程续接](docs/media-transfer.md) 追踪一条从第 34 行分支的请求，解释为什么另一进程要在 KV 第 71 行写入、从三轴位置 15 继续。先跑[无权重算例](examples/qwen35/media_transfer_demo.py)，再看[真实组合验证](examples/qwen35/verify_media_transfer.py)如何检查交接写权、目标执行计划及独立视觉记忆。

[RFC 0027 · 图文分块的五种额度](docs/media-chunks.md) 从第 34 行续跑一条真实图片请求，分别核对 patch、特征字节、语言行、状态槽与 KV 页。用[七轮 CPU 示例](examples/qwen35/chunk_demo.py)对照复用投影和恢复语言前缀，检查换序、取消与释放。

[RFC 0026 · 媒体归属与两种融合](docs/media-fusion.md) 用同一份 7 行文本和 64 行特征，对照注入后的 71 行语言输入与独立视觉记忆。可运行[无权重算例](examples/qwen35/media_demo.py)检查行映射、可见性和取消后的续接。

[RFC 0025 · 图文输入与增量解码](docs/image-language.md) 从同一张图的 256 个 patch、64 行特征和 71 行语言输入讲到下一次 Decode 为什么从三轴位置 15 开始。[小型 CPU 样例](examples/qwen35/test_image.py) 无需下载权重。[真实图文验证](examples/qwen35/verify_image.py) 在 CPU 与单张 H20 上逐步对照视觉特征、注入、位置、logits 和全部 48 槽。

[RFC 0024 · 一步执行的一致性](docs/step-consistency.md) 逐项复核并修订上面评审的 A–E，覆盖延期请求关闭、可变输入、跨调用存储效果、前缀校验和离线预测记录。导读和复审保留原版本供对照。

[RFC 0023 · 分布式执行](docs/distributed-execution.md) 用[一套 MLIR 计划](examples/mlir/distributed.mlir)表达 TP、PP、EP、CP 的切分、通信和完成条件。[CPU 双进程对照](examples/models/verify_distributed.py)覆盖真实 Pythia 层和完整两段模型，以及合成专家路由和因果注意力。PP 在两段都完成后一次发布 12 个 KV 槽。尚未验证多设备执行。

[RFC 0022 · 特性组合验收](docs/feature-matrix.md) 跟踪同一个 red 请求从三种有效权重的混合批，经前缀分支、分页和部分接受，到另一进程恢复并续跑。[组合规则](examples/mlir/composition.mlir) 与[双进程程序](examples/qwen35/verify_matrix.py)分别检查可见状态、许可和设备条件。单张 H20 上目标进程在领取首项后本地捕获，两个 Decode 步骤各提交七段图，重建进程后可重放。

[RFC 0021 · 跨模型导入](docs/model-families.md) 让真实 Pythia 与 Qwen3.5 共用打包帧、状态和提交协议。[小型 MoE](examples/mlir/moe.mlir) 单独验证动态路由、空专家和归并。[复验入口](examples/models/verify_models.py) 逐请求对照 Transformers 和标量参考。

[RFC 0020 · CUDA Graph Lowering](docs/cuda-plan.md) 让[设备计划](examples/mlir/cuda-plan.mlir)编排 packed 单行准备、分段回放和完成事件。[验证入口](examples/qwen35/verify_cuda_plan.py)分别检查静态张量、实际提交和发射前回退。单张 H20 的四步回放已逐步对照 eager、独立 Transformers 和全部 48 个状态槽，另有 Nsight Systems 时间线与同步计时。

[RFC 0019 · 通用推测执行](docs/speculation.md) 通过[轮次 MLIR](examples/mlir/speculate.mlir)编排独立 Draft 与 Target，分别检查 greedy 分支、概率修正和尾项消费。

[RFC 0018 · Placement 与状态交接](docs/transfer.md) 用[可执行交接计划](examples/mlir/transfer.mlir)在[两个独立进程](examples/qwen35/verify_transfer.py)间迁移 48 槽、分段历史和待交付的首个 token。对照本地续跑，验证布局转换、取消和确认丢失。

[RFC 0017 · 异步依赖与资源回收](docs/streams.md) 将[显式完成事件](examples/mlir/streams.mlir)绑定到真实页读写、模型调用和宿主发布。同步入口继续可用。

[RFC 0016 · Multi-LoRA 资源与动态参数](docs/multi-lora.md) 将两种非训练测试适配器和基础请求放进同一次 `@extend`。可从[权重合并 MLIR](examples/mlir/lora-merge.mlir)、[真实权重验收](examples/qwen35/verify_lora.py)和[复现入口](examples/qwen35/README.md#多适配器验证)检查有效参数、状态差异和回收。

[RFC 0015 · IR 核心契约与资源边界](docs/core-contracts.md) 从模型和真实步骤说明六个核心概念、状态来源及完成依赖。

实现修订见 [RFC 0013 · 规则与发布](docs/rule-publication.md) 和 [RFC 0014 · 绑定与执行证据](docs/binding-evidence.md)。[可运行的版本回归](examples/qwen35/verify_revision.py) 同时覆盖负例、两种实际 packed MLP、独立重放和连续存储对照。

当前规则与发布行为以 [RFC 0013](docs/rule-publication.md) 为准。试算与重放必须经 Session 准入，取消会同步更新等待队列和历史。

**架构提案 · Draft**　这里把 RSI（Recursive Self-Improvement）理解为：引擎在服务期间持续积累证据，Agent 据此改进推理实现和搜索策略。仓库包含最小 RSI Dialect、候选选型原型和已在单张 H20 上跑通的 [Qwen3.5-0.8B 文本执行器](examples/qwen35/README.md)。完整推理服务仍在设计中。

[RFC 0003–0023 体系复审](docs/ir-system-review.md) 以 #19 为基线，复核 #12 的修订和后续新增路径。[早期架构评审](docs/ir-architecture-review.md) 保留了 #8 时点的 RFC 0003–0012 结论。

**当前设计入口**　[RFC 0006 · Model IR](docs/model-ir.md) 给出 Qwen3.5 打包入口的正式契约、HF 导入命令、状态槽和逐站点验证。[RFC 0007 · State IR](docs/state-ir.md) 规定 24 组状态的所有权、暂存、按序列发布与失败恢复。[RFC 0008 · Engine IR](docs/engine-ir.md) 从同一份模型执行整段 Prefill、逐步 Decode、Chunked Prefill 和 Mixed Batch。

### 用一批请求读懂四层 IR

从[共同接口图](docs/storage.md)和[逐轮状态表](docs/scheduling.md)开始。A 从 7 追加 3 行、B 从 32 追加 1 行。取消 B 后让 C 共享 A 的 10 行前缀，独立写尾页，再试算 4 行并重放接受的前 2 行。

| 阅读顺序 | 可检查的 MLIR | 实际职责 |
|---|---|---|
| P0 [RFC 0009 · 存储与 Lowering](docs/storage.md) | [storage](examples/mlir/storage.mlir) | 物理页读写、所有权和回收 |
| P0 [RFC 0010 · 连续调度](docs/scheduling.md) | [schedule](examples/mlir/schedule.mlir) | 准入、行和页额度、延期与下一轮 |
| P1 [RFC 0011 · 执行计划](docs/execution-plan.md) | [plan](examples/mlir/plan.mlir) | 站点绑定、效果依赖、寿命与 Graph 轨迹守卫 |
| P1 [RFC 0012 · 前缀缓存与推测执行](docs/prefix-spec.md) | [prefix-spec](examples/mlir/prefix-spec.mlir) | 最长完整前缀、分支、接受与恢复 |

[跨层验收](examples/qwen35/verify_flow.py) 复用同一份 `@extend`。计算走 eager，Graph 仅验证轨迹。无权重可用 `uv run --no-project --python 3.12 examples/qwen35/test_schedule.py --trace` 重放缩小模型。

[RFC 0005 · Model IR 与 State IR](docs/model-state-engine-ir.md) 从一次 `@extend` 推导状态的读写和提交规则，用混合批示例与真实权重反例说明未来 Engine IR 如何接入。[RFC 0003 · MLIR 模型编译器](docs/mlir-model-compiler.md) 说明 Model First 架构。[RFC 0004 · Qwen3.5 的多后端实现与回退](docs/qwen35-implementations.md) 对照 H20 的实测数据，说明哪些计算由 MLIR 描述、哪些操作由运行时负责，以及候选何时可以替换基线。

从仓库根目录运行 `bash examples/check.sh cpu` 可在无需模型权重的情况下验证编译边界、绑定和回退。要复现 GPU 验收，先按[环境与快照说明](examples/qwen35/README.md#复现)设置 `MODEL`，在已分配的一张 GPU 上执行 `bash examples/check.sh gpu`。

建议采用 **稳定的语义 IR + 可递归展开的 Implementation + 按版本发布的执行计划**。以 Hugging Face 模型和兼容 OpenAI 的服务接口为边界。用户选择模型及服务目标，不选择 kernel、页大小或调度器。Agent 可以生成新的实现，但不能改写当前请求正在使用的执行计划。

[本地 RSI Agent](docs/qwen35-rsi.md) 可以在固定的 Qwen3.5-0.8B 权重上生成 MLIR 候选、重放数值反例、比较延迟并决定是否切换实验绑定。默认不发布，也不修改已有执行器。

```bash
uv run --no-project --python 3.12 examples/qwen35/rsi_agent.py "$MODEL" --output build/rsi/new-run
```

已有固定版本的官方权重和 CUDA 环境时，可直接生成文本。`--tune` 在本次生成前使用真实层输入选型。详见[模型获取、环境和 HF 差分回归](examples/qwen35/README.md)。

```bash
python examples/qwen35/generate.py "$MODEL" --tune --prompt '请只用一句话回答：中国的首都是哪里？'
```

[分段 CUDA Graph Decode](docs/qwen35-decode.md) 可用 `--decode graph` 启用。H20 上已对照原始 eager 和静态缓存 eager，验证 64、128 两档的状态传递与超界回退。一次性短请求仍默认使用 eager。

[Gated DeltaNet 跨算子融合](docs/qwen35-fusion.md) 在单行 Decode 中把校正外积、状态加法和读出乘法绑定为一个双输出实现。CPU 用 IREE 编译，CUDA 用独立 kernel，二者均对照未融合路径和 Transformers。

要在本地先验证 [Implementation Framework](examples/mlir/README.md)，无需下载模型或使用 GPU。在仓库根目录执行以下命令。

```bash
uv run --no-project --python 3.12 examples/mlir/check.py
uv run --no-project --python 3.12 examples/mlir/test_framework.py
uv run --no-project --python 3.12 examples/mlir/demo.py --dump-dir build/evidence
```

演示从 decoder 的 `mlp.gate_mul` 站点出发，在 IREE CPU 上比较整算子、递归分解和 MLIR Transform 分块。先对照 NumPy 参考，再以同条件实测中位数选型。带状态的 `rsi.attend_append` 由[独立构建的 rsi-opt](examples/mlir/README.md#构建独立的-rsi-opt) 做静态验证。

## 1. 总体架构

```mermaid
flowchart TB
    HF[HF 固定版本快照] --> Import[模型识别与语义验证]
    Import --> Spec[Program: MLIR 模型、算子与状态契约]
    Spec --> Bind[Planner: 匹配、联合选型、静态检查]
    Reg[Implementation Registry] --> Bind
    Bind --> Plan[Plan: 绑定与变换后的 MLIR、资源 ABI、分派]
    Plan --> Build[IREE 或原生适配器、加载、预热]
    Build --> Gate[独立验证: 正确性、回放、性能、发布策略]
    subgraph Serving[在线数据面]
        Router[入口: 按新请求选择版本] --> A[Worker A: 在途请求继续使用旧版本]
        Router --> B[Worker B: 新版本灰度]
    end
    Gate -->|批准的不可变 Bundle| Router
    Serving -->|聚合指标、匿名负载分布| Evidence[(实验与运行记录)]
    Gate -->|成功、失败、反例| Evidence
    Evidence --> Agent[异步 RSI Agent]
    Agent -->|提交候选 IR、实现或搜索规则| Reg
```

**三种时间尺度分开处理**：模型加载时确定语义、权重与可用后端；发布时选择相互兼容的实现并完成编译、显存规划和 CUDA Graph 捕获；每个推理 step 只执行已验证的调度策略和有限分派。Agent 离线、编译失败或实验资源不足时，当前版本照常服务。

上层 IR 以单序列的 `model.extend` 和单请求的 `serve.generate` 为参考语义。发布时将它们编译成批处理、状态管理和分布式执行模板；运行时只填入本轮的 `StepFrame`。见 [RFC 0002：模型与引擎 IR](docs/model-engine-ir.md)，其中用同一个批次推导 chunked prefill、普通 decode、推测验证和跨 rank 的 KV 提交。

### 谁决定什么

| 层 | 稳定的契约 | 可优化的 Implementation |
|---|---|---|
| 模型与算子 | 张量含义、形状、位置编码、精度、允许的误差 | 单算子、跨算子融合、整层、整模型、库调用 |
| 推理循环 | 请求生命周期、已接受 token、输出顺序、取消与终止 | 批处理、prefill 分块、调度优先级、异步执行 |
| KV 与其他状态 | 逻辑位置、状态可见性、共享和隔离规则 | 页布局、分配策略、prefix 索引、搬运、读写 kernel |
| 服务特性 | 功能及其可观察行为，例如采样分布与停止条件 | 采样器、推测解码子计划、并行与通信计划 |
| 优化器 | 不可被候选修改的验证标准和资源预算 | 候选生成、搜索顺序、代价模型、IR rewrite 规则 |

**关键边界：决策可以被替换，状态提交权不能交给候选。** 例如调度器产生一个批次建议，运行时检查预算并持有页租约；新 KV 布局要连同写入、读取、容量计算和失效逻辑一起发布。线上 GPU 仍使用原生 tensor、指针与 kernel，不逐 token 解释通用 IR。

## 2. 架构取舍

| 选择 | 理由与代价 |
|---|---|
| Model 与 Operator 共用 MLIR | 用 `func`、`tensor`、`linalg` 等描述层级和计算，只为上游无法表达的语义补少量 `rsi` op。Transform dialect 表达可重放的变换。运行时的请求表、页地址和测量值不是计算图。 |
| vLLM 作为对照和整引擎回退 | 第一条路径是独立 ModelExecutor，不依赖 vLLM 暴露算子替换点。后续有需要再接入锁定版本的适配器；未暴露的内部状态视为 opaque。 |
| 同一契约允许不同粒度的实现 | 既能直接调用成熟 backend，又能把一个大区域展开成可继续优化的小区域；跨算子融合不受最初分图限制。代价是要验证区域边界和所有副作用。 |
| 按 worker 版本发布，首版不迁移在途 KV | 消除旧页布局、已捕获地址和新代码混用的风险。需要额外容量才能无停机灰度；只有一张满载 GPU 时先积累候选，等维护窗口或空闲副本。 |

## 3. Hugging Face 自动适配

自动适配按**语义能力**选择路径，不维护一张只看模型名字的白名单。导入器输出 `MLIR Program + 所需能力 + 权重映射 + 导入报告`，或给出拒绝原因。

1. **固定输入**：解析模型、权重索引、tokenizer、chat template、generation config、processor 的 revision 和实际内容标识。先读配置与权重元数据，不默认执行 `trust_remote_code`。
2. **识别并验证**：用 `model_type` / `architectures` 找候选规则，用 tensor 名称和形状、QKV 排列及 bias、GQA、RoPE 变体、窗口、归一化、权重绑定等确认。未知且可能改变语义的配置不能静默忽略。形状相同不代表模型等价。
3. **按能力绑定**：先建立模型级 `Generate` 契约。即使不能展开模型内部，也可以由明确支持该组合的 vLLM 整引擎实现。能完整表达并通过差分验证后，细粒度计划才有资格与它按实测延迟竞争。两者都不支持时，仅在允许的情况下使用隔离的 Transformers 参考服务，或明确报告缺失能力。回退发生在接收请求前，不在生成途中切引擎。
4. **扩展覆盖**：Agent 可从尚未支持的模型提出族规则、权重转换或子图分解。对照独立参考检查真实 checkpoint 的输入处理、层输出、prefill、带历史的 decode 和生成结果，再登记适用范围。`torch.export` / FX 可辅助抽取纯计算，不能据此推断缓存或 Python 控制流语义。

例如，两个 Qwen2 系 checkpoint 可共享 GQA 规则，但仍需各自检查配置与权重。视觉模型要增加 processor、视觉编码和跨模态位置契约；混合 SSM 模型要增加 recurrent state 契约。**能加载、能正确服务、已针对当前设备优化是三个不同等级**，分别记录，不宣称任意 HF 仓库均可自动加速。

## 4. 第一轮要验证的设计假设

真实 checkpoint 的首个验收目标为 `Qwen/Qwen3.5-0.8B`、单张 H20、BF16、TP=1、纯文本。原 `Qwen/Qwen2.5-7B-Instruct` 设计和结构样例保留，用于独立契约和 Transform 实验。

1. **同一份程序能否分段执行？** 用 HF 作数值参考，比较完整 prefill 和分块后继续 decode 的预测与状态。不要求先实现 scheduler。
2. **同一个站点能否透明替换？** 在独立执行器中对照直接调用、通过 IR 绑定原实现、绑定候选实现三条路径。先用 `SiLU(gate) × up` 验证机制，不预设它是瓶颈。
3. **模型边界能否支持引擎？** 用混合批次、跨页拒绝和取消反例检查接口。完整调度、分页和分布式编译后置。

最终以**固定到达负载和质量约束下的端到端延迟**与调优的 vLLM 对比，不用单个 kernel 加速比或裸模型耗时替代服务性能。

### 设计文档

- [MLIR 模型编译器](docs/mlir-model-compiler.md)：Model 与 Operator 的分层、变换、绑定和 lowering；附 [HF 导入契约](docs/hf-import.md) 和 [MLIR 样例](examples/mlir/README.md)。
- [IR 与运行时契约](docs/ir-runtime.md)：Implementation 如何递归展开，如何选型、执行一个 step、管理状态以及组合 vLLM 特性。
- [模型与引擎 IR](docs/model-engine-ir.md)：如何组合 continuous batching、spec decode、TP / PP / PCP / DCP 和 KV 管理；附 [混合批次样例](examples/mixed-step.json)。
- [候选变更样例](examples/gate-candidate.json) 声明 `llvm-cpu` 上特定物理行数可用的变换配方，由原型加载、匹配与验证。
- [RSI 闭环与验证计划](docs/rsi-validation.md)：Agent 权限、实验分组、指标、灰度回滚和 H20 阶段门槛。
