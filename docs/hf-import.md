# HF → MLIR 导入契约

[RFC 0021](model-families.md) 在统一入口中增加固定 Pythia 快照、独立输出头和 FP32 KV。下文保留早期设计与示例。

[模型编译器 RFC](mlir-model-compiler.md) · [单层 MLIR 样例](../examples/mlir/decoder-layer.mlir)

[实际运行的 Qwen3.5-0.8B 文本导入](../examples/qwen35/README.md) 已验证固定快照的 320 个文本参数槽位和共享输出头。该模型混合使用 18 层 Gated DeltaNet 与 6 层带输出门的全注意力。下文的 Qwen2 尺寸和 QKV bias 规则只用于原有结构示例。

**设计目标**：同一模型族换 checkpoint 时不手写 `forward`，新增算子实现时不重新导入模型。原设计示例限定为标准 Qwen2 风格的纯文本、全因果 GQA、未量化 BF16 decoder；不是对整个 Hugging Face Hub 的支持承诺。

## 1. 导入边界

```text
import(snapshot, policy) → Imported { program: MLIR ModuleOp,
                                      parameters: WeightManifest,
                                      requirements: CapabilitySet,
                                      evidence: ImportReport }
                         | Unsupported { stage, path, expected, observed, alternatives }
```

`WeightManifest` 只记录参数名、来源、形状、dtype、共享关系和内容身份。`CapabilitySet` 记录因果掩码、位置规则、状态、切分/恢复、额外输出等需求，不写入 `tp_rank`、页号或具体 kernel。`ImportReport` 将站点、参数与配置来源关联，便于定位首个不一致。**只有 `program` 表达计算图**；可变换的权重拼接、转置和切片也进入 MLIR，不能隐藏在不可回放的加载回调中。

## 2. 识别模型，而不是猜模型

1. **固定快照**。记录仓库 revision、config、权重索引与各 shard 的身份，独立记录 tokenizer、generation config、chat template 和 processor 的服务语义。先读 safetensors header，验证索引、重复项和缺失项；不下载或执行任意自定义 Python 来猜结构。
2. **挑选候选族**。`model_type` 和 `architectures` 只是线索。候选规则必须说明接受的配置变体、允许省略的默认值及来源版本、预期参数集合和禁止的组合。不要把一个未知的 RoPE 或 mask 选项当成普通全注意力。
3. **构造高层程序**。规则用 MLIR builder 生成模型入口、层函数和参数槽位。纯计算的 `torch.export` / FX 图可用作辅助证据；若用于变换，先导入 MLIR 再匹配和重写。不从一次 trace 推断增量状态、动态控制流或隐藏的 Python 副作用。
4. **证明可绑定**。核对每个 trainable tensor 的消费、共享或明确豁免原因。用独立 HF 参考对比中间输出和状态。无法消歧就返回带字段或权重路径的 `Unsupported`；上层可选择另一个已验证的整引擎实现，不生成“可能能用”的细粒度图。

## 3. 第一条具体映射：Qwen2 风格 GQA

以 `Qwen/Qwen2.5-7B-Instruct` 为拟验收对象。下列是样例假设，正式导入必须从锁定快照逐项核实。令 `H=3584, I=18944, Q=28, K=4, D=128, L=28`。本规则要求 `Q×D=H`、`Q % K=0`，不把这些限制推广到 MLA 等其他结构。

权重按 HF `Linear` 的 `[out, in]` 顺序描述。每一层 `model.layers.{i}.` 对应一个函数调用点，`0 ≤ i < L`。

| 源路径（相对层） | 原形状 | 样例函数参数与语义 |
|---|---|---|
| `input_layernorm.weight` | `[H]` | `%norm1`；epsilon 另从配置绑定 |
| `self_attn.{q,k,v}_proj.weight` | `[Q×D,H]`、两份 `[K×D,H]` | 按 Q/K/V 顺序沿输出维拼为 `%wqkv[4608,3584]` |
| `self_attn.{q,k,v}_proj.bias` | `[Q×D]`、两份 `[K×D]` | 同序 `%bqkv[4608]`，不能因为别的族没有 bias 就忽略 |
| `self_attn.o_proj.weight` | `[H,Q×D]` | `%wo`；不能把 Q 和 KV 的通道数混用 |
| `post_attention_layernorm.weight` | `[H]` | `%norm2` |
| `mlp.{gate,up}_proj.weight` | 两份 `[I,H]` | 沿输出维 `[gate;up]`，得 `%wgu[37888,3584]` |
| `mlp.down_proj.weight` | `[H,I]` | `%wd[3584,18944]` |

全局槽位另有 `model.embed_tokens.weight[V,H]`、`model.norm.weight[H]`、`lm_head.weight[V,H]`。按配置和实际权重证明是否绑定同一个参数；不能因形状相同就推断 tied weights。若配置声明共享而两份实际内容不一致，拒绝模糊绑定。

**语义与物理打包分开**：上表是单层样例的逻辑张量约定。导入器保留独立源槽位，构造具名的权重准备函数。例如下列 MLIR 片段可在权重加载阶段求值，而不是每次 `@extend` 执行：

```mlir
%wgu = tensor.concat dim(0) %gate, %up :
    (tensor<18944x3584xbf16>, tensor<18944x3584xbf16>) -> tensor<37888x3584xbf16>
```

Planner 可把拼接、分片和后端 pack 合并为一次写入，或用接受独立参数的实现免去拼接；前提是保持逻辑通道顺序。记录源标识、布局版本、目标、转换配方与内存峰值。不要把整份权重内嵌为 MLIR `dense` 常量，也不要在每个候选上重复拷贝权重。

### 不能从权重 shape 得到的语义

- RoPE 的旋转维、配对方式、`rope_theta`、缩放算法和位置来源；分块或 prefix 命中后不能从 0 重新编号。
- 每层 attention mask、窗口开关及长度。存在 `sliding_window` 字段不等于该层启用窗口；要解析实际生效的组合。
- RMSNorm epsilon、激活函数、QKV bias 的施加次序、归约精度、中间舍入，以及用于 speculative proposer 的可选输出。
- 特殊 token、padding、模板和停止条件属于输入输出契约；权重相同也不代表完整服务行为相同。

对于样例，`28×128 + 2×4×128 = 4608` 和 `2×18944 = 37888` 是必要检查，但交换 K/V 或 gate/up 后它们仍成立。应在独立的权重映射测试中给各段设置不同哨兵值，并差分比较 bias 后、RoPE 后以及 SiLU 后的值。

## 4. 自动适配的验收矩阵

| 样例 | 应验证的现象 | 失败的定位 |
|---|---|---|
| 小尺寸、确定性参数的同构层 | 分开投影与拼接投影一致，交换 gate/up 必须被检测到 | weight mapper / 通道顺序 |
| 固定 checkpoint 的单层 | 分别比对 RMSNorm、Q/K/V、旋转、attention、MLP 和 residual | 首个差异站点，而非只对最终生成文本 |
| 全序列 vs 多段 `extend` | 相同逻辑位置的预测、后续 token 的预测和可见状态符合数值约定 | 位置、mask、state delta |
| 第 7 层特化 | 其余层绑定和站点不变；多余 hidden-state 使用者不会被融合吞掉 | 函数共享 / 区域边界 |
| 验证草稿后部分接受 | `keep_until` 后重算与从真实前缀直接执行一致 | 暂存写、截断、旧尾部泄漏 |
| 未见同族 checkpoint | 不改导入器即可构建；若配置超出规则，指向明确字段并拒绝 | 规则是否把具体尺寸写死 |
| 不支持的结构 | 例如未识别的 RoPE 缩放、缺少必需 bias、混合 recurrent state | 必须在构建前拒绝，不能静默丢语义 |

优先复用同一份族规则。新族由 Agent 提议新规则与最小反例，经过独立的可信参考验证后加入。一次成功导入只证明该快照通过了指定检查，不自动为同名模型、其他精度或设备背书。
