# RFC 0019 · 通用推测执行与精确验收

**第三组 P1，可选 `spec.round@1`**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [完整前缀与试算](prefix-spec.md) · [独立发布检查](rule-publication.md) · [参数](multi-lora.md) · [异步完成](streams.md) · [交接](transfer.md)

## 1. 示例与目标

给定前缀 `[248045,846,198]`，基础 Qwen 的末行首选 `3710`。另一个使用 red 参数的 Qwen 生成 `[220,220]`。两者的词表一致，计算状态和下一位置的分布都不同。即使它们接受了相同的前缀，也不能把 Draft 的 KV、卷积窗口或递归矩阵提交给 Target。

本规范把每轮工作分为提议、读出、选择、发布四个调用。目标是给候选生成器一个可以替换的入口，同时让状态恢复和选择分布有可独立核对的判据。每轮只服务一个序列。多条分支顺序验证，保留可复查的中间结果，额外执行成本计入证据。`Session.trial`、原有 `@compare`、`@resolve` 和原 18 轮工作负载保持不变。

| 输入来源 | 实际计算 | 验收范围 |
|---|---|---|
| `given` | 调用者给出一条链或合法树，Draft 不执行 | 只允许 greedy，没有抽样来源的候选无法参与随机验收 |
| `draft` | 另一份已绑定的 `@extend` 先算相同提示，再把自己的逐行首选喂回 | 真实 Qwen，深度 1 到计划上限，Target 在自己选定的切分上验证 |
| `sample` | 真实 Draft 从自己的 q 抽一项，Target 用 p 验收，接受后另读一行 | 单个候选、一个修正或奖励，分布为下文定义的离散策略 |
| 双头 MTP | `mtp` 输入同一根的两组 horizon 分数，第一头取前二，第二头取第一并扩展两个父节点 | 结构样例，缩小模型执行分支。没有训练头、联合训练或真实 Qwen MTP 权重 |

## 2. 从 MLIR 到一次真实执行

[speculate.mlir](../examples/mlir/speculate.mlir) 使用标准 `func`、`arith` 和调用内的 `index` 票据。以下列出省略属性的接线。外部声明带有 `rsi.contract`、`rsi.impl`、`rsi.native`。每次调用的 `rsi.site` 和 `rsi.effect` 由绑定器按位置验证。

```mlir
%tree = func.call @propose(%draft) : (index) -> index
%rows = func.call @score(%target, %tree) : (index, index) -> index
%choice = func.call @choose(%tree, %rows) : (index, index) -> index
%receipt = func.call @publish(%target, %choice) : (index, index) -> index
```

[独立 pass](../compiler/rsi-opt.cpp) 核对入口、深度、可见性约定、每条 SSA 边、效果和返回。`@score(%draft,%tree)` 或 `@choose(%rows,%tree)` 都符合 `index` 类型，仍会被拒绝。[Program](../examples/qwen35/spec_ir.py) 另核对导入契约，复用 `executor.lower` 解析操作数和实际调用。`rules.Rules` 将 `@visible`、`@accept` 和 `@residual` 绑定为可运行的整数运算。将 `rsi.max_depth` 改为 1 后，同一执行器会拒绝深度 2 的输入。角色与权限不依赖调用者提供的地址。

| 站点 | 谁拥有资源 | 可观察效果及检查 |
|---|---|---|
| `propose` | Draft 的 Session、独立参数选择、私有 D 和分页池 | 模型可以共享只读基础矩阵。按 Target 已提交的 ID 和 cuts 重建 D，独立 `Plan.step`，保留实际候选和 q，归还 D |
| `score` | Target 的基础视图 A 与每个叶子的临时分支 | 只从 A 读取，分支沿用 Target 自己的参数版本。尾页写时复制，固定槽单独替换。一个叶子结束后关闭，再处理下一个 |
| `choose` | 临时路径、候选来源、各自读出和 RNG 坐标 | greedy 取接受长度最大的叶，等长按叶子在拓扑序中的首次出现。采样重算候选来源，拒绝错误的正残差和门限 |
| `publish` | A 的当前 epoch、版本、写租约、一次性 receipt | 再检查参数和 A 的精确历史，独立检查决定。只提交选中路径的准确前缀，未消费的尾项保留在 receipt 中 |

[Speculator](../examples/qwen35/speculate.py) 绑定两个专用 Session。构造时检查不同的存储实例、独立物理池和词表大小。同一 token 的语义还需要加载者保证，此处固定同一个 tokenizer 和 revision。每端身份包含自己的 Program、参数代际、Plan、布局、数值规则和可选适配器。D 只存在于生成期。每轮重建相对慢，但不会让拒绝的输入进入下一轮 Draft 历史。有效参数可以不同。不能通过把某一方的 view 交给另一方来省掉重建。

## 3. 候选树、位置和掩码

节点按拓扑序编号 `0…N−1`，`1≤N≤64`，父索引 `-1` 表示已提交根，其他父索引必须小于当前编号。禁止同一父节点出现两个相同 token。`mask[i]` 为 64 位无符号位图，根的初始掩码为零。`@visible(mask[parent],1<<i)` 做按位或，宿主独立验证等式和深度。已有 `c` 行对所有节点可见，节点的绝对位置为 `c+popcount(mask[i])−1`。每个叶子只将掩码内的候选按拓扑序送进因果 `@extend`。

| 节点 | 父 | ID | 掩码 | 位置 | 读出解释 |
|---|---:|---|---|---|---|
| 0 | −1 | a | `0001` | c | 用根分数验 a，行 0 预测子节点 |
| 1 | −1 | b | `0010` | c | 用同一根分数验 b，不能看 a |
| 2 | 0 | z | `0101` | c+1 | 只用分支 `[a,z]` 的行 0 验 z |
| 3 | 1 | z | `1010` | c+1 | 只用分支 `[b,z]` 的行 0 验 z |

把 `0101` 改成 `0111` 会泄露兄弟的输入，改成 `0100` 则丢失父节点，均在分配分支前拒绝。缩小测试将正确的首项放在第二条分支，真实执行两条路径后只让胜者影响 A。线性 GDN 也按路径各自推进。单次扁平前向加一张 attention 掩码不能隔离 GDN。尚未实现共享树 kernel、祖先复用或按兄弟分布无放回抽样。

## 4. Greedy 的切分与恢复

令长度为 k 的候选为 x，基础末行首选为 `g[-1]`。试算读 `0…k−1` 全部行，得到 `g[0…k−1]`。第 i 项与 `g[i−1]` 比较。首个不同位置 a 即接受数，全部匹配时 `a=k`。原 [acceptance.verify](../examples/qwen35/acceptance.py) 对实际分数独立验证最长前缀、取消、能力、票据来源和终点。树上的每个临时分支和最终胜者均经同一调度器和该检查。

| 情形 | A 的可见版本 | 待消费项 |
|---|---|---|
| `a=0` | 保持原视图 | 原首选，修正 |
| `0<a<k` | 丢弃整段试算，从原视图重放 a 行，发布一次 | 取**重放**末行首选，修正 |
| `a=k` | 发布完整终态一次 | 最后一行首选，奖励 |

只有发布成功或明确接受零行才创建回执。注意部分接受时试算第 a 行之后的预测没有修正权限。分块 GDN 在 `k` 与 `a` 下可能发生不同归约，禁止只裁 K/V 或把另一种切分的 logits 当成当前参考。真实对照使用同设备、同参数、同输入切分。临时分支的终态不交换给 A，胜者在 A 上再走一次试算。这样能沿用原有的写权和逐序列检查，代价是多算一次。

## 5. 采样与可独立核对的分布

### 5.1 策略、随机数和实际读出

先检查有限 logits，排除文本入口不接受的四个多模态标记。CPU float64 稳定排序取前四个 ID，等分从较小 ID 开始。温度为 1，softmax 后乘 `M=65536`，向下取整，再按小数部分从大到小依次补足到 M，平局保持原排名。p、q 均指**该离散策略**的整数质量表，未入选者质量为零。分布验证相对于这个目标，不声称等于全词表浮点 softmax。

参考 RNG 按 `(spec/1, seed, round_id, row, lane)` 构造 Python `Random`，使用 `randrange(n)` 取 `[0,n)` 的整数。四个用途分别为 `proposal`、`accept`、`correction`、`bonus`。逆累积分布按 ID 升序。单轮单条链仅使用 `row=0`。独立坐标避免早停改变另一用途的随机数流。固定 Python 3.12 便于重放，不承诺跨 RNG 实现同一位串。每个逻辑请求应使用独立种子。

Draft 从 `q/M` 抽出 x，Target 在输入 x 之前的末行提供 p。在独立分支算 x 后的末行分布，只有接受时才用它产生奖励。目标状态仅保留 greedy ID 的旧前缀无法直接参加采样，需要重新得到原切分的完整末行。候选来源、q 的正质量、两表等总量、抽样坐标都必须可检验。不能把外部 token 配上一张猜测的 q。

### 5.2 为什么修正能还原 p

令 `u` 在 `[0,q[x])` 均匀取整。`@accept` 在 `u < min(p[x],q[x])` 时接受。否则由 `@residual` 得 `r[i]=p[i]−min(p[i],q[i])`，用新的坐标按 `r/sum(r)` 取修正项。相同分布总是接受，`sum(r)=0` 时不会进入拒绝分支。发布前另用 `u<p[x]` 和 `max(0,p[i]−q[i])` 重算决定，篡改修正或奖励会在 A 写入前失败。

按理想的独立均匀整数抽样，直接接受 i 的概率为 `min(p[i],q[i])/M`。总拒绝概率为 `1−sum(min(p,q))/M = sum(r)/M`。所以由拒绝得到 i 的概率为 `r[i]/M`，两者相加恰为 `p[i]/M`。接受后的奖励按已接受输入的条件目标分布独立抽样。拒绝后只交付修正项。多候选或多分支采样需要针对每个已接受条件前缀的真实 q 和 p，本版在入口拒绝这种组合。

[分布测试](../examples/qwen35/test_speculate.py) 用四组总量 8 的小表枚举提议和验收的所有基本结果，以 `Fraction` 累加修正后的概率。覆盖相同支持、部分重叠、完全不交和质量为零的类别。另取 `p=(1,3,4)`、`q=(5,3,0)`。期望接受率 `4/8`，第三项只能经修正得到。每个种子 4096 轮，对三个类别和接受率分别要求绝对偏差小于 0.035。该阈值是确定性回归报警线。枚举和公式承担正确性论证，跨种子试验可发现实现偏差。

| seed | 0 次数 | 1 次数 | 2 次数 | 接受次数 |
|---:|---:|---:|---:|---:|
| 0 | 465 | 1535 | 2096 | 2000 |
| 7 | 529 | 1517 | 2050 | 2046 |
| 93 | 529 | 1542 | 2025 | 2071 |
| 2026 | 539 | 1505 | 2052 | 2044 |

## 6. 交付、丢单和失效

回执含逻辑轮次、来源、路径、接受数、尾项和类型。已提交的候选为 `path[:accepted]`，本轮待交付的 ID 为这些候选加一个尾项。`consume` 才在下一次 `@extend` 消耗尾项并得到新分布。只允许同一实例的当前回执。首次返回丢失后，同一轮次与相同输入重发直接返回同一对象，模型调用、版本、RNG 和页数不变。冲突重发、复制的回执、消费两次、跨轮次请求均拒绝。取消使视图失效，失败后关闭本轮执行者，不能自动重发已提交的工作。

- Target 复用 [双流步骤](streams.md)，每次阶段完成后才能读取预测、关闭分支或发布。设备完成未知时由原 Store 隔离，保留引用。Draft 使用独立同步计划。两个模型没有并发流水。
- 当前接口只接受本地 `PagedStore` / `AdapterStore`。`PlacedStore` 仍按 [RFC 0018](transfer.md) 的 greedy 首项和 epoch 规则运行。它的传输格式没有候选树、完整分数、q、随机坐标和回执所有权，故拒绝将未完成轮次移入 PD。
- 去重仅限单宿主、单进程、存活的专用 Session。没有持久提交日志、网络恰好一次投递或任意掉电恢复。设备异常与回执丢失必须区分，前者不能套用后者的重放规则。

## 7. 复现与实际范围

按 [MLIR 环境](../examples/mlir/README.md) 构建 `rsi-opt`，按 [模型环境](../examples/qwen35/README.md) 设置固定 `MODEL`。在仓库根目录运行，CUDA 环境只暴露一张已分配的 GPU。每次使用新输出目录。

```bash
build/native/rsi-opt examples/mlir/speculate.mlir --pass-pipeline='builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_speculate.py -v
uv run --no-project --python 3.12 examples/qwen35/verify_speculate.py "$MODEL" --device cpu --output build/spec-cpu
python examples/qwen35/verify_speculate.py "$MODEL" --device cuda --output build/spec-gpu
```

[真实验证](../examples/qwen35/verify_speculate.py) 固定 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`。Target 是 `packed_extend@1`，Draft 是 `@2`，red v1 采用第 0 层 `up_proj`、rank 2、scale 1、seed 17 的非训练因子。独立 HF 用外积累加有效矩阵，分开运行 Draft 和 Target。每个场景重新开始，采样种子 7。下表为 CPU 与单张 H20 的逐设备对照，差异单列。`speculate.json` 记录真实调用数、各次读出、事件代次和身份，`speculate.mlir` 记录实际轮次程序。

| 场景 | 候选 | 接受 | 尾项 | 消耗后首选 | Draft / Target 调用数 |
|---|---|---:|---:|---:|---:|
| 给定错误 | `[3711]` | 0 | 修正 3710 | 369 | 0 / 4 |
| 给定部分正确 | `[3710,370]` | 1 | 修正 369 | 279 | 0 / 6 |
| 给定全部正确 | `[3710,369]` | 2 | 奖励 279 | 1379 | 0 / 4 |
| red 真实 greedy | `[220,220]` | 0 | 修正 3710 | 369 | 2 / 4 |
| red 真实采样 | `[220]` | 0 | 修正 3710 | 369 | 1 / 3 |
| 两端基础参数采样 | `[1]` | 1 | 奖励 CPU 5328、H20 271 | CPU 1438、H20 248046 | 1 / 4 |

同参数案例中，两端各自在接受 `1` 后按条件分布抽奖励。`sampling` 记录 p、q、尾项的整数质量和各次实际抽样值，按 ID 升序可重算。两端的 `tail_draw` 都是 23613。CPU 的 ID 198、271 质量分别为 20421、2942，ID 5328 区间为 `[23363,27384)`。H20 的 ID 198、271 质量分别为 21168、3049，ID 271 区间为 `[21168,24217)`。相同种子不消除设备间数值差异。奖励与下一步分别由同设备 HF 验证。

调用数含提示、分支验证、选中路径重放及尾项。独立 HF 参考不计入两端调用。每例比较根和消耗后的 logits，根、接受前缀与消耗后分别检查全部 48 个槽，检查重复返回和只消费一次。两端各 8 组页最终全部可用。该路径用于检验语义，不作推测加速结论。
