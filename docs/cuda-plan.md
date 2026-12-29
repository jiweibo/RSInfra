# RFC 0020 · 从 Execution Plan 到分段 CUDA Graph

[RFC 0022](feature-matrix.md) 允许已安装快照且已领取首项的 Decode 端按自己的页池和布局捕获。原许可、参数代次、实际输入和地址检查继续生效。

**第三组 P1，可选设备计划**　[总计划 #13](https://github.com/jiweibo/RSInfra/issues/13) · [Plan](execution-plan.md) · [站点绑定](binding-evidence.md) · [状态](state-ir.md) · [参数](multi-lora.md) · [异步完成](streams.md) · [单请求实验](qwen35-decode.md)

## 1. 一个固定入口，三种证据

`@extend` 的一步 Decode 可能复用上一步的权重、形状和实现，却读取完全不同的物理页。当参数版本、设备地址或有效行数变化时，如何确认同一组设备命令仍然安全？本版在 `Plan` 的模型与存储约束之内，增加[设备计划 MLIR](../examples/mlir/cuda-plan.mlir)。实现限定 Qwen3.5 文本、非空历史、一个请求、一个输入、一个读出，默认最多 16 个有效位置。选择单条路径便于独立检查页表、数值顺序和失败边界。

| 入口 | 实际执行 | 能证明的事实 |
|---|---|---|
| 早期 `DecodeSession` | batch-one 自有桶和模型绑定，已有单请求设备实验 | 分段捕获和按有效长度做 attention 可行。该实验使用另一种模型和状态入口 |
| [原 Plan](../examples/qwen35/plan.py) 的 `capture_trace` | 宿主解释六个事件与十三个轨迹标记，模型始终走 eager | 守卫在给定输入上是否成立。即使 `trace-replay` 命中，设备提交也可以为零 |
| [CudaPlan](../examples/qwen35/cuda_plan.py) | `@prepare` 中调用 `torch.cuda.CUDAGraph.capture_begin/end`，`@submit` 在真实 `Engine._invoke` 内调用 `replay()` | 只有 CUDA 成功运行、完成事件、状态对照和独立设备记录可支持实际图结论。CPU 另跑相同静态张量计算 |

**当前验收状态**　单张 H20 的实际回放已通过同设备 eager 和独立 Transformers 对照。Nsight Systems 在两个步骤各观察到 7 次 `cudaGraphLaunch`。第 4.4 节列出同步计时、物理提交和异常后的状态。

## 2. 绑定和执行边界

入口沿用 `engine.step@1` 和 `qwen35.packed_extend@1` 或 `@2`。`CudaPlan` 先执行原 `Plan` 的资源验证，将模型、Engine、存储、设备、候选实现和已绑定站点固定下来。再解析 `graph.prepare@1` 与 `graph.submit@1`。`rsi-opt` 和 Python [Recipe](../examples/qwen35/cuda_plan.py) 分别验证形状、宿主票据、导入和顺序。`executor.lower` 根据 `func.call` 选择实际调用，根据 SSA 查找输入。`index` 在这里引用当前宿主执行上下文，不能转换为设备指针或写权。

```mermaid
flowchart TD
  P[Plan 校验程序、实现和布局] --> A[prepare 在私有流上分配、预热、捕获和封存]
  A --> G[当前请求准入]
  G -->|无有效写权或契约已过期| N[拒绝]
  G -->|捕获不可复用且语义仍合法| E[原 Plan.step 一次]
  G -->|可复用| B[Engine.pack 和 acquire]
  B --> I[invoke 内更新静态输入]
  I --> S[七段 replay 交错六次有效长度 context]
  S --> W[记录新事件并等待]
  W --> D[原 Batch 私有写、完成和授权复核]
  D --> C[逐序列提交或丢弃]
  S -->|异常| F[排空或隔离，作废本代捕获]
```

- `plan.mlir` 仍验证 `reserve → gather → dispatch → scatter → complete → resolve`、工作区和真实 `decoder.layers[0].mlp` 绑定。`graph` 配方只接管 `dispatch` 中的计算。输入合法性、租约、COW、私有更新和发布仍由 Engine / Store 控制。
- `Image.allocate` 读取已特化的 `bound.text`，验证摘要和选中实现来源，以 `mlp_selected` 导入真实 Registry 函数。其余 MLP 保持原实现。按单行布局替换 `full_attention` 的状态装配与上下文切分，沿用原生投影、RoPE、门控和输出。动态参数版本仍执行 `segment_rms` 和选择后的有效矩阵。
- 捕获时观察 `@extend` 的 101 个唯一站点和 49 项输出，包含 logits 和 48 个更新。回放时 Python 不再逐站点执行。`model.calls` 计一次模型入口，`submitted` 只在一次 `graph.replay()` 返回后递增，`contexts` 计实际的动态计算。发射记录不复制捕获期的站点，也不伪造原 v2 的 Python 返回证据。

### 2.1 准备阶段

| `@prepare` 的 SSA 链 | 执行与成本 | 失败行为 |
|---|---|---|
| `allocate(binding)` | 建立私有输入、设备行号表、固定状态和参数快照，重新降低已绑定的 `@extend`，测 `allocate_ms` | 验证失败不产生句柄 |
| `warm(buffers)` | 默认 3 次静态计算，以私有零池和零状态运行，等待流完成，测 `warm_ms` | 不访问用户历史，不发布 |
| `capture(warm)` | 在非默认流记录设备命令，六处 attention 上下文切断捕获，测 `capture_ms` | 退出捕获，排空已提交工作，不将半成品放入 Plan |
| `seal(graphs)` | 核实段、桥接对象、站点和返回数，以强引用和地址快照绑定代次 | 缺段、缺站点或完成未知时不得回放 |

`rsi.capacity`、`rsi.warmup`、`rsi.page_rows` 和 `rsi.bank_order` 的默认值依次为 16、3、4 和 `kv`。前两个参数直接控制张量容量和实际预热次数，合法范围为 1 到 64、1 到 16。布局与 Store 的真实布局匹配后才允许准备。准备要求没有在途步骤、写者或现有捕获。只用调用流上的依赖进入准备流，准备结束后同步。`total_ms` 含创建流、分配、编译绑定、预热、捕获、最终校验和栅栏，起点在模型加载及提示处理之后。驱动或框架延迟初始化仍可能落在第一次提交。

### 2.2 从物理页到有效上下文

设旧长度 c、页宽 P、容量 C。对 `0≤i<c`，按 `table[i//P].number*P+i%P` 得一维物理行号。每次重验页号、代次、引用、页数和唯一性。`@update` 在实际租约内将行号复制到地址不变的 `rows[C]`，更新 token、位置 c、读出 0 和 36 个固定槽。剩余行号重复第一个合法位置，避免让捕获命令读取无主区域。空历史直接走 eager。

`Image.forward` 在**图内**用 `index_select` 从固定页池的十二个 bank 读取 `rows`，得到临时 K/V。每层用设备位置 c 把新 K/V 写入私有空间。图不会对已提交页做原地修改。每个 KV 返回值只携带本步新行。GDN 返回新的卷积和 FP32 递归状态。旧 `Batch` 仍会 gather 一份普通输入供合法性检查与私有发布使用，因此本实现确有额外的读和复制，不能用它估算去重后的延迟。

例如 `P=4,c=5,C=16`，物理页号为 `[2,0]`，图读取的前五个行号是 `[8,9,10,11,0]`。保留地址但改写行号就能读到另一条序列。注意力必须只看到前六个位置，不能依赖填充行的值。桥接处实际执行 `native.attention_context(q, k[:,:,:c+1], v[:,:,:c+1])`，再写回下一段的固定输入。这样保留实际长度的 matmul 和 softmax 归约形状。额外计算的代价是每步六次动态图外上下文和六次桥接复制。

### 2.3 一次提交与完成

```mlir
%ready = func.call @update(%lease) {rsi.site = "update"} : (index) -> index
%s0 = func.call @segment(%ready) {rsi.site = "segment.0"} : (index) -> index
%c3 = func.call @context(%s0) {rsi.site = "context.3"} : (index) -> index
%s1 = func.call @segment(%c3) {rsi.site = "segment.1"} : (index) -> index
```

完整程序按层 `3,7,11,15,19,23` 交替执行。每次 `@segment` 消费上一个操作的票据，`Launch` 另检查已交段数和已完成桥接数。末段之后执行 `@record` 和 `@wait`。事件必须来自本次提交的对象和 serial，且未被消费。同步后再调用 `query`，成功才允许把结果交给 Batch。此处等待确认的是图和上下文，后续私有 scatter 仍需要原步骤的完成保障。单次 `@submit` 的末事件不能授权另一个请求发布。

## 3. 身份、存活和错误处理

| 变化 | 实际判据 | 处理 |
|---|---|---|
| 换 token、位置、同布局的间接页号或页代次 | 当前 view 合法且页表重新验证、`1≤c<C` | 更新表和张量内容，同一捕获可复用 |
| `rows`、页池、桥接张量、返回值或直接参数基址移动 | 对象身份、`data_ptr`、shape、stride、dtype、设备和图对象 | 在有效布局和内容由所有者保证时走 eager。换池例先完整复制旧字节，未授权丢失状态不能靠回退修复 |
| 读出不为 `[0]`、多请求、多行、越过桶 | 实际 Work、读出、原 `@guard` 以及配方容量 | `shape-or-capacity` 或 `plan-guard`，原 Engine 仍独立验证输入 |
| 合法页宽或 bank 顺序与捕获约定不同 | 当前 Store 自洽，但布局不匹配 | `graph-layout`。非法改写 Store 布局由 `validate_layout` 直接拒绝 |
| 换实现 | 当前 Plan 有独立有效绑定，但旧图属于另一种特化 | `implementation`。Registry 条目消失、权重或当前程序失效则拒绝，不放宽实现域 |
| 同名新 Adapter 版本、基础请求和有适配器请求互换 | 按当前 view 核对句柄身份，提交时再核对物化矩阵 | `adapter-version`。陈旧、未授权或矩阵被修改时拒绝 |
| 未捕获、释放、外部代次失配、其他实例 | 已封存的捕获、所有者、配方与本代引用 | `not-captured` 或 `foreign-capture` |
| 取消、过期 epoch、重复写者、未持有租约 | 调用前、图输入更新时和实际交换前分别检查 | 无合法写权时拒绝。不得通过 eager 重新申请一份不相干的写权 |
| 已开始发射后发生异常 | 同一条 Engine 路径排空、失效并保留失败轨迹 | 禁止自动重试。排空未知则隔离 Store 与引用，禁止回收和下一次提交 |

`Image` 持有直接张量和七个图对象，PyTorch 管理图私有分配。历史有效性由 Store 和当前租约提供。批次发布前对固定槽复制，对 K/V 私有写，外部读出也经过选行，下一次回放不会改写已交付的结果。`release` 只在没有活动调用、未完成事件或活跃写者时执行。持有一个旧图的参数副本不能复活已释放的适配器权限。原 Plan 中的 16384 字节 scratch 仅描述模板区间，不能代表真实图内存。可信加载者继续负责权重只读和代次管理。

## 4. 测试、可移植命令与测量口径

按 [MLIR 环境](../examples/mlir/README.md) 构建工具，按 [模型环境](../examples/qwen35/README.md) 设置 `MODEL` 指向 `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`。使用仓库根目录，每条命令给出一个尚未创建的输出目录。CUDA 选择已分配的单卡和已有依赖，不能在框架正在捕获其他任务时运行。

```bash
build/native/rsi-opt examples/mlir/cuda-plan.mlir --pass-pipeline='builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
ctest --test-dir build/native --output-on-failure
RSI_OPT="$PWD/build/native/rsi-opt" uv run --no-project --python 3.12 examples/qwen35/test_cuda_plan.py -v
uv run --no-project --python 3.12 examples/qwen35/verify_cuda_plan.py "$MODEL" --device cpu --output build/cuda-plan-cpu
python examples/qwen35/verify_cuda_plan.py "$MODEL" --device cuda --repeat 16 --output build/cuda-plan-gpu
python examples/qwen35/verify_cuda_plan.py "$MODEL" --device cuda --repeat 16 --hf --output build/cuda-plan-hf
```

`--hf` 在所有计时完成后另加载一份 Transformers 模型，以秩一外积之和独立合并 red v1。先对照 A、B 各自的完整前缀状态，再用独立的两个 HF cache 逐步核对全词表 logits 和状态。成功时 `steps[i].hf` 记录差异和槽数。此选项需要额外模型内存，不能与 `--trace-only` 同用。默认验证仍只加载一份模型。

[单元测试](../examples/qwen35/test_cuda_plan.py) 以缩小的 24 层模型验证静态算子和 48 个更新。把 `@context(%s1)` 的输入换成 `%s0`，跳过 warm 或 wait 的前驱，修改站点层号、导入或越界容量，均应在发射前失败。宿主替身只用于事件身份、提前释放和首段后异常的负例。注入第一段提交后的异常时要求只发生一次提交尝试，当前视图保持不变，模型入口只进入一次，旧状态逐槽比较通过，页数恢复。实际设备路径在 `negative()` 处只替换第一次 context，保留前面的真实 `graph.replay()`。

### 4.1 同设备数值检查

[验证程序](../examples/qwen35/verify_cuda_plan.py) 用 red v1 非训练适配器，rank 2，scale 1，seed 17，作用于第 0 层 `up_proj`。两个独立 Store 分别运行原 Plan 和新计划。提示 A 为 `[248045,846,198]`，B 为 `[248045,846,199]`。下表的 CPU 数值来自实际 Qwen 权重。CPU 的 `prepare` 返回空，模型发布走 eager。验证器另在 `Image.forward` 上执行同一组静态张量操作，组合 12 个追加槽和 36 个替换槽，与原 Plan 的可见状态比较。

| 序列 | 追加 ID | 新长度 | CPU 预测 | 静态计算对 eager 的 logits 与槽 |
|---|---:|---:|---:|---|
| A | 220 | 4 | 220 | 逐元素相等，48/48 |
| A | 220 | 5 | 16 | 逐元素相等，48/48 |
| B | 369 | 4 | 369 | 逐元素相等，48/48 |
| A | 16 | 6 | 13 | 逐元素相等，48/48 |

A 的 `3+1+1` 与 [RFC 0017](streams.md) 的预测对齐。额外的独立 CPU HF 检查用秩一外积之和物化适配器，在相同切分下对照这四步的末行和 48 槽，最大 logits 绝对差为 0。固定表地址下实际访问的 `(页号,代次)` 依次为 `[(0,1)]`、`[(2,1)]`、`[(1,1)]`、`[(2,1),(0,2)]`。页号是当次分配结果，其他运行应按当前 Store 核对。没有跨设备或跨切分逐位相等的承诺。

CUDA 模式必须在每次成功回放后核对实际提交次数、上下文次数、末事件、发布结果、全部 logits 和 48 槽。额外检查同一设备表首行随 A/B 改变。测试将 `rows` 换成克隆，再完整克隆并迁移页池，分别检查零图提交且只有一次 eager，以及输出和 48 槽与独立对照相等。另检查新 Adapter 版本、合法不同布局、错误代次、两行请求、撤掉实现、旧 epoch 和发射后异常。真实权重测试捕获一种固定参数版本。多 Adapter 混合批走 eager。

### 4.2 计时

`cuda-plan.json` 的 `preparation` 记录准备阶段，`timing` 按毫秒保存原始成对观测。每对均从长度 3 的同一已提交提示建立两个独立子序列，输入 `220`，读出 `[0]`，提交到长度 4。先记录一次各自的首次 Decode，然后各预热三次，再跑偶数次配对，默认 16 对。偶数对先 eager，奇数对先 Graph。每次开始前 `torch.cuda.synchronize()`，以 `perf_counter_ns` 计时，结束同步返回后停表。对每列分别计算样本中位数和绝对中位差 MAD。原始首次观测和每一对数据都保留。

测量包含准入、打包、读写权限、参数表、状态读写、桥接、发射、等待、选行和真实发布。创建分支、逐元素检查和关闭放在计时区间之外。Graph 的准备与首次 Decode 分列，模型加载、提示和建 Plan 不计入二者。该口径描述一条固定命令的宿主可见时间，不覆盖排队、吞吐、长上下文或重捕获频率。只在所有正确性检查和计时窗口完整性均确认后解读数据。

### 4.3 独立验证物理提交

在安装 Nsight Systems 且只暴露指定单卡的环境运行下列命令。`NSYS` 可指定已有可执行文件。无需系统范围采样或修改系统参数。

```bash
bash examples/qwen35/trace_plan.sh "$MODEL" build/plan-trace
cat build/plan-trace/observed.txt
nsys stats -r cuda_api_sum,cuda_gpu_kern_sum,nvtx_pushpop_sum build/plan-trace/trace.sqlite
```

[采集脚本](../examples/qwen35/trace_plan.sh) 只采目标进程树的 CUDA 与 NVTX。预热和一次真实回放后开启 `cudaProfilerApi`，记录两次 `rsi.plan.submit`，同步后停止。`--cuda-graph-trace=node` 用于识别节点。检查 `cuda_api_sum` 的 GraphLaunch 记录，在 SQLite 的 `CUPTI_ACTIVITY_KIND_RUNTIME` 按名字计数，在 `CUPTI_ACTIVITY_KIND_KERNEL` 分别统计非零 `graphNodeId` 的活动数与不同节点 ID 数。两条计划各应提交七段，因此期望十四次 GraphLaunch 和非零节点数。脚本不满足时退出失败。节点活动数不等于图段数量，动态 context 还会发射普通 kernel。这段采集单独执行，不把 profiler 下的时间并入成对计时。

### 4.4 单张 H20 的实测结果

下表对照最初的设备运行和 [#16 的 `364eb3b`](https://github.com/jiweibo/RSInfra/commit/364eb3b2b18477709c7fef6b7770be04ae58fdf2) 的独立复测。两轮均按上面的 `--repeat 16` 配置执行。环境为 PyTorch 2.11.0+cu130，CUDA 13.0，单进程四个 CPU 线程，未启用 profiler。只测一个固定 red v1 请求从长度 3 到 4 的同步发布。表中两行来自不同的进程，分别计算。第一轮的客户端连接曾中断，恢复后按原任务取回远端成功退出、完整日志和结果，两者的准备、首次、三对预热和十六对同步样本完全吻合。没有逐步的网络故障时间戳，以下分析使用连接稳定时在发布版本上的第二轮。

| 观测，单位 ms | Graph 准备总耗时 | 首次 eager / Graph | 稳态中位 eager / Graph | 稳态 MAD eager / Graph |
|---|---:|---:|---:|---:|
| 首轮取回的结果 | 628.026 | 176.363 / 17.082 | 30.460 / 15.960 | 0.060 / 0.072 |
| 发布版独立复测 | 280.460 | 82.129 / 16.891 | 32.431 / 16.142 | 0.110 / 0.047 |

首轮与 #16 发布树的区别仅限验证脚本中 CPU 静态路径的增强，CUDA 入口、计时循环、MLIR 和模型计算相同。第二轮 `preparation` 的分配与绑定、私有预热、捕获分别为 20.539、176.539、74.007 ms，总耗时还包含准备流和封存。`timing.first` 在准备完成后记录。16 对中 Graph 的每次耗时均小于同对 eager，中位数之比为 `32.431/16.142 ≈ 2.01`。这次结果同时显示了首次使用时额外的准备成本，不能从稳态比值推算短请求、整次生成、PD、吞吐或其他设备的收益。

验证程序在每对同步计时结束后核对全词表 logits 和 48 个逻辑槽。后续 A、A、B、A 四步的预测为 `220、16、369、13`，每步都完成七次图提交、六次上下文计算、事件等待和一次发布。固定设备行号表的首行实际切换，输入页 `(页号,代次)` 为 `[(0,1)] → [(2,21)] → [(1,1)] → [(2,21),(0,2)]`。其中页 2 已被前面的计时分支复用。不能把物理页号固定成跨运行的契约。

| H20 负例 | 观察和判定 |
|---|---|
| 两行输入、错误代次、行号表换址、整池克隆迁移、另一个 Adapter 版本 | 分别走一次 eager、零次图提交，与独立 eager 的 logits 和状态相等。另用合法 `2/vk` 存储配默认 `4/kv` 图，得到 `graph-layout` |
| 删除当前实现、使用旧写权 | 在模型调用前分别拒绝为 `stale plan`、`stale or foreign snapshot` |
| 第一次 `replay()` 返回后，在动态 context 入口注入异常 | 一次模型入口，完成 `update`、`segment.0`，零次 context，零发布。原视图、全部槽和空闲页数不变，捕获作废。注入的是宿主异常，未破坏实际设备 |

独立时间线使用 #16 发布版和第 4.3 节的 `trace_plan.sh`，Nsight Systems 2026.1.1。`nsys stats -r cuda_api_sum,nvtx_pushpop_sum` 的 `cudaGraphLaunch` 为 **14 次**，`rsi.plan.submit` 为 **2 次**。脚本输出 `kernel activities and distinct node IDs (3908, 1954)`。对 `trace.sqlite` 再按 `NVTX_EVENTS` 的两个窗口检查如下。

```sql
WITH steps AS (
  SELECT n.start, n.end, n.globalTid FROM NVTX_EVENTS n
  LEFT JOIN StringIds s ON s.id = n.textId
  WHERE coalesce(n.text, s.value) = 'rsi.plan.submit' AND n.end > n.start
)
SELECT count(DISTINCT a.correlationId) AS launches, count(*) AS activities,
       count(DISTINCT k.graphNodeId) AS kernel_nodes
FROM steps w JOIN CUPTI_ACTIVITY_KIND_RUNTIME a
  ON a.globalTid = w.globalTid AND a.start >= w.start AND a.end <= w.end
JOIN StringIds s ON s.id = a.nameId
JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = a.correlationId
  AND k.globalPid = (w.globalTid & ~16777215) AND k.start >= w.start AND k.end <= w.end
WHERE s.value LIKE '%GraphLaunch%' AND k.graphNodeId != 0
GROUP BY w.start ORDER BY w.start
```

每个窗口分别得到 `7, 1954, 1954`。按发射次序分段，每步的图内 kernel 活动数都是 `314、321、321、321、321、321、35`。对应段在两步使用了相同的节点 ID 集合。这里只数带非零 `graphNodeId` 的 kernel 活动，不能视为含 memcpy 等所有节点的总数。早期单请求 `DecodeSession` 和仅解释守卫的 `capture_trace` 没有参与这些采集。

### 4.5 独立参考与版本复查

另用 `--hf` 运行两次，保留各版的执行器、模型和 MLIR，只替换 `verify_cuda_plan.py`。第一次使用 #16 的运行时，第二次使用 [#18 的 `3740916`](https://github.com/jiweibo/RSInfra/commit/37409169b923f1faa0cc2504adbbebbf612eb4c8)。后者已包含 #17 的按 schema 检查和交接后授权。两次均在计时结束后创建独立 HF 模型，各自对照两个前缀的状态和四次实际图回放。四步全词表 logits 最大绝对差均为 0，每步 48 槽逐元素相等。四条执行记录和全部回退、拒绝、首段后异常记录与第 4.4 节复测一致。

作为版本复查，#18 运行时在本次验证器下的准备为 386.932 ms，首次 eager / Graph 为 102.525 / 18.875 ms。独立的 16 对同步稳态中位数为 32.243 / 16.221 ms，MAD 为 0.098 / 0.069 ms。各进程的首次成本不同，未合并样本或用两轮差值推断版本间性能变化。

## 5. 与旧入口和其他能力组合

已有 `Plan`、离线 v2 证据、greedy `Session.trial` 和同步/双流入口不需要迁移。要启用新路径，先建立 `CudaPlan(engine)`，按普通步骤填充提示，再对当前视图调用 `prepare`，每次 `step` 可显式传入返回的 generation，最后 `release`。换版时先排空、失效和释放，再准备新版本。一个实例同时仅有一个宿主所有者和一个活跃提交，多个请求并发时的设备时间线尚未验证。

实际验收入口绑定同步 `Engine`，准备流只负责预热和捕获。与 [双流](streams.md) 的组合尚无本轮设备验证。`PlacedStore` 只允许满足 [RFC 0022](feature-matrix.md) 授权条件的目标端在本地重新捕获。跨 PD 不迁移指针、流、图或事件。推测执行在 [RFC 0019](speculation.md) 单独验证，未将其随机路径和图混合计时。多流重叠、跨设备复用、混合适配器批、动态树采样和设备故障后的持久恢复继续由后续实验覆盖。
