# RFC 0025 · 把图片放进一次可续跑的模型调用

[需求 #29](https://github.com/jiweibo/RSInfra/issues/29) · [图像行规则](../examples/mlir/image-layout.mlir) · [视觉模型](../examples/qwen35/vision.py) · [图文执行与缓存](../examples/qwen35/image_model.py) · [真实模型验证](../examples/qwen35/verify_image.py) · [无需权重的测试](../examples/qwen35/test_image.py)

## 1. 一张图在模型里占几行

在一张红底图片上画白色矩形和黑色圆形，输入字母 `A`、这张图片，再输入 `The main color is`。固定 `Qwen/Qwen3.5-0.8B` 的第一个预测为 ` red`。只把底色改蓝，预测变成 ` blue`。两次输入的 token ID、图像尺寸、占位区间和读出行完全相同。

这个例子里要保留三种长度和一个位置。256×256 的 RGB 图片产生 **256 个 patch**。视觉塔每 2×2 个 patch 合并成一行，投影得到 **64 行特征**。加上 5 行普通文本和两行图像边界，语言模型实际处理 **71 行**。此时下一行的逻辑因果位置是 **71**，旋转位置却从 **15** 开始。只传 token ID 和 KV 长度无法恢复这个请求。

设计上增加两个可单独调用的 Model IR 入口。`@encode` 处理一条请求里的有序图片组。`@extend` 接收视觉特征、目标行和三轴位置，沿用文本模型的解码器层、输出头和状态契约。没有图片的新行传空特征，不调用 `@encode`。同一序列的视觉来源、位置续接与全部语言模型状态在同一个提交点生效。

```mermaid
flowchart TD
    A["图文消息 · 分开传递文本与图片"] --> B["宿主处理器 · ID、patch、网格、区间"]
    B --> C["冻结输入 · 检查归属和位置"]
    C --> D["图像组缓存或 @encode"]
    C --> E["@extend 内的 embedding"]
    D --> F["按目标行覆盖 embedding"]
    E --> F
    C --> G["逻辑位置与三轴 MRoPE"]
    F --> H["原解码器层、选行、共享输出头"]
    G --> H
    H --> I["Stage · 48 槽与候选游标"]
    I --> J["Finish · 按序列发布或丢弃"]
    J --> K["下一步只给新 ID、已提交视图"]
    K --> C
```

图中的 `@encode`、`@extend` 和 `@step` 分别从可检查的 MLIR 入口下沉。图像缓存未命中才需要编码。图中的 Stage 和 Finish 是原有步骤中的调用。逻辑上先构造输入，实际展开图像特征的设备计算发生在取得本次 lease 之后。`@encode` 和 `@extend` 之间可保留只读的特征，二者没有共同的可写 KV。

### 用四行看清三个坐标系

先用 [#29](https://github.com/jiweibo/RSInfra/issues/29) 的小例子。给定 `grid_thw=(1,4,4)`、`merge=2`，假设 A 由一行文本、图像开始标记、四个占位、结束标记和一行文本组成。B 有两行文本。按 `[B,A]` 打包，A 从全局第 2 行开始。区间均从 0 开始，右端不含。

| A 的局部行 | 打包行 | 输入角色 | 图像内 patch 行 | 特征行 | T、H、W |
|---:|---:|---|---|---|---|
| 0 | 2 | 文本 | 无 | 无 | `(0,0,0)` |
| 1 | 3 | 开始标记 | 无 | 无 | `(1,1,1)` |
| 2 | 4 | 左上占位 | `[0,4)` | 0 | `(2,2,2)` |
| 3 | 5 | 右上占位 | `[4,8)` | 1 | `(2,2,3)` |
| 4 | 6 | 左下占位 | `[8,12)` | 2 | `(2,3,2)` |
| 5 | 7 | 右下占位 | `[12,16)` | 3 | `(2,3,3)` |
| 6 | 8 | 结束标记 | 无 | 无 | `(4,4,4)` |
| 7 | 9 | 文本 | 无 | 无 | `(5,5,5)` |

处理器已按合并块重排 patch。例如 `[0,4)` 是左上角 2×2 的四块。`image_rows=[4,5,6,7]` 只覆盖 A 的四行。B 的位置仍为 0、1。若换成 `[A,B]`，目标行改为 `[2,3,4,5]`，A 的局部坐标和模型语义不变。成功提交后 A 的 KV 长度为 8、下一三轴起点为 6，B 的两个值都为 2。仓库的 `--demo` 用 `[A,B]` 做首步再换序，单元测试另跑表中的 `[B,A]`。

这个小例子从预切好的 patch 开始，使用缩小随机权重。把一张 64×64 原图交给固定的官方处理配置时，最小像素面积会使其放大到 256×256。真实图片没有借用小例子的网格。

## 2. 模型族与权重来源

固定 [Qwen3.5-0.8B 快照](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)。原 [文本导入器](../examples/qwen35/hf_import.py) 核对六个文件、分片索引和完整 safetensors 摘要，再按 `model.language_model.*` 映射 320 个参数。新入口还读取同一 revision 的 [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/preprocessor_config.json)，SHA-256 为 `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516`。缺失、修改或者拿另一份快照的配置拼接都会失败。只读本地文件，HF 参考不加载远端仓库代码。

### 从原图到 patch

配置声明 `Qwen3VLProcessor` 和 `Qwen2VLImageProcessorFast`。为了让 CPU 和单卡使用同一可复现的重采样规则，本实现明确选择 PIL bicubic，参考端明确使用 Transformers 5.14.1 的 `Qwen2VLImageProcessorPil` 与 `Qwen3VLProcessor`，按固定配置取值。未检验其他图片后端逐位等价。视频处理器只为参考类的构造签名提供，输入没有视频。宿主输入为静态 PIL RGB 对象，文件解码、颜色空间转换和网络下载由调用者负责。

1. 文本片段经固定 tokenizer、`add_special_tokens=False` 编码。原始文本不得含视觉保留 ID，包含字面量 `<|image_pad|>` 的文本也会被拒绝。图片只能经类型明确的媒体项引入。示例直接使用片段，不套聊天模板。
2. 将高宽对齐至 32 的倍数，按面积上下限 65,536 与 16,777,216 等比调整，再按小图向上、大图向下的规则取整。长宽比超过 200 时拒绝。面积参数不能直接当作目标边长。
3. 将 RGB 分量从 `[0,255]` 缩放到 `[0,1]`，每个通道减 0.5 再除以 0.5。静态图片复制一帧以满足时间 patch 宽度 2。每个输入行按 `[3,2,16,16]` 展平为 1536 个 FP32 值。空间遍历次序是合并块行、合并块列、块内行、块内列。模型看见的 `grid_thw` 仍为 `(1,H/16,W/16)`。
4. `vision_start=248053`、`vision_end=248054`、`image_pad=248056`。前后标记走普通 embedding。`vision_pad=248055` 和 `video_pad=248057` 在静态图像路径无合法位置。处理器展开占位后必须与模型按网格算出的长度相符。每张图片都要有自己的边界，禁止只核对整批占位总数。

[实现](../examples/qwen35/image_model.py) 的 `Picture` 包含序列名、图片序号、不可变的 patch 字节和 `Span`。`Span` 保存序列内占位起止、网格、规范化 patch 内容摘要与处理器摘要。比较内容使用处理后的实际输入。两个原文件若解码后产生完全相同的规范化输入，允许复用。面向多租户服务还需外加权限域和隔离策略。本原型使用可信本机处理器，摘要只用于内容身份和捕获错误。

### 从视觉参数到可调用的 `@encode`

[vision.py](../examples/qwen35/vision.py) 显式检查 `vision_config`、特殊 token、全部 `model.visual.*` 名字、形状、BF16 类型及设备。没有 DeepStack 旁路。每个权重都以带 `rsi.weight` 的函数实参进入调用。参数量表按张量个数计。

| 位置 | 形状与算子 | 张量数 |
|---|---|---:|
| `patch_embed.proj`、`pos_embed` | 卷积核 `[768,3,2,16,16]` 与 bias，学习位置表 `[2304,768]` 在 48×48 网格上双线性插值 | 3 |
| `blocks.i`，共 12 层 | 两个 LayerNorm，带偏置的 QKV、输出和两次 MLP 投影。12 个头、每头 64 维，中间宽 3072，MLP 使用 tanh 近似 GELU | 144 |
| `merger` | 先在 768 维做 LayerNorm，每 4 行依次拼成 3072 维，经 3072→3072、精确 GELU、3072→1024 | 6 |
| 合计 | 合并器末层已投影到文本宽度，输出 BF16 | 153 |

视觉注意力使用二维块内坐标和视觉塔自己的 rotary，非因果，每张图只能看本图。语言模型的三轴 rotary 有独立的位置和频率规则。MLIR 展开了 patch、12 对注意力和 MLP、24 次残差相加以及 merger。实现由 `executor.lower` 读取 SSA 和有版本的外部导入，绑定到 PyTorch 张量算子。RSInfra 运行路径不调用 Transformers 的视觉塔、语言模型或 `generate`。

### 为什么缓存单位是一条请求的有序图片组

首版逐图计算后拼接。在 CPU 上通过，但 H20 上双图请求的 139,264 个输出元素有 41 个不一致，最大绝对差 `0.001953125`。保持权重和图片不变，做了如下独立对照。

| 单张 H20 上的对照 | 不同元素 | 最大绝对差 |
|---|---:|---:|
| 初版逐图计算与 HF 双图联合投影 | 41 | 0.001953125 |
| HF 自己逐图计算与 HF 联合投影 | 41 | 0.001953125 |
| 初版逐图计算与 HF 逐图计算 | 0 | 0 |

HF 内部 hook 检查 patch 投影和每个视觉块，前面均一致，首次可见差异在 merger 输出。因此保留与单请求 HF 一致的视觉投影行数。`@encode` 输入是一条请求中的全部图片，顺序与原始媒体一致。每个视觉块的投影共用整组行数，注意力根据 `grid_thw` 将 Q、K、V 拆开，分别计算再拼回。这保留图像隔离，也保留了本例需要的数值切分。不能从这次观测推断所有 GPU 和所有矩阵形状都会有差异。

因此单独编码的红图不能直接替代红绿双图组中的第一段。另一个只有同一张红图、文本不同的请求可以复用整组。这里牺牲了一部分潜在复用，保留同设备同切分逐元素对照。若以后要按图片独立缓存，需重新声明数值策略和验证基准。

## 3. 可执行的接口和 SSA 连接

沿用 [RFC 0015](core-contracts.md) 的 Program、Contract、Resource、Effect、Placement 和 Implementation。每个 `?` 有具体的运行时来源。令 `B` 为本步请求数，`L` 为本次打包输入的总行数，`P` 为所有旧历史的行数之和，`R` 为有序读出数。每一组图像有 `I` 张、`N` 行 patch 和 `F` 行投影，整批有 `J` 行视觉特征。`R` 可以为零，也可以包含重复行。

| 边界 | MLIR 形状 | 生产者与约束 |
|---|---|---|
| `@encode` 实参 0、1 | `tensor<?x1536xf32>`、`tensor<?x3xi64>` | N 行规范化输入交给设备，I 行网格留在宿主。时间维必须为 1，空间维为正且能被 2 整除 |
| `@encode` 后续参数与结果 | 153 个静态形状 BF16 权重，返回 `tensor<?x1024xbf16>` | N 为各 `h*w` 之和，F 为各 `h*w/4` 之和。权重、分块和目标宽度由模型版本固定 |
| `@extend` 实参 0 到 4 | `i64[L]` token、`i64[L]` 逻辑位置、`i32[B+1]` 分段、`i32[R]` 读出、`i64[B+1]` 旧历史分段 | 复用 [Packed Frame](../examples/qwen35/packed_model.py)。`segments` 与 `past_splits` 在宿主，token 与读出在设备。位置从每段的实际历史长度开始 |
| `@extend` 实参 5 到 7 | `tensor<3x?xi64>`、`tensor<?xi64>`、`tensor<?x1024xbf16>` | 设备上的三轴坐标 `[3,L]`、J 个全局目标行号、J 行有序特征。`J=0` 表示本步没有新的图片 |
| `@extend` 参数和状态 | 320 个原文本权重，按 `rsi.state` 标识的 48 个输入和 48 个更新 | 12 个 KV 输入按 P、追加按 L 分段。18 个卷积窗和 18 个递推矩阵按 B 分段，整份替换 |
| `@extend` 首结果 | `tensor<?x248320xbf16>` | 原共享 embedding 再用于输出头。按给定顺序先取 R 行，再映射到词表 |
| `@step` 的宿主帧 | 五个原字段、三轴、行映射和一个 `index` | `index` 是本次调用内冻结媒体来源的逻辑引用。`ImageFrame.items` 保留有序的归属和字节，不能把这个宿主引用当作可传输指针或写权 |

`@encode` 采用 `qwen35.image_encode@1`，`@extend` 采用 `qwen35.image_extend@1`。两个纯张量程序可以分别绑定，编码结果可以多次使用。只有图文入口额外接收三种操作数。若只传原文本帧，即使没有新图片，也不能恢复旧图文历史。`image-layout.mlir` 是由 `Rules` 下沉的宿主标量规则。`ImageEngine` 特化 [原步骤](../examples/mlir/engine-step.mlir) 的帧类型与用到它的导入。`@pack` 构造已检查的布局，`@acquire` 绑定同一组旧视图，`@invoke` 解析媒体组，取缓存或调用 `@encode`，拼入 `@extend`，再由原 `@stage` 和 `@finish` 完成。这里是单宿主所有者的同步实现，未给动态控制流虚构一条总是执行视觉编码的 SSA 边。

### 行数与坐标

下面是 [image-layout.mlir](../examples/mlir/image-layout.mlir) 的实际算术。`@geometry` 计算三种消耗，`@coordinate` 根据合并后的列数定位。轴宽与行数先由宿主检查，不能用整数除法吞掉不完整块。

```mlir
%patches = arith.muli %h, %w : index
%rows = arith.divui %h, %merge : index
%cols = arith.divui %w, %merge : index
%features = arith.muli %rows, %cols : index
%advance = arith.maxui %rows, %cols : index
```

设一张图的第一行特征从旋转坐标 `s` 开始。对第 `j` 行，T 为 `s`，H 为 `s + floor(j/cols)`，W 为 `s + j mod cols`。图后第一行的三轴均为 `s+max(rows,cols)`。普通文本与起止标记均让三个坐标一起递增。每个请求从自己的旧游标开始，打包重排只改变全局行偏移。

```text
image_rows[k] = segments[所属段] + 图像在该段的局部起点 + 图内行号
next_position = 已提交行数 + Σ(max(h/2,w/2) − h*w/4)
```

求和只包含已提交历史内的图片。当前 Qwen3.5 只对注意力头的前 64 维做部分旋转，32 个频率按 `[11,11,10]` 的实际 interleaved 规则在 T、H、W 间循环。末两个频率取 T 和 H。以 `theta=10000000` 构造 FP32 相位，复制后取 cos、sin，再转 BF16。应用于 Q/K。逻辑位置负责因果可见性和 KV 追加，不能拿旋转位置作物理写偏移。GDN 也要处理所有真实输入行。

### 视觉行进入原语言模型的地方

以下摘自真实 `extend.mlir`。`%arg8` 是原 embedding 权重，在函数末尾的 `tied_head` 再次使用。`%arg6` 是全局目的行，`%arg7` 是特征，`%arg5` 是三轴坐标。

```mlir
%0 = call @embed(%arg0, %arg8) {rsi.site = "embedding"}
    : (tensor<?xi64>, tensor<248320x1024xbf16>) -> tensor<?x1024xbf16>
%1 = call @inject(%0, %arg6, %arg7) {rsi.site = "image_injection"}
    : (tensor<?x1024xbf16>, tensor<?xi64>, tensor<?x1024xbf16>) -> tensor<?x1024xbf16>
%2:2 = call @mrope(%arg5) {rsi.site = "image_positions"}
    : (tensor<3x?xi64>) -> (tensor<?x64xbf16>, tensor<?x64xbf16>)
%3 = call @segment_rms(%1, %arg10, %arg2) {rsi.site = "decoder.layers[0].input_norm"}
    : (tensor<?x1024xbf16>, tensor<1024xbf16>, tensor<?xi32>) -> tensor<?x1024xbf16>
```

`@inject` 用函数式 `index_copy` 产生新张量。特征按打包段顺序、图像序号和图内行号排列。目标索引必须恰好是该帧中全部 `image_pad` 的有序位置。输入 embedding、视觉缓存和旧视图都保持只读。第一层归一化与残差必须读融合后的值。沿用 [model_ir.program](../examples/qwen35/model_ir.py) 原来的层序、两种 mixer 和末端读出。归一化及 MLP 按原请求切分保持计算形状。`@extend` 一次接收整批，调用 102 个站点，其中包含一次融合，所有 Decode 步均通过同一入口。

### 检查在哪一步生效

| 边界 | 正常行为 | 最小反例与处置 |
|---|---|---|
| 绑定 | [注册验证器](../compiler/rsi-opt.cpp) 检查角色、共享权重、状态生产者和新图文接线。Python 将实际导入与模型生成的规范展开核对后才绑定 | 把 `image_rows` 换成同类型 token、首层绕过融合、交换 cos/sin 或改视觉权重来源，拒绝绑定 |
| 构造与热查询 | `project` 同时验证 ID 类型和取值、上下文、媒体顺序、网格、字节长度、处理器和摘要 | `True`、浮点 ID、裸保留串、缺图、乱序、跨序列交换、旧 processor 或切开完整视觉片段均拒绝 |
| 租约 | `ImageFrame.check` 从同一冻结输入重算各段结果，`ImageStore.acquire` 核对视图对象身份 | 调整一个段、改目标行、用逻辑位置冒充三轴或把 A 的输入租给 B 都不能执行 |
| 实际调用 | 输入 patch 必须是连续 FP32 矩阵，结果必须在绑定设备上、BF16、宽 1024、行数准确且有限 | 错类型、错宽度、缓存 key 与实际来源错位、失效权重或错误输出都会中止，不发布任何新状态 |
| 发布 | 预先完成决定与可见视图检查，同步后才替换当前版本 | 取消、旧 epoch、异常或非整段决定保留旧内容，临时持有者经原 `Batch` 路径释放 |

`rsi-opt` 检查静态形状和 SSA 来源，不能从 `?` 推导图片内容与运行时所有者。Python 绑定当前只接受各模型族的规范展开。`canonicalize` 和 `cse` 后的独立验证表明这些样例的结构约束仍成立，不承诺任意变换后直接绑定。这个版本没有新增方言或专用所有权类型。

## 4. 哪些对象可以跨步留下来

| 组件 | 持有与决定 | 不授予的能力 |
|---|---|---|
| Processor | 规范化输入、特殊标记展开、网格、图片顺序和内容摘要 | 不能批准跨序列共享，也不能决定实际读出 |
| Model IR 和 Operator | 视觉、融合、位置、解码器依赖及有版本的输入输出契约 | 不持有请求级可写状态 |
| Implementation | 绑定纯张量算子、形状范围和数值策略 | 更换实现不能自行沿用旧的特征和历史 |
| Engine 和 Store | 固定工作表、读出顺序和图片来源，按序列取得租约，提交 48 槽及不可变 `Cursor` | 缓存命中不转移其他请求的写权 |
| Scheduler、Plan、Runtime | 调用者给出完整可接受的工作，执行器检查段边界，Runtime 等待实际完成 | 旧分页调度与图计划不能用一个长度值推断图文位置 |

`ImageView` 在已有 `View` 上增加 `Cursor`，其中有模型绑定、完整 token、切分、已提交的图像区间与来源、`next_position`。进入步骤时复制外部工作表、嵌套 token、图像元组和读出。patch 已成为不可变字节，原图修改不会改变在途输入。`ImageBatch.advance` 只在 `Batch.finish` 校验通过后构造新视图，Store 以一次本地引用替换把新游标与完整槽集合同时放到当前版本。回调取消会换 epoch 并保留原游标和张量。发布以序列为单位，同一批另一条请求仍可提交。

续跑从当前视图取出旧长度、切分和三轴起点。以 A 为例，`71→72` 的新增逻辑行是 71，其三轴为 `(15,15,15)`，结束后新起点为 16。刚读出的 ` red` 要到下次真的输入时才占一个 KV 位置。已提交视图不保存输入图片字节，也无需再次借用视觉特征。消费首项的策略属于调用者。该例选用 greedy，图文模型本身也允许显式输入其他普通文本 ID。

### 两个缓存的兼容条件不同

- **视觉特征**由 `ImageModel` 私有保存，最多四个有序图片组。键包含绑定、每张图片的顺序、处理器摘要、网格和规范化字节摘要。相同图片组可以用于不同提示和不同局部区间。每次取用检查逻辑来源及张量版本，组合后只传副本。编码完成后即使语言模型步骤取消，也可以保留这份只读纯计算结果。
- **模型前缀**由 `ImageStore` 私有保存，最多四个已完整提交的初始快照。精确键另包含 token、切分、每张图的位置和旋转续接信息。命中时核对状态形状与完整性，为新序列创建独立视图并共享不可变旧值。旧值在后续追加与替换时不被原地改写。未命中时得到长度 0 的新视图，调用者重新提交原输入。只保存完整初始前缀，未实现任意最长子串复用。
- **绑定与失效**覆盖固定 revision、整个权重分片摘要、视觉和语言程序、处理器与布局规则、代次、设备与数值策略。运行时还检查本地参数对象、地址和版本。不同 Store 或模型实例没有公共缓存。真实改版应构造新绑定。图文入口当前拒绝 LoRA 参数和外部 Plan，未来启用视觉适配器时必须将其目标、有效内容、版本和数值策略加入视觉组身份，并让这些依赖传递到前缀身份。只改变语言层的适配器理论上可共享视觉组，仍须隔离语言前缀。

### 分块、迁移与替代方案

首版一次提交完整图文提示。后续只接受普通文本行。缺少开始或结束标记、区间前后错位、拆开一个图像段、在非空历史后追加新图片都拒绝。本文没有实现 [#28](https://github.com/jiweibo/RSInfra/issues/28) 讨论的任意中间恢复。若要扩展分块调度，应选择视觉段外的安全切点，或先获得整组特征再显式保存图内续接和可恢复的全部语言状态。

[原有分页](storage.md)、[PD 交接](transfer.md) 和 [CUDA Graph](cuda-plan.md) 均按文本契约准备。`PagedStore` 拒绝当前图文模型，`PlacedStore` 无法为它建立旧传输端点，`CudaPlan` 在准入前拒绝。可执行的图文基线是连续 Store 和同步 eager。不得丢掉游标改走文本入口。将来 PD 要把完整 Cursor、语义绑定和 48 槽放在同一冻结、验证和授予协议中。若图像已经全被消费，Decode 不必传原图或再次编码。设备图需要分离实际逻辑行号与三轴输入，重新绑定本地地址、容量、版本和完成依赖。

直接把一张图片展开成连续的 token ID 只够计数。把融合后的 embedding 隐藏在宿主对象里又会丢失参数和消费者的 SSA 关系。本实现让图片组编码与注入成为可检查的算子边界，保留未覆盖的文本行和原共享头。视频扩展还需真实帧顺序、时间戳、帧组边界、时轴缩放与缓存键。采用 cross-attention 的模型应另建只读视觉记忆和掩码的显式操作数，在对应的解码层按请求读取。其记忆可以在整个 Decode 生命周期仍被使用，语言 KV 的长度也不必含视觉行。两者当前均未实现。

## 5. 实测记录

### 请求、打包行与读出

`scene(width,color)` 在本机生成一张高 256 的 RGB 图片，纯色背景上绘制白色矩形 `(32,48,95,207)` 与黑色椭圆 `(128,64,223,159)`。坐标沿用 Pillow 的闭区间。红、蓝、绿依次取 `(255,0,0)`、`(0,0,255)`、`(0,255,0)`。一张红图与另一条请求的红图可以共享特征。双图组独立计算。

| 请求 | 有序输入 | patch / 特征 | 语言行与全局区间 | 局部图片占位 | 下一轴位置 |
|---|---|---|---|---|---:|
| B | `A`、蓝图 256×256、`The main color is` | 256 / 64 | 71 行 `[0,71)` | `[2,66)` | 15 |
| T | `Color?` | 0 / 0 | 2 行 `[71,73)` | 无 | 2 |
| M | `A`、红图、`B`、绿图 288×256、`Color?` | 544 / 136 | 144 行 `[73,217)` | `[2,66)`、`[69,141)` | 25 |
| A | `A`、红图 256×256、`The main color is` | 256 / 64 | 71 行 `[217,288)` | `[2,66)` | 15 |
| R | `Z`、同一红图、`The main color is` | 256 / 64 | 71 行 `[288,359)` | `[2,66)` | 15 |

A 和 B 的完整 ID 可以写成 `[32,248053] + [248056]×64 + [248054,760,1822,1829,369]`。`(1,16,16)` 的网格在语言模型里排列为 8×8。第一行图片坐标为 `(2,2,2)`，最后一行是 `(2,9,9)`，结束标记为 `(10,10,10)`，四行后缀为 11 到 14。M 的第二张图片网格为 `(1,16,18)`，产生 8×9 行，旋转起点推进 9。M 的三轴偏移是 `25−144=−119`。

```text
segments    = [0,71,73,217,288,359]
past_splits = [0,0,0,0,0,0]
image_rows  = [2,66) + [75,139) + [142,214) + [219,283) + [290,354)
readouts    = [70,72,216,287,358, 0,71,73,217,288, 70,72,216,287,358]
```

每段按 `[末行,首行,末行]` 读出，整批按列交织。语言模型消耗 **359 行**，其中 **328 行**为视觉特征。所有图片输入共对应 1312 个 patch。经过 R 的特征命中，实际编码的三组分别为 256、544、256 个 patch，合计 1056。每次视觉入口实际调用 26 个站点。自注意力按图分段，单头单层需要形成的分数元素数为 `3×256²+288²`。这是按形状推算的工作量，未测量加速。视觉命中仍然消耗语言模型占位行，完整模型前缀命中才能跳过那一段语言计算。

### 同设备、同切分差分

在 CPU 和单张 H20 上分别运行。PyTorch 2.11.0，CUDA 构建为 `2.11.0+cu130`，Torchvision 0.26.0，Transformers 5.14.1，IREE 3.15.0，Pillow 在 CPU 为 12.2.0、H20 为 12.3.0。各端独立加载 `Qwen3_5ForConditionalGeneration`，使用 BF16 和 eager。参考每次只处理一条请求，维护独立的 `past_key_values` 和 `rope_deltas`。HF 在模块上保存位置偏移，参考程序在换序前为当前请求恢复自己的偏移。没有把 RSInfra 算出的坐标或特征送给参考。

| 步骤 | 本次顺序 | 每段末行预测 ID，两个设备本例相同 | 新视觉调用 |
|---|---|---|---:|
| 图文 Prefill | B、T、M、A、R | `6105,198,198,2438,2438` | 3 |
| Decode 1 | A、M、T、B | `13,248068,1579,13` | 0 |
| Decode 2 | T、B、A、M | `30,561,561,271` | 0 |
| Decode 3 | M、A、B、T | `248069,1822,1822,198` | 0 |

每端 4 次主路径 `@extend`、17 次逐请求对照。处理器输出逐项检查 token、网格、模态类型和每个 FP32 patch 值。通过参考端的 merger、语言模型入口和 rotary hooks 与本端实际 `func.call` 观测，比较特征、覆盖后的完整 embedding、三轴和 cos/sin。每次检查有序读出的每个词表分数、greedy ID、KV 长度、下一轴起点及所有 48 个已提交张量。以上同端对照均逐元素相等。额外给 A 建立前缀缓存，复用相同红图请求得到长度 71，换蓝图得到长度 0。后三轮 Decode 没有改写父快照，命中分支消费 `2438` 后预测 `13`，logits 与 48 槽等于原 A 的第一步，视觉调用增量仍为 0。

| 只改变图片背景，比较 A 与 B 的末行 | CPU | H20 |
|---|---:|---:|
| 首项从 ` red` 变为 ` blue` | `2438 → 6105` | `2438 → 6105` |
| 不同的词表分数个数 | 243717 | 243517 |
| 最大绝对差 | 2.40625 | 2.4375 |
| 有变化的语言模型状态槽 | 47 / 48 | 47 / 48 |

这张表比较不同输入的实际影响。与独立参考的误差仍为 0。设备间的分数变化数量不同，不能推导任意异设备的张量逐位相等。这里也不评价通用视觉问答能力。

### 与原实现的兼容性

原 `qwen35.packed_extend@1`、`@2`、`engine.step@1` 的文本帧、参数顺序、状态布局与选中实现保持不变。原低层文本验证器补拒绝了过去遗漏的 `248055` 视觉保留标记，热查询和冷执行采用相同限制。过去若给文本入口直接传了这个保留 ID，需要在分词前处理原文字面量。图文入口不接受无来源的视觉保留 ID。

干净导出通过 209 项 Python 测试、5 组 BF16 与 CTest 1/1，注册工具的原 61 个拒绝诊断保持通过。图文静态错接另由 Python 测试调用注册工具确认。CPU 与 H20 各复跑 [RFC 0024](step-consistency.md) 的三组 18 轮分页、连续 36 步、双流协议和原 19 项组合。各自的 30 份 MLIR、7 份 JSON 与该设备的前序基线逐字节一致。每端三份分页记录分别拒绝 24 项离线变体。原 19 项组合中的图回放只覆盖文本，不能据此声称图文支持 Graph。这里没有把 #28 的讨论稿当成已落地的协议，也没有将其他并行导读分支合入本次实现。

## 6. 可复制的命令

在仓库根目录运行。先按 [MLIR 构建说明](../examples/mlir/README.md) 生成注册过 RSI 的独立工具。`uv` 脚本使用 Python 3.12，依赖声明随文件提供。示例使用新建的输出目录，`RSI_OPT` 未设置时依赖该工具的单元测试会跳过。

```bash
export MLIR_OPT="$(command -v mlir-opt)" RSI_OPT="$PWD/build/native/rsi-opt"
ctest --test-dir build/native --output-on-failure
OUT=$(mktemp -d)
uv run --no-project --python 3.12 examples/qwen35/test_image.py --demo "$OUT/demo"
uv run --no-project --python 3.12 examples/qwen35/test_image.py
bash examples/check.sh cpu
```

`--demo` 无需模型或图片下载，使用两层随机视觉塔、缩小文本权重和合成的 `(1,4,4)` 输入。保留真实特殊 ID，因此测试词表仍为 248320。`steps.json` 可查看两个步骤的打包、读出和状态发布。

真实复现先按 [Qwen 快照说明](../examples/qwen35/README.md#复现) 设置 `MODEL`。以下命令只额外下载固定的公开图像配置，不需要视频文件。已经有同一文件时可以直接指定它的路径。

```bash
rev=2fc06364715b967f1860aea9cf38778875588b17
hf download Qwen/Qwen3.5-0.8B preprocessor_config.json --revision "$rev" --local-dir "$OUT/processor"
PROCESSOR="$OUT/processor/preprocessor_config.json"
uv run --no-project --python 3.12 examples/qwen35/verify_image.py "$MODEL" \
  --processor "$PROCESSOR" --device cpu --output "$OUT/cpu"
for file in "$OUT/demo/"*.mlir "$OUT/cpu/"*.mlir; do
  "$RSI_OPT" "$file" '--pass-pipeline=builtin.module(rsi-verify-program,canonicalize,cse,rsi-verify-program)' -o /dev/null
done
```

在已分配的单卡环境，使用 [CUDA 文本依赖](../examples/qwen35/requirements.txt)，另准备与本机 PyTorch 构建一致的 Torchvision 0.26.0 及 Pillow。使用相同输入和处理器配置。CPU 文本回归可把下列循环的设备改为 `cpu` 并使用独立输出目录。

```bash
python examples/qwen35/verify_image.py "$MODEL" --processor "$PROCESSOR" --device cuda --output "$OUT/cuda"
for name in revision streams matrix; do
  python "examples/qwen35/verify_${name}.py" "$MODEL" --device cuda --output "$OUT/$name"
done
python examples/qwen35/check_evidence.py --flow "$OUT/revision/candidate"
```

每端生成 `vision.mlir`、`layout.mlir`、`extend.mlir`、`step.mlir` 与 `image.json`。可从 `vision_calls` 确认实际视觉块，从 `steps[].execution.frame` 对照行映射和位置，从 `steps[].checks` 查看每条请求的输入、特征误差、预测与完整状态核对。`prefix_lengths`、`prefix_decode`、`pixel_control` 分别记录完整前缀命中、恢复后续跑和像素反例。JSON 为观测摘要，不能单凭一份可编辑记录证明实际权重来源，数值结论需要复跑。

进一步阅读可沿 [Model IR 导读的固定版本](https://github.com/jiweibo/RSInfra/blob/822daa8f862581ad5216c481d2ec14544b98cd0e/docs/model-ir-guide.md) 理解原 `@extend`，再沿[算子专题的固定版本](https://github.com/jiweibo/RSInfra/blob/09ae6d396a5fec11bc0ff92e629cdf0e6d39ab42/docs/operator-ir.md) 检查一个外部实现如何进入绑定。图文新入口只使用这里明确列出的算子和能力。
