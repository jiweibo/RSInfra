# 用两张图检查 BLIP 的视觉记忆

在仓库根目录运行下面三行。需要 Python 3.9+，只用标准库。打开最后打印出的 `blip.html`，不需要安装模型、下载权重或启动服务。

```bash
mkdir -p build
out=$(mktemp -d "$PWD/build/blip-XXXXXXXX")
python3 -I -S examples/blip/replay.py --output "$out/blip.html" --ir-dir "$out/ir"
```

这是一次真实 CPU 验证的记录。原输入由 [Pillow 画图函数](verify_blip.py)生成，页面用 SVG 重绘。提示为 `a picture of`，红圆 A 的续写是 `a red circle`，蓝方块 B 的续写是 `a blue square`。图像各编码一次，R 继承 A 的图像和 4 行提示，独立推进。

## 试着核对三个问题

1. **同一句提示，图像何时改变了读出？** 选 `#00 提示`，分别点 A 和 B，展开「对照张量摘要」。两段首个预测都是 `a`，但视觉记忆、跨注意力输出和 logits 的摘要已经不同。比较时注意每图有 577 行记忆，语言历史各只有 4 行。
2. **B 的 `blue` 何时可以用于下一步？** 在 `#01 丢弃 B` 看 B 的历史和版本。计算已返回 `blue`，可见状态仍为 4/v1。切到 `#02 重试 B`，点 B，确认再次输入 `a` 后才到 5/v2。两次 `blue` 的 logits 相同，批内图像区间却从 `[0,577)` 移到 `[1154,1731)`。
3. **A 退出后，谁还在读图？** `#03 结束 A` 后切到 `#04`，点 R。R 的语言状态独立到达 7，视觉记忆仍来自 A。选第 7 层并展开「当前层的 MLIR」，从 `memory.layers[7].project` 追到 `decoder.layers[7].cross_attention`。`%d7` 只暂存语言 K/V。展开拒绝对照，最后一项显示所有读者退出后已不能再读。

用左右方向键换步，Tab 在控件间移动。点「查看完整 MLIR」切换阶段，Esc 返回。`$out/ir` 中有 `import.mlir`、`bound.mlir`、`engine.mlir`、`state.mlir`，与页面中可复制的全文一致。浏览器内可用 [test-viewer.js](test-viewer.js) 遍历所有请求和层。

## 自己复验

- `python3 -I -S examples/blip/test_replay.py` 验证离线记录与篡改反例。[replay.py](replay.py) 固定读取同一场景，拒绝混入其他模型、程序、请求路线或发布决定。页面不能独立证明来自外部的记录可信。
- [RFC 0034 第七节](../../docs/blip-memory.md#7-从干净源码复现)给出 `rsi-opt` 构建、无权重执行、真实快照下载与数值对照命令。`uv run --no-project --python 3.12 examples/blip/verify_blip.py "$BLIP" --output "$out/real"` 使用本地快照。`python3 -I -S examples/blip/replay.py --archive "$out/real" --output "$out/local.html"` 打开同版本本地记录。所有输出使用新路径。
- [模型声明](blip_family.py)生成 MLIR，[运行时](blip_runtime.py)管理许可和提交，[Torch 原语](blip_ops.py)执行张量计算，[独立参考](verify_blip.py)逐步核对视觉与语言状态。仅支持该快照的单图 CPU FP32 路径。其他模型与计划调试见[统一规范](../../docs/ir-specification.md)和 [Qwen3.5 离线示例](../ir-debug/README.md)。
