# TetrisRL 模型库 · Model library

All seven files are parameter averages for inference. The default demonstration uses the deep restart model. The two wider networks are the selected checkpoints from one training seed and a paired development screen. See [training settings](../docs/width-training.md) and [measurements](../results/network-width/README.md) for the distinction between screening scores and lifetime estimates.

七份模型均随仓库提供，训练种子为 101。每个文件包含网络规格和平均权重，可直接用于推理。第 1500 轮的深度重启版仍是默认演示。128 和 256 维模型各自从头训练，轮次只在对应训练过程中有意义。

| 用途 · Model | 维度 | 参数量 | 平均快照 · Download | 训练配置 | 结果 |
|---|---:|---:|---|---|---|
| 宽网络 · Twelve-slot recovery | 256 | 1,137,521 | [第 1104 轮](p030-s101-r1104-avg.pt) | [普通段](../configs/p030.json) · [专项段](../configs/wide-mixed.json) | [换题比较](../results/network-width/README.md) |
| 宽网络 · Twelve-slot recovery | 128 | 292,849 | [第 1200 轮](p029-s101-r1200-avg.pt) | [普通段](../configs/p029.json) · [专项段](../configs/wide-mixed.json) | [换题比较](../results/network-width/README.md) |
| 消行机会 · Clear opportunities | 64 | 79,409 | [第 1326 轮](p024-s101-r1326-avg.pt) | [普通段](../configs/p024.json) · [专项段](../configs/p024-mixed.json) | [六高度筛选](../results/p024/README.zh-CN.md) |
| 默认演示 · Deep restarts | 64 | 79,345 | [第 1500 轮](p020-s101-r1500-avg.pt) | [深度重启](../configs/p020.json) | [论文 C 组](../results/paper/README.md) |
| 险局对照 · Simple restarts | 64 | 79,345 | [第 1500 轮](p025-s101-r1500-avg.pt) | [简单重启](../configs/simple.json) | [论文 B 组](../results/paper/README.md) |
| 险局对照 · Ordinary continuation | 64 | 79,345 | [第 1500 轮](p013-s101-r1500-avg.pt) | [普通续训](../configs/ordinary.json) | [论文 A 组](../results/paper/README.md) |
| 三组共同起点 · Base network | 64 | 79,345 | [第 1200 轮](p013-s101-r1200-avg.pt) | [基础训练](../configs/p013.json) | [首版报告](../docs/technical-report.md) |

## v0.5.0 下载 · Downloads

[256D · 1104](https://github.com/au12321ua/TetrisRL/releases/download/v0.5.0/p030-s101-r1104-avg.pt) · [128D · 1200](https://github.com/au12321ua/TetrisRL/releases/download/v0.5.0/p029-s101-r1200-avg.pt) · [复算包 · Evaluation data and script](https://github.com/au12321ua/TetrisRL/releases/download/v0.5.0/network-width-results-v0.5.0.zip) · [SHA256SUMS](https://github.com/au12321ua/TetrisRL/releases/download/v0.5.0/SHA256SUMS)

在同一目录下载上述四个文件后，可运行 `sha256sum -c SHA256SUMS` 核对附件。The release weights are identical to the files in this repository.

## 运行 · Run

在仓库根目录按[安装说明](../docs/reproduction.md)准备环境。把文件名去掉 `.pt` 后作为 `--policy` 的值。也可以用 `--checkpoint` 指定本地文件。两种方法只选一种。下例都使用 CPU。

```bash
uv run --locked scripts/play.py --policy p030-s101-r1104-avg --height 20 --seed 900100
uv run --locked scripts/play.py --policy p029-s101-r1200-avg --height 20 --seed 900100
uv run --locked scripts/play.py --checkpoint models/p020-s101-r1500-avg.pt --height 20 --seed 900100
```

模型从宽 10 的可见棋盘和当前块选取顶部直落位置。训练和比较均采用独立等概率发块、无预览、无暂存、先消行再判顶的规则。训练高度为 7、8、10、12、16 和 20。命令中的种子用于演示。训练加载还需要优化器、回放和各自玩环境等完整状态。

[机器可读索引](index.json)包含文件大小、SHA-256、结构和协议路径。通过 `--policy` 读取模型时会自动校验权重。原始代码和随仓模型的许可见 [LICENSE](../LICENSE)，移植内容见 [第三方声明](../THIRD_PARTY_NOTICES.md)。
