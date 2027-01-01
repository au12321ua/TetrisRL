# TetrisRL project site · 研究网站

Build the static site and serve it locally from the repository root with Python 3.12 and uv. The isolated environment needs no GPU or model inference.

在仓库根目录执行以下命令。独立构建环境使用 Python 3.12 和 uv，无需显卡或 PyTorch。

```bash
uv run --isolated --locked --only-group site python scripts/build_site.py
python3 -m http.server 8642 --bind 127.0.0.1 --directory out/pages
```

- [Overview](http://127.0.0.1:8642/TetrisRL/) · [中文首页](http://127.0.0.1:8642/TetrisRL/zh/)
- [IID Tetris AI benchmark](http://127.0.0.1:8642/TetrisRL/benchmark/) · [中文基准测试](http://127.0.0.1:8642/TetrisRL/zh/benchmark/)

The [builder](../scripts/build_site.py) writes static pages, verified weights, `results.json` and `sitemap.xml` under `out/pages/TetrisRL/`. Both languages have [research](http://127.0.0.1:8642/TetrisRL/research/), [models](http://127.0.0.1:8642/TetrisRL/models/), benchmarks and [papers](http://127.0.0.1:8642/TetrisRL/papers/). Seven Chinese essays share their Markdown sources with GitHub. Add titles and abstracts in [articles.json](articles.json). Keep published slugs stable. The first three entries appear on the home page.

[提前加入险局训练](../docs/checkpoint-selection.md)一文先用[早期对照图](../docs/media/early-training.svg)比较 64 维和 128 维在第 300 轮前后的变化，数据来自[早期曲线表](../results/network-width/early-training.csv)。文末与首页共用 [256 维粗测图](curve.html)。[宽度复算](../scripts/recompute_width.py)提供 49 个主曲线测点，另外提供 128 维轨迹和六份换题细测数据。入选点按换题结果标记，曲线纵坐标始终来自粗测。读者可以切换局部放大、移动指针或用滑块方向键逐点查看。关闭脚本后仍有全程图、[逐轮表格](http://127.0.0.1:8642/TetrisRL/zh/benchmark/#trajectory)和全部正文。文章中的 `<!-- training-figure -->` 标记用于插入数据图，装饰性封面独立于测量结果。

[早期长局](../scripts/recompute.py)和[消行机会模型](../scripts/recompute_p024.py)的复算仍保留在构建流程中。原有 `#boards`、`#replay` 和 `#height-comparison` 入口指向首页折叠的早期实验区。

[两张棋盘](boards.json)每行用一个整数保存，最低位对应最左列。构建时用游戏引擎检查七个块种的所有直落位置。T 固定展示朝向 3、从零起第 6 列，其他方块优先展示能消行并存活的落点。示例不调用模型。站点从 [加权加压法](../docs/weighted-pressure.md) 和 [消行机会](../docs/clear-opportunities.md) 直接构建中文文章。

[回放数据](moves.json)保存了两份发布权重在 CPU 上选出的 17 对落点，每个落点用朝向编号和列号表示。构建时从[归档入口](../results/recovery/README.md#开头那块-j)还原相同盘面和发块，调用引擎逐步结算。[测试](../tests/test_site.py)用两份模型重新选步，比对每一个落点。

## Publishing

The [workflow](../.github/workflows/pages.yml) builds the site on pushes to `master`. It deploys only from `master` and never enables Pages itself. For the first deployment, set the Pages source to **GitHub Actions** and run **Project website** on `master`. The project URL in the builder is `https://au12321ua.github.io/TetrisRL/`. Update it and the repository URL if publishing a fork.
