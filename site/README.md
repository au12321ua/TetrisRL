# TetrisRL project site · 双语基准网站

Build the static site and serve it locally from the repository root with Python 3.12 and uv. The isolated environment needs no GPU or model inference.

在仓库根目录执行以下命令。独立构建环境使用 Python 3.12 和 uv，无需显卡或 PyTorch。

```bash
uv run --isolated --locked --only-group site python scripts/build_site.py
python3 -m http.server 8642 --bind 127.0.0.1 --directory out/pages
```

- [Overview](http://127.0.0.1:8642/TetrisRL/) · [中文首页](http://127.0.0.1:8642/TetrisRL/zh/)
- [IID Tetris AI benchmark](http://127.0.0.1:8642/TetrisRL/benchmark/) · [中文基准测试](http://127.0.0.1:8642/TetrisRL/zh/benchmark/)

The [builder](../scripts/build_site.py) uses the same [recomputation](../scripts/recompute.py) as the CLI. It writes HTML, assets, verified weights, `results.json` and `sitemap.xml` to `out/pages/TetrisRL/`. The homepage leads with the round 1500 long-game estimate, followed by the paired screening ratios for round 1326 relative to that same model at six heights. The board selector and the replay controls use JavaScript. The initial board, the chart and both essays are readable without scripts. The [screening script](../scripts/recompute_p024.py) also rebuilds the six-height screen for the chart and the `p024` section of `results.json`. The networks share a single training seed.

[两张棋盘](boards.json)每行用一个整数保存，最低位对应最左列。构建时用游戏引擎检查七个块种的所有直落位置。T 固定展示朝向 3、从零起第 6 列，其他方块优先展示能消行并存活的落点。示例不调用模型。站点从 [加权加压法](../docs/weighted-pressure.md) 和 [消行机会](../docs/clear-opportunities.md) 直接构建中文文章。

[回放数据](moves.json)保存了两份发布权重在 CPU 上选出的 17 对落点，每个落点用朝向编号和列号表示。构建时从[归档入口](../results/recovery/README.md#开头那块-j)还原相同盘面和发块，调用引擎逐步结算。[测试](../tests/test_site.py)用两份模型重新选步，比对每一个落点。

## Publishing

The [workflow](../.github/workflows/pages.yml) builds the site on pushes to `master`. It deploys only from `master` and never enables Pages itself. For the first deployment, set the Pages source to **GitHub Actions** and run **Project website** on `master`. The project URL in the builder is `https://au12321ua.github.io/TetrisRL/`. Update it and the repository URL if publishing a fork.
