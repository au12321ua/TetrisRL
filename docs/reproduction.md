# 安装、训练和复现

[128 维与 256 维网络](../results/network-width/README.md)的训练轨迹和换题细测用 `python scripts/recompute_width.py` 复算。两条训练路线的起点与配置见[训练说明](../docs/width-training.md)。[数学预印本](../papers/occupancy-measures/README.md)的表 2 用 `python scripts/check_tetris_math.py --benchmarks` 复算。

[六高度加权评估和第 1326 轮模型](../results/p024/README.zh-CN.md)包含训练、复放样例及独立验收的边界。用 `python scripts/recompute_p024.py` 从分组数据复算 55 份快照的筛选，用 `python scripts/recompute_p024_controls.py` 单独核对四种线性策略。两项复算仅需 Python 和 NumPy。

[论文实验与命令](../results/paper/README.md)涵盖第 1500 轮常规续训 A、简单重启 B 和深度重启 C。运行 `python scripts/recompute_paper.py` 可单独复算这组比较。

以下命令从克隆后的仓库根目录运行。模型、配置和归档数据按仓库相对路径读取。只想核对结果时，先看[复算入口](../results/README.md)。[首版技术报告](technical-report.md)介绍基础训练，[险局训练](recovery-training.md)讲解续训方案的由来，[长局寿命估计](h20-lifetime.md)给出测量方法和算例。

## 先选运行环境

- **离线复算**需要 Python 和 NumPy。`python scripts/recompute.py` 输出早期基准成绩，`python scripts/recompute.py --json` 输出各个对照。只重算 10×20 的寿命和关口时，`python3 scripts/recompute_lifetime.py` 仅使用标准库。历史限长结果用 `python scripts/recompute_results.py`。
- **观战和快速评估**可以用 CPU。建议 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。`uv sync --locked` 在 Linux 和 Windows 默认安装体积较大的 CUDA 12.8 版 PyTorch。下面第一组按锁文件安装，第二组只装 CPU 版。选用第二组时，把此页后续命令中的 `uv run --locked` 换成 `uv run --no-sync`。

```bash
uv sync --locked
```

```bash
uv venv
uv pip install --torch-backend cpu --no-sources -e . pytest markdown jinja2
```

- **训练和归档协议重放**使用 Linux 和支持 C++17 的 `g++`。正式训练和网络重放需要 CUDA。原实验环境为 RTX 4090、Python 3.12.13、NumPy 2.5.4 和 PyTorch 2.11.0+cu128。CPU 观战与归档的 `graph_fp32` 前向计算路径不同。不同设备、库版本或舍入差异可能改变接近同分的落子，随后整局轨迹也会改变。

```bash
uv run --locked python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --locked pytest -q
```

## 观看、录制和快速对局

```bash
uv run --locked scripts/play.py --policy both --seed 900100
uv run --locked scripts/play.py --policy both --height 10 --seed 900100 --max-pieces 56 --gif out/demo.gif
uv run --locked scripts/play.py --policy p020-s101-r1500-avg --height 20
uv run --locked scripts/play.py --policy p013-s101-r1200-avg --height 20
uv run --locked scripts/evaluate.py --policy both --preset quick --output out/quick.json
```

观战和 `quick` 里的 `both` 会选择[模型索引](../models/index.json)中的推荐项与 tetr-ai 同场。v0.5.0 继续默认使用第 1500 轮深度重启模型 C。自己的平均快照用 `--checkpoint out/base/run.snapshots/average-001200.pt` 代替 `--policy both`。按空格暂停，R 重开，Esc 退出。

## 训练、分叉和断点恢复

**先试一遍 CPU 小配置。** 第一条跑两轮基础训练。后面三条另起一条微型训练轨迹，从第 1 轮完整断点分叉，使用随仓险局起点训练第 2 轮，再从新断点恢复到第 3 轮。这个例子检验程序能否工作，产生的模型没有评估意义。

```bash
uv run --locked scripts/train.py --smoke --output-dir out/smoke
uv run --locked scripts/train.py --config configs/p020-smoke-parent.json --output-dir out/tiny-parent
uv run --locked scripts/train.py --fork-from out/tiny-parent/run.checkpoints --output-dir out/tiny-child --rounds 2
uv run --locked scripts/train.py --resume out/tiny-child/run.checkpoints --rounds 3
```

**正式训练**从随机初始化开始，先按[六高度配置](../configs/p013.json)自玩 1200 轮，再按[险局配置](../configs/p020.json)续训 300 轮。原实验分别用时约 7 小时 42 分钟和 2 小时 57 分钟。请为大容量回放和完整断点预留空间，原始父断点约 6.1 GiB。

```bash
uv run --locked scripts/train.py --config configs/p013.json --output-dir out/base
uv run --locked scripts/train.py --fork-from out/base/run.checkpoints --output-dir out/recovery
```

- `--fork-from` 读取普通多高度训练的完整断点，继承在线、目标和平均参数、Adam 状态、回放以及普通自玩状态。另选新输出目录，默认从父轮再做 300 轮。第 1200 轮之后按父配置切换到学习率 0.000015 和批量 2040。`--rounds` 指累计轮数。
- `--resume out/recovery/run.checkpoints` 继续中断的险局训练，保持原目录、起点文件和环境不变。若基础训练中断，则用 `--resume out/base/run.checkpoints` 恢复。`run.json` 记录训练过程，`run.snapshots/average-001500.pt` 是推理用的参数平均快照。
- 分叉默认从独立采集的 [starts.npz](../results/training/starts.npz) 抽取起点并核对摘要。可在分叉时用 `--gate-starts` 指定同格式文件，`--gate-slots` 和 `--gate-cap` 调整槽数与段长上限。自己的训练即便配置相同，也可能和归档权重在字节上不同。

**可选的起点重建**需要第 1200 轮发行权重。下列操作重新采集 16 组完整空盘段，再依次生成训练盘面。保留既有训练库时，请把重建结果写到新目录。

```bash
uv run --locked scripts/evaluate_lifetime.py --protocol results/training/collection-protocol.json --phase collect --output out/collection
uv run --locked scripts/build_starts.py --collection out/collection --model models/p013-s101-r1200-avg.pt --output out/rebuilt/starts.npz
```

## 按冻结协议核对模型

评估按协议中的 SHA-256 查找模型，即使推荐项改变，也会选择对应权重。第 1200 和 1500 轮可直接重放。第 1300、1400 轮和同轮常规续训对照只提供指纹和结果。若持有未随仓分发的原始快照，可用 `--model` 指定文件。摘要不匹配时程序会拒绝运行。

### 10×10 无上限对局

```bash
uv run --locked scripts/evaluate_complete.py --round 1200 --verify-prefix
uv run --locked scripts/evaluate_complete.py --round 1500 --verify-prefix
uv run --locked scripts/evaluate_complete.py --round 1500 --output out/h10-r1500
```

前两条分别核对两版模型 128 局各自的前 64 步，第三条一直运行到每局都自然出局。每 16,384 步保存一次累计行数、棋盘和发块状态，中断后用相同命令继续。`report.json` 中的 `episodes` 可按种子与[逐局数据](../results/h10-complete/episodes.csv)核对。切换快照时更换 `--round` 和输出目录。

### 10×20 长局采样

```bash
uv run --locked scripts/evaluate_lifetime.py --protocol results/h20-lifetime/protocol.json --output out/h20-r1200-check --smoke
uv run --locked scripts/evaluate_lifetime.py --protocol results/h20-lifetime/r1500.json --output out/h20-r1500-check --smoke
uv run --locked scripts/evaluate_lifetime.py --protocol results/h20-lifetime/r1500.json --output out/h20-r1500
```

前两条只重放各自第 0 组和首套续玩。第三条执行第 1500 轮的完整协议，耗时较长。不同协议和短查需要使用不同目录。下表是短查的预期结果，各关都收取 64 次成功。

| 轮次 | 协议 | 采集块数 | 遇险次数 | 10 / 12 / 14 / 16 / 18 / 出局的尝试次数 |
|---|---|---:|---:|---|
| 1200 | [protocol.json](../results/h20-lifetime/protocol.json) | 382,775 | 22 | 922 / 701 / 432 / 205 / 237 / 145 |
| 1500 | [r1500.json](../results/h20-lifetime/r1500.json) | 415,910 | 51 | 1041 / 596 / 448 / 547 / 771 / 226 |

运行时在输出目录保存采集库和逐组续玩记录。中断后原命令可复用已完成的部分。`--phase report` 只汇总现有记录。第 1200 轮协议有累计 4 小时预算，达到预算后未完成则报告样本不足。后三轮用固定组数和每关尝试上限。`metadata.json` 中的 tetr-ai 独立验证使用原实验专用随机流，仓内可从计数复算。

### 固定入口和换手

```bash
uv run --locked scripts/verify_recovery.py --arm tetrai --entries 20
uv run --locked scripts/verify_recovery.py --arm p013_to_14 --entries 20
uv run --locked scripts/verify_recovery.py --arm mixed1500 --entries 20
```

三条命令各重放前 20 个入口的 200 次续玩。省略 `--entries` 将核对该组全部 30,000 次续玩。换手实验中原模型达到均高 14 后由 tetr-ai 接管。[数据字典](../results/recovery/README.md)给出各组命名、祖先编号和换手时刻。

## 首发预设和报告插图

```bash
uv run --locked scripts/evaluate.py --policy both --preset h10 --device cuda --output out/h10.json
uv run --locked scripts/evaluate.py --policy both --preset h20 --device cuda --output out/h20.json
uv run --locked scripts/evaluate.py --policy both --preset h20-long --device cuda --output out/h20-long.json
uv run --locked scripts/plot_lifetime.py --output out/lifetime.png
```

历史三个预设中的 `both` 固定比较第 1200 轮与 tetr-ai，上限依次为 30 万、10 万、3000 万块。评估脚本使用标准 FP32，历史高 20 长局曾使用 `graph_fp32`。两者共享规则、种子和上限。完整对局与分段测量请用前面的专用入口。

重绘[主图](media/lifetime.png)只读取公开计数，使用 Pillow 与 Noto Sans CJK 字体。默认字体目录为 `/usr/share/fonts/opentype/noto`，可用 `--fonts` 改为含 `NotoSansCJK-Regular.ttc` 与 `NotoSansCJK-Bold.ttc` 的目录。
