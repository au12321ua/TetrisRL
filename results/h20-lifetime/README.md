# 10×20 长局计数

在仓库根目录运行 `python3 scripts/recompute_lifetime.py` 即可用 Python 标准库复算四份模型和 tetr-ai 的平均寿命、各关概率及区间。[寿命估计方法](../../docs/h20-lifetime.md)用第 1500 轮第 0 组的计数演示如何从分段采样推算整局寿命。[复现指南](../../docs/reproduction.md)给出短查和完整执行命令。

| 文件 | 唯一键 | 内容 |
|---|---|---|
| [groups.csv](groups.csv) | `policy,group` | 共 384 行，各策略内部以独立组采集。`roots` 为空盘段数，`pieces` 为该组正常采集的落子数，`entries` 为遇险次数，`root_deaths` 为直接出局数，`root_families` 为贡献入口的空盘段数。 |
| [stages.csv](stages.csv) | `policy,group,repeat,stage` | 8,064 条逐关计数。`attempts` 为按编号收齐 `successes` 时的尝试数，`started_attempts` 和 `pieces` 包含并行预先执行的工作。`accepted_pieces` 只计截止编号以内的落子。`root_families` 为成功样本涉及的祖先数。 |
| [tetr-ai-direct.csv](tetr-ai-direct.csv) | `seed` | 每局的落子数、消行和结束方式。250 局均在首档 100 亿块上限前自然结束，种子 219540000～219540249。 |

关卡编号从 0 开始，依次为均高 10、12、14、16、18 和出局。回落线始终为 8。每关的 `family_size_squares` 是各祖先成功次数的平方和，有效家族数为 `successes² / family_size_squares`。同一祖先的后代相关。同组内的多套续玩共享入口，区间计算以独立来源组为单位。

| `policy` | 采集和分裂协议 | 随机流与来源 |
|---|---|---|
| `network` | [第 1200 轮](protocol.json) | 224 组。采集与续玩种子为 219190220、219190221。随机流键含策略，配置摘要按排序后的 JSON 计算。 |
| `r1300`、`r1400`、`r1500` | [1300](r1300.json) · [1400](r1400.json) · [1500](r1500.json) | 各 32 组。共用 `p020-four-snapshots-h20-v1`，种子 220350000、220350001。三轮之间按组配对，对原模型和直接长测采用独立样本比较。 |
| `tetr-ai` | [验证样本与直接长测元数据](metadata.json) | 独立验证取原编号 32～95 共 64 组，使用历史专用随机流。`tetr-ai_direct` 对应直接长测。 |

四份网络每组 128 个空盘段，四套续玩，每关收齐 64 次成功。tetr-ai 每组 256 个空盘段，一套续玩，每关 300 次成功。分裂估计与直接均值的比值为 0.980（95% 区间 0.802～1.199）。直接评估的标准误按独立对局计算。历史的 3000 万块生存比例来自[首发记录](../episodes.csv)。

[早期探索](pilot/)单独保存两份协议和对应的两个计数表，字段与上表相同。每轮 8 组、每组两套续玩。执行 `python3 scripts/recompute_lifetime.py --pilot` 只复算这批探索样本。
