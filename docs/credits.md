# 致谢与来源

## 项目贡献者

- [au12321ua](https://github.com/au12321ua) 负责项目设计、实验方案和模型发布。
- [OpenAI Codex](https://github.com/openai/codex) 作为 AI 编程助手，参与了长局评估与险局训练代码的整理、测试、数据复算和中英文文档编写。

## MISAKAMM 的 tetr-ai V2.0

感谢 MISAKAMM（御坂美琴）公开 tetr-ai 的策略、评分和评估细节。TetrisRL 使用的上游版本为 V2.0，提交 `b336d5dc36f957d0e20613bcc286cd8efc21f906`。版权与许可文本见[第三方版权声明](../THIRD_PARTY_NOTICES.md)。[上游版本](https://github.com/misakamm/tetr-ai/tree/b336d5dc36f957d0e20613bcc286cd8efc21f906) · [上游说明](https://raw.githubusercontent.com/misakamm/tetr-ai/b336d5dc36f957d0e20613bcc286cd8efc21f906/README.md)

P-011 移植了上游 `LookaheadMode::None` 的单块固定评分。它保留原 V2.0 的整数权重、井深分段、底部轮廓匹配分数和同分顺序，并按字母映射上游 `IJLOSTZ` 与本项目 `IOTSZJL` 的方块编号。形状适配分采用原代码对六种非 I 块求和的行为。逐格 Python 实现和原生 C++ 实现均使用本项目的候选与结算，原生对局与模型共用 NumPy iid 发块协议。tetr-ai 在本项目中优先选择自然终局以外的落点。所有候选均为终局时，本项目继续用相同的整数评分与同分键选最优，保留这一步的实际消行。[逐格实现](../tetrisrl/baselines/tetrai.py) · [原生实现](../tetrisrl/native/cpp/tetrai.cpp)

上游规则锁定后先判越界，再消行，发块用其 PCG 实现。本项目的 `project_rules_v2` 先消行再判越界，允许靠消行把露出顶线的格子救回。首发限长评估与固定险局实验在同组内共用发块序列。新版首页采用的 tetr-ai 完整对局独立采集。上游自报数据对应自己的规则和种子。[上游规则与 RNG](https://raw.githubusercontent.com/misakamm/tetr-ai/b336d5dc36f957d0e20613bcc286cd8efc21f906/README.md) · [本项目评估协议](../results/README.md)

tetr-ai 对主路线有三项直接贡献。

- **基线。** 固定评分策略是高 10 和高 20 的主要对手。上游亦将行转换、列转换和洞数的传统特征归功于 Pierre Dellacherie。[上游特征说明](https://raw.githubusercontent.com/misakamm/tetr-ai/b336d5dc36f957d0e20613bcc286cd8efc21f906/README.md)
- **训练目标的候选筛选。** 每个非终局训练盘面分别按七种可能来块排序，保留各自前八个候选，后续目标值由冻结网络与引擎消行计算。部署时神经网络评估当前块的全部顶部直落候选。[目标实现](../tetrisrl/learning/fvi/targets.py)
- **模型输入。** 十项几何量中的行／列转换、洞数、加权边洞、最高洞所在列的最大高度、表面井分数和形状适配源自或沿用这套评分。边洞合并为单一加权量。洞覆盖总量、含洞行数、顶部危险度沿用本项目早期特征。十项量经缩放后投影到价值 token，由网络学习组合方式。[特征实现](../tetrisrl/learning/fvi/geometry_features.py)

## 算法与研究背景

- 价值模型用 Fitted Value Iteration 的一步 Bellman 回代，将当前策略自玩数据用于拟合后决策状态的价值。Scherrer 等的近似修正策略迭代和 Gabillon 等的分类式策略改进提供俄罗斯方块上策略学习与价值拟合的研究背景。TetrisRL 的回放方式和训练目标见[首版技术报告](technical-report.md)。[Scherrer 等，JMLR 2015](https://www.jmlr.org/papers/v16/scherrer15a.html) · [Gabillon 等，NeurIPS 2013](https://papers.neurips.cc/paper_files/paper/2013/hash/7504adad8bb96320eb3afdd4df6e1f60-Abstract.html)
- CNN 后的多头自注意力与正弦位置编码采用 Transformer 的通用做法。这里的二维位置、价值 token、棋盘几何条件输入和价值读出由项目实现。训练使用 PyTorch 的 Adam，值域重定采用 Pop-Art 中保持未归一化输出的重参数化方法。[Vaswani 等](https://arxiv.org/abs/1706.03762) · [Kingma 与 Ba](https://arxiv.org/abs/1412.6980) · [van Hasselt 等](https://arxiv.org/abs/1602.07714)
- Şimşek 等对俄罗斯方块决策结构的研究，以及 Demaine 等对广义离线俄罗斯方块复杂度的研究，属于项目的背景阅读。本文的棋力结论来自固定尺寸、iid 发块和本项目规则下的对局。[Şimşek 等，ICML 2016](https://proceedings.mlr.press/v48/simsek16.html) · [Demaine 等，COCOON 2003](https://erikdemaine.org/papers/Tetris_COCOON2003/)
