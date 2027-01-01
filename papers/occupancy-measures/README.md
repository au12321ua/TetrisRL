# Occupancy Measures and Undiscounted Values in Tetris: A Self-Contained Guide

Xingyao Huang · [English preprint v0.4.2](https://doi.org/10.5281/zenodo.25839722) · 31 December 2026 · Not peer reviewed

The [Chinese introduction](../../docs/occupancy-measures.md) follows a short game through three calculations. Appendix D of the English paper gives seven small-board benchmarks. Zenodo hosts the PDF only. The ZIP mentioned in D.4 was not uploaded. This repository contains the numerical checks adapted to the public `tetrisrl` package and the [reference values](benchmarks.json).

## Reproduce Table 2

From the repository root with Python 3.12 and assertions enabled, run the following in a fresh environment. The script needs NumPy and Gymnasium. It uses no training checkpoints or GPU.

```sh
python -m pip install numpy==2.5.4 gymnasium==1.4.0 pytest==9.2.0
python scripts/check_tetris_math.py --benchmarks > reproduced.json
python -c "import json; assert json.load(open('reproduced.json')) == json.load(open('papers/occupancy-measures/benchmarks.json'))"
python -m pytest -q tests/test_tetris_math*.py
```

Each graph enumerates live boards and includes losing actions. The two objectives, expected lines and number of pieces, are optimized independently. The tests check individual transitions against a cell-by-cell implementation. They also check the repeating 8×4 example in Appendix A.4. These numerical checks address particular claims in the paper.

| Board | Settlement | Optimal expected lines | Optimal expected pieces |
|---|---|---:|---:|
| 5×1 | post | 1933/16806 | 9835/8403 |
| 5×2 | pre0 | 0.394805 | 2.899118 |
| 5×2 | post0 | 1.197475 | 3.832722 |
| 5×2 | post | 1.449757 | 3.832722 |
| 5×3 | pre0 | 2.097800 | 5.812770 |
| 5×3 | post0 | 3.899429 | 7.985162 |
| 5×3 | post | 4.078171 | 7.985162 |

With `pre0`, overflow is checked before clearing. With `post0` and `post`, the check follows clearing. Only `post` counts lines on the losing move. It corresponds to the main project rule. For the rational row use `exact_lines` and `exact_time`. For each other row divide `lines_int` and `time_int` by `integer_scale`. The common absolute error bound before rounding is `error_fraction` in that row. See Proposition D.1 for its derivation.

The paper describes the contributions of OpenAI Codex and Anthropic Claude to drafting, review and numerical verification. [Software license](../../LICENSE) · [Cite the preprint](../README.md)
