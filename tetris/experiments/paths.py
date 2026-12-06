"""本项目源码与本地产物的默认位置。"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
