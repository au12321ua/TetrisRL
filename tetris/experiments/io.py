"""报告的原子写入。"""

from __future__ import annotations

import json
from pathlib import Path


def write_json(path, document):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=1, ensure_ascii=False))
    temporary.replace(path)
