"""记录实际源码、Git 状态和依赖版本。"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
from tetrisrl.experiments.paths import ROOT


def provenance() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, check=True,
                                  capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    digest = hashlib.sha256()
    paths = [*(ROOT / "tetrisrl").rglob("*.py"), *(ROOT / "tetrisrl").rglob("*.cpp"),
             *(ROOT / "tetrisrl").rglob("*.hpp"),
             *(ROOT / "scripts").rglob("*.py"),
             ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for path in sorted(path for path in paths if path.is_file()):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    git_root = git("rev-parse", "--show-toplevel")
    repo = git_root is not None and Path(git_root).resolve() == ROOT
    status = git("status", "--porcelain") if repo else None
    return {
        "git_revision": git("rev-parse", "HEAD") if repo else None,
        "git_dirty": bool(status) if status is not None else None,
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "gymnasium": version("gymnasium"),
    }
