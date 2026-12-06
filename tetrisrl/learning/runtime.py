"""各训练路线共用的设备选择、精度和同步设置。"""

from __future__ import annotations

import torch


def configure_precision():
    """FP32 且固定 cuDNN 算法；减少不同后端的数值/动作排序差异。"""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device="auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = torch.device(device)
    if selected.type not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable to this process")
    return selected


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
