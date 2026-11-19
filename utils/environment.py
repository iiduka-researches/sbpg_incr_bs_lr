from __future__ import annotations

import platform
from typing import Any

import torch


def runtime_environment(
    cuda_device: int = 0,
    *,
    deterministic: bool | None = None,
) -> dict[str, Any]:
    visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_name = None
    used_gpu_count = 0
    if 0 <= cuda_device < visible_gpu_count:
        gpu_name = torch.cuda.get_device_name(cuda_device)
        used_gpu_count = 1

    return {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": gpu_name,
        "visible_gpu_count": visible_gpu_count,
        "used_gpu_count": used_gpu_count,
        "deterministic": deterministic,
    }
