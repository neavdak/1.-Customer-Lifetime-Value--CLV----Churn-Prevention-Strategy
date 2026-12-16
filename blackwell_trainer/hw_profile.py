"""Hardware profiling and Blackwell (sm_120) precision/runtime configuration."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "outputs" / "blackwell_training"


def configure_blackwell_runtime() -> Dict[str, Any]:
    """Configure PyTorch for NVIDIA RTX PRO 4000 Blackwell (24 GB VRAM, sm_120) or CPU fallback."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    info: Dict[str, Any] = {
        "os": platform.system(),
        "cpu_cores": os.cpu_count() or 1,
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "device": "cpu",
        "device_name": platform.processor() or "CPU",
        "compute_capability": None,
        "vram_total_gb": 0.0,
        "precision": "float32",
        "tf32_enabled": False,
        "recommended_workers": max(2, min(8, (os.cpu_count() or 4) // 3)),
    }

    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = str(torch.__version__)
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cc = f"{props.major}.{props.minor}"
            vram_gb = round(props.total_memory / (1024.0 ** 3), 2)

            # Unlock Blackwell 5th-gen Tensor Cores (TF32 + bfloat16)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")

            bf16_ok = bool(torch.cuda.is_bf16_supported())
            info.update(
                {
                    "cuda_available": True,
                    "cuda_version": getattr(torch.version, "cuda", None),
                    "device": "cuda",
                    "device_name": props.name,
                    "compute_capability": cc,
                    "sm_count": props.multi_processor_count,
                    "vram_total_gb": vram_gb,
                    "precision": "bfloat16" if bf16_ok else "float16",
                    "tf32_enabled": True,
                }
            )
        else:
            torch.set_num_threads(max(1, min(os.cpu_count() or 4, 24)))
    except Exception as exc:
        info["error"] = str(exc)

    return info
