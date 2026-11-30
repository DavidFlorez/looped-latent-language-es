"""GPU guard verifying NVIDIA Blackwell architecture with >= 32 GB VRAM (unless explicitly overridden)."""

from __future__ import annotations

import torch


def verify_blackwell_gpu(
    min_vram_gb: float = 32.0,
    allow_non_blackwell: bool = False,
) -> tuple[str, float]:
    """Print GPU name and memory; stop if not Blackwell with >= min_vram_gb unless overridden."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Must run on a Google Colab GPU runtime.")

    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = props.total_memory / (1024 ** 3)
    print(f"[GPU] Name: {gpu_name} | VRAM: {vram_gb:.2f} GB | Compute Capability: sm_{props.major}{props.minor}")

    is_blackwell = (
        ("blackwell" in gpu_name.lower())
        or ("rtx pro 6000" in gpu_name.lower())
        or ("rtx 5090" in gpu_name.lower())
        or (props.major >= 10)
        or (props.major == 12)
    )
    if not is_blackwell or vram_gb < min_vram_gb:
        msg = (
            f"GPU '{gpu_name}' (sm_{props.major}{props.minor}, {vram_gb:.2f} GB VRAM) "
            f"does not meet Blackwell >= {min_vram_gb:.1f} GB requirement."
        )
        if not allow_non_blackwell:
            raise RuntimeError(msg + " Stopping.")
        print(f"[GPU WARNING] {msg} Proceeding due to --allow-non-blackwell override.")
    return gpu_name, vram_gb


if __name__ == "__main__":
    verify_blackwell_gpu()
