import psutil
import torch

VRAM_LIMIT_GB = 2
RAM_LIMIT_GB = 8
# ponytail: fixed headroom for the CUDA context and library kernels, which live outside the
# caching allocator. Measured ~0.1 GB on the GTX 1650 (nvidia-smi before/after init);
# re-measure on another card.
CUDA_CONTEXT_GB = 0.25
GB = 1024**3


def cap_vram(device=0):
    """Call first in every entry point. Caps the caching allocator so that allocator plus
    CUDA context stay within VRAM_LIMIT_GB; going over raises OutOfMemoryError.
    Covers this process only, not child processes."""
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = (VRAM_LIMIT_GB - CUDA_CONTEXT_GB) * GB / total
    torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), device)


def peak_memory():
    """Peak VRAM (allocator-reserved plus context headroom) and peak RAM of this process,
    in GB; raises if RAM went past RAM_LIMIT_GB."""
    mem = psutil.Process().memory_info()
    ram = getattr(mem, "peak_wset", mem.rss) / GB  # peak_wset exists only on Windows
    vram = torch.cuda.max_memory_reserved() / GB + CUDA_CONTEXT_GB if torch.cuda.is_available() else 0.0
    if ram > RAM_LIMIT_GB:
        raise MemoryError(f"peak RAM {ram:.2f} GB > {RAM_LIMIT_GB} GB")
    return {"peak_vram_gb": vram, "peak_ram_gb": ram}
