import pytest
import torch

from moe_lora.evaluate import GB, VRAM_LIMIT_GB, cap_vram, peak_memory


def test_cuda_available():
    assert torch.cuda.is_available()


def test_vram_cap():
    if torch.cuda.mem_get_info()[0] < 2.5 * GB:
        pytest.skip("GPU busy: an out-of-memory error here would not prove the cap")
    cap_vram()
    held = torch.empty(int(1.2 * GB), dtype=torch.uint8, device="cuda")  # under the cap
    with pytest.raises(torch.OutOfMemoryError):
        # 2.0 GB in total: fits on the card, so only the cap can refuse it
        torch.empty(int(0.8 * GB), dtype=torch.uint8, device="cuda")
    del held
    torch.cuda.empty_cache()
    assert 1.2 <= peak_memory()["peak_vram_gb"] <= VRAM_LIMIT_GB
