"""Memory caps and peaks, nDCG@10 and the paired significance test.

DEVICE is CUDA when available; the CPU is for smoke tests only, the
teachers stay on CUDA.

CUDA_CONTEXT_GB is a fixed headroom for the CUDA context and library
kernels, which live outside the caching allocator. It was measured at
about 0.1 GB on the GTX 1650 (nvidia-smi before and after init); on
other cards read device_used_gb - reserved_now_gb in the run JSONs
(peak_memory). A deliberate simplification.
"""

import sys

import numpy as np
import psutil
import pytrec_eval
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VRAM_LIMIT_GB = 2
RAM_LIMIT_GB = 8
CUDA_CONTEXT_GB = 0.25
GB = 1024**3


def cap_vram(device=0, gb=None):
    """Cap the caching allocator; call first in every entry point.

    Caps the caching allocator so that allocator plus CUDA context stay
    within VRAM_LIMIT_GB (gb: another limit, for runs after D22 lifted
    the 2 GB premise); going over raises OutOfMemoryError. Covers this
    process only, not child processes. Without CUDA there is nothing to
    cap.
    """
    if DEVICE == "cpu":
        return
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = ((gb or VRAM_LIMIT_GB) - CUDA_CONTEXT_GB) * GB / total
    torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), device)


def peak_memory(check=True):
    """Return the peak VRAM and peak RAM of this process.

    Peak VRAM (allocator-reserved plus context headroom) and peak RAM of
    this process, in GB; raises if RAM went past RAM_LIMIT_GB
    (check=False only reports). Also, at call time, device_used_gb
    (total - free on the card) and reserved_now_gb (allocator): their
    difference is the real CUDA context on this card, to check
    CUDA_CONTEXT_GB against. None without CUDA.

    ru_maxrss is in KB on Linux. On a shared GPU (a local display card)
    device_used_gb also counts the other processes.
    """
    if sys.platform == "win32":
        ram = psutil.Process().memory_info().peak_wset / GB
    else:
        import resource

        ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB
    out = {
        "peak_vram_gb": 0.0,
        "peak_ram_gb": ram,
        "device_used_gb": None,
        "reserved_now_gb": None,
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(
            peak_vram_gb=torch.cuda.max_memory_reserved() / GB
            + CUDA_CONTEXT_GB,
            device_used_gb=(total - free) / GB,
            reserved_now_gb=torch.cuda.memory_reserved() / GB,
        )
    if check and ram > RAM_LIMIT_GB:
        raise MemoryError(f"peak RAM {ram:.2f} GB > {RAM_LIMIT_GB} GB")
    return out


def ndcg10(qrels, run):
    """Compute nDCG@10 with pytrec_eval.

    nDCG@10 with pytrec_eval (trec_eval gains, as BEIR and MTEB use).
    qrels {qid: {doc_id: grade}}, run {qid: {doc_id: score}}. Returns
    (mean, {qid: value}); a qrels query missing from the run counts as
    0.
    """
    scores = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(
        run
    )
    per_query = {
        qid: scores[qid]["ndcg_cut_10"] if qid in scores else 0.0
        for qid in qrels
    }
    return sum(per_query.values()) / len(per_query), per_query


def pick_weight(weights, make_run, qrels):
    """Pick the weight whose run has the best mean nDCG@10.

    The weight whose run (make_run(weight) -> pytrec_eval run) has the
    best mean nDCG@10 on qrels; the first one wins ties. Returns
    (weight, mean nDCG@10).
    """
    scores = [ndcg10(qrels, make_run(w))[0] for w in weights]
    best = max(range(len(weights)), key=scores.__getitem__)
    return weights[best], scores[best]


def paired_randomization(a, b, n=10_000, seed=0):
    """Return the p-value of the paired sign-flip test on a - b.

    Two-sided p-value of the paired sign-flip test on the mean of a - b
    (per-query values in the same order): random sign flips of the
    differences, (hits + 1) / (n + 1).

    The comparison allows a 1e-9 tolerance: the flipped sums add in a
    different order than the observed one.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(d)))
    hits = np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9)
    return float((hits + 1) / (n + 1))
