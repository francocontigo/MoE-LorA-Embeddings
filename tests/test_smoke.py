import math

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


def test_ndcg10_known_answer():
    from moe_lora.evaluate import ndcg10

    qrels = {"q1": {"a": 1}, "q2": {"b": 2, "c": 1}, "q3": {"z": 1}}
    run = {"q1": {"x": 3.0, "a": 2.0}, "q2": {"b": 2.0, "c": 1.0}}  # q3 not retrieved
    mean, per_query = ndcg10(qrels, run)
    # q1: relevant at rank 2 -> 1/log2(3); q2: ideal order -> 1; q3: 0
    assert per_query["q1"] == pytest.approx(1 / math.log2(3))
    assert per_query["q2"] == pytest.approx(1.0)
    assert per_query["q3"] == 0.0
    assert mean == pytest.approx((1 / math.log2(3) + 1) / 3)


def test_rrf():
    from moe_lora.index import rrf

    (f,) = rrf([{0: 9.0, 1: 5.0}], [{1: 0.8, 2: 0.1}], k=60)
    assert f == pytest.approx({0: 1 / 61, 1: 1 / 62 + 1 / 61, 2: 1 / 62})


def test_convex():
    from moe_lora.index import convex

    # dense normalizes to {0: 1, 1: 0.5, 2: 0}; sparse to {1: 1, 3: 0}; missing counts as 0
    (f,) = convex([{0: 0.9, 1: 0.7, 2: 0.5}], [{1: 4.0, 3: 2.0}], alpha=0.3)
    assert f == pytest.approx({0: 0.3, 1: 0.3 * 0.5 + 0.7, 2: 0.0, 3: 0.0})


def test_unmatched_sparse_query_adds_nothing():
    from moe_lora.index import bm25, convex, rrf

    (hit, miss) = bm25(["red apple", "green pear", "blue plum"], ["apple", "zebra quantum"])
    assert list(hit) == [0] and miss == {}  # no zero-score padding
    dense_run = [{0: 0.9, 1: 0.5, 2: 0.1}]
    (f,) = convex(dense_run, [miss], alpha=0.7)
    assert sorted(f, key=f.get, reverse=True) == [0, 1, 2]  # dense order survives
    (f,) = rrf(dense_run, [miss])
    assert sorted(f, key=f.get, reverse=True) == [0, 1, 2]


def test_teacher_ensemble_oracle_mix():
    from moe_lora.evaluate import ndcg10, pick_weight
    from moe_lora.index import convex
    from moe_lora.teacher import ensemble, oracle, znorm

    qrels = {"q": {"a": 2, "b": 1, "z": 1}}  # z was never retrieved
    fusion = {"q": {"a": 0.2, "b": 0.9, "c": 0.5}}
    t1 = {"q": {"a": 3.0, "b": 1.0, "c": 2.0}}
    t2 = {"q": {"a": 30.0, "b": 25.0, "c": 20.0}}
    assert znorm({"q": {"x": 1.0, "y": 1.0}}) == {"q": {"x": 0.0, "y": 0.0}}
    assert sum(znorm(t1)["q"].values()) == pytest.approx(0.0)
    # z-scores: t1 a=1.22 b=-1.22 c=0; t2 a=1.22 b=0 c=-1.22 -> mean puts a, then b and c tied
    e = ensemble([t1, t2])["q"]
    assert e["a"] == pytest.approx(1.2247, abs=1e-4) and e["b"] == pytest.approx(e["c"])
    # the oracle orders the list by grade but cannot recover z: ideal DCG still counts it
    best, _ = ndcg10(qrels, oracle(fusion, qrels))
    ideal = 2 + 1 / math.log2(3) + 1 / math.log2(4)  # trec_eval gain = grade
    assert best == pytest.approx((2 + 1 / math.log2(3)) / ideal)
    # mix weight 1 is the teacher alone, 0 the fusion alone; pick_weight keeps the best
    mix = lambda w: dict(zip(["q"], convex([t2["q"]], [fusion["q"]], w)))
    w, score = pick_weight([0.0, 1.0], mix, qrels)
    assert w == 1.0 and score == pytest.approx(best)


def test_check_leakage():
    from moe_lora.data import check_leakage

    queries = {"1": "a", "2": "b", "3": "c", "4": "B ", "5": " A"}
    qrels = {"train": {"1": {}}, "dev": {"2": {}}, "test": {"3": {}}}
    check_leakage(queries, qrels)
    with pytest.raises(AssertionError, match="share"):
        check_leakage(queries, {**qrels, "dev": {"3": {}}})
    with pytest.raises(AssertionError, match="test query texts appear in dev"):
        check_leakage(queries, {**qrels, "test": {"4": {}}})
    with pytest.raises(AssertionError, match="dev query texts appear in train"):
        check_leakage(queries, {**qrels, "dev": {"5": {}}})


def test_distill_loss():
    from moe_lora.experts import distill_loss

    z = torch.tensor([[0.0, math.log(3)]])  # teacher probabilities 1/4, 3/4 at T = 1
    sim = torch.zeros(1, 2)  # student 1/2, 1/2 at any tau
    kl = lambda p, q: sum(a * math.log(a / b) for a, b in zip(p, q))
    assert distill_loss(sim, z, 1.0, 0.05).item() == pytest.approx(kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6)
    assert distill_loss(z * 0.05, z, 1.0, 0.05).item() == pytest.approx(0.0, abs=1e-6)  # same distribution
    # a negative with teacher probability 0 that the student already ranks far below changes nothing ...
    far = torch.tensor([[0.0, 0.0, -1e4]])
    assert distill_loss(far, z, 1.0, 1.0).item() == pytest.approx(kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6)
    # ... one at the candidates' level takes student mass: higher loss, and the gradient only pushes it down
    near = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    loss = distill_loss(near, z, 1.0, 1.0)
    assert loss.item() == pytest.approx(kl([0.25, 0.75], [1 / 3, 1 / 3]), abs=1e-6)
    loss.backward()
    assert near.grad[0, 2] > 0  # gradient descent lowers the negative's similarity
    # a masked negative (-inf, a draw that was one of the candidates) is ignored
    assert distill_loss(torch.tensor([[0.0, 0.0, float("-inf")]]), z, 1.0, 1.0).item() == pytest.approx(
        kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6)


def test_distill_loss_padding():
    from moe_lora.experts import distill_loss

    z = torch.tensor([[0.0, math.log(3)]])
    sim = torch.tensor([[0.3, -0.2, 0.1]])  # two candidates and one extra negative
    ref = distill_loss(sim, z, 1.0, 0.5)
    # the same row padded to 4 candidates, with arbitrary values in the padded slots
    padded = torch.tensor([[0.3, -0.2, 9.0, -9.0, 0.1]], requires_grad=True)
    mask = torch.tensor([[True, True, False, False]])
    loss = distill_loss(padded, torch.tensor([[0.0, math.log(3), 5.0, -5.0]]), 1.0, 0.5, mask)
    assert loss.item() == pytest.approx(ref.item(), abs=1e-6)
    loss.backward()
    assert torch.isfinite(padded.grad).all() and (padded.grad[0, 2:4] == 0).all()
    # an all-True mask changes nothing
    assert distill_loss(sim, z, 1.0, 0.5, torch.ones(1, 2, dtype=torch.bool)).item() == ref.item()


def test_restrict():
    from run import restrict

    qrels = {"q1": {"a": 1, "b": 0}, "q2": {"b": 2, "c": 1}, "q3": {"a": 0, "c": 1}}
    assert restrict(qrels, {"a", "b"}) == {"q1": {"a": 1, "b": 0}, "q2": {"b": 2}}  # q3 keeps only a grade-0 document
    assert restrict(qrels, {"c"}) == {"q2": {"c": 1}, "q3": {"c": 1}}


def test_judge_qrels():
    from moe_lora.experts import judge_qrels

    g = judge_qrels({"q": {"a": 2.4, "b": 0.6, "c": 0.2, "d": -1.7}})
    assert g == {"q": {"a": 2, "b": 1, "c": 0, "d": 0}}
    assert all(type(v) is int for v in g["q"].values())  # pytrec_eval wants int grades


def test_label_free():
    from run import label_free

    # the judge agrees on the order but for the last two points: it picks the second best
    real, judge = [50.0, 52.0, 55.0, 54.0], [10.0, 11.0, 12.0, 13.0]
    points = [{"lr": i, "tau": 0.05, "n_neg": 0, "epoch": 1, "macro_dense": r, "dense": {"x": r},
               "macro_judge": {j: s for j in ["gte", "granite", "ensemble"]}, "judge": {j: {"x": s} for j in ["gte", "granite", "ensemble"]}}
              for i, (r, s) in enumerate(zip(real, judge))]
    out = label_free(points, ["Alibaba-NLP/gte-reranker-modernbert-base"])
    assert out["granite"]["kendall_tau"] == pytest.approx(4 / 6)  # 5 concordant, 1 discordant pair
    assert out["granite"]["kendall_tau_per_dataset"]["x"] == pytest.approx(4 / 6)
    assert out["granite"]["pick"]["lr"] == 3 and out["granite"]["regret"] == pytest.approx(1.0)
    assert out["gte"]["trained_on"] and not out["gte"]["independent"]
    assert out["granite"]["independent"] and not out["granite"]["trained_on"]
    assert not out["ensemble"]["trained_on"] and not out["ensemble"]["independent"]


def test_paired_randomization():
    from moe_lora.evaluate import paired_randomization

    a = [0.1 * i for i in range(30)]
    assert paired_randomization(a, a) == 1.0
    p = paired_randomization([x + 0.5 for x in a], a)  # consistent gain on every query
    assert p == pytest.approx(1 / 10_001)
    assert paired_randomization([x + 0.5 for x in a], a) == p  # fixed seed
    assert paired_randomization([0.5, -0.5] * 15, [0.0] * 30) == 1.0  # gains cancel
