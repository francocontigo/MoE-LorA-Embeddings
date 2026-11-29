"""Smoke tests for moe_lora and run.py.

They check hand-computed answers for the metrics, fusion, losses, caches
and selection helpers.

test_cuda_available and test_vram_cap need a CUDA GPU and fail by design
on a CPU-only machine.
"""

import hashlib
import math
import sqlite3

import pytest
import torch

from moe_lora.evaluate import GB, VRAM_LIMIT_GB, cap_vram, peak_memory


def test_cuda_available():
    """Check that a CUDA GPU is visible."""
    assert torch.cuda.is_available()


def test_vram_cap():
    """Check that cap_vram refuses an allocation past the cap.

    The first 1.2 GB tensor is under the cap. The second brings the
    total to 2.0 GB, which fits on the card, so only the cap can refuse
    it. The test skips when the GPU is busy, since an out-of-memory
    error then would not prove the cap.
    """
    if torch.cuda.mem_get_info()[0] < 2.5 * GB:
        pytest.skip(
            "GPU busy: an out-of-memory error here would not prove the cap"
        )
    cap_vram()
    held = torch.empty(int(1.2 * GB), dtype=torch.uint8, device="cuda")
    with pytest.raises(torch.OutOfMemoryError):
        torch.empty(int(0.8 * GB), dtype=torch.uint8, device="cuda")
    del held
    torch.cuda.empty_cache()
    assert 1.2 <= peak_memory()["peak_vram_gb"] <= VRAM_LIMIT_GB


def test_ndcg10_known_answer():
    """Check nDCG@10 against a hand-computed answer.

    q3 is not retrieved. q1 has its relevant document at rank 2, so
    1/log2(3); q2 is in the ideal order, so 1; q3 scores 0.
    """
    from moe_lora.evaluate import ndcg10

    qrels = {"q1": {"a": 1}, "q2": {"b": 2, "c": 1}, "q3": {"z": 1}}
    run = {
        "q1": {"x": 3.0, "a": 2.0},
        "q2": {"b": 2.0, "c": 1.0},
    }
    mean, per_query = ndcg10(qrels, run)
    assert per_query["q1"] == pytest.approx(1 / math.log2(3))
    assert per_query["q2"] == pytest.approx(1.0)
    assert per_query["q3"] == 0.0
    assert mean == pytest.approx((1 / math.log2(3) + 1) / 3)


def test_rrf():
    """Check reciprocal rank fusion against hand-computed scores."""
    from moe_lora.index import rrf

    (f,) = rrf([{0: 9.0, 1: 5.0}], [{1: 0.8, 2: 0.1}], k=60)
    assert f == pytest.approx({0: 1 / 61, 1: 1 / 62 + 1 / 61, 2: 1 / 62})


def test_convex():
    """Check the convex fusion against hand-normalized scores.

    Dense normalizes to {0: 1, 1: 0.5, 2: 0}, sparse to {1: 1, 3: 0}; a
    missing document counts as 0.
    """
    from moe_lora.index import convex

    (f,) = convex([{0: 0.9, 1: 0.7, 2: 0.5}], [{1: 4.0, 3: 2.0}], alpha=0.3)
    assert f == pytest.approx({0: 0.3, 1: 0.3 * 0.5 + 0.7, 2: 0.0, 3: 0.0})


def test_unmatched_sparse_query_adds_nothing():
    """Check that a sparse query matching nothing leaves the dense order.

    BM25 returns no zero-score padding for an unmatched query, and the
    convex and RRF fusions then keep the dense order.
    """
    from moe_lora.index import bm25, convex, rrf

    (hit, miss) = bm25(
        ["red apple", "green pear", "blue plum"], ["apple", "zebra quantum"]
    )
    assert list(hit) == [0] and miss == {}
    dense_run = [{0: 0.9, 1: 0.5, 2: 0.1}]
    (f,) = convex(dense_run, [miss], alpha=0.7)
    assert sorted(f, key=f.get, reverse=True) == [
        0,
        1,
        2,
    ]
    (f,) = rrf(dense_run, [miss])
    assert sorted(f, key=f.get, reverse=True) == [0, 1, 2]


def test_teacher_ensemble_oracle_mix():
    """Check znorm, the teacher ensemble, the oracle and pick_weight.

    z was never retrieved. The z-scores are t1 a=1.22 b=-1.22 c=0 and t2
    a=1.22 b=0 c=-1.22, so the mean puts a first, then b and c tied. The
    oracle orders the list by grade but cannot recover z: the ideal DCG
    still counts it (trec_eval gain = grade). Mix weight 1 is the
    teacher alone, 0 the fusion alone; pick_weight keeps the best.
    """
    from moe_lora.evaluate import ndcg10, pick_weight
    from moe_lora.index import convex
    from moe_lora.teacher import ensemble, oracle, znorm

    qrels = {"q": {"a": 2, "b": 1, "z": 1}}
    fusion = {"q": {"a": 0.2, "b": 0.9, "c": 0.5}}
    t1 = {"q": {"a": 3.0, "b": 1.0, "c": 2.0}}
    t2 = {"q": {"a": 30.0, "b": 25.0, "c": 20.0}}
    assert znorm({"q": {"x": 1.0, "y": 1.0}}) == {"q": {"x": 0.0, "y": 0.0}}
    assert sum(znorm(t1)["q"].values()) == pytest.approx(0.0)
    e = ensemble([t1, t2])["q"]
    assert e["a"] == pytest.approx(1.2247, abs=1e-4) and e[
        "b"
    ] == pytest.approx(e["c"])
    best, _ = ndcg10(qrels, oracle(fusion, qrels))
    ideal = 2 + 1 / math.log2(3) + 1 / math.log2(4)
    assert best == pytest.approx((2 + 1 / math.log2(3)) / ideal)

    def mix(w):
        """Return the mix at weight w."""
        return dict(zip(["q"], convex([t2["q"]], [fusion["q"]], w)))

    w, score = pick_weight([0.0, 1.0], mix, qrels)
    assert w == 1.0 and score == pytest.approx(best)


def test_check_leakage():
    """Check that check_leakage refuses shared or repeated query texts."""
    from moe_lora.data import check_leakage

    queries = {"1": "a", "2": "b", "3": "c", "4": "B ", "5": " A"}
    qrels = {"train": {"1": {}}, "dev": {"2": {}}, "test": {"3": {}}}
    check_leakage(queries, qrels)
    with pytest.raises(ValueError, match="share"):
        check_leakage(queries, {**qrels, "dev": {"3": {}}})
    with pytest.raises(ValueError, match="test query texts appear in dev"):
        check_leakage(queries, {**qrels, "test": {"4": {}}})
    with pytest.raises(ValueError, match="dev query texts appear in train"):
        check_leakage(queries, {**qrels, "dev": {"5": {}}})


def test_distill_loss():
    """Check the distillation loss against hand-computed KL values.

    The teacher probabilities are 1/4, 3/4 at T = 1 and the student's
    are 1/2, 1/2 at any tau; the same distribution gives 0. A negative
    with teacher probability 0 that the student already ranks far below
    changes nothing; one at the candidates' level takes student mass, so
    the loss is higher and the gradient only pushes it down (gradient
    descent lowers the negative's similarity). A masked negative (-inf,
    a draw that was one of the candidates) is ignored.
    """
    from moe_lora.experts import distill_loss

    z = torch.tensor([[0.0, math.log(3)]])
    sim = torch.zeros(1, 2)

    def kl(p, q):
        """Return KL(p || q) of two distributions."""
        return sum(a * math.log(a / b) for a, b in zip(p, q))

    assert distill_loss(sim, z, 1.0, 0.05).item() == pytest.approx(
        kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6
    )
    assert distill_loss(z * 0.05, z, 1.0, 0.05).item() == pytest.approx(
        0.0, abs=1e-6
    )
    far = torch.tensor([[0.0, 0.0, -1e4]])
    assert distill_loss(far, z, 1.0, 1.0).item() == pytest.approx(
        kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6
    )
    near = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
    loss = distill_loss(near, z, 1.0, 1.0)
    assert loss.item() == pytest.approx(
        kl([0.25, 0.75], [1 / 3, 1 / 3]), abs=1e-6
    )
    loss.backward()
    assert near.grad[0, 2] > 0
    assert distill_loss(
        torch.tensor([[0.0, 0.0, float("-inf")]]), z, 1.0, 1.0
    ).item() == pytest.approx(kl([0.25, 0.75], [0.5, 0.5]), abs=1e-6)


def test_distill_loss_padding():
    """Check that padded candidate slots do not change the loss.

    The reference row has two candidates and one extra negative. The
    same row padded to 4 candidates, with arbitrary values in the padded
    slots, gives the same loss and no gradient there; an all-True mask
    changes nothing.
    """
    from moe_lora.experts import distill_loss

    z = torch.tensor([[0.0, math.log(3)]])
    sim = torch.tensor([[0.3, -0.2, 0.1]])
    ref = distill_loss(sim, z, 1.0, 0.5)
    padded = torch.tensor([[0.3, -0.2, 9.0, -9.0, 0.1]], requires_grad=True)
    mask = torch.tensor([[True, True, False, False]])
    loss = distill_loss(
        padded, torch.tensor([[0.0, math.log(3), 5.0, -5.0]]), 1.0, 0.5, mask
    )
    assert loss.item() == pytest.approx(ref.item(), abs=1e-6)
    loss.backward()
    assert (
        torch.isfinite(padded.grad).all() and (padded.grad[0, 2:4] == 0).all()
    )
    assert (
        distill_loss(
            sim, z, 1.0, 0.5, torch.ones(1, 2, dtype=torch.bool)
        ).item()
        == ref.item()
    )


def test_negative_masking():
    """Check that batch_sim masks negatives that are own candidates.

    There are two candidates and the padded slot repeats the first; the
    negatives are two of the question's own candidates and doc 3. With
    no negatives only the candidates are scored. Padding and masked
    negatives get no gradient.
    """
    from moe_lora.experts import batch_sim, distill_loss

    docs_t = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    q = torch.nn.functional.normalize(
        torch.randn(1, 4), dim=-1
    ).requires_grad_()
    idx = torch.tensor([[2, 1, 2]])
    mask = torch.tensor([[True, True, False]])
    sim = batch_sim(q, docs_t, idx, torch.tensor([1, 3, 2]))
    assert (
        sim.shape == (1, 6)
        and torch.isinf(sim[0, [3, 5]]).all()
        and torch.isfinite(sim[0, [0, 1, 2, 4]]).all()
    )
    assert torch.equal(batch_sim(q, docs_t, idx), sim[:, :3])
    sim.retain_grad()
    distill_loss(
        sim, torch.tensor([[1.0, -1.0, 7.0]]), 1.0, 0.05, mask
    ).backward()
    assert sim.grad[0, 2] == 0 and (sim.grad[0, [3, 5]] == 0).all()
    assert sim.grad[0, 4] > 0 and torch.isfinite(q.grad).all()


def test_strict_cache(tmp_path, monkeypatch):
    """Check the strict teacher cache reads and scored_only.

    The cache holds 1000 pairs; the first score_pairs call creates the
    cache file and tables. One missing pair of 1000 is dropped and
    nothing is scored; two missing is past MISSING_MAX, meaning the
    labels were never produced. With two teachers missing different
    pairs, both pairs leave the lists and the order is kept; with
    nothing missing the lists are the same, in the candidates' order.
    """
    from moe_lora import teacher
    from moe_lora.experts import scored_only

    monkeypatch.setattr(teacher, "CACHE", str(tmp_path))
    model = teacher.ENSEMBLE[0]
    d = {
        "doc_ids": [f"d{i}" for i in range(50)],
        "docs": [f"doc {i}" for i in range(50)],
        "queries": {f"q{i}": f"query {i}" for i in range(20)},
    }
    cands = {q: {doc: 0.0 for doc in d["doc_ids"]} for q in d["queries"]}
    teacher.score_pairs(model, [], "t")
    (path,) = tmp_path.glob("teacher__*.sqlite")
    db = sqlite3.connect(path)

    def key(q, doc):
        """Return the teacher cache key of a pair."""
        return hashlib.sha1(
            f"{d['queries'][q]}\x00doc {doc[1:]}".encode()
        ).hexdigest()

    db.executemany(
        "INSERT INTO s VALUES (?, ?)",
        [
            (key(q, doc), float(i))
            for q in cands
            for i, doc in enumerate(cands[q])
            if (q, doc) != ("q0", "d3")
        ],
    )
    db.commit()
    run, stats = teacher.teacher_run(model, d, cands, "t")
    assert (
        stats["missing"] == 1
        and stats["new"] == 0
        and "d3" not in run["q0"]
        and len(run["q1"]) == 50
    )
    db.execute("DELETE FROM s WHERE k = ?", (key("q5", "d0"),))
    db.commit()
    db.close()
    with pytest.raises(RuntimeError, match="2 of 1000 pairs"):
        teacher.teacher_run(model, d, cands, "t")
    c = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0}, "q2": {"a": 1.0, "b": 0.5}}
    r1, r2 = (
        {"q1": {"a": 1.0, "c": 3.0}, "q2": {"a": 4.0, "b": 5.0}},
        {"q1": {"a": 6.0, "b": 7.0, "c": 8.0}, "q2": {"b": 9.0}},
    )
    out, runs, dropped = scored_only(c, [r1, r2])
    assert (
        out == {"q1": {"a": 3.0, "c": 1.0}, "q2": {"b": 0.5}} and dropped == 2
    )
    assert runs == [
        {"q1": {"a": 1.0, "c": 3.0}, "q2": {"b": 5.0}},
        {"q1": {"a": 6.0, "c": 8.0}, "q2": {"b": 9.0}},
    ]
    full = {
        "q1": {"c": 1.0, "a": 2.0, "b": 3.0},
        "q2": {"b": 1.0, "a": 2.0},
    }
    out, runs, dropped = scored_only(c, [full, full])
    assert (
        out == c
        and list(out["q1"]) == ["a", "b", "c"]
        and list(runs[0]["q1"]) == ["a", "b", "c"]
        and dropped == 0
    )


def test_peak_memory_keys():
    """Check the keys and ranges peak_memory returns."""
    m = peak_memory(check=False)
    assert (
        set(m)
        == {"peak_vram_gb", "peak_ram_gb", "device_used_gb", "reserved_now_gb"}
        and 0 < m["peak_ram_gb"] < 100
    )
    assert (m["device_used_gb"] is None) == (not torch.cuda.is_available())


def test_restrict():
    """Check that restrict keeps only the judged documents in a set.

    q3 keeps only a grade-0 document, so it is dropped.
    """
    from run import restrict

    qrels = {
        "q1": {"a": 1, "b": 0},
        "q2": {"b": 2, "c": 1},
        "q3": {"a": 0, "c": 1},
    }
    assert restrict(qrels, {"a", "b"}) == {
        "q1": {"a": 1, "b": 0},
        "q2": {"b": 2},
    }
    assert restrict(qrels, {"c"}) == {"q2": {"c": 1}, "q3": {"c": 1}}


def test_judge_qrels():
    """Check the z-to-grade mapping of judge_qrels.

    The grades are int because pytrec_eval wants int grades.
    """
    from moe_lora.experts import judge_qrels

    g = judge_qrels({"q": {"a": 2.4, "b": 0.6, "c": 0.2, "d": -1.7}})
    assert g == {"q": {"a": 2, "b": 1, "c": 0, "d": 0}}
    assert all(type(v) is int for v in g["q"].values())


def test_label_free():
    """Check the label-free judge agreement on a hand-made curve.

    The judge agrees on the order but for the last two points, so it
    picks the second best: 5 concordant pairs and 1 discordant.
    """
    from run import label_free

    real, judge = [50.0, 52.0, 55.0, 54.0], [10.0, 11.0, 12.0, 13.0]
    points = [
        {
            "lr": i,
            "tau": 0.05,
            "n_neg": 0,
            "epoch": 1,
            "macro_dense": r,
            "dense": {"x": r},
            "macro_judge": {j: s for j in ["gte", "granite", "ensemble"]},
            "judge": {j: {"x": s} for j in ["gte", "granite", "ensemble"]},
        }
        for i, (r, s) in enumerate(zip(real, judge))
    ]
    out = label_free(points, ["Alibaba-NLP/gte-reranker-modernbert-base"])
    assert out["granite"]["kendall_tau"] == pytest.approx(4 / 6)
    assert out["granite"]["kendall_tau_per_dataset"]["x"] == pytest.approx(
        4 / 6
    )
    assert out["granite"]["pick"]["lr"] == 3 and out["granite"][
        "regret"
    ] == pytest.approx(1.0)
    assert out["gte"]["trained_on"] and not out["gte"]["independent"]
    assert out["granite"]["independent"] and not out["granite"]["trained_on"]
    assert (
        not out["ensemble"]["trained_on"]
        and not out["ensemble"]["independent"]
    )


def test_paired_randomization():
    """Check the paired randomization test on fixed cases.

    A consistent gain on every query gives the smallest p, the seed is
    fixed so the p repeats, and gains that cancel give p = 1.
    """
    from moe_lora.evaluate import paired_randomization

    a = [0.1 * i for i in range(30)]
    assert paired_randomization(a, a) == 1.0
    p = paired_randomization([x + 0.5 for x in a], a)
    assert p == pytest.approx(1 / 10_001)
    assert paired_randomization([x + 0.5 for x in a], a) == p
    assert paired_randomization([0.5, -0.5] * 15, [0.0] * 30) == 1.0


def test_dev_halves():
    """Check the dev halves split.

    The split does not depend on the input order, is keyed by dataset
    too, and the halves are disjoint and cover the questions.
    """
    from moe_lora.data import dev_halves

    qids = [str(i) for i in range(101)]
    h = dev_halves("scifact", qids)
    assert h == dev_halves("scifact", qids[::-1])
    assert not set(h["select"]) & set(h["report"]) and sorted(
        h["select"] + h["report"]
    ) == sorted(qids)
    assert abs(len(h["select"]) - len(h["report"])) <= 1
    assert h != dev_halves("fiqa", qids)


def test_memory_shift():
    """Check the memory shift on hand-computed cases.

    lambda 0 is the identity. With one neighbour (k=1, weight 1) the
    shift is e + lambda * r of the nearest key, re-normalized. The
    neighbours come from the base embeddings q, not from the system's e.
    """
    from moe_lora.experts import memory

    e = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    keys, res = (
        torch.nn.functional.normalize(torch.randn(5, 4), dim=-1),
        torch.randn(5, 4),
    )
    assert torch.allclose(memory(e, e, keys, res, k=3, lam=0.0), e, atol=1e-6)
    nearest = (e @ keys.T).argmax(1)
    want = torch.nn.functional.normalize(e + 0.5 * res[nearest], dim=-1)
    assert torch.allclose(
        memory(e, e, keys, res, k=1, lam=0.5), want, atol=1e-6
    )
    q = keys[[4, 4, 4]]
    assert torch.allclose(
        memory(e, q, keys, res, k=1, lam=0.5),
        torch.nn.functional.normalize(e + 0.5 * res[4], dim=-1),
        atol=1e-6,
    )


def test_scale_lora():
    """Check that scale_lora scales the LoRA delta and restores it.

    The LoRA B weights are filled to make a trained, non-zero delta;
    scaling back to 1 returns the init scale exactly.
    """
    from peft import LoraConfig, get_peft_model

    from moe_lora.experts import scale_lora

    torch.manual_seed(0)
    base = torch.nn.Sequential()
    base.add_module("query", torch.nn.Linear(4, 4))
    x = torch.randn(2, 4)
    ref = base(x).detach()
    model = get_peft_model(
        base, LoraConfig(r=2, lora_alpha=4, target_modules=["query"])
    )
    torch.nn.init.normal_(
        model.base_model.model.query.lora_B["default"].weight
    )
    trained = model(x).detach()
    for lam, want in [
        (0.0, ref),
        (1.0, trained),
        (2.0, ref + 2 * (trained - ref)),
    ]:
        scale_lora(model, lam)
        assert torch.allclose(model(x), want, atol=1e-6)
    scale_lora(model, 1.0)
    assert torch.equal(model(x), trained)


def test_routed_memory():
    """Check routed_memory against a memory over one cluster.

    Cluster 0 lies along axis 0 and cluster 1 along axis 1; q0 routes to
    cluster 0 although key 2 is nearer overall. Only the routed
    cluster's rows count, the same as a memory over that cluster's keys
    alone, and the pooled memory differs. lambda 0 is the identity. q2
    is far from both centroids (cosine 0.07): below the threshold it
    keeps e exactly.
    """
    from moe_lora.experts import memory, routed_memory

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    centroids = torch.eye(4)[:2]
    keys = norm(
        torch.tensor(
            [
                [1.0, 0.1, 0, 0],
                [1.0, -0.1, 0.1, 0],
                [0.1, 1.0, 0, 0],
                [0, 1.0, 0.1, 0.1],
            ]
        )
    )
    labels = torch.tensor([0, 0, 1, 1])
    res = torch.randn(4, 4)
    q = norm(
        torch.tensor(
            [[1.0, 0.9, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.1, 0.1, 1.0, 1.0]]
        )
    )
    e = norm(torch.randn(3, 4))
    out = routed_memory(
        e, q, keys, res, k=4, lam=0.5, labels=labels, centroids=centroids
    )
    assert torch.allclose(
        out[0],
        memory(e[:1], q[:1], keys[:2], res[:2], k=2, lam=0.5)[0],
        atol=1e-6,
    )
    assert torch.allclose(
        out[1],
        memory(e[1:2], q[1:2], keys[2:], res[2:], k=2, lam=0.5)[0],
        atol=1e-6,
    )
    assert not torch.allclose(
        out[0], memory(e[:1], q[:1], keys, res, k=4, lam=0.5)[0], atol=1e-4
    )
    assert torch.allclose(
        routed_memory(e, q, keys, res, 2, 0.0, labels, centroids), e, atol=1e-6
    )
    out = routed_memory(
        e, q, keys, res, 2, 0.5, labels, centroids, threshold=0.5
    )
    assert torch.equal(out[2], e[2]) and not torch.allclose(
        out[:2], e[:2], atol=1e-4
    )


def test_stratified_subset():
    """Check stratified_subset sizes, order and determinism.

    Rows have no repeats and are sorted, and the same seed gives the
    same rows.
    """
    import numpy as np

    from run import stratified_subset

    groups = np.array([0] * 100 + [1] * 40 + [2] * 7)
    for frac in [0.1, 0.25, 0.5, 1.0]:
        rows = stratified_subset(groups, frac, seed=1)
        assert [int((groups[rows] == g).sum()) for g in range(3)] == [
            round(frac * 100),
            round(frac * 40),
            max(1, round(frac * 7)),
        ]
        assert len(set(rows.tolist())) == len(rows) and np.all(
            np.diff(rows) > 0
        )
        assert np.array_equal(rows, stratified_subset(groups, frac, seed=1))
    assert not np.array_equal(
        stratified_subset(groups, 0.5, 1), stratified_subset(groups, 0.5, 2)
    )
    assert np.array_equal(stratified_subset(groups, 1.0, 3), np.arange(147))


def test_fit_free_snapshots():
    """Check that fit_free snapshots match the plain fit.

    The same seed gives the same fit, with or without snapshots.
    """
    import numpy as np

    from moe_lora.experts import fit_free

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    docs_t = norm(torch.randn(30, 8))
    s = {
        "docs_t": docs_t,
        "pool": torch.arange(30),
        "idx": torch.randint(30, (5, 4)),
        "z": torch.randn(5, 4),
        "mask": torch.tensor([[True] * 4] * 4 + [[True, True, False, False]]),
    }
    q0 = norm(torch.randn(5, 8)).numpy()
    ref, loss = fit_free(q0, s, steps=10, n_neg=6, chunk=3)
    v, loss2, snaps = fit_free(
        q0, s, steps=10, n_neg=6, chunk=3, at=[1, 4, 10]
    )
    assert (
        np.array_equal(v, ref)
        and loss2 == loss
        and np.array_equal(snaps[10], ref)
    )
    assert snaps[1].shape == q0.shape and not np.allclose(snaps[1], snaps[4])


def test_two_way():
    """Check the two-way select/report pick and its deltas.

    z ties x, and the first one wins the x/z tie.
    """
    from run import two_way

    halves = {
        "a": {"select": ["1", "2"], "report": ["3", "4"]},
        "b": {"select": ["5"], "report": ["6"]},
    }

    def mk(v):
        """Build per-query values of datasets a and b."""
        return {"a": dict(zip("1234", v[:4])), "b": dict(zip("56", v[4:]))}

    pq = {
        "x": mk([1, 1, 0, 0, 1, 0]),
        "y": mk([0, 0, 1, 1, 0, 1]),
        "z": mk([1, 1, 0, 0, 1, 0]),
    }
    base = mk([0.5] * 6)
    out = two_way(pq, halves, ref=base)
    assert (
        out["select->report"]["pick"] == "x"
        and out["report->select"]["pick"] == "y"
    )
    r = out["select->report"]
    assert r["picked_on"]["macro"] == 100 and r["reported"] == {
        "a": 0.0,
        "b": 0.0,
        "macro": 0.0,
    }
    assert (
        r["delta"]["macro"] == -50
        and out["report->select"]["reported"]["macro"] == 0.0
    )
    assert 0 < r["p"]["macro"] <= 1 and set(r["p"]) == {"a", "b", "macro"}
    assert "ref" not in two_way(pq, halves)["select->report"]


def test_rocchio_csls():
    """Check rocchio and csls_hub against hand-computed values.

    With a = 1 the query is unchanged; with a = 0 it is the top
    document.
    """
    import numpy as np

    from moe_lora.experts import csls_hub, rocchio

    docs = np.eye(3, dtype=np.float32)
    q = np.array([[0.8, 0.6, 0.0]], dtype=np.float32)
    assert np.allclose(rocchio(q, docs, k=1, a=1.0), q)
    assert np.allclose(rocchio(q, docs, k=1, a=0.0), [[1, 0, 0]])
    want = 0.5 * q + 0.5 * (docs[0] + docs[1]) / 2
    assert np.allclose(
        rocchio(q, docs, k=2, a=0.5), want / np.linalg.norm(want)
    )
    bank = np.array([[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0]], dtype=np.float32)
    assert np.allclose(
        csls_hub(docs, bank, k=2, chunk=2), [(1 + 0.6) / 2, (1 + 0.8) / 2, 0.0]
    )


def test_loo_mask_knn():
    """Check the leave-one-out mask in knn_stats and memory.

    Each query is its own log row: without the mask it is its own
    nearest neighbour (itself first), with the mask never its own row.
    The masked memory is the same as a log with that row deleted.
    """
    from moe_lora.experts import memory
    from run import knn_stats, loo_mask

    torch.manual_seed(0)
    keys = torch.nn.functional.normalize(torch.randn(12, 6), dim=-1)
    res = torch.randn(12, 6)
    rows = torch.arange(3, 9)
    q = keys[rows]
    mask = loo_mask(rows, len(keys))
    nn, ent, idx = knn_stats(q, keys, k=4, mask=mask)
    assert not (idx == rows.numpy()[:, None]).any()
    other = (q @ keys.T).masked_fill(~mask, -2).max(1).values.numpy()
    assert (
        (nn == other).all()
        and (nn < 1 - 1e-4).all()
        and (ent > 0).all()
        and (ent <= torch.log(torch.tensor(4.0)).item() + 1e-6).all()
    )
    assert (knn_stats(q, keys, k=4)[2][:, 0] == rows.numpy()).all()
    out = memory(q, q, keys, res, 4, 0.5, mask=mask)
    for i, r in enumerate(rows.tolist()):
        keep = torch.arange(len(keys)) != r
        assert torch.allclose(
            out[i],
            memory(q[i : i + 1], q[i : i + 1], keys[keep], res[keep], 4, 0.5)[
                0
            ],
            atol=1e-6,
        )


def test_memory_lambda0_hybrid_equals_base():
    """Check that a lambda-0 memory leaves the hybrid run as the base.

    Re-normalizing a unit vector moves the last float bits, so scores
    match to 1e-6 and nDCG exactly.
    """
    from moe_lora.evaluate import ndcg10
    from moe_lora.experts import memory
    from moe_lora.index import convex, search, to_run

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    docs, e, keys = (
        norm(torch.randn(40, 8)).numpy(),
        norm(torch.randn(5, 8)),
        norm(torch.randn(10, 8)),
    )
    bm = [{i: float(i % 7 + 1) for i in range(j, 40, 3)} for j in range(5)]
    qids, ids = [f"q{i}" for i in range(5)], [f"d{i}" for i in range(40)]
    qrels = {
        q: {f"d{(3 * i) % 40}": 1, f"d{(7 * i + 1) % 40}": 2}
        for i, q in enumerate(qids)
    }
    base = to_run(qids, ids, convex(search(e.numpy(), docs, 20), bm, 0.7))
    mem = to_run(
        qids,
        ids,
        convex(
            search(
                memory(e, e, keys, torch.randn(10, 8), 3, 0.0).numpy(),
                docs,
                20,
            ),
            bm,
            0.7,
        ),
    )
    assert ndcg10(qrels, mem)[1] == ndcg10(qrels, base)[1]
    assert all(
        mem[q].keys() == base[q].keys()
        and mem[q][d] == pytest.approx(base[q][d], abs=1e-6)
        for q in qids
        for d in base[q]
    )


def test_strata():
    """Check the nearest-neighbour similarity strata table."""
    import numpy as np

    from run import strata

    nn = np.array([0.99, 0.5, 0.92, 0.85, 0.7, 0.96, 0.6, 0.91, 0.81, 0.3])
    gain = np.array([2.0, -1.0, 1.0, 0.0, -2.0, 3.0, 0.0, -1.0, 1.0, 0.0])
    table, top = strata(gain, nn)
    assert [q["n"] for q in table["quintiles"]] == [2] * 5
    assert (
        top.tolist() == (nn >= 0.96).tolist()
        and table["quintiles"][-1]["mean_gain"] == 2.5
    )
    b = table["bins"]
    assert b[">=0.95"]["n"] == 2 and b[">=0.95"]["help"] == 1.0
    assert b["[0.90,0.95)"] == {
        "n": 2,
        "mean_gain": 0.0,
        "help": 0.5,
        "hurt": 0.5,
    }
    assert (
        b["[0.80,0.90)"]["n"] == 2
        and b["<0.80"]["n"] == 4
        and b["<0.80"]["hurt"] == 0.5
    )


def test_oracle_targets():
    """Check oracle_targets on a hand-made candidate set.

    a has two candidates plus padding, b has no relevant document, and
    c's relevant doc d4 is outside its candidates; d9 is not in the
    corpus. The appended positive d4 goes last and a is padded with its
    first candidate. The loss through these targets is finite, and a
    random negative that is an appended positive is masked.
    """
    from moe_lora.experts import batch_sim, distill_loss, oracle_targets

    s = {
        "qids": ["a", "b", "c"],
        "texts": ["ta", "tb", "tc"],
        "doc_ids": ["d0", "d1", "d2", "d3", "d4"],
        "idx": torch.tensor([[0, 1, 0], [2, 3, 2], [1, 2, 3]]),
        "mask": torch.tensor(
            [[True, True, False], [True, True, False], [True, True, True]]
        ),
    }
    qrels = {
        "a": {"d1": 2, "d0": 1, "d9": 1},
        "b": {"d0": 0},
        "c": {"d4": 1, "d1": 0},
    }
    new, st = oracle_targets(s, qrels)
    assert (
        new["qids"] == ["a", "c"]
        and new["texts"] == ["ta", "tc"]
        and st == {"dropped": 1, "appended": 1, "max_list": 4}
    )
    p = torch.softmax(new["z"].masked_fill(~new["mask"], float("-inf")), -1)
    assert torch.allclose(p.sum(1), torch.ones(2))
    assert torch.allclose(
        p[0], torch.tensor([1 / 3, 2 / 3, 0, 0])
    ) and torch.allclose(p[1], torch.tensor([0, 0, 0, 1.0]))
    assert new["idx"].tolist() == [
        [0, 1, 0, 0],
        [1, 2, 3, 4],
    ]
    assert new["mask"].tolist() == [
        [True, True, False, False],
        [True, True, True, True],
    ]
    q = torch.nn.functional.normalize(
        torch.randn(2, 4), dim=-1
    ).requires_grad_()
    docs_t = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    sim = batch_sim(q, docs_t, new["idx"], torch.tensor([4]))
    assert torch.isinf(sim[1, 4]) and torch.isfinite(sim[0, 4])
    loss = distill_loss(sim, new["z"], 1.0, 0.05, new["mask"])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()


def test_smoke_docs():
    """Check the --smoke document subset order and size."""
    from run import SMOKE_DOCS, _smoke_docs

    idx = torch.tensor([[3, 1, 3], [1, 2, 0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert _smoke_docs(idx, mask) == [3, 1, 2, 0]
    big = torch.arange(2 * SMOKE_DOCS).reshape(2, SMOKE_DOCS)
    assert _smoke_docs(big, torch.ones_like(big, dtype=torch.bool)) == list(
        range(SMOKE_DOCS)
    )


def test_output_adapter_starts_at_base():
    """Check that an OutputAdapter starts as the base and then moves.

    f is exactly 0 at init, so the adapter is the base, bit for bit. One
    fit step moves it, and the loss is the distillation of fit_free.
    """
    from moe_lora.experts import (
        OutputAdapter,
        batch_sim,
        distill_loss,
        fit_adapter,
    )

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    q = norm(torch.randn(7, 16))
    for kind, r in [("lowrank", 4), ("mlp", None)]:
        a = OutputAdapter(16, kind, r)
        assert torch.equal(a.f(q), torch.zeros_like(q))
        assert torch.equal(a(q), norm(q))
    s = {
        "texts": ["t"] * 7,
        "docs_t": norm(torch.randn(30, 16)),
        "pool": torch.arange(30),
        "idx": torch.randint(30, (7, 4)),
        "z": torch.randn(7, 4),
        "mask": torch.ones(7, 4, dtype=torch.bool),
    }
    a = OutputAdapter(16, "lowrank", 4)
    start = distill_loss(
        batch_sim(a(q), s["docs_t"], s["idx"]), s["z"], 1.0, 0.05, s["mask"]
    ).item()
    losses = [
        loss
        for _, loss in fit_adapter(
            a,
            {"x": s},
            {"x": q},
            lr=1e-2,
            tau=0.05,
            n_neg=0,
            epochs=30,
            chunk=4,
        )
    ]
    assert (
        len(losses) == 30
        and not torch.equal(a(q), norm(q))
        and losses[-1] < start
    )


def test_train_dropout_flag_sets_backbone_mode():
    """Check that the dropout flag sets the backbone training mode.

    bge-small has active dropout in its frozen backbone.
    """
    from moe_lora.experts import student, train

    model = student(0)
    drops = [
        m
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Dropout) and m.p > 0 and "lora" not in n
    ]
    assert drops
    seen = []
    drops[0].register_forward_pre_hook(lambda m, _: seen.append(m.training))

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    s = {
        "texts": ["a question", "another one"],
        "docs_t": norm(torch.randn(10, 384)),
        "pool": torch.arange(10),
        "idx": torch.tensor([[0, 1, 2], [3, 4, 5]]),
        "z": torch.randn(2, 3),
        "mask": torch.ones(2, 3, dtype=torch.bool),
    }
    for flag in [True, False]:
        seen.clear()
        list(
            train(
                model,
                {"x": s},
                lr=1e-4,
                tau=0.05,
                n_neg=0,
                epochs=1,
                dropout=flag,
            )
        )
        assert seen == [flag] and all(m.training == flag for m in drops)


def test_memory_variants_pca_and_gate():
    """Check pca_residuals, the gate and the uniform-weight memory.

    p = full gives the residuals back. theta above every similarity
    gives no shift. With uniform weights the shift is the plain mean of
    the top-k residuals.
    """
    from moe_lora.experts import gate, memory, pca_residuals

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    res = torch.randn(40, 8)
    assert torch.allclose(pca_residuals(res, 8), res, atol=1e-5)
    assert torch.linalg.matrix_rank(pca_residuals(res, 2) - res.mean(0)) == 2
    keys, e = norm(torch.randn(40, 8)), norm(torch.randn(5, 8))
    s1 = (e @ keys.T).max(1).values
    for soft in [False, True]:
        lam = gate(s1, 0.5, theta=float(s1.max()) + 0.01, soft=soft)
        assert lam.shape == (5, 1) and torch.equal(
            memory(e, e, keys, res, 4, lam), norm(e)
        )
    assert torch.equal(
        gate(torch.tensor([0.5, 0.9]), 0.5, 0.8), torch.tensor([[0.0], [0.5]])
    )
    assert torch.allclose(
        gate(torch.tensor([0.9]), 0.5, 0.8, soft=True), torch.tensor([[0.25]])
    )
    _, i = (e @ keys.T).topk(4, dim=1)
    assert torch.allclose(
        memory(e, e, keys, res, 4, 1.0, temp=None), norm(e + res[i].mean(1))
    )


def test_adapter_batches_balanced():
    """Check proportional and balanced adapter batches.

    In balanced batches the big dataset has no repeats and the small one
    covers every question, repeated.
    """
    from moe_lora.experts import adapter_batches

    sets = {
        "a": {"texts": ["x"] * 2582},
        "b": {"texts": ["x"] * 707},
        "c": {"texts": ["x"] * 5500},
    }
    torch.manual_seed(0)
    prop = adapter_batches(sets, 512)
    assert sorted(sum(len(b) for n, b in prop if n == x) for x in sets) == [
        707,
        2582,
        5500,
    ]
    bal = adapter_batches(sets, 512, balanced=True)
    counts = {x: sum(n == x for n, _ in bal) for x in sets}
    assert counts == {"a": 6, "b": 6, "c": 6} and all(
        len(b) == 512 for _, b in bal
    )
    assert (
        len(set(torch.cat([b for n, b in bal if n == "c"]).tolist()))
        == 6 * 512
    )
    assert len(set(torch.cat([b for n, b in bal if n == "b"]).tolist())) == 707


def test_memory_diagnostics_helpers():
    """Check the memory-diagnostics helpers against the plain memory.

    LODO: all three datasets (an all-True column mask) is the standard
    memory exactly; one source is that log alone. Given neighbours equal
    to the dense top-k give the same as memory (also with all-one weight
    multipliers, and under LOO); all weights zero give no shift. tf-idf
    and fused neighbours never return the query's own row in LOO (the
    own row is made the most similar); fused with equal rankings is that
    ranking. Rankings that differ, dense 0,1,2,3 and tf-idf 1,2,3,0 (own
    row 4 excluded), fuse by RRF to 1,0,... Per-query lambda (queries x
    1, as gate() returns): rows with 0 stay at base, rows with 0.25
    match the scalar memory. zrows is teacher.znorm on the masked
    entries (a constant row maps to 0); subset_mask keeps round(0.8 n).
    """
    from moe_lora.experts import memory
    from moe_lora.teacher import znorm
    from run import loo_mask, md_neighbours, memory_at, subset_mask, zrows

    torch.manual_seed(0)

    def norm(x):
        """Return x with unit-length rows."""
        return torch.nn.functional.normalize(x, dim=-1)

    keys, res = norm(torch.randn(30, 8)), torch.randn(30, 8)
    q = keys[5:15]
    rows = torch.arange(5, 15)
    assert torch.equal(
        memory(
            q,
            q,
            keys,
            res,
            4,
            0.25,
            mask=torch.ones(30, dtype=torch.bool)[None],
        ),
        memory(q, q, keys, res, 4, 0.25),
    )
    src = torch.arange(30) >= 12
    assert torch.allclose(
        memory(q, q, keys, res, 4, 0.25, mask=src[None]),
        memory(q, q, keys[12:], res[12:], 4, 0.25),
        atol=1e-6,
    )
    mask = loo_mask(rows, 30)
    i = md_neighbours(q @ keys.T, None, "dense", 4, rows)
    ref = memory(q, q, keys, res, 4, 0.25, mask=mask)
    assert torch.allclose(memory_at(q, q, keys, res, i, 0.25), ref, atol=1e-6)
    assert torch.allclose(
        memory_at(q, q, keys, res, i, 0.25, wmul=torch.ones(30)),
        ref,
        atol=1e-6,
    )
    assert torch.equal(
        memory_at(q, q, keys, res, i, 0.25, wmul=torch.zeros(30)), norm(q)
    )
    tf = torch.rand(10, 30)
    tf[torch.arange(10), rows] = 2.0
    for space in ["tfidf", "fused"]:
        idx = md_neighbours(q @ keys.T, tf, space, 6, rows)
        assert not (idx == rows[:, None]).any() and idx.shape == (10, 6)
    assert torch.equal(
        md_neighbours(tf, tf, "fused", 6, rows),
        md_neighbours(tf, tf, "tfidf", 6, rows),
    )
    d1, t1 = (
        torch.tensor([[0.9, 0.8, 0.7, 0.6, 1.0]]),
        torch.tensor([[0.1, 0.9, 0.8, 0.7, 1.0]]),
    )
    assert md_neighbours(d1, t1, "fused", 4, torch.tensor([4]))[
        0, :2
    ].tolist() == [1, 0]
    lam = torch.tensor([0.0] * 5 + [0.25] * 5)[:, None]
    mixed = memory(q, q, keys, res, 4, lam, mask=mask)
    assert torch.allclose(
        mixed[:5], norm(q)[:5], atol=1e-6
    ) and torch.allclose(mixed[5:], ref[5:], atol=1e-6)
    x = torch.randn(3, 6, dtype=torch.float64)
    m = torch.tensor(
        [[True] * 6, [True] * 4 + [False] * 2, [True] * 3 + [False] * 3]
    )
    x[2, :3] = 1.5
    z = zrows(x, m)
    for r in range(3):
        n = int(m[r].sum())
        want = list(
            znorm({"q": {d: float(x[r, d]) for d in range(n)}})["q"].values()
        )
        assert (
            torch.allclose(z[r, :n], torch.tensor(want, dtype=torch.float64))
            and (z[r, n:] == 0).all()
        )
    big = torch.tensor([[True] * 50, [True] * 45 + [False] * 5])
    s = subset_mask(big, 0.8, 0)
    assert (
        s.sum(1).tolist() == [40, 36]
        and not (s & ~big).any()
        and torch.equal(s, subset_mask(big, 0.8, 0))
    )


def test_rerank_fuse_and_cascade():
    """Check fuse_order, cascade and uncertainty on hand cases.

    The first-stage rows are descending, as first_stage_top returns
    them. beta 0 reproduces the first stage, beta 1 is the teacher
    order, and teacher ties fall back to the first-stage order. An
    uncached (NaN) column leaves the reranking and goes after it in
    first-stage order. beta 0.5 by hand: z over the 3 cached columns
    only (fs 3,2,1 -> 1.22, 0, -1.22; t 0, 0.1, 10 -> -0.72, -0.70,
    1.41), fused 0.25, -0.35, 0.09 -> order 0,2,1, uncached 3 last;
    raw-score fusion or z over all 4 columns would give 2,0,1. In the
    cascade at 0.3, the round(2.7) = 3 most uncertain questions take the
    fusion.
    """
    import numpy as np

    from run import cascade, fuse_order, uncertainty

    rng = np.random.default_rng(0)
    fs = -np.sort(-rng.random((4, 12)), axis=1)
    t = rng.normal(size=(4, 12))
    ident = np.broadcast_to(np.arange(12), fs.shape)
    assert (fuse_order(fs, t, 0.0) == ident).all()
    assert (fuse_order(fs, t, 1.0)[:, 0] == t.argmax(1)).all()
    tie = np.zeros_like(t)
    tie[:, 5] = 1.0
    assert (fuse_order(fs, tie, 1.0) == [5, *range(5), *range(6, 12)]).all()
    t[:, 2] = np.nan
    o = fuse_order(fs, t, 0.0)
    assert (o == [*(j for j in range(12) if j != 2), 2]).all() and (
        fuse_order(fs, t, 1.0)[:, -1] == 2
    ).all()
    assert fuse_order(
        np.array([[3.0, 2.0, 1.0, 0.5]]),
        np.array([[0.0, 0.1, 10.0, np.nan]]),
        0.5,
    )[0].tolist() == [0, 2, 1, 3]
    first, fused, u = rng.random(9), rng.random(9), rng.random(9)
    assert (cascade(first, fused, u, 0.0) == first).all() and (
        cascade(first, fused, u, 1.0) == fused
    ).all()
    half = cascade(first, fused, u, 0.3)
    top = np.argsort(-u)[:3]
    assert (half[top] == fused[top]).all() and np.delete(
        half, top
    ).tolist() == np.delete(first, top).tolist()
    s = uncertainty(fs)
    assert (
        np.allclose(s["margin"], fs[:, 9] - fs[:, 0])
        and (s["entropy"] > 0).all()
        and (s["entropy"] <= np.log(12) + 1e-9).all()
    )


def test_label_curve_subsets_and_negatives():
    """Check nested_subsets, lc_negatives and lc_batch.

    1% is inside 10% inside 100%; the input order does not matter, the
    seed does; every subset has at least one question. In the batch,
    question 2 has no hard negative and k 7 is larger than the pool, so
    all are drawn, and a hard negative is never relevant. The mask
    covers documents relevant to the row that are not its own positive
    (e.g. doc 2 is question 0's negative and question 2's relevant).
    """
    import random

    from run import lc_batch, lc_negatives, nested_subsets

    qids = [f"q{i}" for i in range(250)]
    s = nested_subsets(qids, (0.01, 0.1, 1.0), 0)
    assert [len(s[p]) for p in (0.01, 0.1, 1.0)] == [2, 25, 250] and sorted(
        s[1.0]
    ) == sorted(qids)
    assert s[1.0][:25] == s[0.1] and s[0.1][:2] == s[0.01]
    assert nested_subsets(list(reversed(qids)), (0.01, 0.1, 1.0), 0) == s
    assert nested_subsets(qids, (0.1,), 1)[0.1] != s[0.1]
    assert nested_subsets(qids[:10], (0.01,), 0)[0.01] != []
    rel = [{1, 4}, {7}, {2, 9}]
    cands = [[0, 1, 2, 3, 4, 5], [7, 8, 1, 4], [9, 2]]
    neg = [lc_negatives(c, r) for c, r in zip(cands, rel)]
    assert neg == [[0, 2, 3, 5], [8, 1, 4], []]
    st = {"rel": rel, "pos": [sorted(r) for r in rel], "neg": neg}
    random.seed(0)
    for _ in range(50):
        cols, fn = lc_batch([0, 1, 2], st, 7)
        assert [c in rel[i] for i, c in enumerate(cols[:3])] == [True] * 3
        owner = [0] * 4 + [1] * 3
        assert len(cols) == 10 and all(
            c not in rel[i] for i, c in zip(owner, cols[3:])
        )
        assert sorted(cols[3:7]) == [0, 2, 3, 5]
        assert fn == [
            [c != r and j in rel[r] for c, j in enumerate(cols)]
            for r in range(3)
        ]
        assert (
            not any(fn[r][r] for r in range(3))
            and fn[2][3 + cols[3:7].index(2)]
        )


def test_label_metrics_hand_example():
    """Check label_metrics against a hand-computed example.

    q1: trec_eval gains are the grades, dcg 2 / log2(3), ideal 2 + 1 /
    log2(3); q3 has its relevant document first, so 1. The top-1 of q1
    is b (grade 0) and of q3 is y. r@1: q1 0 of 2, q3 1 of 1. q3's list
    has 2 documents and p@3 still divides by k. c is outside q1's list,
    which lowers pool recall. Rank scores mean the list order decides
    ties, not doc ids.
    """
    from run import label_metrics

    qrels = {"q1": {"a": 2, "b": 0, "c": 1}, "q2": {"x": 0}, "q3": {"y": 1}}
    order = {"q1": ["b", "a", "d"], "q2": ["x"], "q3": ["y", "z"]}
    m, nd = label_metrics(order, qrels, ks=(1, 3))
    assert (
        m["queries"] == 2 and m["no_relevant"] == 1 and set(nd) == {"q1", "q3"}
    )
    assert nd["q1"] == pytest.approx(
        (2 / math.log2(3)) / (2 + 1 / math.log2(3))
    ) and nd["q3"] == pytest.approx(1.0)
    assert m["ndcg10"] == pytest.approx(50 * (nd["q1"] + 1))
    assert m["p@1"] == m["top1_relevant"] == pytest.approx(50.0)
    assert m["r@1"] == pytest.approx(50.0)
    assert m["p@3"] == pytest.approx(50 * (1 / 3 + 1 / 3))
    assert m["r@3"] == pytest.approx(50 * (1 / 2 + 1))
    assert m["pool_recall"] == pytest.approx(50 * (1 / 2 + 1))
    tie = label_metrics({"q": ["n", "r"]}, {"q": {"r": 1}})[0]
    assert tie["top1_relevant"] == 0.0 and tie["ndcg10"] == pytest.approx(
        100 / math.log2(3)
    )


def test_gpl_margins_scaling():
    """Check that gpl_margins scales each teacher by its margin std.

    Raw margins are gte [[2, 1], [1, 0]] (std 0.7071) and granite [[10,
    -10], [10, -10]] (std 10). The ensemble is the mean of the two
    scaled margins, so each teacher weighs the same whatever its logit
    scale, and it is invariant to a teacher's scale.
    """
    import numpy as np

    from run import gpl_margins

    pos = {"gte": [3.0, 1.0], "granite": [10.0, 0.0]}
    neg = {
        "gte": [[1.0, 2.0], [0.0, 1.0]],
        "granite": [[0.0, 20.0], [-10.0, 10.0]],
    }
    m, sd = gpl_margins(pos, neg, "gte")
    assert sd["gte"] == pytest.approx(0.5**0.5) and sd[
        "granite"
    ] == pytest.approx(10.0)
    assert np.allclose(m, np.array([[2, 1], [1, 0]]) / 0.5**0.5)
    e, _ = gpl_margins(pos, neg, "ensemble")
    assert np.allclose(
        e,
        (np.array([[2, 1], [1, 0]]) / 0.5**0.5 + np.array([[1, -1], [1, -1]]))
        / 2,
    )
    big = (
        {t: [10 * x for x in v] for t, v in pos.items()},
        {t: [[10 * x for x in r] for r in v] for t, v in neg.items()},
    )
    assert np.allclose(gpl_margins(*big, "ensemble")[0], e)


def test_gpl_dedupe():
    """Check that gpl_dedupe drops empty, banned and repeated questions."""
    from run import gpl_dedupe

    rows = [
        ("d1", "What is X?"),
        ("d1", "what is x? "),
        ("d2", "  "),
        ("d2", "Dev Question"),
        ("d2", "other"),
        ("d3", "What is X?"),
    ]
    kept, c = gpl_dedupe(rows, banned={"dev question"})
    assert kept == [("d1", "What is X?"), ("d2", "other")]
    assert c == {
        "generated": 6,
        "empty": 1,
        "dev_test_text": 1,
        "duplicate": 2,
        "kept": 2,
    }


def test_margin_mse_by_hand():
    """Check margin_mse by hand and its micro-batch weighting.

    Cosine margins 0.6 - 0 and 1 - 0 divided by 0.05 give 12 and 20;
    targets 10 and 20 give mean((2^2 + 0^2)) = 2. In gpl_train's
    micro-batches, parts weighted by their share of the batch sum to the
    batch mean.
    """
    from run import margin_mse

    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    p = torch.tensor([[0.6, 0.8], [0.0, 1.0]])
    n = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert margin_mse(
        q, p, n, torch.tensor([10.0, 20.0]), tau=0.05
    ).item() == pytest.approx(2.0)
    q4, p4, n4 = (
        torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
        for _ in range(3)
    )
    t4 = torch.randn(5)
    parts = sum(
        margin_mse(q4[s], p4[s], n4[s], t4[s]) * (s.stop - s.start) / 5
        for s in (slice(0, 2), slice(2, 4), slice(4, 5))
    )
    assert parts.item() == pytest.approx(margin_mse(q4, p4, n4, t4).item())


def test_final_guards(tmp_path):
    """Check the final-test guards on hash, dirty tree and existing output."""
    from run import _final_guards, _sha256

    frozen, prereg, out = (
        tmp_path / "frozen.json",
        tmp_path / "prereg.md",
        tmp_path / "final_test.json",
    )
    frozen.write_text('{"arms": []}')
    prereg.write_text(f"# x\n\nfrozen_sha256: {_sha256(frozen)}\n")
    assert _final_guards(out, frozen, prereg, dirty=False) == _sha256(prereg)
    with pytest.raises(RuntimeError):
        _final_guards(out, frozen, prereg, dirty=True)
    prereg.write_text(f"frozen_sha256: {'0' * 64}\n")
    with pytest.raises(ValueError):
        _final_guards(out, frozen, prereg, dirty=False)
    prereg.write_text("frozen_sha256: TBD\n")
    with pytest.raises(ValueError):
        _final_guards(out, frozen, prereg, dirty=False)
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        _final_guards(out, frozen, prereg, dirty=False)


def test_final_cascade_changes_half():
    """Check that the final cascade changes half the lists.

    Every fused order differs from the first stage, so exactly the
    round(0.5 n) most uncertain lists change.
    """
    import numpy as np

    from run import FT_CASCADE, cascade

    rng = np.random.default_rng(0)
    for n in (2, 7, 10, 323):
        u = rng.random(n)
        ident, fused = (
            np.zeros((n, 5), int),
            np.ones((n, 5), int),
        )
        pick = cascade(np.zeros(n), np.ones(n), u, FT_CASCADE["f"]).astype(
            bool
        )
        lists = np.where(pick[:, None], fused, ident)
        assert (lists != ident).any(1).sum() == round(0.5 * n)
        assert set(np.flatnonzero(pick)) == set(
            np.argsort(-u)[: round(0.5 * n)]
        )


def test_holm_by_hand():
    """Check the Holm adjustment by hand.

    Sorted 0.01, 0.02, 0.03, 0.04 give 4 x 0.01, max(.04, 3 x .02),
    max(.06, 2 x .03), max(.06, .04). The adjusted values are capped at
    1 and monotone.
    """
    from run import holm

    assert holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx(
        [0.06, 0.04, 0.06, 0.06]
    )
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_ranked_ndcg_by_hand():
    """Check ranked_ndcg by hand.

    q1 with trec_eval linear gains: 1 at rank 2, 2 at rank 3; ideal 2 at
    rank 1, 1 at rank 2 (= 0.6199).
    """
    from run import ranked_ndcg

    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"z": 1}}
    v = ranked_ndcg({"q1": ["x", "b", "a"], "q2": ["y"]}, qrels)
    dcg, idcg = 1 / math.log2(3) + 2 / math.log2(4), 2 + 1 / math.log2(3)
    assert v["q1"] == pytest.approx(dcg / idcg) and v["q2"] == 0.0
