import hashlib
import math
import sqlite3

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
    with pytest.raises(ValueError, match="share"):
        check_leakage(queries, {**qrels, "dev": {"3": {}}})
    with pytest.raises(ValueError, match="test query texts appear in dev"):
        check_leakage(queries, {**qrels, "test": {"4": {}}})
    with pytest.raises(ValueError, match="dev query texts appear in train"):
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


def test_negative_masking():
    from moe_lora.experts import batch_sim, distill_loss

    docs_t = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(1, 4), dim=-1).requires_grad_()
    idx = torch.tensor([[2, 1, 2]])  # two candidates, the padded slot repeats the first
    mask = torch.tensor([[True, True, False]])
    sim = batch_sim(q, docs_t, idx, torch.tensor([1, 3, 2]))  # negatives: two own candidates and doc 3
    assert sim.shape == (1, 6) and torch.isinf(sim[0, [3, 5]]).all() and torch.isfinite(sim[0, [0, 1, 2, 4]]).all()
    assert torch.equal(batch_sim(q, docs_t, idx), sim[:, :3])  # no negatives: candidates only
    sim.retain_grad()
    distill_loss(sim, torch.tensor([[1.0, -1.0, 7.0]]), 1.0, 0.05, mask).backward()
    assert sim.grad[0, 2] == 0 and (sim.grad[0, [3, 5]] == 0).all()  # padding and masked negatives get no gradient
    assert sim.grad[0, 4] > 0 and torch.isfinite(q.grad).all()


def test_strict_cache(tmp_path, monkeypatch):
    from moe_lora import teacher
    from moe_lora.experts import scored_only

    monkeypatch.setattr(teacher, "CACHE", str(tmp_path))
    model = teacher.ENSEMBLE[0]
    d = {"doc_ids": [f"d{i}" for i in range(50)], "docs": [f"doc {i}" for i in range(50)], "queries": {f"q{i}": f"query {i}" for i in range(20)}}
    cands = {q: {doc: 0.0 for doc in d["doc_ids"]} for q in d["queries"]}  # 1000 pairs
    teacher.score_pairs(model, [], "t")  # creates the cache file and tables
    (path,) = tmp_path.glob("teacher__*.sqlite")
    db = sqlite3.connect(path)
    key = lambda q, doc: hashlib.sha1(f"{d['queries'][q]}\x00doc {doc[1:]}".encode()).hexdigest()
    db.executemany("INSERT INTO s VALUES (?, ?)", [(key(q, doc), float(i)) for q in cands for i, doc in enumerate(cands[q]) if (q, doc) != ("q0", "d3")])
    db.commit()
    run, stats = teacher.teacher_run(model, d, cands, "t")  # 1 missing of 1000: dropped, nothing scored
    assert stats["missing"] == 1 and stats["new"] == 0 and "d3" not in run["q0"] and len(run["q1"]) == 50
    db.execute("DELETE FROM s WHERE k = ?", (key("q5", "d0"),))
    db.commit()
    db.close()
    with pytest.raises(RuntimeError, match="2 of 1000 pairs"):  # past MISSING_MAX: the labels were never produced
        teacher.teacher_run(model, d, cands, "t")
    # two teachers missing different pairs: both pairs leave the lists, order kept
    c = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0}, "q2": {"a": 1.0, "b": 0.5}}
    r1, r2 = {"q1": {"a": 1.0, "c": 3.0}, "q2": {"a": 4.0, "b": 5.0}}, {"q1": {"a": 6.0, "b": 7.0, "c": 8.0}, "q2": {"b": 9.0}}
    out, runs, dropped = scored_only(c, [r1, r2])
    assert out == {"q1": {"a": 3.0, "c": 1.0}, "q2": {"b": 0.5}} and dropped == 2
    assert runs == [{"q1": {"a": 1.0, "c": 3.0}, "q2": {"b": 5.0}}, {"q1": {"a": 6.0, "c": 8.0}, "q2": {"b": 9.0}}]
    full = {"q1": {"c": 1.0, "a": 2.0, "b": 3.0}, "q2": {"b": 1.0, "a": 2.0}}  # nothing missing: same lists, the candidates' order
    out, runs, dropped = scored_only(c, [full, full])
    assert out == c and list(out["q1"]) == ["a", "b", "c"] and list(runs[0]["q1"]) == ["a", "b", "c"] and dropped == 0


def test_peak_memory_keys():
    m = peak_memory(check=False)
    assert set(m) == {"peak_vram_gb", "peak_ram_gb", "device_used_gb", "reserved_now_gb"} and 0 < m["peak_ram_gb"] < 100
    assert (m["device_used_gb"] is None) == (not torch.cuda.is_available())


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


def test_dev_halves():
    from moe_lora.data import dev_halves

    qids = [str(i) for i in range(101)]
    h = dev_halves("scifact", qids)
    assert h == dev_halves("scifact", qids[::-1])  # order-independent
    assert not set(h["select"]) & set(h["report"]) and sorted(h["select"] + h["report"]) == sorted(qids)
    assert abs(len(h["select"]) - len(h["report"])) <= 1
    assert h != dev_halves("fiqa", qids)  # keyed by dataset too


def test_memory_shift():
    from moe_lora.experts import memory

    e = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    keys, res = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1), torch.randn(5, 4)
    assert torch.allclose(memory(e, e, keys, res, k=3, lam=0.0), e, atol=1e-6)  # lambda 0: identity
    # one neighbour (k=1, weight 1): e + lambda * r of the nearest key, re-normalized
    nearest = (e @ keys.T).argmax(1)
    want = torch.nn.functional.normalize(e + 0.5 * res[nearest], dim=-1)
    assert torch.allclose(memory(e, e, keys, res, k=1, lam=0.5), want, atol=1e-6)
    # neighbours come from the base embeddings q, not from the system's e
    q = keys[[4, 4, 4]]
    assert torch.allclose(memory(e, q, keys, res, k=1, lam=0.5), torch.nn.functional.normalize(e + 0.5 * res[4], dim=-1), atol=1e-6)


def test_scale_lora():
    from peft import LoraConfig, get_peft_model

    from moe_lora.experts import scale_lora

    torch.manual_seed(0)
    base = torch.nn.Sequential()
    base.add_module("query", torch.nn.Linear(4, 4))
    x = torch.randn(2, 4)
    ref = base(x).detach()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["query"]))
    torch.nn.init.normal_(model.base_model.model.query.lora_B["default"].weight)  # a trained, non-zero delta
    trained = model(x).detach()
    for lam, want in [(0.0, ref), (1.0, trained), (2.0, ref + 2 * (trained - ref))]:
        scale_lora(model, lam)
        assert torch.allclose(model(x), want, atol=1e-6)
    scale_lora(model, 1.0)
    assert torch.equal(model(x), trained)  # back to the init scale exactly


def test_routed_memory():
    from moe_lora.experts import memory, routed_memory

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    centroids = torch.eye(4)[:2]  # cluster 0 along axis 0, cluster 1 along axis 1
    keys = norm(torch.tensor([[1.0, 0.1, 0, 0], [1.0, -0.1, 0.1, 0], [0.1, 1.0, 0, 0], [0, 1.0, 0.1, 0.1]]))
    labels = torch.tensor([0, 0, 1, 1])
    res = torch.randn(4, 4)
    q = norm(torch.tensor([[1.0, 0.9, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.1, 0.1, 1.0, 1.0]]))  # q0 to cluster 0, nearer key 2 overall
    e = norm(torch.randn(3, 4))
    out = routed_memory(e, q, keys, res, k=4, lam=0.5, labels=labels, centroids=centroids)
    # only the routed cluster's rows: the same as a memory over that cluster's keys alone
    assert torch.allclose(out[0], memory(e[:1], q[:1], keys[:2], res[:2], k=2, lam=0.5)[0], atol=1e-6)
    assert torch.allclose(out[1], memory(e[1:2], q[1:2], keys[2:], res[2:], k=2, lam=0.5)[0], atol=1e-6)
    assert not torch.allclose(out[0], memory(e[:1], q[:1], keys, res, k=4, lam=0.5)[0], atol=1e-4)  # the pooled memory differs
    assert torch.allclose(routed_memory(e, q, keys, res, 2, 0.0, labels, centroids), e, atol=1e-6)  # lambda 0: identity
    # q2 is far from both centroids (cosine 0.07): below the threshold it keeps e exactly
    out = routed_memory(e, q, keys, res, 2, 0.5, labels, centroids, threshold=0.5)
    assert torch.equal(out[2], e[2]) and not torch.allclose(out[:2], e[:2], atol=1e-4)


def test_stratified_subset():
    import numpy as np

    from run import stratified_subset

    groups = np.array([0] * 100 + [1] * 40 + [2] * 7)
    for frac in [0.1, 0.25, 0.5, 1.0]:
        rows = stratified_subset(groups, frac, seed=1)
        assert [int((groups[rows] == g).sum()) for g in range(3)] == [round(frac * 100), round(frac * 40), max(1, round(frac * 7))]
        assert len(set(rows.tolist())) == len(rows) and np.all(np.diff(rows) > 0)  # no repeats, sorted
        assert np.array_equal(rows, stratified_subset(groups, frac, seed=1))  # deterministic
    assert not np.array_equal(stratified_subset(groups, 0.5, 1), stratified_subset(groups, 0.5, 2))
    assert np.array_equal(stratified_subset(groups, 1.0, 3), np.arange(147))


def test_fit_free_snapshots():
    import numpy as np

    from moe_lora.experts import fit_free

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    docs_t = norm(torch.randn(30, 8))
    s = {"docs_t": docs_t, "pool": torch.arange(30), "idx": torch.randint(30, (5, 4)), "z": torch.randn(5, 4),
         "mask": torch.tensor([[True] * 4] * 4 + [[True, True, False, False]])}
    q0 = norm(torch.randn(5, 8)).numpy()
    ref, loss = fit_free(q0, s, steps=10, n_neg=6, chunk=3)
    v, loss2, snaps = fit_free(q0, s, steps=10, n_neg=6, chunk=3, at=[1, 4, 10])
    assert np.array_equal(v, ref) and loss2 == loss and np.array_equal(snaps[10], ref)  # same seed: same fit
    assert snaps[1].shape == q0.shape and not np.allclose(snaps[1], snaps[4])


def test_two_way():
    from run import two_way

    halves = {"a": {"select": ["1", "2"], "report": ["3", "4"]}, "b": {"select": ["5"], "report": ["6"]}}
    mk = lambda v: {"a": dict(zip("1234", v[:4])), "b": dict(zip("56", v[4:]))}
    pq = {"x": mk([1, 1, 0, 0, 1, 0]), "y": mk([0, 0, 1, 1, 0, 1]), "z": mk([1, 1, 0, 0, 1, 0])}  # z ties x
    base = mk([0.5] * 6)
    out = two_way(pq, halves, ref=base)
    assert out["select->report"]["pick"] == "x" and out["report->select"]["pick"] == "y"  # first wins the x/z tie
    r = out["select->report"]
    assert r["picked_on"]["macro"] == 100 and r["reported"] == {"a": 0.0, "b": 0.0, "macro": 0.0}
    assert r["delta"]["macro"] == -50 and out["report->select"]["reported"]["macro"] == 0.0
    assert 0 < r["p"]["macro"] <= 1 and set(r["p"]) == {"a", "b", "macro"}
    assert "ref" not in two_way(pq, halves)["select->report"]


def test_rocchio_csls():
    import numpy as np

    from moe_lora.experts import csls_hub, rocchio

    docs = np.eye(3, dtype=np.float32)
    q = np.array([[0.8, 0.6, 0.0]], dtype=np.float32)
    assert np.allclose(rocchio(q, docs, k=1, a=1.0), q)  # a = 1: unchanged
    assert np.allclose(rocchio(q, docs, k=1, a=0.0), [[1, 0, 0]])  # a = 0: the top document
    want = 0.5 * q + 0.5 * (docs[0] + docs[1]) / 2
    assert np.allclose(rocchio(q, docs, k=2, a=0.5), want / np.linalg.norm(want))
    bank = np.array([[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0]], dtype=np.float32)
    assert np.allclose(csls_hub(docs, bank, k=2, chunk=2), [(1 + 0.6) / 2, (1 + 0.8) / 2, 0.0])


def test_loo_mask_knn():
    from moe_lora.experts import memory
    from run import knn_stats, loo_mask

    torch.manual_seed(0)
    keys = torch.nn.functional.normalize(torch.randn(12, 6), dim=-1)
    res = torch.randn(12, 6)
    rows = torch.arange(3, 9)
    q = keys[rows]  # each query is its own log row: without the mask it is its own nearest neighbour
    mask = loo_mask(rows, len(keys))
    nn, ent, idx = knn_stats(q, keys, k=4, mask=mask)
    assert not (idx == rows.numpy()[:, None]).any()  # never its own row
    other = (q @ keys.T).masked_fill(~mask, -2).max(1).values.numpy()
    assert (nn == other).all() and (nn < 1 - 1e-4).all() and (ent > 0).all() and (ent <= torch.log(torch.tensor(4.0)).item() + 1e-6).all()
    assert (knn_stats(q, keys, k=4)[2][:, 0] == rows.numpy()).all()  # unmasked: itself first
    out = memory(q, q, keys, res, 4, 0.5, mask=mask)
    for i, r in enumerate(rows.tolist()):  # the same as a log with that row deleted
        keep = torch.arange(len(keys)) != r
        assert torch.allclose(out[i], memory(q[i:i + 1], q[i:i + 1], keys[keep], res[keep], 4, 0.5)[0], atol=1e-6)


def test_memory_lambda0_hybrid_equals_base():
    from moe_lora.evaluate import ndcg10
    from moe_lora.experts import memory
    from moe_lora.index import convex, search, to_run

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    docs, e, keys = norm(torch.randn(40, 8)).numpy(), norm(torch.randn(5, 8)), norm(torch.randn(10, 8))
    bm = [{i: float(i % 7 + 1) for i in range(j, 40, 3)} for j in range(5)]
    qids, ids = [f"q{i}" for i in range(5)], [f"d{i}" for i in range(40)]
    qrels = {q: {f"d{(3 * i) % 40}": 1, f"d{(7 * i + 1) % 40}": 2} for i, q in enumerate(qids)}
    base = to_run(qids, ids, convex(search(e.numpy(), docs, 20), bm, 0.7))
    mem = to_run(qids, ids, convex(search(memory(e, e, keys, torch.randn(10, 8), 3, 0.0).numpy(), docs, 20), bm, 0.7))
    # re-normalizing a unit vector moves the last float bits, so scores match to 1e-6 and nDCG exactly
    assert ndcg10(qrels, mem)[1] == ndcg10(qrels, base)[1]
    assert all(mem[q].keys() == base[q].keys() and mem[q][d] == pytest.approx(base[q][d], abs=1e-6) for q in qids for d in base[q])


def test_strata():
    import numpy as np

    from run import strata

    nn = np.array([0.99, 0.5, 0.92, 0.85, 0.7, 0.96, 0.6, 0.91, 0.81, 0.3])
    gain = np.array([2.0, -1.0, 1.0, 0.0, -2.0, 3.0, 0.0, -1.0, 1.0, 0.0])
    table, top = strata(gain, nn)
    assert [q["n"] for q in table["quintiles"]] == [2] * 5
    assert top.tolist() == (nn >= 0.96).tolist() and table["quintiles"][-1]["mean_gain"] == 2.5
    b = table["bins"]
    assert b[">=0.95"]["n"] == 2 and b[">=0.95"]["help"] == 1.0
    assert b["[0.90,0.95)"] == {"n": 2, "mean_gain": 0.0, "help": 0.5, "hurt": 0.5}
    assert b["[0.80,0.90)"]["n"] == 2 and b["<0.80"]["n"] == 4 and b["<0.80"]["hurt"] == 0.5


def test_oracle_targets():
    from moe_lora.experts import batch_sim, distill_loss, oracle_targets

    # two candidates + padding for a; b has no relevant document; c's relevant doc d4 is outside its candidates
    s = {"qids": ["a", "b", "c"], "texts": ["ta", "tb", "tc"], "doc_ids": ["d0", "d1", "d2", "d3", "d4"],
         "idx": torch.tensor([[0, 1, 0], [2, 3, 2], [1, 2, 3]]), "mask": torch.tensor([[True, True, False], [True, True, False], [True, True, True]])}
    qrels = {"a": {"d1": 2, "d0": 1, "d9": 1}, "b": {"d0": 0}, "c": {"d4": 1, "d1": 0}}  # d9 not in the corpus
    new, st = oracle_targets(s, qrels)
    assert new["qids"] == ["a", "c"] and new["texts"] == ["ta", "tc"] and st == {"dropped": 1, "appended": 1, "max_list": 4}
    p = torch.softmax(new["z"].masked_fill(~new["mask"], float("-inf")), -1)
    assert torch.allclose(p.sum(1), torch.ones(2))
    assert torch.allclose(p[0], torch.tensor([1 / 3, 2 / 3, 0, 0])) and torch.allclose(p[1], torch.tensor([0, 0, 0, 1.0]))
    assert new["idx"].tolist() == [[0, 1, 0, 0], [1, 2, 3, 4]]  # appended positive d4 last, a padded with its first candidate
    assert new["mask"].tolist() == [[True, True, False, False], [True, True, True, True]]
    # the loss through these targets is finite, and a random negative that is an appended positive is masked
    q = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1).requires_grad_()
    docs_t = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    sim = batch_sim(q, docs_t, new["idx"], torch.tensor([4]))
    assert torch.isinf(sim[1, 4]) and torch.isfinite(sim[0, 4])
    loss = distill_loss(sim, new["z"], 1.0, 0.05, new["mask"])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()


def test_smoke_docs():
    from run import SMOKE_DOCS, _smoke_docs

    idx = torch.tensor([[3, 1, 3], [1, 2, 0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    assert _smoke_docs(idx, mask) == [3, 1, 2, 0]
    big = torch.arange(2 * SMOKE_DOCS).reshape(2, SMOKE_DOCS)
    assert _smoke_docs(big, torch.ones_like(big, dtype=torch.bool)) == list(range(SMOKE_DOCS))


def test_output_adapter_starts_at_base():
    from moe_lora.experts import OutputAdapter, batch_sim, distill_loss, fit_adapter

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    q = norm(torch.randn(7, 16))
    for kind, r in [("lowrank", 4), ("mlp", None)]:
        a = OutputAdapter(16, kind, r)
        assert torch.equal(a.f(q), torch.zeros_like(q))  # f is exactly 0 at init
        assert torch.equal(a(q), norm(q))  # so the adapter is the base, bit for bit
    # one fit step moves it, and the loss is the distillation of fit_free
    s = {"texts": ["t"] * 7, "docs_t": norm(torch.randn(30, 16)), "pool": torch.arange(30), "idx": torch.randint(30, (7, 4)),
         "z": torch.randn(7, 4), "mask": torch.ones(7, 4, dtype=torch.bool)}
    a = OutputAdapter(16, "lowrank", 4)
    start = distill_loss(batch_sim(a(q), s["docs_t"], s["idx"]), s["z"], 1.0, 0.05, s["mask"]).item()
    losses = [loss for _, loss in fit_adapter(a, {"x": s}, {"x": q}, lr=1e-2, tau=0.05, n_neg=0, epochs=30, chunk=4)]
    assert len(losses) == 30 and not torch.equal(a(q), norm(q)) and losses[-1] < start


def test_train_dropout_flag_sets_backbone_mode():
    from moe_lora.experts import student, train

    model = student(0)
    drops = [m for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0 and "lora" not in n]
    assert drops  # bge-small has active dropout in its frozen backbone
    seen = []
    drops[0].register_forward_pre_hook(lambda m, _: seen.append(m.training))
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    s = {"texts": ["a question", "another one"], "docs_t": norm(torch.randn(10, 384)), "pool": torch.arange(10),
         "idx": torch.tensor([[0, 1, 2], [3, 4, 5]]), "z": torch.randn(2, 3), "mask": torch.ones(2, 3, dtype=torch.bool)}
    for flag in [True, False]:
        seen.clear()
        list(train(model, {"x": s}, lr=1e-4, tau=0.05, n_neg=0, epochs=1, dropout=flag))
        assert seen == [flag] and all(m.training == flag for m in drops)


def test_memory_variants_pca_and_gate():
    from moe_lora.experts import gate, memory, pca_residuals

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    res = torch.randn(40, 8)
    assert torch.allclose(pca_residuals(res, 8), res, atol=1e-5)  # p = full: the residuals back
    assert torch.linalg.matrix_rank(pca_residuals(res, 2) - res.mean(0)) == 2
    keys, e = norm(torch.randn(40, 8)), norm(torch.randn(5, 8))
    s1 = (e @ keys.T).max(1).values
    for soft in [False, True]:
        lam = gate(s1, 0.5, theta=float(s1.max()) + 0.01, soft=soft)  # theta above every similarity
        assert lam.shape == (5, 1) and torch.equal(memory(e, e, keys, res, 4, lam), norm(e))
    assert torch.equal(gate(torch.tensor([0.5, 0.9]), 0.5, 0.8), torch.tensor([[0.0], [0.5]]))
    assert torch.allclose(gate(torch.tensor([0.9]), 0.5, 0.8, soft=True), torch.tensor([[0.25]]))
    # uniform weights: the plain mean of the top-k residuals
    _, i = (e @ keys.T).topk(4, dim=1)
    assert torch.allclose(memory(e, e, keys, res, 4, 1.0, temp=None), norm(e + res[i].mean(1)))


def test_adapter_batches_balanced():
    from moe_lora.experts import adapter_batches

    sets = {"a": {"texts": ["x"] * 2582}, "b": {"texts": ["x"] * 707}, "c": {"texts": ["x"] * 5500}}
    torch.manual_seed(0)
    prop = adapter_batches(sets, 512)
    assert sorted(sum(len(b) for n, b in prop if n == x) for x in sets) == [707, 2582, 5500]
    bal = adapter_batches(sets, 512, balanced=True)
    counts = {x: sum(n == x for n, _ in bal) for x in sets}
    assert counts == {"a": 6, "b": 6, "c": 6} and all(len(b) == 512 for _, b in bal)
    assert len(set(torch.cat([b for n, b in bal if n == "c"]).tolist())) == 6 * 512  # the big one: no repeats
    assert len(set(torch.cat([b for n, b in bal if n == "b"]).tolist())) == 707  # the small one: every question, repeated


def test_memory_diagnostics_helpers():
    from moe_lora.experts import memory
    from moe_lora.teacher import znorm
    from run import loo_mask, md_neighbours, memory_at, subset_mask, zrows

    torch.manual_seed(0)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1)
    keys, res = norm(torch.randn(30, 8)), torch.randn(30, 8)
    q = keys[5:15]
    rows = torch.arange(5, 15)
    # LODO: all three datasets (an all-True column mask) is the standard memory exactly; one source = that log alone
    assert torch.equal(memory(q, q, keys, res, 4, 0.25, mask=torch.ones(30, dtype=torch.bool)[None]), memory(q, q, keys, res, 4, 0.25))
    src = torch.arange(30) >= 12
    assert torch.allclose(memory(q, q, keys, res, 4, 0.25, mask=src[None]), memory(q, q, keys[12:], res[12:], 4, 0.25), atol=1e-6)
    # given neighbours = the dense top-k: the same as memory (also with all-one weight multipliers, and under LOO)
    mask = loo_mask(rows, 30)
    i = md_neighbours(q @ keys.T, None, "dense", 4, rows)
    ref = memory(q, q, keys, res, 4, 0.25, mask=mask)
    assert torch.allclose(memory_at(q, q, keys, res, i, 0.25), ref, atol=1e-6)
    assert torch.allclose(memory_at(q, q, keys, res, i, 0.25, wmul=torch.ones(30)), ref, atol=1e-6)
    assert torch.equal(memory_at(q, q, keys, res, i, 0.25, wmul=torch.zeros(30)), norm(q))  # all weights zero: no shift
    # tf-idf and fused neighbours never return the query's own row in LOO; fused with equal rankings = that ranking
    tf = torch.rand(10, 30)
    tf[torch.arange(10), rows] = 2.0  # own row the most similar
    for space in ["tfidf", "fused"]:
        idx = md_neighbours(q @ keys.T, tf, space, 6, rows)
        assert not (idx == rows[:, None]).any() and idx.shape == (10, 6)
    assert torch.equal(md_neighbours(tf, tf, "fused", 6, rows), md_neighbours(tf, tf, "tfidf", 6, rows))
    # rankings that differ: dense 0,1,2,3 and tf-idf 1,2,3,0 (own row 4 excluded) fuse by RRF to 1,0,...
    d1, t1 = torch.tensor([[0.9, 0.8, 0.7, 0.6, 1.0]]), torch.tensor([[0.1, 0.9, 0.8, 0.7, 1.0]])
    assert md_neighbours(d1, t1, "fused", 4, torch.tensor([4]))[0, :2].tolist() == [1, 0]
    # per-query lambda: rows with 0 stay at base, rows with 0.25 match the scalar memory
    lam = torch.tensor([0.0] * 5 + [0.25] * 5)[:, None]  # queries x 1, as gate() returns
    mixed = memory(q, q, keys, res, 4, lam, mask=mask)
    assert torch.allclose(mixed[:5], norm(q)[:5], atol=1e-6) and torch.allclose(mixed[5:], ref[5:], atol=1e-6)
    # zrows = teacher.znorm on the masked entries; subset_mask keeps round(0.8 n)
    x = torch.randn(3, 6, dtype=torch.float64)
    m = torch.tensor([[True] * 6, [True] * 4 + [False] * 2, [True] * 3 + [False] * 3])
    x[2, :3] = 1.5  # constant row -> 0
    z = zrows(x, m)
    for r in range(3):
        n = int(m[r].sum())
        want = list(znorm({"q": {d: float(x[r, d]) for d in range(n)}})["q"].values())
        assert torch.allclose(z[r, :n], torch.tensor(want, dtype=torch.float64)) and (z[r, n:] == 0).all()
    big = torch.tensor([[True] * 50, [True] * 45 + [False] * 5])
    s = subset_mask(big, 0.8, 0)
    assert s.sum(1).tolist() == [40, 36] and not (s & ~big).any() and torch.equal(s, subset_mask(big, 0.8, 0))


def test_rerank_fuse_and_cascade():
    import numpy as np

    from run import cascade, fuse_order, uncertainty

    rng = np.random.default_rng(0)
    fs = -np.sort(-rng.random((4, 12)), axis=1)  # rows descending, as first_stage_top returns them
    t = rng.normal(size=(4, 12))
    ident = np.broadcast_to(np.arange(12), fs.shape)
    assert (fuse_order(fs, t, 0.0) == ident).all()  # beta 0 reproduces the first stage
    assert (fuse_order(fs, t, 1.0)[:, 0] == t.argmax(1)).all()  # beta 1 is the teacher order
    tie = np.zeros_like(t)
    tie[:, 5] = 1.0
    assert (fuse_order(fs, tie, 1.0) == [5, *range(5), *range(6, 12)]).all()  # teacher ties fall back to first-stage order
    t[:, 2] = np.nan  # uncached: out of the reranking, after it in first-stage order
    o = fuse_order(fs, t, 0.0)
    assert (o == [*(j for j in range(12) if j != 2), 2]).all() and (fuse_order(fs, t, 1.0)[:, -1] == 2).all()
    # beta 0.5 by hand: z over the 3 cached columns only (fs 3,2,1 -> 1.22,0,-1.22; t 0,0.1,10 -> -0.72,-0.70,1.41),
    # fused 0.25,-0.35,0.09 -> order 0,2,1, uncached 3 last; raw-score fusion or z over all 4 columns give 2,0,1
    assert fuse_order(np.array([[3.0, 2.0, 1.0, 0.5]]), np.array([[0.0, 0.1, 10.0, np.nan]]), 0.5)[0].tolist() == [0, 2, 1, 3]
    first, fused, u = rng.random(9), rng.random(9), rng.random(9)
    assert (cascade(first, fused, u, 0.0) == first).all() and (cascade(first, fused, u, 1.0) == fused).all()
    half = cascade(first, fused, u, 0.3)  # round(2.7) = 3 most uncertain take the fusion
    top = np.argsort(-u)[:3]
    assert (half[top] == fused[top]).all() and np.delete(half, top).tolist() == np.delete(first, top).tolist()
    s = uncertainty(fs)
    assert np.allclose(s["margin"], fs[:, 9] - fs[:, 0]) and (s["entropy"] > 0).all() and (s["entropy"] <= np.log(12) + 1e-9).all()


def test_label_curve_subsets_and_negatives():
    import random

    from run import lc_batch, lc_negatives, nested_subsets

    qids = [f"q{i}" for i in range(250)]
    s = nested_subsets(qids, (0.01, 0.1, 1.0), 0)
    assert [len(s[p]) for p in (0.01, 0.1, 1.0)] == [2, 25, 250] and sorted(s[1.0]) == sorted(qids)
    assert s[1.0][:25] == s[0.1] and s[0.1][:2] == s[0.01]  # 1% inside 10% inside 100%
    assert nested_subsets(list(reversed(qids)), (0.01, 0.1, 1.0), 0) == s  # input order does not matter, the seed does
    assert nested_subsets(qids, (0.1,), 1)[0.1] != s[0.1]
    assert nested_subsets(qids[:10], (0.01,), 0)[0.01] != []  # at least one question
    rel = [{1, 4}, {7}, {2, 9}]
    cands = [[0, 1, 2, 3, 4, 5], [7, 8, 1, 4], [9, 2]]
    neg = [lc_negatives(c, r) for c, r in zip(cands, rel)]
    assert neg == [[0, 2, 3, 5], [8, 1, 4], []]
    st = {"rel": rel, "pos": [sorted(r) for r in rel], "neg": neg}
    random.seed(0)
    for _ in range(50):
        cols, fn = lc_batch([0, 1, 2], st, 7)
        assert [c in rel[i] for i, c in enumerate(cols[:3])] == [True] * 3
        owner = [0] * 4 + [1] * 3  # question 2 has no hard negative; k 7 > pool: all drawn
        assert len(cols) == 10 and all(c not in rel[i] for i, c in zip(owner, cols[3:]))  # never a relevant hard negative
        assert sorted(cols[3:7]) == [0, 2, 3, 5]
        # masked: relevant to the row, not its own positive (e.g. doc 2 is question 0's negative and question 2's relevant)
        assert fn == [[c != r and j in rel[r] for c, j in enumerate(cols)] for r in range(3)]
        assert not any(fn[r][r] for r in range(3)) and fn[2][3 + cols[3:7].index(2)]


def test_label_metrics_hand_example():
    from run import label_metrics

    qrels = {"q1": {"a": 2, "b": 0, "c": 1}, "q2": {"x": 0}, "q3": {"y": 1}}
    order = {"q1": ["b", "a", "d"], "q2": ["x"], "q3": ["y", "z"]}
    m, nd = label_metrics(order, qrels, ks=(1, 3))
    assert m["queries"] == 2 and m["no_relevant"] == 1 and set(nd) == {"q1", "q3"}
    # q1: trec_eval gains are the grades: dcg 2 / log2(3), ideal 2 + 1 / log2(3); q3: relevant first -> 1
    assert nd["q1"] == pytest.approx((2 / math.log2(3)) / (2 + 1 / math.log2(3))) and nd["q3"] == pytest.approx(1.0)
    assert m["ndcg10"] == pytest.approx(50 * (nd["q1"] + 1))
    assert m["p@1"] == m["top1_relevant"] == pytest.approx(50.0)  # q1 top-1 b (grade 0), q3 y
    assert m["r@1"] == pytest.approx(50.0)  # q1 0 of 2, q3 1 of 1
    assert m["p@3"] == pytest.approx(50 * (1 / 3 + 1 / 3))  # q3's list has 2 documents, still / k
    assert m["r@3"] == pytest.approx(50 * (1 / 2 + 1))
    assert m["pool_recall"] == pytest.approx(50 * (1 / 2 + 1))  # c is outside q1's list
    tie = label_metrics({"q": ["n", "r"]}, {"q": {"r": 1}})[0]  # rank scores: the list order decides, not doc ids
    assert tie["top1_relevant"] == 0.0 and tie["ndcg10"] == pytest.approx(100 / math.log2(3))


def test_gpl_margins_scaling():
    import numpy as np

    from run import gpl_margins

    pos = {"gte": [3.0, 1.0], "granite": [10.0, 0.0]}
    neg = {"gte": [[1.0, 2.0], [0.0, 1.0]], "granite": [[0.0, 20.0], [-10.0, 10.0]]}
    # raw margins gte [[2, 1], [1, 0]] (std 0.7071), granite [[10, -10], [10, -10]] (std 10)
    m, sd = gpl_margins(pos, neg, "gte")
    assert sd["gte"] == pytest.approx(0.5 ** 0.5) and sd["granite"] == pytest.approx(10.0)
    assert np.allclose(m, np.array([[2, 1], [1, 0]]) / 0.5 ** 0.5)
    e, _ = gpl_margins(pos, neg, "ensemble")  # mean of the two scaled margins: each teacher weighs the same whatever its logit scale
    assert np.allclose(e, (np.array([[2, 1], [1, 0]]) / 0.5 ** 0.5 + np.array([[1, -1], [1, -1]])) / 2)
    big = {t: [10 * x for x in v] for t, v in pos.items()}, {t: [[10 * x for x in r] for r in v] for t, v in neg.items()}
    assert np.allclose(gpl_margins(*big, "ensemble")[0], e)  # invariant to a teacher's scale


def test_gpl_dedupe():
    from run import gpl_dedupe

    rows = [("d1", "What is X?"), ("d1", "what is x? "), ("d2", "  "), ("d2", "Dev Question"), ("d2", "other"), ("d3", "What is X?")]
    kept, c = gpl_dedupe(rows, banned={"dev question"})
    assert kept == [("d1", "What is X?"), ("d2", "other")]
    assert c == {"generated": 6, "empty": 1, "dev_test_text": 1, "duplicate": 2, "kept": 2}


def test_margin_mse_by_hand():
    from run import margin_mse

    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    p = torch.tensor([[0.6, 0.8], [0.0, 1.0]])
    n = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    # cosine margins 0.6 - 0 and 1 - 0 -> / 0.05 = 12 and 20; targets 10 and 20 -> mean((2^2 + 0^2)) = 2
    assert margin_mse(q, p, n, torch.tensor([10.0, 20.0]), tau=0.05).item() == pytest.approx(2.0)
    # gpl_train's micro-batches: parts weighted by their share of the batch sum to the batch mean
    q4, p4, n4 = (torch.nn.functional.normalize(torch.randn(5, 3), dim=-1) for _ in range(3))
    t4 = torch.randn(5)
    parts = sum(margin_mse(q4[s], p4[s], n4[s], t4[s]) * (s.stop - s.start) / 5 for s in (slice(0, 2), slice(2, 4), slice(4, 5)))
    assert parts.item() == pytest.approx(margin_mse(q4, p4, n4, t4).item())


def test_final_guards(tmp_path):
    from run import _final_guards, _sha256

    frozen, prereg, out = tmp_path / "frozen.json", tmp_path / "prereg.md", tmp_path / "final_test.json"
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
    import numpy as np

    from run import FT_CASCADE, cascade

    rng = np.random.default_rng(0)
    for n in (2, 7, 10, 323):
        u = rng.random(n)
        ident, fused = np.zeros((n, 5), int), np.ones((n, 5), int)  # every fused order differs from the first stage
        pick = cascade(np.zeros(n), np.ones(n), u, FT_CASCADE["f"]).astype(bool)
        lists = np.where(pick[:, None], fused, ident)
        assert (lists != ident).any(1).sum() == round(0.5 * n)
        assert set(np.flatnonzero(pick)) == set(np.argsort(-u)[:round(0.5 * n)])


def test_holm_by_hand():
    from run import holm

    # sorted 0.01, 0.02, 0.03, 0.04 -> 4 x 0.01, max(.04, 3 x .02), max(.06, 2 x .03), max(.06, .04)
    assert holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1, monotone


def test_ranked_ndcg_by_hand():
    from run import ranked_ndcg

    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"z": 1}}
    v = ranked_ndcg({"q1": ["x", "b", "a"], "q2": ["y"]}, qrels)
    # q1, trec_eval linear gains: 1 at rank 2, 2 at rank 3; ideal 2 at rank 1, 1 at rank 2 (= 0.6199)
    dcg, idcg = 1 / math.log2(3) + 2 / math.log2(4), 2 + 1 / math.log2(3)
    assert v["q1"] == pytest.approx(dcg / idcg) and v["q2"] == 0.0
