"""Teacher labels: cross-encoder scores of fusion candidates.

Teacher labels: top-K candidates of the dense+BM25 convex fusion per
query, scored by a cross-encoder. Scores are cached per pair, so any
split (dev now, train later) and any ensemble reuses what was already
scored.

CHUNK is the number of pairs scored between cache commits, so an
interrupted labelling run resumes. MISSING_MAX: strict (cache-only)
reads drop up to this share of missing pairs, since candidate lists
rebuilt on another device can differ by a pair or two at the rank-50
boundary (2 of 275,000 FiQA train pairs on CPU); more than that means
the labels were not produced.

TEACHERS pins the hub revisions; max_length, batch and precision come
from the throughput check on the GTX 1650 under the 2 GB cap (see the
teacher-dev report). The 568M-parameter model runs in fp16 only, because
its fp32 weights alone (2.3 GB) exceed the cap. It was measured at 1.2
pairs/s on the GTX 1650 (about 100 hours to label train), so it is not a
usable teacher here: it is scored on two dev sets only, as a reference
for what a larger teacher would add.

ENSEMBLE is the teacher picked on dev (runs/teacher_dev.json): the mean
of the per-query z-scores of these two models.
"""

import gc
import hashlib
import os
import sqlite3
import time

import numpy as np
import torch

from moe_lora.index import CACHE, bm25, convex, dense, dev_alpha

CANDIDATES = 50
CHUNK = 2048
MISSING_MAX = 0.001

TEACHERS = {
    "cross-encoder/ms-marco-MiniLM-L12-v2": {
        "revision": "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
        "max_length": 512,
        "batch": 32,
        "precision": "fp32",
        "params": 33360897,
    },
    "Alibaba-NLP/gte-reranker-modernbert-base": {
        "revision": "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        "max_length": 512,
        "batch": 16,
        "precision": "fp32",
        "params": 149605633,
    },
    "ibm-granite/granite-embedding-reranker-english-r2": {
        "revision": "d09d3d6971b689bf9c23839e45a470874d46e13a",
        "max_length": 512,
        "batch": 16,
        "precision": "fp32",
        "params": 149605633,
    },
    "BAAI/bge-reranker-v2-m3": {
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "max_length": 512,
        "batch": 8,
        "precision": "fp16",
        "params": 567755777,
        "datasets": ["nfcorpus", "scifact"],
    },
}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
ENSEMBLE = [
    "Alibaba-NLP/gte-reranker-modernbert-base",
    "ibm-granite/granite-embedding-reranker-english-r2",
]


def candidates(d, name, qids, k=CANDIDATES):
    """Return the top-k dense+BM25 fusion documents per query id.

    Top-k documents of the dense+BM25 convex fusion for each query id,
    with alpha picked on the dev split exactly as the baselines pick it.
    qids may come from train or dev, never test. Returns (alpha, {qid:
    {doc_id: fusion score}}). Test pairs may exist in the teacher cache
    (scored by `run.py freeze-test` for the final evaluation only);
    training reads teacher scores only through candidates /
    experts.prepare, which refuse test ids, so those pairs never reach a
    training target.

    Train and dev queries go through one encoding pass; alpha only ever
    sees the dev part.
    """
    if set(qids) & d["qrels"]["test"].keys():
        raise ValueError("test queries cannot be candidates")
    dev = list(d["qrels"]["dev"])
    extra = [q for q in dict.fromkeys(qids) if q not in d["qrels"]["dev"]]
    all_q = dev + extra
    texts = [d["queries"][q] for q in all_q]
    dense_res, bm25_res = dense(d["docs"], texts, name), bm25(d["docs"], texts)
    n = len(dev)
    alpha, _ = dev_alpha(
        dense_res[:n], bm25_res[:n], dev, d["doc_ids"], d["qrels"]["dev"]
    )
    fused = dict(zip(all_q, convex(dense_res, bm25_res, alpha)))
    out = {}
    for q in qids:
        top = sorted(fused[q], key=fused[q].get, reverse=True)[:k]
        out[q] = {d["doc_ids"][i]: fused[q][i] for i in top}
    return alpha, out


def score_pairs(model, pairs, tag, strict=True):
    """Return cross-encoder logits for (query, document) pairs.

    Cross-encoder logits for (query, document) pairs, cached in a sqlite
    file under cache/ named by model, revision, max length and
    precision, keyed by the pair texts. Only pairs not in the cache
    touch the GPU. Returns (scores array, {"scored": n, "seconds": t,
    "new": m, "missing": x}), where n and t are all pairs ever scored
    under this tag on this GPU and the time that took (model loading
    excluded), kept in the cache file so the throughput survives an
    interrupted run, m is the pairs scored in this call (0: everything
    came from the cache) and x the pairs left without a score. strict
    (the default): nothing is scored, a missing pair gets NaN, and more
    than MISSING_MAX of them raises (the labels were never produced);
    only label-train and teacher-dev pass strict=False.

    Throughput rows carry the GPU name, because a rate measured on one
    card says nothing about another (rows written before this tag change
    have no @ and are left out). Pairs are scored longest first: batches
    of similar length pad less, and an OOM shows up at once. NaN or inf
    scores (fp16 overflow) are never cached.
    """
    cfg = TEACHERS[model]
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(
        CACHE,
        f"teacher__{model.replace('/', '__')}__"
        f"{cfg['revision'][:12]}__{cfg['max_length']}__"
        f"{cfg['precision']}.sqlite",
    )
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS s (k TEXT PRIMARY KEY, v REAL)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS t (tag TEXT, n INTEGER, seconds REAL)"
    )
    keys = [hashlib.sha1(f"{q}\x00{p}".encode()).hexdigest() for q, p in pairs]
    known = dict(db.execute("SELECT k, v FROM s"))
    todo = sorted(
        {k: i for i, k in enumerate(keys) if k not in known}.values(),
        key=lambda i: -len(pairs[i][1]),
    )
    if strict and todo:
        missing = sum(k not in known for k in keys)
        if missing > MISSING_MAX * len(keys):
            raise RuntimeError(
                f"{tag} {model}: {missing} of {len(keys)} pairs are "
                "not in the teacher cache; "
                "produce the labels with `run.py label-train` "
                "(train) or `run.py teacher-dev` (dev) first"
            )
        todo = []
    tag = f"{tag}@{
        torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'
    }"
    if todo:
        from sentence_transformers import CrossEncoder

        ce = CrossEncoder(
            model,
            revision=cfg["revision"],
            device="cuda",
            max_length=cfg["max_length"],
            model_kwargs={"dtype": DTYPES[cfg["precision"]]},
        )
        for s in range(0, len(todo), CHUNK):
            t0 = time.time()
            idx = todo[s : s + CHUNK]
            v = ce.predict(
                [pairs[i] for i in idx],
                batch_size=cfg["batch"],
                activation_fn=torch.nn.Identity(),
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float64)
            assert v.shape == (len(idx),), (
                f"{model}: expected one logit per pair, got shape {v.shape}"
            )
            if not np.isfinite(v).all():
                raise FloatingPointError(
                    f"{model}: {int((~np.isfinite(v)).sum())} "
                    f"non-finite scores"
                )
            db.executemany(
                "INSERT OR REPLACE INTO s VALUES (?, ?)",
                [(keys[i], float(x)) for i, x in zip(idx, v)],
            )
            db.execute(
                "INSERT INTO t VALUES (?, ?, ?)",
                (tag, len(idx), time.time() - t0),
            )
            db.commit()
            known.update((keys[i], float(x)) for i, x in zip(idx, v))
            print(
                f"{tag} {model}: {s + len(idx)}/{len(todo)} pairs", flush=True
            )
        del ce
        gc.collect()
        torch.cuda.empty_cache()
    n, seconds = db.execute(
        "SELECT COALESCE(SUM(n), 0), COALESCE(SUM(seconds), 0.0) "
        "FROM t WHERE tag = ?",
        (tag,),
    ).fetchone()
    db.close()
    return (
        np.array([known.get(k, np.nan) for k in keys]),
        {
            "scored": n,
            "seconds": seconds,
            "new": len(todo),
            "missing": sum(k not in known for k in keys),
        },
    )


def fp16_agreement(model, pairs):
    """Compare one model's logits in fp32 and fp16.

    Logits of one model in fp32 and fp16 on the same pairs (uncached,
    one copy on the GPU at a time): NaN count in fp16, max absolute
    difference and Spearman correlation.
    """
    from scipy.stats import spearmanr
    from sentence_transformers import CrossEncoder

    cfg, v = TEACHERS[model], {}
    for prec in ["fp32", "fp16"]:
        ce = CrossEncoder(
            model,
            revision=cfg["revision"],
            device="cuda",
            max_length=cfg["max_length"],
            model_kwargs={"dtype": DTYPES[prec]},
        )
        v[prec] = (
            ce.predict(
                pairs,
                batch_size=cfg["batch"],
                activation_fn=torch.nn.Identity(),
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            .astype(np.float64)
            .reshape(-1)
        )
        del ce
        gc.collect()
        torch.cuda.empty_cache()
    ok = np.isfinite(v["fp16"])
    return {
        "pairs": len(pairs),
        "nan_fp16": int((~ok).sum()),
        "max_abs_diff": float(np.abs(v["fp32"] - v["fp16"])[ok].max())
        if ok.any()
        else None,
        "spearman": float(spearmanr(v["fp32"][ok], v["fp16"][ok]).statistic)
        if ok.sum() > 2
        else None,
    }


def teacher_run(model, d, cands, tag, strict=True):
    """Return {qid: {doc_id: teacher score}} over candidates.

    {qid: {doc_id: teacher score}} over the candidate lists; tag names
    the dataset in the throughput log. strict (see score_pairs): read
    from the cache only, and a missing pair is left out of the run (a
    question with none left is absent).

    A NaN score means the pair is not in the cache (strict); cached
    scores are always finite.
    """
    text = dict(zip(d["doc_ids"], d["docs"]))
    flat = [(q, doc) for q, docs in cands.items() for doc in docs]
    scores, stats = score_pairs(
        model, [(d["queries"][q], text[doc]) for q, doc in flat], tag, strict
    )
    run = {}
    for (q, doc), s in zip(flat, scores):
        if not np.isnan(s):
            run.setdefault(q, {})[doc] = float(s)
    return run, stats


def znorm(run):
    """Return per-query z-normalized scores.

    Per-query z-normalized scores; a query whose scores are all equal
    maps to 0.

    The test is max > min, not std > 0: the std of equal floats can come
    out as a tiny non-zero value.
    """
    out = {}
    for q, r in run.items():
        v = np.array(list(r.values()))
        out[q] = {
            doc: (s - v.mean()) / v.std() if v.max() > v.min() else 0.0
            for doc, s in r.items()
        }
    return out


def ensemble(runs):
    """Average per-query z-normalized scores of several runs.

    Mean of per-query z-normalized scores of several runs over the same
    candidates.
    """
    zs = [znorm(r) for r in runs]
    return {
        q: {doc: sum(z[q][doc] for z in zs) / len(zs) for doc in zs[0][q]}
        for q in zs[0]
    }


def oracle(cands, qrels):
    """Score candidates by their relevance grade.

    Candidates scored by their relevance grade: the best order of the
    list itself.
    """
    return {
        q: {doc: float(qrels.get(q, {}).get(doc, 0)) for doc in docs}
        for q, docs in cands.items()
    }
