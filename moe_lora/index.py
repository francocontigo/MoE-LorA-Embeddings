"""Retrievers and fusion.

Every retriever takes a list of document texts and a list of query texts
and returns, per query, a dict {document index: score} with its top
TOP_K documents.

QUERY_CHUNK is the number of queries scored against the corpus at a
time: it bounds RAM on large query sets. ALPHAS are the convex fusion
weights tried on dev. DENSE_QUERY_PROMPT is the query instruction for
retrieval from the model card; documents get no instruction.
SPARSE_BATCH is 4 because 8 hits the 2 GB cap on 512-token SciFact
batches (the MLM logits are batch x 512 x 30522). MAX_LENGTH is the
number of tokens per document for both models (their configured
maximum).
"""

import hashlib
import os

import bm25s
import numpy as np
import scipy.sparse as sp
import Stemmer
import torch

from moe_lora.evaluate import DEVICE

TOP_K = 1000
QUERY_CHUNK = 512
CACHE = "cache"
ALPHAS = [i / 10 for i in range(11)]

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DENSE_QUERY_PROMPT = (
    "Represent this sentence for searching relevant passages: "
)
DENSE_BATCH = 32
SPARSE_MODEL = (
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill"
)
SPARSE_REVISION = "babf71f3c48695e2e53a978208e8aba48335e3c0"
SPARSE_BATCH = 4
MAX_LENGTH = 512


def bm25(docs, queries, k=TOP_K):
    """Retrieve with bm25s as in its paper's BEIR table.

    bm25s as in its paper's BEIR table: Lucene variant, k1=1.5, b=0.75,
    English stopwords, Snowball English stemmer (the defaults of
    bm25-benchmarks/benchmark/on_bm25s.py).

    bm25s pads the top-k with arbitrary zero-score documents when fewer
    than k match; those are not retrieved documents and must not reach
    the fusion, so they are dropped.
    """
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    retriever.index(
        bm25s.tokenize(
            docs, stopwords="en", stemmer=stemmer, show_progress=False
        ),
        show_progress=False,
    )
    q = bm25s.tokenize(
        queries, stopwords="en", stemmer=stemmer, show_progress=False
    )
    idx, scores = retriever.retrieve(
        q, k=min(k, len(docs)), show_progress=False
    )
    return [
        {i: s for i, s in zip(ii.tolist(), ss.tolist()) if s > 0}
        for ii, ss in zip(idx, scores)
    ]


def dense(docs, queries, cache_name, k=TOP_K):
    """Retrieve with bge-small-en-v1.5 (fp32, normalized embeddings).

    bge-small-en-v1.5 in fp32, normalized embeddings, cosine = dot
    product. Document embeddings are cached in cache/, keyed by model
    revision, max length and document texts.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
    )
    model.max_seq_length = MAX_LENGTH
    path = cache_path(DENSE_MODEL, DENSE_REVISION, cache_name, docs, "npy")
    if os.path.exists(path):
        d = np.load(path)
    else:
        d = model.encode(
            docs,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        np.save(path, d)
    assert d.shape[0] == len(docs), f"stale cache {path}"
    q = model.encode(
        queries,
        prompt=DENSE_QUERY_PROMPT,
        batch_size=DENSE_BATCH,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    del model
    torch.cuda.empty_cache()
    return search(q, d, k)


def doc_embeddings(model_name, revision, cache_name, docs, cache=True):
    """Return normalized fp32 document embeddings of an encoder.

    Normalized fp32 document embeddings of another encoder
    (lora-k1-base: bge-base), cached as dense() caches bge-small's
    (cache_path keyed by model, revision, max length and texts).
    cache=False: neither read nor written (smoke subsamples).

    The batch size is fixed at 8: bge-base at 512 tokens and batch 32
    ran out of the 1.75 GB cap on the T4 (kernel moe-lora-b1-base v1). A
    deliberate simplification.
    """
    from sentence_transformers import SentenceTransformer

    path = cache_path(model_name, revision, cache_name, docs, "npy")
    if cache and os.path.exists(path):
        d = np.load(path)
        assert d.shape[0] == len(docs), f"stale cache {path}"
        return d
    model = SentenceTransformer(model_name, revision=revision, device=DEVICE)
    model.max_seq_length = MAX_LENGTH
    d = model.encode(
        docs, batch_size=8, normalize_embeddings=True, convert_to_numpy=True
    )
    del model
    torch.cuda.empty_cache()
    if cache:
        np.save(path, d)
    return d


def search(q, d, k=TOP_K):
    """Return the top-k documents by dot product (numpy).

    Top-k documents by dot product of query embeddings q with document
    embeddings d (numpy).
    """
    return [
        r
        for s in range(0, len(q), QUERY_CHUNK)
        for r in _top_k(q[s : s + QUERY_CHUNK] @ d.T, k)
    ]


def learned_sparse(docs, queries, cache_name, k=TOP_K):
    """Retrieve with opensearch doc-v3-distill.

    opensearch doc-v3-distill through SparseEncoder in fp32: documents
    go through the model, queries only through tokenizer + IDF weights
    (the model's query route). Score = dot product. Document vectors are
    cached in cache/, keyed like the dense ones.
    """
    from sentence_transformers import SparseEncoder

    model = SparseEncoder(
        SPARSE_MODEL, revision=SPARSE_REVISION, device=DEVICE
    )
    model.max_seq_length = MAX_LENGTH
    path = cache_path(SPARSE_MODEL, SPARSE_REVISION, cache_name, docs, "npz")
    if os.path.exists(path):
        d = sp.load_npz(path)
    else:
        d = _to_scipy(
            model.encode_document(
                docs,
                batch_size=SPARSE_BATCH,
                convert_to_sparse_tensor=True,
                save_to_cpu=True,
            )
        )
        sp.save_npz(path, d)
    assert d.shape[0] == len(docs), f"stale cache {path}"
    q = _to_scipy(
        model.encode_query(
            queries, batch_size=DENSE_BATCH, convert_to_sparse_tensor=True
        )
    )
    del model
    torch.cuda.empty_cache()
    return [
        {i: s for i, s in r.items() if s > 0}
        for c in range(0, q.shape[0], QUERY_CHUNK)
        for r in _top_k((q[c : c + QUERY_CHUNK] @ d.T).toarray(), k)
    ]


def rrf(a, b, k=60):
    """Fuse two runs by reciprocal rank fusion.

    Reciprocal rank fusion of two runs (lists of {doc: score}), rank
    starting at 1.
    """
    fused = []
    for x, y in zip(a, b):
        f = {}
        for run in (x, y):
            for rank, doc in enumerate(
                sorted(run, key=run.get, reverse=True), 1
            ):
                f[doc] = f.get(doc, 0.0) + 1.0 / (k + rank)
        fused.append(f)
    return fused


def convex(dense_run, sparse_run, alpha):
    """Fuse two runs convexly over min-max normalized scores.

    alpha * dense + (1 - alpha) * sparse over per-query min-max
    normalized scores; a document missing from one run's top-k counts as
    0 for that run.
    """
    fused = []
    for x, y in zip(dense_run, sparse_run):
        x, y = _minmax(x), _minmax(y)
        fused.append(
            {
                doc: alpha * x.get(doc, 0.0) + (1 - alpha) * y.get(doc, 0.0)
                for doc in x.keys() | y.keys()
            }
        )
    return fused


def dev_alpha(dense_run, other_run, qids, doc_ids, dev_qrels):
    """Pick the convex fusion weight on the dev split.

    Convex fusion weight picked on the dev split: runs and qids must be
    the dev queries only. Returns (alpha, dev nDCG@10).
    """
    from moe_lora.evaluate import pick_weight

    return pick_weight(
        ALPHAS,
        lambda a: to_run(qids, doc_ids, convex(dense_run, other_run, a)),
        dev_qrels,
    )


def to_run(qids, doc_ids, results):
    """Convert per-query results to a pytrec_eval run.

    Per-query {document index: score} to the pytrec_eval run {qid:
    {doc_id: score}}.
    """
    return {
        qid: {doc_ids[i]: float(s) for i, s in r.items()}
        for qid, r in zip(qids, results)
    }


def _minmax(run):
    """Min-max normalize the scores of one query's run.

    A sparse retriever that matched nothing contributes nothing (an
    empty run maps to an empty dict); equal scores map to 1.0.
    """
    if not run:
        return {}
    lo, hi = min(run.values()), max(run.values())
    return {
        doc: (s - lo) / (hi - lo) if hi > lo else 1.0 for doc, s in run.items()
    }


def _top_k(scores, k):
    """Return the top-k columns of each row of scores, best first."""
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top = np.take_along_axis(scores, idx, 1)
    order = np.argsort(-top, axis=1, kind="stable")
    idx, top = (
        np.take_along_axis(idx, order, 1),
        np.take_along_axis(top, order, 1),
    )
    return [dict(zip(i.tolist(), s.tolist())) for i, s in zip(idx, top)]


def _to_scipy(t):
    """Convert a sparse torch tensor to a scipy CSR matrix."""
    t = t.coalesce().cpu()
    rows, cols = t.indices().numpy()
    return sp.csr_matrix(
        (t.values().numpy(), (rows, cols)), shape=tuple(t.shape)
    )


def cache_path(model, revision, cache_name, docs, ext):
    """Return the cache file path of a model's document vectors.

    The key covers everything that changes the vectors: model revision,
    max length, and the document texts in order (so a reordered or
    edited corpus cannot load a stale file).
    """
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1(
        "\x00".join([revision, str(MAX_LENGTH), *docs]).encode()
    ).hexdigest()[:12]
    return os.path.join(
        CACHE, f"{model.replace('/', '__')}__{cache_name}__{key}.{ext}"
    )
