"""Load the BEIR datasets and split their questions.

REVISIONS pins the hub revision of each mteb/<name> repo, so document
order and splits cannot change under us. EXTERNAL pins the held-out
datasets of the external validation (docs/preregistration-external.md):
test split only, never used for any choice.
"""

import hashlib
import random

from datasets import load_dataset

REVISIONS = {
    "nfcorpus": "52ac3f19d3449632d9f00aab0ad34a110fc03816",
    "scifact": "cf10ab6856b15b0e670ef8ae5dae4e266c12d035",
    "fiqa": "5e59eeb3a7df6b85882112b747008547c21587ea",
}
DATASETS = list(REVISIONS)
EXTERNAL = {
    "scidocs": "490848228d0a9ca7a7244f5e77d8fe33e6df6974",
    "arguana": "6c1bcf74b13dfd823aff056b79d4d93e702f19c7",
    "trec-covid": "0724773f091de506941c2108e1647af956de07f7",
    "touche2020": "a34f9a33db75fa0cbb21bb5cfc3dae8dc8bec93f",
}
SCIFACT_DEV_SIZE = 100
SEED = 0
PAIRS = [("train", "dev"), ("train", "test"), ("dev", "test")]


def load(name):
    """Load corpus, queries and qrels of one BEIR dataset.

    Corpus, queries and qrels of one BEIR dataset from the mteb/<name>
    hub repo. Returns doc_ids and docs (title + " " + text, stripped, as
    BEIR does), queries {qid: text} and qrels {split: {qid: {doc_id:
    grade}}} for train/dev/test. Only queries with qrels exist in a
    split. SciFact has no dev split: 100 train queries move to dev
    (fixed seed).

    The published splits repeat a few query texts across splits
    (NFCorpus, SciFact). Test stays as published so scores compare to
    the literature, and dev stays intact against train; the copy is
    dropped from the earlier split of each pair.
    """
    hub, rev = f"mteb/{name}", REVISIONS[name]
    doc_ids, docs, queries = _corpus_queries(hub, rev)
    qrels = {
        split: _qrels(hub, rev, split)
        for split in ["train", "dev", "test"]
        if not (split == "dev" and name == "scifact")
    }
    dropped = {"train": [], "dev": []}

    def drop(a, b):
        """Drop from split a the queries whose text is in b."""
        texts = {_norm(queries[qid]) for qid in qrels[b]}
        for qid in [qid for qid in qrels[a] if _norm(queries[qid]) in texts]:
            del qrels[a][qid]
            dropped[a].append(qid)

    for split in sorted(qrels.keys() - {"test"}):
        drop(split, "test")
    if name == "scifact":
        dev = random.Random(SEED).sample(
            sorted(qrels["train"]), SCIFACT_DEV_SIZE
        )
        qrels["dev"] = {qid: qrels["train"].pop(qid) for qid in dev}
    drop("train", "dev")
    return {
        "doc_ids": doc_ids,
        "docs": docs,
        "queries": queries,
        "qrels": qrels,
        "dropped": {s: sorted(ids) for s, ids in dropped.items()},
    }


def load_external(name, qrels=True):
    """Load a held-out BEIR dataset of the external validation.

    Corpus and queries of one EXTERNAL dataset in the format of load(),
    and qrels {"test": {qid: {doc_id: grade}}} only when qrels is True.
    freeze-external loads with qrels=False and keeps the questions of
    the test split through test_qids, which reads the query ids of the
    qrels file and none of its grades.
    """
    hub, rev = f"mteb/{name}", EXTERNAL[name]
    doc_ids, docs, queries = _corpus_queries(hub, rev)
    return {
        "doc_ids": doc_ids,
        "docs": docs,
        "queries": queries,
        "qrels": {"test": _qrels(hub, rev, "test")} if qrels else None,
    }


def test_qids(name):
    """Return the sorted query ids of an EXTERNAL dataset's test split.

    Only the query-id column of the qrels file is read, so the
    relevance grades stay unseen.
    """
    rows = load_dataset(
        f"mteb/{name}", "default", split="test", revision=EXTERNAL[name]
    )
    return sorted({str(q) for q in rows["query-id"]})


def _corpus_queries(hub, rev):
    """Return doc ids, document texts and {qid: text} of a hub repo.

    Document text is title + " " + text, stripped, as BEIR builds it.
    """
    corpus = load_dataset(hub, "corpus", split="corpus", revision=rev)
    doc_ids = list(corpus["_id"])
    docs = [
        f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])
    ]
    q = load_dataset(hub, "queries", split="queries", revision=rev)
    return doc_ids, docs, dict(zip(q["_id"], q["text"]))


def _qrels(hub, rev, split):
    """Return {qid: {doc_id: grade}} of one qrels split of a hub repo."""
    rows = load_dataset(hub, "default", split=split, revision=rev)
    out = {}
    for qid, did, score in zip(
        rows["query-id"], rows["corpus-id"], rows["score"]
    ):
        out.setdefault(str(qid), {})[str(did)] = int(score)
    return out


def dev_halves(name, qids):
    """Split the dev questions of one dataset into two halves.

    The dev questions of one dataset split into a "select" half (model
    selection) and a "report" half (every reported number): qids sorted
    by sha1 of "name:qid", cut in the middle. Deterministic and
    independent of the input order; select has the smaller half.
    """
    order = sorted(
        qids, key=lambda q: hashlib.sha1(f"{name}:{q}".encode()).hexdigest()
    )
    return {
        "select": order[: len(order) // 2],
        "report": order[len(order) // 2 :],
    }


def _norm(text):
    """Normalize a query text for duplicate detection."""
    return text.strip().lower()


def check_leakage(queries, qrels):
    """Raise if two of train/dev/test share a query id or a query text."""
    for a, b in PAIRS:
        shared = qrels[a].keys() & qrels[b].keys()
        if shared:
            raise ValueError(
                f"{a}/{b} share {len(shared)} query ids, e.g. "
                f"{sorted(shared)[:3]}"
            )
        texts = {_norm(queries[qid]) for qid in qrels[a]}
        dup = [qid for qid in qrels[b] if _norm(queries[qid]) in texts]
        if dup:
            raise ValueError(
                f"{len(dup)} {b} query texts appear in {a}, e.g. {dup[:3]}"
            )
