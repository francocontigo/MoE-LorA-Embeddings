import hashlib
import random

from datasets import load_dataset

# Hub revisions of mteb/<name>, pinned so document order and splits cannot change under us.
REVISIONS = {
    "nfcorpus": "52ac3f19d3449632d9f00aab0ad34a110fc03816",
    "scifact": "cf10ab6856b15b0e670ef8ae5dae4e266c12d035",
    "fiqa": "5e59eeb3a7df6b85882112b747008547c21587ea",
}
DATASETS = list(REVISIONS)
SCIFACT_DEV_SIZE = 100
SEED = 0
PAIRS = [("train", "dev"), ("train", "test"), ("dev", "test")]


def load(name):
    """Corpus, queries and qrels of one BEIR dataset from the mteb/<name> hub repo.
    Returns doc_ids and docs (title + " " + text, stripped, as BEIR does), queries {qid: text}
    and qrels {split: {qid: {doc_id: grade}}} for train/dev/test. Only queries with qrels exist
    in a split. SciFact has no dev split: 100 train queries move to dev (fixed seed)."""
    hub, rev = f"mteb/{name}", REVISIONS[name]
    corpus = load_dataset(hub, "corpus", split="corpus", revision=rev)
    doc_ids = list(corpus["_id"])
    docs = [f"{t} {x}".strip() for t, x in zip(corpus["title"], corpus["text"])]
    q = load_dataset(hub, "queries", split="queries", revision=rev)
    queries = dict(zip(q["_id"], q["text"]))
    qrels = {}
    for split in ["train", "dev", "test"]:
        if split == "dev" and name == "scifact":
            continue
        rows = load_dataset(hub, "default", split=split, revision=rev)
        qrels[split] = {}
        for qid, did, score in zip(rows["query-id"], rows["corpus-id"], rows["score"]):
            qrels[split].setdefault(str(qid), {})[str(did)] = int(score)
    # The published splits repeat a few query texts across splits (NFCorpus, SciFact). Test stays
    # as published so scores compare to the literature, and dev stays intact against train; the
    # copy is dropped from the earlier split of each pair.
    dropped = {"train": [], "dev": []}

    def drop(a, b):
        texts = {_norm(queries[qid]) for qid in qrels[b]}
        for qid in [qid for qid in qrels[a] if _norm(queries[qid]) in texts]:
            del qrels[a][qid]
            dropped[a].append(qid)

    for split in sorted(qrels.keys() - {"test"}):
        drop(split, "test")
    if name == "scifact":
        dev = random.Random(SEED).sample(sorted(qrels["train"]), SCIFACT_DEV_SIZE)
        qrels["dev"] = {qid: qrels["train"].pop(qid) for qid in dev}
    drop("train", "dev")
    return {"doc_ids": doc_ids, "docs": docs, "queries": queries, "qrels": qrels,
            "dropped": {s: sorted(ids) for s, ids in dropped.items()}}


def dev_halves(name, qids):
    """The dev questions of one dataset split into a "select" half (model selection) and a
    "report" half (every reported number): qids sorted by sha1 of "name:qid", cut in the middle.
    Deterministic and independent of the input order; select has the smaller half."""
    order = sorted(qids, key=lambda q: hashlib.sha1(f"{name}:{q}".encode()).hexdigest())
    return {"select": order[:len(order) // 2], "report": order[len(order) // 2:]}


def _norm(text):
    return text.strip().lower()


def check_leakage(queries, qrels):
    """Raise if two of train/dev/test share a query id or a query text."""
    for a, b in PAIRS:
        shared = qrels[a].keys() & qrels[b].keys()
        if shared:
            raise ValueError(f"{a}/{b} share {len(shared)} query ids, e.g. {sorted(shared)[:3]}")
        texts = {_norm(queries[qid]) for qid in qrels[a]}
        dup = [qid for qid in qrels[b] if _norm(queries[qid]) in texts]
        if dup:
            raise ValueError(f"{len(dup)} {b} query texts appear in {a}, e.g. {dup[:3]}")
