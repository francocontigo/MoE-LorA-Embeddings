"""Query-side LoRA experts on the frozen bge-small.

Query-side LoRA experts on the frozen bge-small: listwise distillation
of the teacher scores over the top-50 fusion candidates of each
question. Document embeddings are the cached ones of the base model and
never change.

JUDGES are the label-free judges on dev: teacher pseudo-qrels over the
dev candidates, observational only, never used for selection or the
gate. GRID is the stage A grid (seed 0); every config trains EPOCHS
epochs with dev evaluated after each one. WARMUP is the fraction of the
first epoch's steps with a linear warmup, then the learning rate stays
constant. T is the teacher temperature.
"""

import gc
import json
import math
import random

import numpy as np
import torch
import torch.nn.functional as functional
from peft import LoraConfig

from moe_lora.evaluate import DEVICE, ndcg10
from moe_lora.index import (
    DENSE_BATCH,
    DENSE_MODEL,
    DENSE_QUERY_PROMPT,
    DENSE_REVISION,
    MAX_LENGTH,
    bm25,
    cache_path,
    dev_alpha,
    search,
    to_run,
)
from moe_lora.teacher import ENSEMBLE, candidates, ensemble, teacher_run, znorm

JUDGES = {
    "gte": ["Alibaba-NLP/gte-reranker-modernbert-base"],
    "granite": ["ibm-granite/granite-embedding-reranker-english-r2"],
    "ensemble": ENSEMBLE,
}
LORA = {
    "r": 8,
    "lora_alpha": 16,
    "target_modules": ["query", "value"],
    "lora_dropout": 0.0,
    "use_dora": False,
    "use_rslora": False,
}
GRID = [
    {"lr": lr, "tau": tau, "n_neg": n}
    for lr in (1e-4, 3e-4, 1e-3)
    for tau in (0.02, 0.05)
    for n in (0, 256)
]
EPOCHS = 8
BATCH = 32
WARMUP = 0.1
T = 1.0


def prepare(d, name, qids, teachers, tag, keep=None):
    """Prepare one dataset for training on qids and dev evaluation.

    One dataset ready for training on qids (labels: teacher z-scores
    over the fusion candidates, averaged over the teachers) and for the
    dev evaluation. tag names the dataset in the teacher throughput log.
    Teacher scores are read from the cache only, never scored here: a
    missing pair is dropped from its candidate list (teacher.MISSING_MAX
    caps how many), counted in missing_pairs. Also the judge
    pseudo-qrels of the dev questions (judge_qrels), from the
    teacher-dev scores. Candidate lists may differ in length (padded to
    equal length, mask False on the padding); a question left with fewer
    than 2 candidates is dropped. keep: a set of doc ids (corpus
    snapshot). Training then sees only those documents: candidate lists
    are filtered to them and random negatives come from pool = their
    indices.

    Training and dev questions share one encoding pass. The fusion
    weight must equal the teacher-dev run's: another alpha gives other
    candidates, which are not in the teacher cache. With keep, the
    candidates come from the full-corpus fusion top-50 minus the
    documents outside the snapshot, not from the top-50 of a fusion over
    the snapshot alone: lists come out shorter, and the BM25 statistics
    and fusion weight still saw the whole corpus. A deliberate
    simplification; the exact version would rebuild both indexes per
    snapshot. A question with a single candidate has no ranking to
    learn. The ensemble target is z-normalized again after averaging:
    the mean of two z-scores has a smaller spread, and the target must
    be as sharp for the ensemble as for one teacher. The teacher-dev tag
    is the bare dataset name. The document embeddings are the cached
    dense ones that candidates() wrote (through index.dense). Padding
    repeats the first candidate: a negative drawn there is masked
    anyway.
    """
    dev = list(d["qrels"]["dev"])
    alpha, cands = candidates(d, name, list(dict.fromkeys([*qids, *dev])))
    dev_cands, cands = {q: cands[q] for q in dev}, {q: cands[q] for q in qids}
    with open("runs/teacher_dev.json") as f:
        if alpha != json.load(f)["alpha"][name]:
            raise ValueError("fusion weight differs from the teacher-dev run")
    if keep is not None:
        cands = {
            q: {doc: v for doc, v in c.items() if doc in keep}
            for q, c in cands.items()
        }
    cands, runs, missing = scored_only(
        cands, [teacher_run(m, d, cands, tag)[0] for m in teachers]
    )
    qids = [q for q in qids if len(cands[q]) >= 2]
    z = znorm(ensemble(runs))
    dev_cands, dev_runs, dev_missing = scored_only(
        dev_cands, [teacher_run(m, d, dev_cands, name)[0] for m in ENSEMBLE]
    )
    dev_runs = dict(zip(ENSEMBLE, dev_runs))
    judge = {
        j: judge_qrels(znorm(ensemble([dev_runs[m] for m in ms])))
        for j, ms in JUDGES.items()
    }
    pos = {doc: i for i, doc in enumerate(d["doc_ids"])}
    docs = np.load(
        cache_path(DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy")
    )
    dev_texts = [d["queries"][q] for q in dev]
    k = max(map(len, z.values()))

    def pad(q):
        """Return the padding length of question q."""
        return k - len(z[q])

    return {
        "alpha": alpha,
        "qids": qids,
        "texts": [d["queries"][q] for q in qids],
        "idx": torch.tensor(
            [
                [pos[doc] for doc in z[q]] + [pos[next(iter(z[q]))]] * pad(q)
                for q in qids
            ],
            device=DEVICE,
        ),
        "z": torch.tensor(
            [list(z[q].values()) + [0.0] * pad(q) for q in qids],
            dtype=torch.float32,
            device=DEVICE,
        ),
        "mask": torch.tensor(
            [[True] * len(z[q]) + [False] * pad(q) for q in qids],
            device=DEVICE,
        ),
        "pool": torch.tensor(sorted(pos[doc] for doc in keep), device=DEVICE)
        if keep is not None
        else torch.arange(len(pos), device=DEVICE),
        "docs": docs,
        "docs_t": torch.from_numpy(docs).to(DEVICE),
        "doc_ids": d["doc_ids"],
        "dev_qids": dev,
        "dev_texts": dev_texts,
        "dev_qrels": d["qrels"]["dev"],
        "dev_bm25": bm25(d["docs"], dev_texts),
        "judge_qrels": judge,
        "missing_pairs": {"train": missing, "dev": dev_missing},
    }


def scored_only(cands, runs):
    """Drop the candidate pairs some teacher run lacks.

    cands without the pairs some teacher run lacks (strict reads leave
    out pairs missing from the cache), and the runs restricted to them
    in candidate order. Returns (cands, runs, number of pairs dropped).
    With nothing missing, the same lists and order as the input.
    """
    out = {
        q: {
            doc: v
            for doc, v in c.items()
            if all(doc in r.get(q, {}) for r in runs)
        }
        for q, c in cands.items()
    }
    dropped = sum(map(len, cands.values())) - sum(map(len, out.values()))
    return (
        out,
        [
            {q: {doc: r[q][doc] for doc in c} for q, c in out.items()}
            for r in runs
        ],
        dropped,
    )


def judge_qrels(z):
    """Build pseudo-qrels from per-query teacher z-scores.

    Pseudo-qrels from per-query teacher z-scores over the candidates:
    grade max(0, round(z)). Documents outside the candidates are
    unjudged, which pytrec_eval counts as grade 0.

    A deliberate simplification: a fixed z-to-grade mapping (round, so
    0.5 -> 0 and 1.5 -> 2), with no calibration to real grades.
    """
    return {
        q: {doc: max(0, int(round(v))) for doc, v in r.items()}
        for q, r in z.items()
    }


def student(seed, lora=LORA, model=DENSE_MODEL, revision=DENSE_REVISION):
    """Build bge-small in fp32 with a fresh LoRA.

    bge-small in fp32 with a fresh LoRA (B = 0, so it starts as the base
    model). Seeds python, numpy and torch first, so the seed also fixes
    the LoRA init, batch order and negatives. lora: the LoraConfig
    arguments (phase 3b capacity arm: LORA_3B); None: no adapter, every
    weight trainable (both-towers). model, revision: another encoder
    (lora-k1-base: bge-base).

    A previous student sits in a reference cycle, so only gc frees it,
    and only if the caller dropped its reference first (model = None
    before model = student(...)). PEFT freezes everything but the LoRA
    weights.
    """
    from sentence_transformers import SentenceTransformer

    gc.collect()
    torch.cuda.empty_cache()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SentenceTransformer(model, revision=revision, device=DEVICE)
    model.max_seq_length = MAX_LENGTH
    if lora is not None:
        model.add_adapter(LoraConfig(**lora))
    return model


def oracle_targets(s, qrels):
    """Rebuild the train targets from the qrels (node A7).

    Supervised control (node A7, breaks the label-free premise: reads
    TRAIN qrels): the train targets of a prepare() set rebuilt from
    teacher.oracle instead of the teacher scores. Each question's list =
    its candidates (padding dropped) + its relevant documents (grade >
    0, in the corpus) missing from them, appended; target probability =
    grade / sum of grades over the relevant ones, 0 for the rest (z =
    log p, -inf where p = 0: still in the student softmax, and never
    drawn as a random negative since batch_sim masks own candidates).
    Padding as prepare(). Questions with no relevant document are
    dropped. Returns the keys qids, texts, idx, z, mask to update s
    with, and stats {"dropped", "appended", "max_list"}.
    """
    from moe_lora.teacher import oracle

    pos = {doc: i for i, doc in enumerate(s["doc_ids"])}
    cands, appended = {}, 0
    for i, q in enumerate(s["qids"]):
        c = [s["doc_ids"][j] for j in s["idx"][i][s["mask"][i]].tolist()]
        extra = [
            doc
            for doc, g in qrels.get(q, {}).items()
            if g > 0 and doc in pos and doc not in set(c)
        ]
        appended += len(extra)
        cands[q] = c + extra
    graded = oracle(cands, qrels)
    keep = [
        i
        for i, q in enumerate(s["qids"])
        if sum(v for v in graded[q].values() if v > 0) > 0
    ]
    qids = [s["qids"][i] for i in keep]
    k = max(len(cands[q]) for q in qids)

    def pad(q):
        """Return the padding length of question q."""
        return k - len(cands[q])

    def logp(r):
        """Return log target probabilities from grades."""
        return [
            math.log(v / sum(x for x in r.values() if x > 0))
            if v > 0
            else float("-inf")
            for v in r.values()
        ]

    dev = s["idx"].device
    return (
        {
            "qids": qids,
            "texts": [s["texts"][i] for i in keep],
            "idx": torch.tensor(
                [
                    [pos[doc] for doc in cands[q]]
                    + [pos[cands[q][0]]] * pad(q)
                    for q in qids
                ],
                device=dev,
            ),
            "z": torch.tensor(
                [logp(graded[q]) + [0.0] * pad(q) for q in qids],
                dtype=torch.float32,
                device=dev,
            ),
            "mask": torch.tensor(
                [[True] * len(cands[q]) + [False] * pad(q) for q in qids],
                device=dev,
            ),
        },
        {
            "dropped": len(s["qids"]) - len(qids),
            "appended": appended,
            "max_list": k,
        },
    )


def scale_lora(model, lam):
    """Scale a trained LoRA's delta by lam (WiSE-FT style).

    WiSE-FT style interpolation of a trained LoRA: every LoRA layer's
    delta is multiplied by lam (0: the base model, 1: the adapter as
    trained) through PEFT's scaling factor.

    PEFT's scaling is set to lam * lora_alpha / r, the init value when
    lam = 1.
    """
    from peft.tuners.lora import LoraLayer

    for m in model.modules():
        if isinstance(m, LoraLayer):
            for a in m.scaling:
                m.set_scale(a, lam)


def lora_modules(model):
    """Return the names of the modules that carry a LoRA.

    Names of the modules that carry a LoRA (to report what a
    target_modules list matched).
    """
    from peft.tuners.lora import LoraLayer

    return [n for n, m in model.named_modules() if isinstance(m, LoraLayer)]


def embed(model, texts):
    """Return query embeddings with gradients.

    Query embeddings with gradients, through the same route as encode()
    in index.dense: query prompt, CLS pooling, L2-normalized.
    """
    from sentence_transformers.util import batch_to_device

    features = batch_to_device(
        model.preprocess(texts, prompt=DENSE_QUERY_PROMPT), DEVICE
    )
    return functional.normalize(model(features)["sentence_embedding"], dim=-1)


def distill_loss(sim, teacher_z, t, tau, mask=None):
    """Return KL(softmax(teacher_z / t) || softmax(sim / tau)).

    The divergence is averaged over queries.

    Columns of sim past teacher_z are extra negatives: teacher
    probability 0, so they only enter the student softmax. mask (same
    shape as teacher_z): False marks padding, out of both softmaxes and
    the gradient.

    The student log-probabilities are set to 0 on the padding: p = 0
    there, and 0 * -inf would be NaN in kl_div.
    """
    k = teacher_z.shape[1]
    if mask is not None:
        teacher_z = teacher_z.masked_fill(~mask, float("-inf"))
        sim = torch.cat(
            [sim[:, :k].masked_fill(~mask, float("-inf")), sim[:, k:]], 1
        )
    p = torch.softmax(teacher_z / t, -1)
    log_q = torch.log_softmax(sim / tau, -1)[:, :k]
    if mask is not None:
        log_q = log_q.masked_fill(~mask, 0.0)
    return functional.kl_div(log_q, p, reduction="batchmean")


def batch_sim(q, docs_t, idx, neg=None):
    """Return the similarities of queries to their candidates.

    Similarities of the query embeddings q to their candidates
    docs_t[idx], followed by the shared negatives neg (document indices)
    if given; a negative that is one of the query's own candidates
    (padding included, which repeats the first one) gets -inf.
    """
    sim = torch.einsum("bd,bkd->bk", q, docs_t[idx])
    if neg is None:
        return sim
    return torch.cat(
        [
            sim,
            (q @ docs_t[neg].T).masked_fill(
                (idx[:, :, None] == neg).any(1), float("-inf")
            ),
        ],
        1,
    )


def train(model, sets, lr, tau, n_neg, epochs, dropout=True, regress=False):
    """Train the LoRA with AdamW; yield (epoch, mean loss) per epoch.

    Batches hold one dataset each and the batch order of every epoch is
    shuffled. Seed through student(). dropout=False keeps the frozen
    backbone in eval mode (no dropout) while the LoRA trains.
    regress=True: loss = mean(1 - cosine) to the per-question targets
    s["free"] (fit_free) instead of the distillation; tau and n_neg are
    then unused.

    The training mode is set again every epoch, because encode() in the
    dev evaluation leaves the model in eval mode. Query and target are
    both unit length, so dot = cosine. A deliberate simplification:
    negatives are uniform random draws shared by the batch. A draw that
    is one of the query's own candidates is masked out; a relevant
    document outside the top-50 can still be drawn (about n_neg / corpus
    size per relevant document). Mine harder negatives if that starts to
    hurt.
    """
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )
    warm = max(
        1,
        math.ceil(
            WARMUP
            * sum(math.ceil(len(s["texts"]) / BATCH) for s in sets.values())
        ),
    )
    step = 0
    for epoch in range(1, epochs + 1):
        batches = [
            (name, b)
            for name, s in sets.items()
            for b in torch.randperm(len(s["texts"])).split(BATCH)
        ]
        random.shuffle(batches)
        model.train(dropout)
        total = 0.0
        for name, b in batches:
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / warm)
            s = sets[name]
            q = embed(model, [s["texts"][i] for i in b.tolist()])
            if regress:
                loss = (1 - (q * s["free"][b.to(DEVICE)]).sum(-1)).mean()
            else:
                neg = (
                    s["pool"][
                        torch.randint(len(s["pool"]), (n_neg,), device=DEVICE)
                    ]
                    if n_neg
                    else None
                )
                sim = batch_sim(q, s["docs_t"], s["idx"][b.to(DEVICE)], neg)
                loss = distill_loss(
                    sim, s["z"][b.to(DEVICE)], T, tau, s["mask"][b.to(DEVICE)]
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        yield epoch, total / len(batches)


def dev_eval(model, sets, hybrid=True):
    """Return dev nDCG@10 (x100) per dataset.

    Dev nDCG@10 (x100) per dataset: dense-only over the cached document
    embeddings (top-1000) and hybrid = convex fusion with BM25, alpha
    re-picked on dev as in the baselines. Also the per-query dense
    values and the macro-average of the dense ones. judge: the same
    dense run scored against each judge's pseudo-qrels (no labels), with
    its macro-average in macro_judge; judged10: percentage of the top-10
    documents that are among the judged candidates.

    A document the student brings into its top-10 from outside the 50
    candidates is unjudged (grade 0): judged10 says how much of the
    judge nDCG is really judged. The candidates are the same for every
    judge. The hybrid run is the slow part and is skipped where only the
    dense number is used.
    """
    out = {
        "dense": {},
        "hybrid": {},
        "alpha": {},
        "per_query": {},
        "judge": {j: {} for j in JUDGES},
        "judged10": {},
    }
    for name, s in sets.items():
        q = model.encode(
            s["dev_texts"],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        res = search(q, s["docs"])
        run = to_run(s["dev_qids"], s["doc_ids"], res)
        mean, out["per_query"][name] = ndcg10(s["dev_qrels"], run)
        out["dense"][name] = 100 * mean
        for j in JUDGES:
            out["judge"][j][name] = 100 * ndcg10(s["judge_qrels"][j], run)[0]
        pool = next(iter(s["judge_qrels"].values()))
        out["judged10"][name] = (
            100
            * sum(
                len(pool[q].keys() & sorted(r, key=r.get, reverse=True)[:10])
                for q, r in run.items()
            )
            / (10 * len(run))
        )
        if hybrid:
            out["alpha"][name], score = dev_alpha(
                res, s["dev_bm25"], s["dev_qids"], s["doc_ids"], s["dev_qrels"]
            )
            out["hybrid"][name] = 100 * score
    out["macro_dense"] = sum(out["dense"].values()) / len(sets)
    out["macro_judge"] = {
        j: sum(v.values()) / len(sets) for j, v in out["judge"].items()
    }
    return out


def fit_free(
    q0, s, lr=3e-3, steps=60, tau=0.05, n_neg=256, seed=0, chunk=512, at=None
):
    """Fit one free query vector per training question.

    Per-question targets (stage 1 of the two-stage arm, EmbedDistill
    style): one free query vector per training question of s, started
    from its base embedding (q0, numpy, rows in the order of s["texts"])
    and fitted with Adam to the phase 3 loss over its candidates
    (teacher z, T, padding masked), with n_neg random negatives from
    s["pool"] per step (masked if one of the question's own candidates).
    Returns (unit vectors, numpy) and the size-weighted mean loss at the
    first and at the last step. at: optional list of step counts
    (1..steps); then also returns {step: unit vectors after that many
    Adam steps}.

    A deliberate simplification: chunks of questions share one Adam
    optimizer and one draw of negatives.
    """
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    out, start, end = [], 0.0, 0.0
    snaps = {a: [] for a in at or []}
    for c in range(0, len(q0), chunk):
        q = torch.tensor(q0[c : c + chunk], device=DEVICE, requires_grad=True)
        idx, z, mask = (
            s["idx"][c : c + chunk],
            s["z"][c : c + chunk],
            s["mask"][c : c + chunk],
        )
        opt = torch.optim.Adam([q], lr=lr)
        for step in range(steps):
            neg = s["pool"][
                torch.randint(
                    len(s["pool"]), (n_neg,), generator=g, device=DEVICE
                )
            ]
            loss = distill_loss(
                batch_sim(
                    functional.normalize(q, dim=-1), s["docs_t"], idx, neg
                ),
                z,
                T,
                tau,
                mask,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step == 0:
                start += loss.item() * len(q)
            if step + 1 in snaps:
                snaps[step + 1].append(
                    functional.normalize(q, dim=-1).detach().cpu().numpy()
                )
        end += loss.item() * len(q)
        out.append(functional.normalize(q, dim=-1).detach().cpu().numpy())
    res = np.concatenate(out), {"start": start / len(q0), "end": end / len(q0)}
    return (
        res
        if at is None
        else (*res, {a: np.concatenate(v) for a, v in snaps.items()})
    )


class OutputAdapter(torch.nn.Module):
    """Learned map on the frozen output query embedding.

    Learned map on the frozen output query embedding (D20, Q-REACT
    style): q' = normalize(q + f(q)). kind "lowrank": f(q) = U V^T q of
    rank r, U zero; "mlp": f(q) = W2 GELU(W1 q), hidden = dim, W2 zero.
    No biases. f is exactly 0 at init, so the adapter starts at
    normalize(q) = base.
    """

    def __init__(self, dim, kind, r=None):
        """Build f with its last layer at zero."""
        super().__init__()

        def linear(i, o):
            """Return a bias-free linear layer."""
            return torch.nn.Linear(i, o, bias=False)

        self.f = (
            torch.nn.Sequential(linear(dim, r), linear(r, dim))
            if kind == "lowrank"
            else torch.nn.Sequential(
                linear(dim, dim), torch.nn.GELU(), linear(dim, dim)
            )
        )
        torch.nn.init.zeros_(self.f[-1].weight)

    def forward(self, q):
        """Return normalize(q + f(q))."""
        return functional.normalize(q + self.f(q), dim=-1)


def adapter_batches(sets, chunk, balanced=False):
    """Return one epoch of fit_adapter's chunks.

    One epoch of fit_adapter's (name, question indices) chunks, in
    shuffled order. Default (proportional): every question of every
    dataset once. balanced: the same number of full chunks per dataset,
    round(total proportional chunks / datasets), cut from reshuffled
    passes over the dataset's questions, so a small dataset repeats
    questions and a large one leaves some out.
    """
    if balanced:
        m = round(
            sum(math.ceil(len(s["texts"]) / chunk) for s in sets.values())
            / len(sets)
        )

        def passes(n):
            """Return m chunks of reshuffled passes over n."""
            return torch.cat(
                [torch.randperm(n) for _ in range(math.ceil(m * chunk / n))]
            )[: m * chunk]

        batches = [
            (name, b)
            for name, s in sets.items()
            for b in passes(len(s["texts"])).split(chunk)
        ]
    else:
        batches = [
            (name, b)
            for name, s in sets.items()
            for b in torch.randperm(len(s["texts"])).split(chunk)
        ]
    random.shuffle(batches)
    return batches


def fit_adapter(
    adapter, sets, q0, lr, tau, n_neg, epochs, chunk=512, balanced=False
):
    """Fit an OutputAdapter with fit_free's loss and batching.

    fit_free's loss and batching with shared parameters: Adam on the
    adapter over chunks of chunk training questions of one dataset (q0
    {name: base embeddings, rows in the order of s["texts"]}), n_neg
    random negatives from s["pool"] per step shared by the chunk,
    teacher z, T, padding masked. Every epoch reshuffles the questions
    and the chunk order (adapter_batches; balanced: equal chunks per
    dataset). Yields (epoch, mean loss). Seed python and torch first.
    """
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        batches = adapter_batches(sets, chunk, balanced)
        total = 0.0
        for name, b in batches:
            s, b = sets[name], b.to(DEVICE)
            neg = (
                s["pool"][
                    torch.randint(len(s["pool"]), (n_neg,), device=DEVICE)
                ]
                if n_neg
                else None
            )
            loss = distill_loss(
                batch_sim(adapter(q0[name][b]), s["docs_t"], s["idx"][b], neg),
                s["z"][b],
                T,
                tau,
                s["mask"][b],
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        yield epoch, total / len(batches)


def rocchio(q, docs, k, a):
    """Move queries toward their top-k documents (Rocchio PRF).

    Vector pseudo-relevance feedback (Rocchio, Li et al. 2108.11044):
    a * q + (1 - a) * mean of the top-k document embeddings of q by dot
    product, re-normalized. numpy, rows are queries.

    The top-k documents are used as a set: order does not change the
    mean.
    """
    top = np.argpartition(-(q @ docs.T), k - 1, axis=1)[:, :k]
    new = a * q + (1 - a) * docs[top].mean(1)
    return new / np.linalg.norm(new, axis=1, keepdims=True)


def csls_hub(docs, bank, k=10, chunk=4096):
    """Return the hubness of each document.

    Hubness of each document (CSLS / querybank normalisation style):
    mean of its top-k cosines to a bank of question embeddings. Score
    with q . d - g * hub(d). numpy, unit rows.
    """
    return np.concatenate(
        [
            np.partition(docs[c : c + chunk] @ bank.T, -k, axis=1)[
                :, -k:
            ].mean(1)
            for c in range(0, len(docs), chunk)
        ]
    )


def memory(e, q, keys, res, k, lam, temp=0.05, mask=None):
    """Move query embeddings by a kNN memory of past questions.

    Non-parametric memory (kNN-LM / kNN-MT style) of past questions:
    each query's neighbours are its top-k keys by cosine of the base
    embeddings (q against keys), weighted by softmax(sim / temp), and
    the query embedding e of the system moves by lam times the weighted
    mean of their residuals res, then is re-normalized. Torch tensors,
    rows are questions. mask (bool, broadcastable to queries x keys):
    False keys are never neighbours (weight 0 when a query has fewer
    than k allowed keys; it needs at least one). temp None: uniform
    weights (mean of the top-k residuals). lam may be a per-query tensor
    (queries x 1, see gate).
    """
    sim = q @ keys.T
    if mask is not None:
        sim = sim.masked_fill(~mask, float("-inf"))
    top, i = sim.topk(k, dim=1)
    w = (
        torch.softmax(top / temp, -1)
        if temp is not None
        else torch.full_like(top, 1 / k)
    )
    return functional.normalize(
        e + lam * torch.einsum("nk,nkd->nd", w, res[i]), dim=-1
    )


def pca_residuals(res, p):
    """Project res onto its top-p principal components.

    res (rows) projected onto its top-p principal components, centred
    with the mean kept: mean + (res - mean) V_p V_p^T. p = the dimension
    gives res back (up to float error).
    """
    mu = res.mean(0)
    v = torch.linalg.svd(res - mu, full_matrices=False).Vh[:p]
    return mu + (res - mu) @ v.T @ v


def gate(s, lam, theta, soft=False):
    """Return a per-query lambda for memory().

    Per-query lambda (queries x 1) for memory(): lam where s >= theta,
    else 0; soft: lam * clip((s - theta) / (1 - theta), 0, 1). s: one
    score per query (e.g. nearest-key cosine).
    """
    g = (
        ((s - theta) / (1 - theta)).clamp(0, 1)
        if soft
        else (s >= theta).to(s.dtype)
    )
    return lam * g[:, None]


def route(q, centroids, threshold=None):
    """Route the rows of q to the nearest centroid by cosine.

    Hard routing of the rows of q (unit length) to the nearest centroid
    by cosine. Returns the cluster index per row and the fallback mask:
    cosine to that centroid below threshold (all False without one).
    """
    cos, c = (q @ functional.normalize(centroids, dim=-1).T).max(1)
    return c, cos < threshold if threshold is not None else torch.zeros_like(
        cos, dtype=torch.bool
    )


def routed_memory(e, q, keys, res, k, lam, labels, centroids, threshold=None):
    """Apply memory() restricted to each query's cluster.

    memory() with each query restricted to the log rows of the cluster
    route() sends it to (labels: cluster of each key); a query sent to
    the fallback keeps e unchanged.
    """
    c, off = route(q, centroids, threshold)
    return torch.where(
        off[:, None],
        e,
        memory(e, q, keys, res, k, lam, mask=c[:, None] == labels[None]),
    )
