"""Query-side LoRA experts on the frozen bge-small: listwise distillation of the teacher scores
over the top-50 fusion candidates of each question. Document embeddings are the cached ones of
the base model and never change."""

import gc
import json
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig

from moe_lora.evaluate import DEVICE, ndcg10
from moe_lora.index import (DENSE_BATCH, DENSE_MODEL, DENSE_QUERY_PROMPT, DENSE_REVISION, MAX_LENGTH, _cache_path, bm25,
                            dev_alpha, search, to_run)
from moe_lora.teacher import candidates, ensemble, teacher_run, znorm

LORA = {"r": 8, "lora_alpha": 16, "target_modules": ["query", "value"], "lora_dropout": 0.0, "use_dora": False, "use_rslora": False}
# Stage A grid (seed 0); every config trains EPOCHS epochs with dev evaluated after each one.
GRID = [{"lr": lr, "tau": tau, "n_neg": n} for lr in (1e-4, 3e-4, 1e-3) for tau in (0.02, 0.05) for n in (0, 256)]
EPOCHS = 8
BATCH = 32
WARMUP = 0.1  # linear warmup over this fraction of the first epoch's steps, then constant LR
T = 1.0  # teacher temperature


def prepare(d, name, qids, teachers, tag):
    """One dataset ready for training on qids (labels: teacher z-scores over the fusion candidates,
    averaged over the teachers) and for the dev evaluation. tag names the dataset in the teacher
    throughput log. Cached teacher scores are read; a missing one is scored on CUDA."""
    alpha, cands = candidates(d, name, qids)
    with open("runs/teacher_dev.json") as f:  # other candidates would not be in the cache and get scored here
        assert alpha == json.load(f)["alpha"][name], "fusion weight differs from the teacher-dev run"
    # z-normalized again after averaging: the mean of two z-scores has a smaller spread, and the
    # target must be as sharp for the ensemble as for one teacher
    z = znorm(ensemble([teacher_run(m, d, cands, tag)[0] for m in teachers]))
    pos = {doc: i for i, doc in enumerate(d["doc_ids"])}
    docs = np.load(_cache_path(DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy"))  # written by candidates()
    dev = list(d["qrels"]["dev"])
    dev_texts = [d["queries"][q] for q in dev]
    return {"alpha": alpha, "texts": [d["queries"][q] for q in qids],
            "idx": torch.tensor([[pos[doc] for doc in z[q]] for q in qids], device=DEVICE),
            "z": torch.tensor([list(z[q].values()) for q in qids], dtype=torch.float32, device=DEVICE),
            "docs": docs, "docs_t": torch.from_numpy(docs).to(DEVICE), "doc_ids": d["doc_ids"],
            "dev_qids": dev, "dev_texts": dev_texts, "dev_qrels": d["qrels"]["dev"], "dev_bm25": bm25(d["docs"], dev_texts)}


def student(seed):
    """bge-small in fp32 with a fresh LoRA (B = 0, so it starts as the base model). Seeds python,
    numpy and torch first, so the seed also fixes the LoRA init, batch order and negatives."""
    from sentence_transformers import SentenceTransformer

    gc.collect()  # the previous student sits in a reference cycle: free it before loading the next
    torch.cuda.empty_cache()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SentenceTransformer(DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE)
    model.max_seq_length = MAX_LENGTH
    model.add_adapter(LoraConfig(**LORA))  # PEFT freezes everything but the LoRA weights
    return model


def embed(model, texts):
    """Query embeddings with gradients, through the same route as encode() in index.dense:
    query prompt, CLS pooling, L2-normalized."""
    from sentence_transformers.util import batch_to_device

    features = batch_to_device(model.preprocess(texts, prompt=DENSE_QUERY_PROMPT), DEVICE)
    return F.normalize(model(features)["sentence_embedding"], dim=-1)


def distill_loss(sim, teacher_z, T, tau):
    """KL(softmax(teacher_z / T) || softmax(sim / tau)), averaged over queries. Columns of sim past
    teacher_z are extra negatives: teacher probability 0, so they only enter the student softmax."""
    p = torch.softmax(teacher_z / T, -1)
    log_q = torch.log_softmax(sim / tau, -1)[:, :teacher_z.shape[1]]
    return F.kl_div(log_q, p, reduction="batchmean")


def train(model, sets, lr, tau, n_neg, epochs):
    """AdamW on the LoRA weights; yields (epoch, mean loss) after each epoch. Batches hold one
    dataset each and the batch order of every epoch is shuffled. Seed through student()."""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    warm = max(1, math.ceil(WARMUP * sum(math.ceil(len(s["texts"]) / BATCH) for s in sets.values())))
    step = 0
    for epoch in range(1, epochs + 1):
        batches = [(name, b) for name, s in sets.items() for b in torch.randperm(len(s["texts"])).split(BATCH)]
        random.shuffle(batches)
        model.train()  # encode() in the dev evaluation leaves the model in eval mode
        total = 0.0
        for name, b in batches:
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / warm)
            s = sets[name]
            q = embed(model, [s["texts"][i] for i in b.tolist()])
            idx = s["idx"][b.to(DEVICE)]
            sim = torch.einsum("bd,bkd->bk", q, s["docs_t"][idx])
            if n_neg:
                # ponytail: uniform random negatives, shared by the batch. A draw that is one of the
                # query's own candidates is masked out; a relevant document outside the top-50 can
                # still be drawn (about n_neg / corpus size per relevant document), mine harder
                # negatives if that starts to hurt.
                neg = torch.randint(len(s["docs_t"]), (n_neg,), device=DEVICE)
                neg_sim = (q @ s["docs_t"][neg].T).masked_fill((idx[:, :, None] == neg).any(1), float("-inf"))
                sim = torch.cat([sim, neg_sim], 1)
            loss = distill_loss(sim, s["z"][b.to(DEVICE)], T, tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        yield epoch, total / len(batches)


def dev_eval(model, sets, hybrid=True):
    """Dev nDCG@10 (x100) per dataset: dense-only over the cached document embeddings (top-1000)
    and hybrid = convex fusion with BM25, alpha re-picked on dev as in the baselines. Also the
    per-query dense values and the macro-average of the dense ones."""
    out = {"dense": {}, "hybrid": {}, "alpha": {}, "per_query": {}}
    for name, s in sets.items():
        q = model.encode(s["dev_texts"], prompt=DENSE_QUERY_PROMPT, batch_size=DENSE_BATCH, normalize_embeddings=True,
                         convert_to_numpy=True)
        res = search(q, s["docs"])
        mean, out["per_query"][name] = ndcg10(s["dev_qrels"], to_run(s["dev_qids"], s["doc_ids"], res))
        out["dense"][name] = 100 * mean
        if hybrid:  # the slow part: skipped where only the dense number is used
            out["alpha"][name], score = dev_alpha(res, s["dev_bm25"], s["dev_qids"], s["doc_ids"], s["dev_qrels"])
            out["hybrid"][name] = 100 * score
    out["macro_dense"] = sum(out["dense"].values()) / len(sets)
    return out
