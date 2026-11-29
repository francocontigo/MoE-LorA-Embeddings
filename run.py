"""Command-line entry point of every experiment phase.

Each phase of the research is one subcommand (see the argparse choices
at the bottom); every command writes runs/<name>.json (smoke variants
write cache/*_smoke.json instead, so smoke numbers never reach runs/).
Notes on the module constants, by block:

PUBLISHED holds the published nDCG@10 on the test split: the bm25s paper
(arXiv 2407.03618, Table 3, Lucene k1=1.5 b=0.75), and the
bge-small-en-v1.5 and opensearch doc-v3-distill model cards.

GATE_POINTS and GATE_DATASETS are the phase 2 gate: beat the best base
hybrid on dev by GATE_POINTS on at least GATE_DATASETS of the three
datasets. FP16_SAMPLE is the number of pairs for the fp32-vs-fp16
agreement check.

K1_SEEDS exclude the stage A seed, so no gate run is the one the
selection picked. A K1_TEACHERS value of None means teacher.ENSEMBLE.
SNAPSHOT is the share of each corpus the drift adapter trains on; the
rest is indexed "later". The deeper depths of fusion-dev serve recall
and oracle only.

Phase 3b grids select on the select half of dev at seed 0, then run the
pick with K1_SEEDS. WISE scales the LoRA delta of the phase 3 adapters
(1 = phase 3 itself, kept so wise never drops below k1 by construction).
LORA_3B targets every linear layer of the BERT encoder on the query
path; the pooler (pooler.dense) is not matched.

Phase 4 (memory experts) selects on the select half of dev and reports
every number on report. In MOE_K, K = 1 is one pooled memory with the
fallback threshold, so the pick may say groups do not help.
MOE_THRESHOLDS: fallback below this percentile of the train questions'
cosine to their own centroid. MOE_CLUSTER_LAMS: lambda per cluster, 0 =
base fallback for that cluster (first wins ties). FREE_STEPS are the
snapshots of the free-vector fit read by free-ceiling (500 = the 6.1
reading).

memory-variants (outside review after D21) was fixed before any number
was computed. MV_K_OTHERS: PCA and gates run only at k 50 (memory_lab's
pick) to fit 30 minutes of CPU, temperatures at both k; a deliberate
cut.

Controls for the phase 3b negative (signal, recipe or scale?) are
flagged diagnostics, and two of them break the premise. CONTROL_EPOCHS:
lora-supervised and lora-k1-base evaluate dev after every epoch up to
this many. BT_DOC_LEN applies to both-towers training only (evaluation
encodes at MAX_LENGTH): 512-token documents with gradients do not fit 2
GB. SMOKE_QUESTIONS and SMOKE_DOCS are the train questions and encoded
documents per dataset under --smoke. ADAPTER_EPOCHS, ADAPTER_EVERY: dev
is evaluated every ADAPTER_EVERY epochs up to ADAPTER_EPOCHS.

memory-diagnostics (after memory-variants) fixed its rule before any
number was computed. MD_K, MD_LAM, MD_T are memory_lab's dense pick,
fixed. MD_SUBSET_FRAC 0.8 keeps 40 of 50 candidates.

rerank-dev (premises changed: the owner allows the teacher at query
time) fixed its rule before any number. RR_MEMORY is memory_lab's dense
pick, fixed. RR_ENTROPY_T is the softmax temperature of the entropy
signal: the memory's T, not tuned.

Block L (D22): labels as references and curves. The label curve is cut
to fit the 3 h Kaggle budget (the full design, about 4-5 T4 hours, is
LC_EPOCHS 3, LC_SEEDS 3 / 2 / 2, LC_TUNE_LR_SMALL True); the cost: epoch
3 untested, 2 seeds at p = 1 and 1 below it, and small p reuse the p = 1
lr. LC_MIN_STEPS is the number of training steps over LC_EPOCHS for
every fraction: an epoch repeats the subset to reach it. With
LC_TUNE_LR_SMALL False, fractions below 1.0 train at the lr of the p =
1.0 pick (epochs still picked per fraction). LC_CUTS is written to
settings.cuts. LC_VRAM_GB: D22 lifts the 2 GB cap, for 32 questions x 8
documents per step with gradients (T4: 16 GB).

Block L2 (D22, research log 10.0): GPL-style label-free domain
adaptation (Wang et al., NAACL 2022, "GPL: Generative Pseudo Labeling
for Unsupervised Domain Adaptation of Dense Retrieval"): questions
generated from the corpus, hard negatives from the base dense index,
cross-encoder margins, MarginMSE on both towers, corpus re-indexed. No
qrels in training. The GPL_GEN model card declares no licence (T5-base,
Apache-2.0, fine-tuned on MS MARCO, whose terms are research-only). The
generator repo ships only spiece.model, which needs sentencepiece (not
installed); t5-base (Apache-2.0, GPL_TOKENIZER) has the same
spiece.model (sha256
d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86) plus a
tokenizer.json. GPL_GEN_ARGS are the BEIR QueryGenerator defaults, which
GPL calls. GPL_GEN_INPUT is the number of document tokens fed to the
generator (BEIR: the T5 maximum) and GPL_GEN_BATCH the documents per
generate(). GPL_DOCS holds the sampled documents per dataset (absent:
every document). The full-scale design is {"fiqa": 12000}, GPL_LABELS
("ensemble", "gte"), GPL_EPOCHS 2, GPL_SEEDS K1_SEEDS[:3]: a later run
only changes these constants (GPL_CUTS, written to settings.cuts of both
JSONs, records why they differ). Negatives are drawn from the base dense
top-GPL_NEG_DEPTH, source document excluded. With GPL_EPOCHS, dev is
evaluated every half epoch. GPL_TAU: the student score is cosine /
GPL_TAU (BT_TAU), so a cosine margin lives on the scale of the
std-scaled teacher margins. GPL_VRAM_GB: D22 dropped the 2 GB premise,
so no gradient checkpointing in gpl-train. GPL_MICRO is the number of
questions per forward/backward inside a batch (gradients accumulated,
same batch-mean gradient): a 32-question step without checkpointing
measured about 0.38 GB per question on CPU (fp32, 256-token documents),
about 12 GB at 32, too close to the cap.

Final test (docs/preregistration.md): freeze-test fixes every system on
train and dev, and final-test reads the test qrels once. FT_SMOKE is per
dataset; its k is the candidate list length (CPU teachers).
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from importlib.metadata import version

from moe_lora.evaluate import cap_vram, ndcg10, peak_memory, pick_weight

PUBLISHED = {
    "bm25": {"nfcorpus": 32.1, "scifact": 68.7, "fiqa": 25.1},
    "dense": {"nfcorpus": 34.3, "scifact": 71.3, "fiqa": 40.3},
    "sparse": {"nfcorpus": 34.5, "scifact": 70.8, "fiqa": 35.6},
}
GATED = ["bm25", "dense"]
TOLERANCE = 0.5
LIBS = [
    "torch",
    "sentence-transformers",
    "transformers",
    "bm25s",
    "PyStemmer",
    "datasets",
    "pytrec-eval-terrier",
    "numpy",
    "scipy",
    "peft",
]


def baselines():
    """Run the phase 1 baselines and check them against the papers.

    BM25, dense and learned sparse retrieval per dataset, with RRF and
    convex fusions of dense with each of the other two (alpha picked on
    dev), scored on test and written to runs/baselines.json; BM25 and
    dense are gated against PUBLISHED within TOLERANCE. Dev and test
    queries run in one pass, so documents are encoded once. git_dirty
    ignores runs/, which is output.
    """
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import (
        bm25,
        convex,
        dense,
        dev_alpha,
        learned_sparse,
        rrf,
        to_run,
    )

    out = {
        "ndcg10_test": {},
        "per_query_test": {},
        "alpha": {},
        "ndcg10_dev_at_alpha": {},
        "queries": {},
        "corpus": {},
        "dropped_duplicate_queries": {},
        "seconds": {},
    }
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        out["corpus"][name] = len(d["docs"])
        out["queries"][name] = {s: len(q) for s, q in d["qrels"].items()}
        out["dropped_duplicate_queries"][name] = d["dropped"]
        dev, test = d["qrels"]["dev"], d["qrels"]["test"]
        qids = list(dev) + list(test)
        texts = [d["queries"][q] for q in qids]
        seconds = {"load": time.time() - t0}

        results = {}
        for system, fn in [
            ("bm25", lambda: bm25(d["docs"], texts)),
            ("dense", lambda: dense(d["docs"], texts, name)),
            ("sparse", lambda: learned_sparse(d["docs"], texts, name)),
        ]:
            t0 = time.time()
            results[system] = fn()
            seconds[system] = time.time() - t0

        t0 = time.time()
        n_dev = len(dev)

        def score(res, qrels):
            """Score the test part of a run."""
            return ndcg10(
                qrels, to_run(qids[n_dev:], d["doc_ids"], res[n_dev:])
            )

        runs = dict(results)
        for other in ["bm25", "sparse"]:
            runs[f"dense+{other}_rrf"] = rrf(results["dense"], results[other])
            alpha, dev_score = dev_alpha(
                results["dense"][:n_dev],
                results[other][:n_dev],
                qids[:n_dev],
                d["doc_ids"],
                dev,
            )
            out["alpha"].setdefault(f"dense+{other}_convex", {})[name] = alpha
            out["ndcg10_dev_at_alpha"].setdefault(f"dense+{other}_convex", {})[
                name
            ] = 100 * dev_score
            runs[f"dense+{other}_convex"] = convex(
                results["dense"], results[other], alpha
            )
        for system, res in runs.items():
            mean, per_query = score(res, test)
            out["ndcg10_test"].setdefault(system, {})[name] = 100 * mean
            out["per_query_test"].setdefault(system, {})[name] = per_query
        seconds["fusion_and_eval"] = time.time() - t0
        out["seconds"][name] = seconds
        print(name, {k: round(v, 1) for k, v in seconds.items()}, flush=True)

    out.update(peak_memory())
    out["git_commit"] = _git("rev-parse", "HEAD")
    out["git_dirty"] = bool(
        _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
    )
    out["versions"] = {lib: version(lib) for lib in LIBS}
    from moe_lora.data import REVISIONS
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_REVISION,
        MAX_LENGTH,
        SPARSE_BATCH,
        SPARSE_MODEL,
        SPARSE_REVISION,
    )

    out["revisions"] = {
        **{f"mteb/{n}": r for n, r in REVISIONS.items()},
        DENSE_MODEL: DENSE_REVISION,
        SPARSE_MODEL: SPARSE_REVISION,
    }
    out["settings"] = {
        "dense_batch": DENSE_BATCH,
        "sparse_batch": SPARSE_BATCH,
        "max_length": MAX_LENGTH,
        "precision": "fp32",
    }
    os.makedirs("runs", exist_ok=True)
    with open("runs/baselines.json", "w") as f:
        json.dump(out, f, indent=1)

    print(
        f"\n{'system':<22}{'dataset':<10}{'nDCG@10':>8}"
        f"{'published':>10}{'diff':>7} "
        " gate"
    )
    for system, by_ds in out["ndcg10_test"].items():
        for name, v in by_ds.items():
            pub = PUBLISHED.get(system, {}).get(name)
            if pub is None:
                print(f"{system:<22}{name:<10}{v:>8.2f}")
                continue
            gate = (
                ("PASS" if abs(v - pub) <= TOLERANCE else "FAIL")
                if system in GATED
                else "info"
            )
            print(
                f"{system:<22}{name:<10}{v:>8.2f}{pub:>10.1f}{v - pub:>+7.2f} "
                f" {gate}"
            )
    print("\nalpha (dev):", out["alpha"])
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB"
    )


GATE_POINTS = 1.0
GATE_DATASETS = 2
FP16_SAMPLE = 512


def teacher_dev():
    """Rerank the dev top-50 candidates with each teacher.

    Rerank the dev top-50 of the dense+BM25 fusion with each candidate
    teacher. Dev split only: no test query or test label is used here.

    The best base hybrid nDCG@10 on dev is read from runs/baselines.json
    as reference only. fp16 safety on this card: fp16 is compared
    against fp32 on the models small enough to run both ways. The train
    labelling time is estimated at the dev-measured rate: per dataset,
    else the model's overall rate. The VRAM peak recorded per teacher is
    that teacher's; the RAM peak is process-wide so far. Then (a) the
    ensemble of the two teachers with the best mean dev nDCG@10 over the
    three datasets (only teachers scored on all three), and (b) each
    teacher or ensemble mixed with the fusion score, the weight picked
    on the same dev set.
    """
    cap_vram()
    import torch

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import ALPHAS, convex
    from moe_lora.teacher import (
        CANDIDATES,
        TEACHERS,
        candidates,
        ensemble,
        fp16_agreement,
        oracle,
        teacher_run,
    )

    with open("runs/baselines.json") as f:
        ref = json.load(f)["ndcg10_dev_at_alpha"]
    best_base = {n: max(ref[s][n] for s in ref) for n in DATASETS}

    out = {
        "candidates": CANDIDATES,
        "alpha": {},
        "queries_dev": {},
        "queries_train": {},
        "best_base_hybrid_dev": best_base,
        "ndcg10_dev": {},
        "per_query_dev": {},
        "mix_weight": {},
        "teachers": {},
        "seconds": {},
    }

    def record(row, name, run):
        """Record dev nDCG@10 of a run in row for name."""
        mean, per_query = ndcg10(data[name][0]["qrels"]["dev"], run)
        out["ndcg10_dev"].setdefault(row, {})[name] = 100 * mean
        out["per_query_dev"].setdefault(row, {})[name] = per_query

    data = {}
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        dev = d["qrels"]["dev"]
        out["alpha"][name], cands = candidates(d, name, list(dev))
        data[name] = (d, cands)
        out["queries_dev"][name], out["queries_train"][name] = (
            len(dev),
            len(d["qrels"]["train"]),
        )
        record("fusion (dense+bm25 convex, top-50)", name, cands)
        record("oracle ceiling of the top-50", name, oracle(cands, dev))
        out["seconds"][f"candidates_{name}"] = time.time() - t0
        print(name, "candidates ready", flush=True)

    d, cands = data["fiqa"]
    text = dict(zip(d["doc_ids"], d["docs"]))
    sample = [(d["queries"][q], text[doc]) for q in cands for doc in cands[q]][
        :FP16_SAMPLE
    ]
    out["fp16_check"] = {
        m: fp16_agreement(m, sample)
        for m, c in TEACHERS.items()
        if c["precision"] == "fp32"
    }
    print("fp16 check", out["fp16_check"], flush=True)

    runs = {}
    for model, cfg in TEACHERS.items():
        torch.cuda.reset_peak_memory_stats()
        info = {
            **cfg,
            "pairs_per_second": {},
            "scored_pairs": {},
            "gpu_seconds": {},
        }
        for name in cfg.get("datasets", DATASETS):
            d, cands = data[name]
            runs.setdefault(model, {})[name], stats = teacher_run(
                model, d, cands, name, strict=False
            )
            record(model, name, runs[model][name])
            info["scored_pairs"][name], info["gpu_seconds"][name] = (
                stats["scored"],
                stats["seconds"],
            )
            info["pairs_per_second"][name] = (
                stats["scored"] / stats["seconds"] if stats["scored"] else None
            )
            print(
                model,
                name,
                f"{out['ndcg10_dev'][model][name]:.2f}",
                stats,
                flush=True,
            )
        pps, seconds = (
            info["pairs_per_second"],
            sum(info["gpu_seconds"].values()),
        )
        if seconds:
            rate = sum(info["scored_pairs"].values()) / seconds
            info["train_labelling_hours_est"] = (
                sum(
                    out["queries_train"][n] * CANDIDATES / (pps.get(n) or rate)
                    for n in DATASETS
                )
                / 3600
            )
        info.update(peak_memory())
        out["teachers"][model] = info

    full = [m for m in TEACHERS if "datasets" not in TEACHERS[m]]
    mean_score = {
        m: sum(out["ndcg10_dev"][m].values()) / len(DATASETS) for m in full
    }
    top2 = sorted(full, key=mean_score.get, reverse=True)[:2]
    ens_row = "ensemble: " + " + ".join(top2)
    out["ensemble_members"] = top2
    for name in DATASETS:
        runs.setdefault(ens_row, {})[name] = ensemble(
            [runs[m][name] for m in top2]
        )
        record(ens_row, name, runs[ens_row][name])

    for model in [*full, ens_row]:
        row = f"mix[dev-tuned w]: {model} + fusion"
        for name in DATASETS:
            d, cands = data[name]
            qids = list(cands)

            def mix(w):
                """Return the teacher run mixed with the fusion at w."""
                return dict(
                    zip(
                        qids,
                        convex(
                            [runs[model][name][q] for q in qids],
                            [cands[q] for q in qids],
                            w,
                        ),
                    )
                )

            w, _ = pick_weight(ALPHAS, mix, d["qrels"]["dev"])
            out["mix_weight"].setdefault(row, {})[name] = w
            record(row, name, mix(w))

    out["gate"] = {
        row: sum(v.get(n, 0) >= best_base[n] + GATE_POINTS for n in DATASETS)
        >= GATE_DATASETS
        for row, v in out["ndcg10_dev"].items()
    }
    out.update(peak_memory())
    out["git_commit"] = _git("rev-parse", "HEAD")
    out["git_dirty"] = bool(
        _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
    )
    out["versions"] = {lib: version(lib) for lib in LIBS}
    with open("runs/teacher_dev.json", "w") as f:
        json.dump(out, f, indent=1)

    print(
        f"\n{'dev nDCG@10':<86}"
        + "".join(f"{n:>10}" for n in DATASETS)
        + "  gate"
    )
    print(
        f"{'best base hybrid (runs/baselines.json)':<86}"
        + "".join(f"{best_base[n]:>10.2f}" for n in DATASETS)
    )
    for row, v in out["ndcg10_dev"].items():
        print(
            f"{row:<86}"
            + "".join(
                f"{v[n]:>10.2f}" if n in v else f"{'-':>10}" for n in DATASETS
            )
            + ("  PASS" if out["gate"][row] else "  fail")
        )
    print(
        f"\ngate: >= {GATE_POINTS} point over the best base hybrid "
        f"on >= {GATE_DATASETS} of {len(DATASETS)} datasets."
    )
    print(
        "mix rows pick their weight on the same dev set they are "
        "reported on: optimistic. oracle and fusion are references."
    )
    for model, info in out["teachers"].items():
        print(
            model,
            {
                k: info[k]
                for k in [
                    "precision",
                    "max_length",
                    "batch",
                    "pairs_per_second",
                    "train_labelling_hours_est",
                    "peak_vram_gb",
                ]
                if k in info
            },
        )


def label_train():
    """Score the top-50 candidates of every train question.

    Score the top-50 candidates of every train question with the chosen
    teachers, so later phases read the labels from cache/. Only train
    query ids are used: no train label is read, and candidates() refuses
    test query ids.

    The git state is recorded at the start: the run takes hours and the
    repo moves on meanwhile. Peak memory is checked before the GPU
    hours: RAM peaks while building candidates, and the lists must come
    from the same fusion the teachers were measured on. One teacher is
    on the GPU at a time. The dev runs used the bare dataset name as
    tag. The VRAM peak per teacher is that teacher's; the RAM peak is
    process-wide so far. When everything came from the cache nothing
    ran, and the VRAM number is only the context headroom.
    """
    cap_vram()
    import torch

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.teacher import (
        CANDIDATES,
        ENSEMBLE,
        TEACHERS,
        candidates,
        teacher_run,
    )

    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "candidates": CANDIDATES,
        "alpha": {},
        "queries_train": {},
        "pairs_train": {},
        "teachers": {},
    }
    data = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        out["alpha"][name], cands = candidates(
            d, name, list(d["qrels"]["train"])
        )
        data[name] = (d, cands)
        out["queries_train"][name], out["pairs_train"][name] = (
            len(cands),
            sum(map(len, cands.values())),
        )
        print(name, "candidates ready", flush=True)
    peak_memory()
    with open("runs/teacher_dev.json") as f:
        if out["alpha"] != json.load(f)["alpha"]:
            raise ValueError("fusion weight differs from the teacher-dev run")

    for model in ENSEMBLE:
        torch.cuda.reset_peak_memory_stats()
        info = out["teachers"][model] = {
            **TEACHERS[model],
            "pairs_per_second": {},
            "scored_pairs": {},
            "gpu_seconds": {},
            "new_pairs": {},
        }
        for name, (d, cands) in data.items():
            _, stats = teacher_run(
                model, d, cands, f"{name}-train", strict=False
            )
            (
                info["scored_pairs"][name],
                info["gpu_seconds"][name],
                info["new_pairs"][name],
            ) = stats["scored"], stats["seconds"], stats["new"]
            info["pairs_per_second"][name] = (
                stats["scored"] / stats["seconds"] if stats["scored"] else None
            )
            print(model, name, stats, flush=True)
            _save(out, "runs/label_train.json")
        info.update(peak_memory())
        if not sum(info["new_pairs"].values()):
            info["peak_vram_gb"] = None

    out.update(peak_memory())
    out["versions"] = {lib: version(lib) for lib in LIBS}
    with open("runs/label_train.json", "w") as f:
        json.dump(out, f, indent=1)


K1_SEEDS = [
    1,
    2,
    3,
]
K1_TEACHERS = {
    "ensemble": None,
    "gte": ["Alibaba-NLP/gte-reranker-modernbert-base"],
}
K1_GATE = (
    "seed-mean dense-only dev nDCG@10 above the base dense on >= 2 "
    "of the 3 datasets AND the macro-average "
    "above the base macro-average; p-values are reported, not part of the gate"
)


def lora_k1(teachers):
    """Train one generalist query LoRA (K=1) on teacher scores.

    One generalist query LoRA (K=1) distilled from the teachers on the
    train questions of the three datasets; dev only. Stage A: GRID at
    seed 0, picks (lr, tau, n_neg, epochs) by the macro-average dense
    dev nDCG@10. Stage B: the pick with seeds K1_SEEDS. No test query is
    retrieved or evaluated.

    The git state is recorded at the start: the run takes hours and the
    repo moves on meanwhile. The dev runs used the bare dataset name as
    tag. Peak memory is checked before the training hours, so the run
    fails early if building the candidates went past the RAM limit. The
    base arm is an untrained adapter (B = 0): the base model through the
    same code path. model = None before each new student lets student()
    free the previous one. Stage A is saved to disk before stage B. Only
    the PEFT adapter is saved, with its sha256 (checked by drift). The
    RAM limit still fails the run, after the results are on disk.
    """
    cap_vram()
    from statistics import mean, stdev

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import paired_randomization
    from moe_lora.experts import (
        BATCH,
        EPOCHS,
        GRID,
        LORA,
        T,
        WARMUP,
        dev_eval,
        prepare,
        student,
        train,
    )
    from moe_lora.teacher import ENSEMBLE

    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "lora": LORA,
        "settings": {
            "batch": BATCH,
            "warmup_first_epoch": WARMUP,
            "teacher_T": T,
            "optimizer": "AdamW, constant LR after warmup, weight decay 0",
            "precision": "fp32",
            "backbone_dropout": "model.train() during training: bge config "
            "dropout "
            "active, LoRA dropout 0",
            "selection": "stage A seed 0, best macro-average dense dev "
            "nDCG@10 "
            "over every (config, epoch); first wins ties",
            "std": "sample std over seeds (n-1)",
            "p_value": "paired sign-flip test, 10000 permutations, seed 0, "
            "seed-averaged per-query dense dev nDCG@10 vs base dense",
        },
        "grid_space": GRID,
        "epochs_stage_a": EPOCHS,
        "seeds_stage_b": K1_SEEDS,
        "gate_rule": K1_GATE,
        "alpha_candidates": {},
        "queries_train": {},
        "missing_pairs": {},
        "seconds": {},
    }
    path = f"runs/lora_k1_{teachers}.json"
    sets = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        out["alpha_candidates"][name], out["queries_train"][name] = (
            sets[name]["alpha"],
            len(sets[name]["texts"]),
        )
        out["missing_pairs"][name] = sets[name]["missing_pairs"]
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def strip(r):
        """Return r without its per_query entry."""
        return {k: v for k, v in r.items() if k != "per_query"}

    base = dev_eval(student(0), sets)
    out["base"], out["base_per_query_dense"] = strip(base), base["per_query"]

    t0 = time.time()
    out["grid"] = []
    for cfg in GRID:
        model = None
        model = student(0)
        hist = [
            {
                "epoch": e,
                "loss": loss,
                **strip(dev_eval(model, sets, hybrid=False)),
            }
            for e, loss in train(model, sets, epochs=EPOCHS, **cfg)
        ]
        out["grid"].append({**cfg, "epochs": hist})
        print(cfg, [round(h["macro_dense"], 2) for h in hist], flush=True)
    best, best_ep = max(
        ((g, h) for g in out["grid"] for h in g["epochs"]),
        key=lambda x: x[1]["macro_dense"],
    )
    cfg = {k: best[k] for k in ["lr", "tau", "n_neg"]}
    out["pick"] = {
        **cfg,
        "epochs": best_ep["epoch"],
        "macro_dense_stage_a": best_ep["macro_dense"],
    }
    out["seconds"]["stage_a"] = time.time() - t0
    points = [
        {**{k: g[k] for k in ["lr", "tau", "n_neg"]}, **h}
        for g in out["grid"]
        for h in g["epochs"]
    ]
    out["label_free"] = label_free(points, members)
    out["settings"]["judge"] = {
        "points": len(points),
        "note": "label-free judge nDCG@10 on dev (teacher pseudo-qrels) "
        "is observational: never used for the stage A selection or the gate",
    }
    for j, r in out["label_free"].items():
        print(
            "judge",
            j,
            {
                k: r[k]
                for k in [
                    "kendall_tau",
                    "spearman_rho",
                    "regret",
                    "trained_on",
                    "independent",
                ]
            },
            "pick",
            r["pick"],
            flush=True,
        )
    _save(out, path)

    t0 = time.time()
    runs = []
    for seed in K1_SEEDS:
        model = None
        model = student(seed)
        losses = [
            loss
            for _, loss in train(
                model, sets, epochs=out["pick"]["epochs"], **cfg
            )
        ]
        runs.append({"seed": seed, "loss": losses, **dev_eval(model, sets)})
        adapter = f"cache/adapters/k1_{teachers}_seed{seed}"
        model.transformers_model.save_pretrained(adapter)
        runs[-1]["adapter_sha256"] = _sha256(
            f"{adapter}/adapter_model.safetensors"
        )
        print(
            "seed",
            seed,
            {k: runs[-1][k] for k in ["dense", "hybrid"]},
            flush=True,
        )
    out["seconds"]["stage_b"] = time.time() - t0
    out["stage_b"] = [strip(r) for r in runs]

    k1, out["per_query_dense_seed_mean"], out["p_value_dense"] = {}, {}, {}
    for name in DATASETS:
        for kind in ["dense", "hybrid"]:
            v = [r[kind][name] for r in runs]
            k1.setdefault(kind, {})[name] = {
                "seeds": v,
                "mean": mean(v),
                "std": stdev(v),
            }
        qids = list(base["per_query"][name])
        avg = out["per_query_dense_seed_mean"][name] = {
            q: mean(r["per_query"][name][q] for r in runs) for q in qids
        }
        out["p_value_dense"][name] = paired_randomization(
            [avg[q] for q in qids], [base["per_query"][name][q] for q in qids]
        )
    out["k1"] = k1
    above = [n for n in DATASETS if k1["dense"][n]["mean"] > base["dense"][n]]
    macro = mean(k1["dense"][n]["mean"] for n in DATASETS)
    out["gate"] = {
        "datasets_above_base": above,
        "macro_k1": macro,
        "macro_base": base["macro_dense"],
        "pass": len(above) >= 2 and macro > base["macro_dense"],
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    print(
        f"\n{'dev nDCG@10':<28}"
        + "".join(f"{n:>10}" for n in DATASETS)
        + f"{'macro':>10}"
    )
    for kind in ["dense", "hybrid"]:
        b, m = (
            [base[kind][n] for n in DATASETS],
            [k1[kind][n]["mean"] for n in DATASETS],
        )
        print(
            f"{'base ' + kind:<28}"
            + "".join(f"{x:>10.2f}" for x in b)
            + f"{mean(b):>10.2f}"
        )
        print(
            f"{'K=1 ' + kind + ' (seed mean)':<28}"
            + "".join(f"{x:>10.2f}" for x in m)
            + f"{mean(m):>10.2f}"
        )
    print(
        f"{'p (dense, paired)':<28}"
        + "".join(f"{out['p_value_dense'][n]:>10.4f}" for n in DATASETS)
    )
    print("teachers:", teachers, members, "| pick:", out["pick"])
    print("gate:", "PASS" if out["gate"]["pass"] else "FAIL", "-", K1_GATE)
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.0f} min"
    )


SNAPSHOT = 0.7


def restrict(qrels, docs):
    """Keep only the judgments of documents in docs.

    qrels with only the judgments of documents in docs, keeping the
    queries left with at least one relevant document (grade > 0).
    """
    out = {
        q: {doc: g for doc, g in r.items() if doc in docs}
        for q, r in qrels.items()
    }
    return {q: r for q, r in out.items() if any(g > 0 for g in r.values())}


def drift(teachers):
    """Test a snapshot-trained adapter on documents indexed later.

    Corpus change: does an adapter trained on a 70% snapshot of each
    corpus help on documents indexed later, with no retraining and no
    re-embedding? Per seed in K1_SEEDS: a random snapshot, one adapter
    trained on it with the phase 3 pick, and three systems (base,
    snapshot adapter, phase 3 full-corpus adapter of the same seed)
    retrieving over the FULL corpus, dense-only, dev only, scored
    against the dev qrels restricted to the old and to the new
    documents. No gate.

    The git state is recorded at the start: the run takes hours and the
    repo moves on meanwhile. A deliberate simplification: prepare reruns
    per seed (fusion candidates rebuilt, teacher scores read from the
    cache). per_query maps (name, group, system) to the per-query
    nDCG@10 of each seed. The base arm is an untrained adapter (B = 0):
    the base model through the same code path. One model is on the GPU
    at a time. The seeds done so far are saved after each seed. The RAM
    limit still fails the run, after the results are on disk.
    """
    cap_vram()
    import gc
    from statistics import mean, stdev

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import DEVICE, paired_randomization
    from moe_lora.experts import prepare, student, train
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        search,
        to_run,
    )
    from moe_lora.teacher import ENSEMBLE

    k1, adapters, hashes = _k1_adapters(teachers, "drift")
    pick = {k: k1["pick"][k] for k in ["lr", "tau", "n_neg", "epochs"]}
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "pick": pick,
        "snapshot": SNAPSHOT,
        "seeds": K1_SEEDS,
        "settings": {
            "snapshot": "per dataset and seed, "
            "np.random.default_rng(seed).permutation over document "
            "indices, "
            "first round(snapshot * corpus) are the snapshot",
            "retrieval": "dense-only top-1000 over the full corpus, dev only",
            "groups": "dev qrels restricted to old (snapshot) or new "
            "documents, queries "
            "with a relevant document left",
            "std": "sample std over seeds (n-1)",
            "p_value": "paired sign-flip "
            "test, 10000 permutations, seed 0, per-query new-group "
            "nDCG@10, snapshot adapter vs base, per seed",
        },
        "adapter_sha256": hashes,
        "train": {},
        "loss": {},
        "ndcg10_dev": {},
        "p_value_new": {},
    }
    out_path = f"runs/drift_{teachers}.json"
    data = {}
    for name in DATASETS:
        data[name] = load(name)
        check_leakage(data[name]["queries"], data[name]["qrels"])

    def dense_run(model, s):
        """Return the dense part of experts.dev_eval."""
        q = model.encode(
            s["dev_texts"],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return to_run(s["dev_qids"], s["doc_ids"], search(q, s["docs"]))

    per_query = {}
    for seed in K1_SEEDS:
        sets, groups = {}, {}
        for name, d in data.items():
            ids, qids = d["doc_ids"], list(d["qrels"]["train"])
            keep = {
                ids[i]
                for i in np.random.default_rng(seed).permutation(len(ids))[
                    : round(SNAPSHOT * len(ids))
                ]
            }
            sets[name] = s = prepare(
                d, name, qids, members, f"{name}-train", keep=keep
            )
            groups[name] = {
                "old": restrict(d["qrels"]["dev"], keep),
                "new": restrict(d["qrels"]["dev"], set(ids) - keep),
            }
            out["train"].setdefault(name, []).append(
                {
                    "seed": seed,
                    "questions": len(s["texts"]),
                    "dropped": len(qids) - len(s["texts"]),
                    "mean_list_length": s["mask"].sum(1).float().mean().item(),
                    "missing_pairs": s["missing_pairs"],
                }
            )
            print(seed, name, out["train"][name][-1], flush=True)
        peak_memory()

        model = student(seed)
        runs = {"base": {n: dense_run(model, s) for n, s in sets.items()}}
        out["loss"][seed] = [loss for _, loss in train(model, sets, **pick)]
        runs["snapshot"] = {n: dense_run(model, s) for n, s in sets.items()}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = SentenceTransformer(
            DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
        )
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        runs["full"] = {n: dense_run(model, s) for n, s in sets.items()}
        del model

        for name in sets:
            for group, qrels in groups[name].items():
                row = (
                    out["ndcg10_dev"]
                    .setdefault(name, {})
                    .setdefault(group, {"queries": []})
                )
                row["queries"].append(len(qrels))
                for system, r in runs.items():
                    m, per_query[name, group, system] = ndcg10(qrels, r[name])
                    row.setdefault(system, {"seeds": []})["seeds"].append(
                        100 * m
                    )
            new = groups[name]["new"]
            out["p_value_new"].setdefault(name, []).append(
                paired_randomization(
                    [per_query[name, "new", "snapshot"][q] for q in new],
                    [per_query[name, "new", "base"][q] for q in new],
                )
            )
        print(
            "seed",
            seed,
            {
                n: {
                    g: {
                        k: round(v["seeds"][-1], 2)
                        for k, v in r.items()
                        if k != "queries"
                    }
                    for g, r in by.items()
                }
                for n, by in out["ndcg10_dev"].items()
            },
            flush=True,
        )
        _save(out, out_path)

    for by in out["ndcg10_dev"].values():
        for row in by.values():
            for system in runs:
                row[system].update(
                    mean=mean(row[system]["seeds"]),
                    std=stdev(row[system]["seeds"]),
                )
    out["seconds"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, out_path)
    peak_memory()

    print(
        f"\n{'dev nDCG@10 (full-corpus dense)':<34}{'queries':>16}"
        + "".join(f"{'seed ' + str(s):>9}" for s in K1_SEEDS)
        + f"{'mean':>9}{'std':>7}"
    )
    for name, by in out["ndcg10_dev"].items():
        for group, row in by.items():
            for system in runs:
                print(
                    f"{name + ' ' + group + ' ' + system:<34}"
                    f"{'/'.join(map(str, row['queries'])):>16}"
                    + "".join(f"{v:>9.2f}" for v in row[system]["seeds"])
                    + f"{row[system]['mean']:>9.2f}{row[system]['std']:>7.2f}"
                )
        print(
            f"{name + ' new: p snapshot vs base':<50}"
            + "".join(f"{p:>9.4f}" for p in out["p_value_new"][name])
        )
    print(
        "teachers:",
        teachers,
        members,
        "| pick:",
        pick,
        "| snapshot:",
        SNAPSHOT,
    )
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, {out['seconds'] / 60:.0f} min"
    )


def _k1_adapters(teachers, command):
    """Return the phase 3 run, its adapters and their hashes.

    The phase 3 run JSON, its adapter paths per seed and their sha256,
    checked against the hashes the run recorded. Stops with a message
    when the run or an adapter is missing, the run is partial or a hash
    differs: checked before the training hours.

    A partial save of a lora-k1 run that died is refused, since the
    adapters on disk are not its own. lora_k1 JSONs written before the
    hashes were recorded are accepted with a warning: the adapter's
    sha256 is recorded but not checked.
    """
    path = f"runs/lora_k1_{teachers}.json"
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} missing: run `run.py lora-k1 --teachers "
            f"{teachers}` first ({command} reuses its outputs)"
        )
    with open(path) as f:
        k1 = json.load(f)
    adapters = {
        seed: f"cache/adapters/k1_{teachers}_seed{seed}" for seed in K1_SEEDS
    }
    missing = [p for p in adapters.values() if not os.path.isdir(p)]
    if missing:
        raise SystemExit(
            f"phase 3 adapters missing: {missing}; run `run.py "
            f"lora-k1 --teachers {teachers}` first"
        )
    if "stage_b" not in k1:
        raise SystemExit(
            f"{path} is a partial lora-k1 run (no stage_b); rerun "
            f"`run.py lora-k1 --teachers {teachers}`"
        )
    expected = {r["seed"]: r.get("adapter_sha256") for r in k1["stage_b"]}
    hashes = {
        seed: _sha256(f"{p}/adapter_model.safetensors")
        for seed, p in adapters.items()
    }
    for seed, h in hashes.items():
        if expected.get(seed) is None:
            print(
                f"warning: {path} has no adapter hash for seed "
                f"{seed}; {adapters[seed]} unchecked, sha256 {h} "
                "recorded",
                flush=True,
            )
        elif expected[seed] != h:
            raise SystemExit(
                f"{adapters[seed]} has sha256 {h}, {path} recorded "
                f"{expected[seed]}: not the adapter that run saved"
            )
    return k1, adapters, hashes


FUSION_DEPTHS = [
    100,
    200,
]


def fusion_dev():
    """Measure the candidate lists the teachers rerank, on dev.

    Dev evidence for the candidate list the teachers rerank: per
    dataset, for dense, BM25 and the two convex fusions with dense
    (alpha picked on dev as in the baselines), dev nDCG@10, the recall
    of the relevant judgments (grade > 0) in the top-50 and the oracle
    nDCG@10 of the top-50 (the ceiling of a perfect reranker on that
    list). Documents an existing choice.

    The deeper lists sit next to the top-50 keys and give the same two
    numbers (recall and oracle) for a deeper candidate list.
    """
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import (
        bm25,
        convex,
        dense,
        dev_alpha,
        learned_sparse,
        to_run,
    )
    from moe_lora.teacher import CANDIDATES, oracle

    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "candidates": CANDIDATES,
        "recall": "micro: relevant (grade > 0) judgments in the top-k over "
        "all relevant judgments",
        "alpha": {},
        "queries_dev": {},
        "ndcg10_dev": {},
        "recall_dev": {},
        "oracle_ndcg10_dev": {},
        "seconds": {},
        "depths": FUSION_DEPTHS,
        "recall_dev_depth": {},
        "oracle_ndcg10_dev_depth": {},
    }
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        qrels = d["qrels"]["dev"]
        dev = list(qrels)
        texts = [d["queries"][q] for q in dev]
        den, bm, spa = (
            dense(d["docs"], texts, name),
            bm25(d["docs"], texts),
            learned_sparse(d["docs"], texts, name),
        )
        lists = {"dense": den, "bm25": bm}
        for label, other in [
            ("dense+bm25_convex", bm),
            ("dense+sparse_convex", spa),
        ]:
            out["alpha"].setdefault(label, {})[name], _ = dev_alpha(
                den, other, dev, d["doc_ids"], qrels
            )
            lists[label] = convex(den, other, out["alpha"][label][name])
        rel = {
            q: {doc for doc, g in r.items() if g > 0} for q, r in qrels.items()
        }
        for label, res in lists.items():
            run = to_run(dev, d["doc_ids"], res)
            top = {
                q: dict(sorted(r.items(), key=lambda x: -x[1])[:CANDIDATES])
                for q, r in run.items()
            }
            out["ndcg10_dev"].setdefault(label, {})[name] = (
                100 * ndcg10(qrels, run)[0]
            )
            out["recall_dev"].setdefault(label, {})[name] = (
                100
                * sum(len(rel[q] & top[q].keys()) for q in dev)
                / sum(map(len, rel.values()))
            )
            out["oracle_ndcg10_dev"].setdefault(label, {})[name] = (
                100 * ndcg10(qrels, oracle(top, qrels))[0]
            )
            for k in FUSION_DEPTHS:
                top = {
                    q: dict(sorted(r.items(), key=lambda x: -x[1])[:k])
                    for q, r in run.items()
                }
                out["recall_dev_depth"].setdefault(str(k), {}).setdefault(
                    label, {}
                )[name] = (
                    100
                    * sum(len(rel[q] & top[q].keys()) for q in dev)
                    / sum(map(len, rel.values()))
                )
                out["oracle_ndcg10_dev_depth"].setdefault(
                    str(k), {}
                ).setdefault(label, {})[name] = (
                    100 * ndcg10(qrels, oracle(top, qrels))[0]
                )
        out["queries_dev"][name], out["seconds"][name] = (
            len(dev),
            time.time() - t0,
        )
        print(name, "done", flush=True)
    out.update(peak_memory())
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, "runs/fusion_dev.json")

    print(
        f"\n{
            f'dev: nDCG@10 / recall@{CANDIDATES} '
            f'/ oracle nDCG@10 of top-{CANDIDATES}':<36}"
        + "".join(f"{n:>24}" for n in out["queries_dev"])
    )
    for label in out["ndcg10_dev"]:
        print(
            f"{label:<36}"
            + "".join(
                f"{out['ndcg10_dev'][label][n]:>8.2f}{out['recall_dev'][label][n]:>8.2f}"
                f"{out['oracle_ndcg10_dev'][label][n]:>8.2f}"
                for n in out["queries_dev"]
            )
        )
    for k in FUSION_DEPTHS:
        print(
            f"top-{k} recall / oracle nDCG@10:",
            {
                label: {
                    n: f"{out['recall_dev_depth'][str(k)][label][n]:.2f} / "
                    f"{out['oracle_ndcg10_dev_depth'][str(k)][label][n]:.2f}"
                    for n in out["queries_dev"]
                }
                for label in out["ndcg10_dev"]
            },
        )
    print("alpha:", out["alpha"])


WISE = [
    0.5,
    1.0,
    1.5,
    2.0,
]
GRID_3B = [
    {"lr": lr, "tau": tau, "n_neg": n}
    for lr in (1e-4, 3e-4, 1e-3)
    for tau in (0.05, 0.1)
    for n in (0, 256)
]
TWOSTAGE = [{"lr": lr} for lr in (1e-4, 3e-4, 1e-3)]
MEMORY = [{"k": k, "lam": lam} for k in (20, 50) for lam in (0.25, 0.5)]
LORA_3B = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "use_dora": False,
    "use_rslora": False,
    "target_modules": [
        "query",
        "key",
        "value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ],
}


def lora_3b(teachers):
    """Compare better students before the experts (phase 3b).

    A better student before the experts: arms base, k1 (phase 3
    adapters), wise (k1 delta scaled), capacity (bigger LoRA, no
    backbone dropout), twostage (regression to per-question free
    vectors) and memory (kNN residuals of the train questions, on base
    and on the best trained arm). Every choice is made on the select
    half of dev; every reported number and p-value uses only the report
    half. Training data exactly as phase 3. No gate.

    The git state is recorded at the start: the run takes hours and the
    repo moves on meanwhile. Candidates are built exactly as phase 3.
    Peak memory is checked before the training hours, so the run fails
    early if building the candidates went past the RAM limit. Per arm
    the run keeps, per seed, the per-query dense nDCG@10 on all of dev,
    and emb keeps per seed {name: (dev, train) embeddings}. The base arm
    is an untrained adapter (B = 0): the base model through the same
    code path. The free vectors (stage 1 of twostage) are also the
    memory's targets. k1 and wise are the phase 3 adapters with the
    delta scaled by lambda; the previous seed's model sits in a
    reference cycle, so gc frees it before the next is loaded. The
    checks compare lambda 1 with k1 and lambda 0 with base. One model is
    on the GPU at a time: student() frees the last one. The memory runs
    on base and on the best trained arm by select (seed mean), each seed
    with its own embeddings. The final table uses the report half only.
    The RAM limit still fails the run, after the results are on disk.
    """
    cap_vram()
    import gc
    from statistics import mean, stdev

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE, paired_randomization
    from moe_lora.experts import (
        EPOCHS,
        LORA,
        fit_free,
        lora_modules,
        memory,
        prepare,
        scale_lora,
        student,
        train,
    )
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        search,
        to_run,
    )
    from moe_lora.teacher import ENSEMBLE

    k1, adapters, hashes = _k1_adapters(teachers, "lora-3b")
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "k1_pick": k1["pick"],
        "k1_adapter_sha256": hashes,
        "lora_capacity": LORA_3B,
        "seeds": K1_SEEDS,
        "grid_space": {
            "wise": WISE,
            "capacity": GRID_3B,
            "twostage": TWOSTAGE,
            "memory": MEMORY,
            "epochs": EPOCHS,
        },
        "settings": {
            "halves": "data.dev_halves: dev qids sorted by sha1('name:qid'), "
            "first half select, second report",
            "selection": "best macro over datasets of dense nDCG@10 on the "
            "select half (seed 0 for the grids, "
            "seed mean for wise and memory); first wins ties",
            "report": "report half only; std = sample std over seeds (n-1); p "
            "= paired sign-flip test, 10000 "
            "permutations, seed 0, per-query seed-mean dense nDCG@10",
            "capacity": "backbone in eval mode while training (no dropout), "
            "LoRA dropout 0",
            "twostage": "stage 1 experts.fit_free from the base query "
            "embeddings (Adam 3e-3, 60 steps, tau 0.05, "
            "256 negatives, seed 0); stage 2 the phase 3 LoRA and "
            "its training (backbone dropout on), loss "
            "mean(1 - cos(student, free))",
            "memory": "log = train questions of all datasets pooled; keys = "
            "base embeddings, residual = free - "
            "train embedding under the system; neighbours by base "
            "cosine, softmax(sim / 0.05) over top k",
        },
        "alpha_candidates": {},
        "queries_train": {},
        "missing_pairs": {},
        "halves": {},
        "seconds": {},
        "grids": {},
        "picks": {},
        "select": {},
        "losses": {},
        "checks": {},
    }
    path = f"runs/lora_3b_{teachers}.json"
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        halves[name] = dev_halves(name, sets[name]["dev_qids"])
        out["alpha_candidates"][name], out["queries_train"][name] = (
            sets[name]["alpha"],
            len(sets[name]["texts"]),
        )
        out["missing_pairs"][name], out["halves"][name] = (
            sets[name]["missing_pairs"],
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def enc(model, texts):
        """Encode texts as normalized query embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def dev_emb(model):
        """Return the dev query embeddings of model per set."""
        return {n: enc(model, s["dev_texts"]) for n, s in sets.items()}

    def per_query(
        embs,
    ):
        """Map {name: dev query embeddings} to {name: {qid: dense nDCG@10}}."""
        return {
            n: ndcg10(
                s["dev_qrels"],
                to_run(
                    s["dev_qids"], s["doc_ids"], search(embs[n], s["docs"])
                ),
            )[1]
            for n, s in sets.items()
        }

    def half(p, which):
        """Return 100 x nDCG@10 per dataset and macro on a half."""
        by = {
            n: 100 * mean(p[n][q] for q in halves[n][which]) for n in DATASETS
        }
        return {**by, "macro": mean(by.values())}

    def seed_mean(ps, which):
        """Return half() averaged over seeds."""
        rows = [half(p, which) for p in ps]
        return {k: mean(r[k] for r in rows) for k in rows[0]}

    pq, emb = {}, {}

    def system(arm, model):
        """Encode dev and train texts and record arm's values."""
        embs = {
            n: (enc(model, s["dev_texts"]), enc(model, s["texts"]))
            for n, s in sets.items()
        }
        emb.setdefault(arm, []).append(embs)
        pq.setdefault(arm, []).append(
            per_query({n: e[0] for n, e in embs.items()})
        )

    t0 = time.time()
    model = student(0)
    system("base", model)
    base_dev = {n: e[0] for n, e in emb["base"][0].items()}
    free, out["losses"]["free_fit"] = {}, {}
    for n, s in sets.items():
        free[n], out["losses"]["free_fit"][n] = fit_free(
            emb["base"][0][n][1], s
        )
        s["free"] = torch.from_numpy(free[n]).to(DEVICE)
    out["select"]["base"] = seed_mean(pq["base"], "select")
    out["seconds"]["base_and_free"] = time.time() - t0
    print(
        "base select",
        out["select"]["base"],
        "| free fit loss",
        out["losses"]["free_fit"],
        flush=True,
    )

    t0 = time.time()
    wise = {lam: [] for lam in WISE}
    for seed in K1_SEEDS:
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        model = SentenceTransformer(
            DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
        )
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        system("k1", model)
        for lam in WISE:
            scale_lora(model, lam)
            wise[lam].append(per_query(dev_emb(model)))
        check = {}
        for lam, ref in [
            (1.0, {n: e[0] for n, e in emb["k1"][-1].items()}),
            (0.0, base_dev),
        ]:
            scale_lora(model, lam)
            embs = dev_emb(model)
            check[f"lambda{lam:g}"] = max(
                float(np.abs(embs[n] - ref[n]).max()) for n in sets
            )
        out["checks"].setdefault("wise_max_abs_diff", {})[seed] = check
    out["select"]["k1"] = seed_mean(pq["k1"], "select")
    out["grids"]["wise"] = [
        {"lam": lam, "select": seed_mean(ps, "select")}
        for lam, ps in wise.items()
    ]
    lam = max(out["grids"]["wise"], key=lambda g: g["select"]["macro"])["lam"]
    out["picks"]["wise"] = {"lam": lam}
    pq["wise"], out["select"]["wise"] = (
        wise[lam],
        seed_mean(wise[lam], "select"),
    )
    out["seconds"]["k1_wise"] = time.time() - t0
    print(
        "wise",
        out["grids"]["wise"],
        "checks",
        out["checks"]["wise_max_abs_diff"],
        flush=True,
    )
    _save(out, path)

    def trained_arm(arm, configs, lora, **kw):
        """Run the seed-0 grid on select, then K1_SEEDS at the pick.

        Grid at seed 0 picked on select (config, epochs), then K1_SEEDS
        at the pick; adapters saved.

        model = None before each new student lets student() free the
        previous one. The grid is saved to disk before the seeds. Only
        the PEFT adapter is saved.
        """
        t0 = time.time()
        grid = out["grids"][arm] = []
        for cfg in configs:
            model = None
            model = student(0, lora)
            if not grid:
                out["checks"][f"{arm}_lora_modules"] = mods = lora_modules(
                    model
                )
                out["checks"][f"{arm}_trainable_params"] = sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                )
                print(
                    arm,
                    len(mods),
                    "LoRA modules, e.g.",
                    mods[:7],
                    "| trainable",
                    out["checks"][f"{arm}_trainable_params"],
                    flush=True,
                )
            grid.append(
                {
                    **cfg,
                    "epochs": [
                        {
                            "epoch": e,
                            "loss": loss,
                            "select": half(
                                per_query(dev_emb(model)), "select"
                            ),
                        }
                        for e, loss in train(
                            model, sets, epochs=EPOCHS, **cfg, **kw
                        )
                    ],
                }
            )
            print(
                arm,
                cfg,
                [round(h["select"]["macro"], 2) for h in grid[-1]["epochs"]],
                flush=True,
            )
        best, ep = max(
            ((g, h) for g in grid for h in g["epochs"]),
            key=lambda x: x[1]["select"]["macro"],
        )
        cfg = {k: best[k] for k in configs[0]}
        out["picks"][arm] = {
            **cfg,
            "epochs": ep["epoch"],
            "select_seed0": ep["select"],
        }
        _save(out, path)
        runs = out["losses"][arm] = []
        for seed in K1_SEEDS:
            model = None
            model = student(seed, lora)
            runs.append(
                {
                    "seed": seed,
                    "loss": [
                        loss
                        for _, loss in train(
                            model, sets, epochs=ep["epoch"], **cfg, **kw
                        )
                    ],
                }
            )
            adapter = f"cache/adapters/3b_{arm}_{teachers}_seed{seed}"
            model.transformers_model.save_pretrained(adapter)
            runs[-1]["adapter_sha256"] = _sha256(
                f"{adapter}/adapter_model.safetensors"
            )
            system(arm, model)
        out["select"][arm] = seed_mean(pq[arm], "select")
        out["seconds"][arm] = time.time() - t0
        print(
            arm,
            "pick",
            out["picks"][arm],
            "| seeds select",
            out["select"][arm],
            flush=True,
        )
        _save(out, path)

    model = None
    trained_arm("capacity", GRID_3B, LORA_3B, dropout=False)
    trained_arm("twostage", TWOSTAGE, LORA, tau=None, n_neg=0, regress=True)

    t0 = time.time()
    keys = torch.from_numpy(
        np.concatenate([emb["base"][0][n][1] for n in DATASETS])
    )
    targets = np.concatenate([free[n] for n in DATASETS])

    def with_memory(embs, k, lam):
        """Return dev embeddings with the memory added."""
        res = torch.from_numpy(
            targets - np.concatenate([embs[n][1] for n in DATASETS])
        )
        return {
            n: memory(
                torch.from_numpy(embs[n][0]),
                torch.from_numpy(base_dev[n]),
                keys,
                res,
                k,
                lam,
            ).numpy()
            for n in DATASETS
        }

    best = max(
        ["k1", "capacity", "twostage"], key=lambda a: out["select"][a]["macro"]
    )
    for arm, on in [("memory_base", "base"), ("memory_trained", best)]:
        grid = {
            (g["k"], g["lam"]): [
                per_query(with_memory(embs, **g)) for embs in emb[on]
            ]
            for g in MEMORY
        }
        out["grids"][arm] = [
            {"k": k, "lam": lam, "select": seed_mean(ps, "select")}
            for (k, lam), ps in grid.items()
        ]
        pick = max(out["grids"][arm], key=lambda g: g["select"]["macro"])
        out["picks"][arm] = {"on": on, "k": pick["k"], "lam": pick["lam"]}
        pq[arm] = grid[pick["k"], pick["lam"]]
        out["select"][arm] = pick["select"]
        embs = with_memory(emb[on][0], MEMORY[0]["k"], 0.0)
        out["checks"][f"{arm}_lambda0_max_abs_diff"] = max(
            float(np.abs(embs[n] - emb[on][0][n][0]).max()) for n in DATASETS
        )
        print(arm, "on", on, out["grids"][arm], flush=True)
    out["seconds"]["memory"] = time.time() - t0

    avg = {
        a: {
            n: {q: mean(p[n][q] for p in ps) for q in ps[0][n]}
            for n in DATASETS
        }
        for a, ps in pq.items()
    }
    out["report"], out["p_value_report"], out["per_query_dense_seed_mean"] = (
        {},
        {},
        avg,
    )
    for a, ps in pq.items():
        rows = [half(p, "report") for p in ps]
        out["report"][a] = {
            k: {
                "seeds": [r[k] for r in rows],
                "mean": mean(r[k] for r in rows),
                "std": stdev(r[k] for r in rows) if len(rows) > 1 else None,
            }
            for k in rows[0]
        }
        out["p_value_report"][a] = {
            f"vs_{ref}": {
                n: paired_randomization(
                    [avg[a][n][q] for q in halves[n]["report"]],
                    [avg[ref][n][q] for q in halves[n]["report"]],
                )
                for n in DATASETS
            }
            for ref in ["base", "k1"]
            if ref != a
        }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    cols = [*DATASETS, "macro"]
    print(
        f"\n{'dense nDCG@10, report half':<30}"
        + "".join(f"{c:>16}" for c in cols)
        + f"{'select macro':>14}  p vs base / vs k1"
    )
    for a, r in out["report"].items():

        def cell(c):
            """Format the mean (and std when known) of row r at column c."""
            return f"{r[c]['mean']:.2f}" + (
                f" +-{r[c]['std']:.2f}" if r[c]["std"] is not None else ""
            )

        p = out["p_value_report"][a]
        print(
            f"{a:<30}"
            + "".join(f"{cell(c):>16}" for c in cols)
            + f"{out['select'][a]['macro']:>14.2f}  "
            + " / ".join(
                ",".join(f"{v:.3f}" for v in p[k].values()) if k in p else "-"
                for k in ["vs_base", "vs_k1"]
            )
        )
    print("picks:", out["picks"])
    print("halves (select/report):", out["halves"])
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.0f} min"
    )


MOE_K = [
    1,
    4,
    8,
    16,
]
MOE_THRESHOLDS = [
    None,
    5,
    10,
]
MOE_WISE = [0.5, 1.0]
MOE_CLUSTER_LAMS = [
    0.0,
    0.25,
    0.5,
]
LOG_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
LOG_SEEDS = [0, 1, 2]
KMEANS_SEED, KMEANS_N_INIT, RANDOM_CLUSTERS_SEED = 0, 10, 0
MOE_GATE = (
    "memory_clusters (picked on select) beats memory_pooled (picked "
    "on select) on the report-half macro AND the "
    "paired sign-flip test (paired_randomization, 10,000 "
    "permutations, two-sided) over the per-query report-half "
    "nDCG@10 of the three datasets concatenated, each query "
    "weighted by 1 / (3 x its dataset's report size) so that "
    "the test statistic is the macro difference, gives p < 0.05. If "
    "it fails, the reported finding is that a "
    "single pooled memory suffices. The gate counts only if the "
    "picked K > 1: K = 1 with a threshold is the pooled memory "
    "plus a base fallback, reported as memory_pooled_fallback (a "
    "pass there would mean the fallback helps, not the groups)."
)


def stratified_subset(groups, frac, seed):
    """Return a stratified random subset of row indices.

    Sorted row indices of a random frac of the rows of each group
    (groups: one label per row), round(frac * group size) rows per
    group, at least 1; np.random.default_rng(seed).
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [
                rng.choice(
                    rows, max(1, round(frac * len(rows))), replace=False
                )
                for rows in (
                    np.flatnonzero(groups == g) for g in np.unique(groups)
                )
            ]
        )
    )


def memory_moe(teachers):
    """Run phase 4: memory experts per group of questions.

    Phase 4, memory experts: the non-parametric memory of past questions
    (3b) per group of questions. Arms: base; memory_pooled (one memory
    over the train questions of the three datasets); memory_clusters
    (k-means of the base embeddings, hard routing to the nearest
    centroid, base fallback below a cosine threshold); controls at its
    pick (random clusters, oracle dataset routing, lambda per cluster,
    the original MoE of LoRA experts with and without WiSE scaling and
    memory, memory on the phase 3 adapters); the memory's log-size
    curve. Training data exactly as phase 3; dense-only; choices on the
    select half of dev, reported numbers on the report half.
    Pre-registered gate MOE_GATE.

    The git state is recorded at the start: the run takes a while and
    the repo moves on meanwhile. The gate is saved to disk before any
    result. Candidates are built exactly as phase 3. Peak memory is
    checked before the GPU time, so the run fails early if building the
    candidates went past the RAM limit.

    Per arm the run keeps, per seed, the per-query dense nDCG@10 on all
    of dev, and emb keeps per seed {name: (dev, train)} embeddings;
    every partial save carries the per-query values, so the gate can be
    recomputed. The base arm is an untrained adapter (B = 0): the base
    model through the same code path. The free vectors are the memory's
    targets, as in 3b, and each log row records its dataset.

    Arms, in order: memory_pooled (the 3b memory on base);
    memory_clusters (k-means, hard routing, fallback), whose members are
    the questions nearest to a centroid by cosine, the same rule that
    routes questions, and where an empty cluster is refused because it
    would give NaN memories and an expert with no data; K = 1 at the
    picked k, lambda and threshold; controls at the memory_clusters
    pick; lambda per cluster, where hard routing makes clusters
    independent and the macro a weighted sum over select questions, so
    the per-cluster argmax is the joint argmax; log_size_curve
    (memory_pooled at its pick on stratified subsets of the log);
    memory_on_k1 (the memory_clusters pick on top of the phase 3
    adapters, the previous model freed by gc before the next is loaded);
    and moe_lora (one phase 3 LoRA expert per k-means cluster, hard
    routing, base fallback), whose embeddings are kept per lambda and
    per seed as {name: (dev, train)}, whose fallback rows stay base, and
    whose lambda grid starts at 1.0 (the expert as trained); only the
    PEFT adapter is saved. model = None before each new student lets
    student() free the previous one. Picks take the first config on
    ties.

    The final table uses the report half only. The macro weights are 1 /
    (3 x report size), so the sum of the weighted differences is the
    macro difference. The RAM limit still fails the run, after the
    results are on disk.
    """
    cap_vram()
    import gc
    from statistics import mean, stdev

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE, paired_randomization
    from moe_lora.experts import (
        LORA,
        fit_free,
        memory,
        prepare,
        route,
        routed_memory,
        scale_lora,
        student,
        train,
    )
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        search,
        to_run,
    )
    from moe_lora.teacher import ENSEMBLE

    k1, adapters, hashes = _k1_adapters(teachers, "memory-moe")
    pick3 = {k: k1["pick"][k] for k in ["lr", "tau", "n_neg", "epochs"]}
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "gate_rule": MOE_GATE,
        "teachers": members,
        "k1_pick": pick3,
        "k1_adapter_sha256": hashes,
        "lora": LORA,
        "seeds": K1_SEEDS,
        "grid_space": {
            "memory": MEMORY,
            "K": MOE_K,
            "threshold_percentiles": MOE_THRESHOLDS,
            "moe_wise": MOE_WISE,
            "cluster_lambdas": MOE_CLUSTER_LAMS,
            "log_fractions": LOG_FRACTIONS,
            "log_seeds": LOG_SEEDS,
        },
        "settings": {
            "halves": "data.dev_halves, as phase 3b",
            "selection": "best macro over datasets of dense nDCG@10 on "
            "the select half (seed mean where seeded); first wins ties",
            "report": "report half only; std = sample "
            "std over seeds (n-1); p = paired sign-flip test, 10000 "
            "permutations, seed 0, per-query seed-mean dense "
            "nDCG@10, per dataset and over the three datasets "
            "concatenated with weights 1 / (3 x report size) (macro)",
            "log": "train questions of all datasets pooled; keys = base "
            "embeddings, residual = free (experts.fit_free "
            "as 3b) - train embedding under the system; softmax(sim "
            "/ 0.05) over the top k",
            "clusters": f"sklearn KMeans(K, random_state={KMEANS_SEED}, "
            f"n_init={KMEANS_N_INIT}) on the base train "
            "embeddings (unit length); members = KMeans labels; "
            "centroids_sha256 = sha256 of the float32 centroids",
            "routing": "nearest centroid by cosine on the base embedding; "
            "fallback (no shift / base model) when that "
            "cosine is below the threshold = the given percentile "
            "of the train questions' cosine to their own "
            "centroid; train questions of a system are routed the same way",
            "random_clusters": "members "
            f"np.random.default_rng({RANDOM_CLUSTERS_SEED}).integers(K), "
            "centroids = mean of "
            "members, threshold percentile recomputed on them",
            "moe_lora": "one phase 3 LoRA per k-means cluster (picked K), "
            "trained on its members only with the phase "
            "3 pick; seeds as K1_SEEDS (student(seed) for every expert)",
            "log_size": "stratified_subset per dataset, seeds LOG_SEEDS, "
            "memory_pooled pick",
        },
        "alpha_candidates": {},
        "queries_train": {},
        "missing_pairs": {},
        "halves": {},
        "seconds": {},
        "clusters": {},
        "grids": {},
        "picks": {},
        "select": {},
        "losses": {},
        "fallback_share_report": {},
        "adapter_sha256": {},
    }
    path = f"runs/memory_moe_{teachers}.json"
    _save(out, path)
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        halves[name] = dev_halves(name, sets[name]["dev_qids"])
        out["alpha_candidates"][name], out["queries_train"][name] = (
            sets[name]["alpha"],
            len(sets[name]["texts"]),
        )
        out["missing_pairs"][name], out["halves"][name] = (
            sets[name]["missing_pairs"],
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def enc(model, texts):
        """Encode texts as normalized query embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def per_query(
        dmat,
    ):
        """Map {name: dev query embeddings} to {name: {qid: dense nDCG@10}}."""
        return {
            n: ndcg10(
                s["dev_qrels"],
                to_run(
                    s["dev_qids"], s["doc_ids"], search(dmat[n], s["docs"])
                ),
            )[1]
            for n, s in sets.items()
        }

    def half(p, which):
        """Return 100 x nDCG@10 per dataset and macro on a half."""
        by = {
            n: 100 * mean(p[n][q] for q in halves[n][which]) for n in DATASETS
        }
        return {**by, "macro": mean(by.values())}

    def seed_mean(ps, which):
        """Return half() averaged over seeds."""
        rows = [half(p, which) for p in ps]
        return {k: mean(r[k] for r in rows) for k in rows[0]}

    pq, emb = {}, {}
    out["per_query_dense"] = pq
    t0 = time.time()
    model = student(0)
    emb["base"] = [
        {
            n: (enc(model, s["dev_texts"]), enc(model, s["texts"]))
            for n, s in sets.items()
        }
    ]
    base = emb["base"][0]
    pq["base"] = [per_query({n: e[0] for n, e in base.items()})]
    free, out["losses"]["free_fit"] = {}, {}
    for n, s in sets.items():
        free[n], out["losses"]["free_fit"][n] = fit_free(base[n][1], s)
    out["select"]["base"] = seed_mean(pq["base"], "select")
    out["seconds"]["base_and_free"] = time.time() - t0
    print(
        "base select",
        out["select"]["base"],
        "| free fit loss",
        out["losses"]["free_fit"],
        flush=True,
    )

    keys_np = np.concatenate([base[n][1] for n in DATASETS])
    keys = torch.from_numpy(keys_np)
    src = np.concatenate(
        [[i] * len(sets[n]["texts"]) for i, n in enumerate(DATASETS)]
    )
    offset = dict(
        zip(
            DATASETS,
            np.cumsum([0] + [len(sets[n]["texts"]) for n in DATASETS]),
        )
    )
    targets = np.concatenate([free[n] for n in DATASETS])
    report_pos = {
        n: [sets[n]["dev_qids"].index(q) for q in halves[n]["report"]]
        for n in DATASETS
    }

    def with_memory(embs, k, lam, clusters=None, rows=None, oracle=False):
        """Add the memory to a system's dev embeddings.

        embs {name: (dev, train)} of a system -> {name: dev embeddings}
        with the memory added. clusters: (labels, centroids, threshold)
        for routed lookup; rows: log subset; oracle: each dataset's own
        rows.
        """
        res = torch.from_numpy(
            targets - np.concatenate([embs[n][1] for n in DATASETS])
        )
        dmat = {}
        for i, n in enumerate(DATASETS):
            e, q = torch.from_numpy(embs[n][0]), torch.from_numpy(base[n][0])
            if clusters is not None:
                dmat[n] = routed_memory(e, q, keys, res, k, lam, *clusters)
            elif oracle:
                dmat[n] = memory(
                    e,
                    q,
                    keys,
                    res,
                    k,
                    lam,
                    mask=torch.from_numpy(src == i)[None],
                )
            elif rows is not None:
                dmat[n] = memory(e, q, keys[rows], res[rows], k, lam)
            else:
                dmat[n] = memory(e, q, keys, res, k, lam)
        return {n: v.numpy() for n, v in dmat.items()}

    def describe(labels, centroids):
        """Describe the clusters.

        Sizes, dataset composition, purity, centroid hash and
        thresholds.
        """
        lab = labels.numpy()
        comp = [
            {
                n: int(((lab == c) & (src == i)).sum())
                for i, n in enumerate(DATASETS)
            }
            for c in range(len(centroids))
        ]
        own = (
            (keys * torch.nn.functional.normalize(centroids, dim=-1)[labels])
            .sum(1)
            .numpy()
        )
        return {
            "sizes": [sum(c.values()) for c in comp],
            "composition": comp,
            "purity": [
                max(c.values()) / max(1, sum(c.values())) for c in comp
            ],
            "centroids_sha256": hashlib.sha256(
                centroids.numpy().astype(np.float32).tobytes()
            ).hexdigest(),
            "thresholds": {
                p: float(np.percentile(own, p))
                for p in MOE_THRESHOLDS
                if p is not None
            },
        }

    def fallback_share(centroids, threshold):
        """Return the share of report questions sent to the fallback."""
        by = {
            n: route(
                torch.from_numpy(base[n][0][report_pos[n]]),
                centroids,
                threshold,
            )[1]
            .float()
            .mean()
            .item()
            for n in DATASETS
        }
        n_all = sum(len(report_pos[n]) for n in DATASETS)
        return {
            **by,
            "pooled": sum(by[n] * len(report_pos[n]) for n in DATASETS)
            / n_all,
        }

    def pick_grid(arm, grid):
        """Pick on select from a grid {config tuple: per-query values}."""
        out["grids"][arm] = [
            {"config": list(cfg), "select": half(p, "select")}
            for cfg, p in grid.items()
        ]
        cfg = max(grid, key=lambda c: half(grid[c], "select")["macro"])
        pq[arm], out["select"][arm] = [grid[cfg]], half(grid[cfg], "select")
        return cfg

    t0 = time.time()
    grid = {
        (g["k"], g["lam"]): per_query(with_memory(base, **g)) for g in MEMORY
    }
    k_pool, lam_pool = pick_grid("memory_pooled", grid)
    out["picks"]["memory_pooled"] = {"k": k_pool, "lam": lam_pool}
    print("memory_pooled", out["grids"]["memory_pooled"], flush=True)

    fits = {}
    for n_clusters in MOE_K:
        km = KMeans(
            n_clusters, random_state=KMEANS_SEED, n_init=KMEANS_N_INIT
        ).fit(keys_np)
        c = torch.from_numpy(km.cluster_centers_.astype(np.float32))
        fits[n_clusters] = (
            route(keys, c)[0],
            c,
        )
        out["clusters"][f"kmeans_K{n_clusters}"] = info = {
            "seed": KMEANS_SEED,
            "n_init": KMEANS_N_INIT,
            **describe(*fits[n_clusters]),
        }
        print(
            "kmeans K",
            n_clusters,
            "sizes",
            info["sizes"],
            "purity",
            [round(p, 2) for p in info["purity"]],
            flush=True,
        )
        if not all(info["sizes"]):
            raise RuntimeError(
                f"K={n_clusters}: empty cluster {info['sizes']}"
            )

    def thr(n_clusters, p, info_key="kmeans"):
        """Return the fallback threshold of a K-cluster pick."""
        return (
            None
            if p is None
            else out["clusters"][f"{info_key}_K{n_clusters}"]["thresholds"][p]
        )

    grid = {
        (n_clusters, g["k"], g["lam"], p): per_query(
            with_memory(
                base,
                g["k"],
                g["lam"],
                clusters=(*fits[n_clusters], thr(n_clusters, p)),
            )
        )
        for n_clusters in MOE_K
        for g in MEMORY
        for p in MOE_THRESHOLDS
    }
    n_clusters, k_cl, lam_cl, p_cl = pick_grid("memory_clusters", grid)
    labels, centroids, threshold = *fits[n_clusters], thr(n_clusters, p_cl)
    picked = (labels, centroids, threshold)
    out["picks"]["memory_clusters"] = {
        "K": n_clusters,
        "k": k_cl,
        "lam": lam_cl,
        "threshold_percentile": p_cl,
        "threshold": threshold,
    }
    out["fallback_share_report"]["memory_clusters"] = fallback_share(
        centroids, threshold
    )
    pq["memory_pooled_fallback"] = [grid[(1, k_cl, lam_cl, p_cl)]]
    out["select"]["memory_pooled_fallback"] = half(
        grid[(1, k_cl, lam_cl, p_cl)], "select"
    )
    out["fallback_share_report"]["memory_pooled_fallback"] = fallback_share(
        fits[1][1], thr(1, p_cl)
    )
    out["seconds"]["memory_pooled_clusters"] = time.time() - t0
    print(
        "memory_clusters pick",
        out["picks"]["memory_clusters"],
        out["select"]["memory_clusters"],
        flush=True,
    )
    _save(out, path)

    t0 = time.time()
    rl = torch.from_numpy(
        np.random.default_rng(RANDOM_CLUSTERS_SEED).integers(
            n_clusters, size=len(keys_np)
        )
    )
    rc = torch.stack([keys[rl == c].mean(0) for c in range(n_clusters)])
    out["clusters"][f"random_K{n_clusters}"] = {
        "seed": RANDOM_CLUSTERS_SEED,
        **describe(rl, rc),
    }
    r_thr = thr(n_clusters, p_cl, "random")
    pq["memory_random_clusters"] = [
        per_query(with_memory(base, k_cl, lam_cl, clusters=(rl, rc, r_thr)))
    ]
    out["fallback_share_report"]["memory_random_clusters"] = fallback_share(
        rc, r_thr
    )
    pq["memory_oracle_dataset"] = [
        per_query(with_memory(base, k_cl, lam_cl, oracle=True))
    ]
    by_lam = {
        lam: per_query(with_memory(base, k_cl, lam, clusters=picked))
        for lam in MOE_CLUSTER_LAMS
    }
    c_dev = {
        n: route(torch.from_numpy(base[n][0]), centroids)[0].numpy()
        for n in DATASETS
    }
    weight = {
        n: 1 / (len(DATASETS) * len(halves[n]["select"])) for n in DATASETS
    }
    gain = {lam: np.zeros(n_clusters) for lam in MOE_CLUSTER_LAMS}
    for n in DATASETS:
        pos = {q: i for i, q in enumerate(sets[n]["dev_qids"])}
        for lam in MOE_CLUSTER_LAMS:
            for q in halves[n]["select"]:
                gain[lam][c_dev[n][pos[q]]] += weight[n] * by_lam[lam][n][q]
    lam_c = [
        max(MOE_CLUSTER_LAMS, key=lambda lam: gain[lam][c])
        for c in range(n_clusters)
    ]
    pq["memory_clusters_lambda_per_cluster"] = [
        {
            n: {
                q: by_lam[lam_c[c_dev[n][i]]][n][q]
                for i, q in enumerate(sets[n]["dev_qids"])
            }
            for n in DATASETS
        }
    ]
    out["picks"]["memory_clusters_lambda_per_cluster"] = {
        "lam_per_cluster": lam_c,
        "clusters_per_lam": {
            str(lam): lam_c.count(lam) for lam in MOE_CLUSTER_LAMS
        },
    }
    for arm in [
        "memory_random_clusters",
        "memory_oracle_dataset",
        "memory_clusters_lambda_per_cluster",
    ]:
        out["select"][arm] = half(pq[arm][0], "select")
    out["seconds"]["memory_controls"] = time.time() - t0
    print(
        "controls select",
        {a: round(out["select"][a]["macro"], 2) for a in pq},
        "| lambda per cluster",
        lam_c,
        flush=True,
    )

    t0 = time.time()
    curve = out["log_size_curve"] = {}
    for frac in LOG_FRACTIONS:
        rows = [
            half(
                per_query(
                    with_memory(
                        base,
                        k_pool,
                        lam_pool,
                        rows=torch.from_numpy(stratified_subset(src, frac, s)),
                    )
                ),
                "report",
            )
            for s in LOG_SEEDS
        ]
        curve[str(frac)] = {
            "log_rows": len(stratified_subset(src, frac, LOG_SEEDS[0])),
            "seeds": LOG_SEEDS,
            **{
                c: {
                    "subsets": [r[c] for r in rows],
                    "mean": mean(r[c] for r in rows),
                    "std": stdev(r[c] for r in rows),
                }
                for c in rows[0]
            },
        }
    out["seconds"]["log_size_curve"] = time.time() - t0
    print(
        "log size curve (report macro)",
        {f: round(v["macro"]["mean"], 2) for f, v in curve.items()},
        flush=True,
    )
    _save(out, path)

    t0 = time.time()
    for seed in K1_SEEDS:
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        model = SentenceTransformer(
            DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
        )
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        embs = {
            n: (enc(model, s["dev_texts"]), enc(model, s["texts"]))
            for n, s in sets.items()
        }
        pq.setdefault("memory_on_k1", []).append(
            per_query(with_memory(embs, k_cl, lam_cl, clusters=picked))
        )
    out["select"]["memory_on_k1"] = seed_mean(pq["memory_on_k1"], "select")
    out["fallback_share_report"]["memory_on_k1"] = out[
        "fallback_share_report"
    ]["memory_clusters"]
    out["seconds"]["memory_on_k1"] = time.time() - t0
    print("memory_on_k1 select", out["select"]["memory_on_k1"], flush=True)
    _save(out, path)

    t0 = time.time()
    c_tr, off_tr = route(keys, centroids, threshold)
    routes = {
        n: route(torch.from_numpy(base[n][0]), centroids, threshold)
        for n in DATASETS
    }
    moe = {lam: [] for lam in MOE_WISE}
    for seed in K1_SEEDS:
        embs = {
            lam: {n: (base[n][0].copy(), base[n][1].copy()) for n in DATASETS}
            for lam in MOE_WISE
        }
        for c in range(n_clusters):
            sub = {}
            for i, n in enumerate(DATASETS):
                rows = (
                    np.flatnonzero((labels.numpy() == c) & (src == i))
                    - offset[n]
                ).tolist()
                if rows:
                    s, r = sets[n], torch.tensor(rows, device=DEVICE)
                    sub[n] = {
                        **s,
                        "texts": [s["texts"][j] for j in rows],
                        "idx": s["idx"][r],
                        "z": s["z"][r],
                        "mask": s["mask"][r],
                    }
            model = None
            model = student(seed)
            loss = [x for _, x in train(model, sub, **pick3)]
            out["losses"].setdefault("moe_lora", {}).setdefault(
                str(seed), []
            ).append(loss)
            adapter = (
                f"cache/adapters/moe_{teachers}_K{n_clusters}_c{c}_seed{seed}"
            )
            model.transformers_model.save_pretrained(adapter)
            out["adapter_sha256"][adapter] = _sha256(
                f"{adapter}/adapter_model.safetensors"
            )
            for lam in sorted(MOE_WISE, reverse=True):
                scale_lora(model, lam)
                for n, s in sets.items():
                    dev_rows = np.flatnonzero(
                        (routes[n][0] == c).numpy() & ~routes[n][1].numpy()
                    )
                    tr_rows = (
                        np.flatnonzero(
                            (c_tr == c).numpy()
                            & ~off_tr.numpy()
                            & (src == DATASETS.index(n))
                        )
                        - offset[n]
                    )
                    if len(dev_rows):
                        embs[lam][n][0][dev_rows] = enc(
                            model, [s["dev_texts"][j] for j in dev_rows]
                        )
                    if len(tr_rows):
                        embs[lam][n][1][tr_rows] = enc(
                            model, [s["texts"][j] for j in tr_rows]
                        )
            print(
                "seed",
                seed,
                "expert",
                c,
                "train rows",
                sum(len(v["texts"]) for v in sub.values()),
                "loss",
                [round(x, 4) for x in loss],
                flush=True,
            )
        for lam in MOE_WISE:
            moe[lam].append(embs[lam])
        _save(out, path)
    wise_grid = {
        lam: [
            per_query({n: e[0] for n, e in embs.items()}) for embs in moe[lam]
        ]
        for lam in MOE_WISE
    }
    pq["moe_lora"], emb["moe_lora"] = wise_grid[1.0], moe[1.0]
    out["grids"]["moe_lora_wise"] = [
        {"lam": lam, "select": seed_mean(ps, "select")}
        for lam, ps in wise_grid.items()
    ]
    lam_w = max(
        MOE_WISE, key=lambda lam: seed_mean(wise_grid[lam], "select")["macro"]
    )
    pq["moe_lora_wise"], emb["moe_lora_wise"] = wise_grid[lam_w], moe[lam_w]
    out["picks"]["moe_lora_wise"] = {"lam": lam_w}
    for arm in ["moe_lora", "moe_lora_wise"]:
        out["select"][arm] = seed_mean(pq[arm], "select")
    on = max(
        ["moe_lora", "moe_lora_wise"], key=lambda a: out["select"][a]["macro"]
    )
    pq["moe_lora_memory"] = [
        per_query(with_memory(embs, k_cl, lam_cl, clusters=picked))
        for embs in emb[on]
    ]
    out["select"]["moe_lora_memory"] = seed_mean(
        pq["moe_lora_memory"], "select"
    )
    out["picks"]["moe_lora_memory"] = {
        "on": on,
        "K": n_clusters,
        "k": k_cl,
        "lam": lam_cl,
        "threshold_percentile": p_cl,
    }
    for arm in ["moe_lora", "moe_lora_wise", "moe_lora_memory"]:
        out["fallback_share_report"][arm] = out["fallback_share_report"][
            "memory_clusters"
        ]
    out["seconds"]["moe_lora"] = time.time() - t0
    print(
        "moe_lora select",
        {
            a: round(out["select"][a]["macro"], 2)
            for a in ["moe_lora", "moe_lora_wise", "moe_lora_memory"]
        },
        flush=True,
    )
    model = None
    gc.collect()
    torch.cuda.empty_cache()

    avg = {
        a: {
            n: {q: mean(p[n][q] for p in ps) for q in ps[0][n]}
            for n in DATASETS
        }
        for a, ps in pq.items()
    }
    out["report"], out["p_value_report"], out["per_query_dense_seed_mean"] = (
        {},
        {},
        avg,
    )

    def rep(a, n):
        """Return arm a's report-half values of dataset n."""
        return [avg[a][n][q] for q in halves[n]["report"]]

    def macro_w(a):
        """Return arm a's report values, macro-weighted."""
        return sum(
            (
                [
                    v / (len(DATASETS) * len(halves[n]["report"]))
                    for v in rep(a, n)
                ]
                for n in DATASETS
            ),
            [],
        )

    for a, ps in pq.items():
        rows = [half(p, "report") for p in ps]
        out["report"][a] = {
            c: {
                "seeds": [r[c] for r in rows],
                "mean": mean(r[c] for r in rows),
                "std": stdev(r[c] for r in rows) if len(rows) > 1 else None,
            }
            for c in rows[0]
        }
        out["p_value_report"][a] = {
            f"vs_{ref}": {
                **{
                    n: paired_randomization(rep(a, n), rep(ref, n))
                    for n in DATASETS
                },
                "macro": paired_randomization(macro_w(a), macro_w(ref)),
            }
            for ref in ["base", "memory_pooled"]
            if ref != a
        }
    cl, po = (
        out["report"]["memory_clusters"]["macro"]["mean"],
        out["report"]["memory_pooled"]["macro"]["mean"],
    )
    p_gate = out["p_value_report"]["memory_clusters"]["vs_memory_pooled"][
        "macro"
    ]
    p_fb = paired_randomization(
        macro_w("memory_clusters"), macro_w("memory_pooled_fallback")
    )
    out["gate"] = {
        "picked_K": n_clusters,
        "macro_memory_clusters": cl,
        "macro_memory_pooled": po,
        "p_macro": p_gate,
        "macro_memory_pooled_fallback": out["report"][
            "memory_pooled_fallback"
        ]["macro"]["mean"],
        "p_macro_vs_memory_pooled_fallback": p_fb,
        "pass": n_clusters > 1 and cl > po and p_gate < 0.05,
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in [*LIBS, "scikit-learn"]}
    _save(out, path)
    peak_memory()

    cols = [*DATASETS, "macro"]
    print(
        f"\n{'dense nDCG@10, report half':<36}"
        + "".join(f"{c:>16}" for c in cols)
        + f"{'select macro':>14}  p macro vs base / vs memory_pooled"
    )
    for a, r in out["report"].items():

        def cell(c):
            """Format the mean (and std when known) of row r at column c."""
            return f"{r[c]['mean']:.2f}" + (
                f" +-{r[c]['std']:.2f}" if r[c]["std"] is not None else ""
            )

        p = out["p_value_report"][a]
        print(
            f"{a:<36}"
            + "".join(f"{cell(c):>16}" for c in cols)
            + f"{out['select'][a]['macro']:>14.2f}  "
            + " / ".join(
                f"{p[k]['macro']:.3f}" if k in p else "-"
                for k in ["vs_base", "vs_memory_pooled"]
            )
        )
    print(
        "log size curve, report macro mean +- std:",
        {
            f: f"{v['macro']['mean']:.2f} +-{v['macro']['std']:.2f}"
            for f, v in curve.items()
        },
    )
    print("picks:", out["picks"])
    print(
        "fallback share (report, pooled):",
        {
            a: round(v["pooled"], 3)
            for a, v in out["fallback_share_report"].items()
        },
    )
    print(
        "gate:",
        "PASS" if out["gate"]["pass"] else "FAIL",
        out["gate"],
        "-",
        MOE_GATE,
    )
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.0f} min"
    )


def two_way(pq, halves, ref=None):
    """Select both ways on the dev halves.

    Selection both ways on the dev halves. pq {config: {dataset: {qid:
    nDCG@10}}} (0-1 values, str configs); halves {dataset:
    data.dev_halves}. "select->report": the config with the best macro
    (x100, mean over datasets) on select, reported on report;
    "report->select" the inverse. The first config wins ties. ref (one
    config's shape, e.g. base): deltas and paired sign-flip p per
    dataset and on the macro (queries of all datasets concatenated, each
    weighted by 1 / (number of datasets x its half size), as
    memory_moe's macro_w).
    """
    from statistics import mean

    from moe_lora.evaluate import paired_randomization

    names = list(halves)

    def half(p, h):
        """Return 100 x nDCG@10 per dataset and macro on h."""
        by = {n: 100 * mean(p[n][q] for q in halves[n][h]) for n in names}
        return {**by, "macro": mean(by.values())}

    def w(p, h):
        """Return the macro-weighted values of p on half h."""
        return [
            p[n][q] / (len(names) * len(halves[n][h]))
            for n in names
            for q in halves[n][h]
        ]

    out = {
        "grid": {
            c: {h: half(p, h) for h in ["select", "report"]}
            for c, p in pq.items()
        }
    }
    for on, rep in [("select", "report"), ("report", "select")]:
        cfg = max(pq, key=lambda c: out["grid"][c][on]["macro"])
        r = out[f"{on}->{rep}"] = {
            "pick": cfg,
            "picked_on": out["grid"][cfg][on],
            "reported": out["grid"][cfg][rep],
        }
        if ref is not None:
            r["ref"] = half(ref, rep)
            r["delta"] = {k: r["reported"][k] - r["ref"][k] for k in r["ref"]}
            r["p"] = {
                **{
                    n: paired_randomization(
                        [pq[cfg][n][q] for q in halves[n][rep]],
                        [ref[n][q] for q in halves[n][rep]],
                    )
                    for n in names
                },
                "macro": paired_randomization(w(pq[cfg], rep), w(ref, rep)),
            }
    return out


def _print_two_way(label, tw):
    """Print both directions of a two_way result."""
    for k in ["select->report", "report->select"]:
        r = tw[k]
        print(
            f"{label} {k}: pick {r['pick']} | reported",
            {c: round(v, 2) for c, v in r["reported"].items()},
            "| delta",
            {c: round(v, 2) for c, v in r.get("delta", {}).items()},
            "| p",
            {c: round(v, 4) for c, v in r.get("p", {}).items()},
            flush=True,
        )


FREE_STEPS = [
    20,
    60,
    100,
    500,
]


def free_ceiling(teachers):
    """Fit one free query vector per dev question (6.1).

    Diagnostic 6.1 as a command: one free query vector per dev question,
    started at its base embedding and fitted (experts.fit_free, lr 3e-3,
    tau 0.05, T 1, 256 negatives, seed 0, 500 steps) to the teacher z
    over its own dev candidates. Transductive upper bound for query-only
    adaptation over the frozen index, not a method. Per snapshot step:
    full-corpus dense nDCG@10 on dev, share of the top-10 inside the
    candidates, mean cosine to the base embedding; the step is picked
    both ways on the dev halves (two_way).

    The teacher-dev tag is the bare name. A deliberate simplification:
    prepare drops questions with fewer than 2 candidates; none is
    dropped on these dev sets, so the run fails loudly instead of
    re-aligning qids if that ever changes. search returns each top-k
    sorted. The curve covers all of dev at every step and is
    descriptive.
    """
    cap_vram()
    from statistics import mean

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import T, fit_free, prepare, student
    from moe_lora.index import DENSE_BATCH, DENSE_QUERY_PROMPT, search, to_run
    from moe_lora.teacher import ENSEMBLE

    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = time.time()
    fit = {
        "lr": 3e-3,
        "steps": max(FREE_STEPS),
        "tau": 0.05,
        "n_neg": 256,
        "seed": 0,
    }
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "steps": FREE_STEPS,
        "fit": {**fit, "T": T},
        "settings": {
            "candidates": "experts.prepare on the dev questions (teacher-dev "
            "cache, strict reads)",
            "base": "student(0), untrained adapter",
            "retrieval": "dense top-1000 over the full corpus",
            "dropped": "questions prepare drops (< 2 candidates) keep their "
            "base embedding",
            "top10_in_candidates": "mean over fitted questions of |top-10 & "
            "own "
            "candidates| / 10",
            "selection": "two_way over the steps, ref = base",
        },
        "queries_dev": {},
        "dropped_questions": {},
        "missing_pairs": {},
        "halves": {},
        "fit_loss": {},
        "top10_in_candidates": {},
        "cos_to_base": {},
        "seconds": {},
    }
    path = f"runs/free_ceiling_{teachers}.json"
    model = student(0)
    pq, halves = {"base": {}, **{str(k): {} for k in FREE_STEPS}}, {}
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        dev = list(d["qrels"]["dev"])
        s = prepare(d, name, dev, members, name)
        if len(s["texts"]) != len(dev):
            raise RuntimeError(
                f"{name}: prepare dropped "
                f"{len(dev) - len(s['texts'])} dev questions"
            )
        rows = list(range(len(dev)))
        halves[name] = dev_halves(name, dev)
        out["queries_dev"][name], out["dropped_questions"][name] = len(dev), []
        out["missing_pairs"][name], out["halves"][name] = (
            s["missing_pairs"],
            {h: len(q) for h, q in halves[name].items()},
        )
        e0 = model.encode(
            s["dev_texts"],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        _, out["fit_loss"][name], snaps = fit_free(
            e0[rows], s, at=FREE_STEPS, **fit
        )
        cands = [
            set(s["idx"][i][s["mask"][i]].tolist()) for i in range(len(rows))
        ]
        for step, vecs in [
            ("base", e0[rows]),
            *((str(k), snaps[k]) for k in FREE_STEPS),
        ]:
            emb = e0.copy()
            emb[rows] = vecs
            res = search(emb, s["docs"])
            pq[step][name] = ndcg10(
                s["dev_qrels"], to_run(dev, s["doc_ids"], res)
            )[1]
            out["top10_in_candidates"].setdefault(step, {})[name] = 100 * mean(
                len(c & set(list(res[r])[:10])) / 10
                for r, c in zip(rows, cands)
            )
            out["cos_to_base"].setdefault(step, {})[name] = float(
                (vecs * e0[rows]).sum(1).mean()
            )
        out["seconds"][name] = time.time() - t0
        print(
            name,
            "fit loss",
            out["fit_loss"][name],
            "| dev nDCG@10",
            {k: round(100 * mean(v[name].values()), 2) for k, v in pq.items()},
            flush=True,
        )
    peak_memory()
    out["ndcg10_dev_full"] = {
        k: {n: 100 * mean(v[n].values()) for n in DATASETS}
        for k, v in pq.items()
    }
    out["two_way"] = two_way(
        {k: v for k, v in pq.items() if k != "base"}, halves, ref=pq["base"]
    )
    out["per_query_dense"] = pq
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print("top-10 in candidates %:", out["top10_in_candidates"])
    print("cos to base:", out["cos_to_base"])
    _print_two_way(f"free-ceiling {teachers}", out["two_way"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def fit_diag(teachers):
    """Measure the distillation loss of base and k1 (6.2).

    Diagnostic 6.2 as a command: the distillation loss (eval mode, tau
    0.05, T 1, no random negatives, teacher z over the candidates,
    padding masked) of base and of the phase 3 adapters (every K1 seed,
    sha256 checked) on the train and on the dev questions, per dataset;
    absolute values and the relative reduction vs base.

    tau 0.05 is the tau of diagnostic 6.2 (the gte pick); the adapters'
    own training tau is the meaningful one. The missing_pairs "train"
    key counts the qids passed.
    """
    cap_vram()
    import gc
    from statistics import mean

    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.experts import (
        T,
        batch_sim,
        distill_loss,
        embed,
        prepare,
        student,
    )
    from moe_lora.index import DENSE_MODEL, DENSE_REVISION, MAX_LENGTH
    from moe_lora.evaluate import DEVICE
    from moe_lora.teacher import ENSEMBLE

    batch = 64
    k1, adapters, hashes = _k1_adapters(teachers, "fit-diag")
    taus = sorted({0.05, k1["pick"]["tau"]})
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "k1_adapter_sha256": hashes,
        "taus": taus,
        "k1_pick_tau": k1["pick"]["tau"],
        "T": T,
        "settings": {
            "loss": "experts.distill_loss over the candidates only (no "
            "random negatives), model.eval(), no_grad; "
            "mean over questions",
            "train": "prepare on the train questions as phase 3",
            "dev": "prepare on the dev questions (teacher-dev cache)",
            "reduction": "(base - adapter) / base",
        },
        "questions": {},
        "missing_pairs": {},
        "loss": {},
        "seconds": {},
    }
    sets = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets["train", name] = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        sets["dev", name] = prepare(
            d, name, list(d["qrels"]["dev"]), members, name
        )
        for split in ["train", "dev"]:
            out["questions"].setdefault(split, {})[name] = len(
                sets[split, name]["texts"]
            )
            out["missing_pairs"].setdefault(split, {})[name] = sets[
                split, name
            ]["missing_pairs"]["train"]
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - start

    def losses(model):
        """Return {tau: {split: {name: mean loss}}}."""
        model.eval()
        r = {}
        with torch.no_grad():
            for (split, name), s in sets.items():
                tot = dict.fromkeys(taus, 0.0)
                for b in torch.arange(len(s["texts"])).split(batch):
                    q = embed(model, [s["texts"][i] for i in b.tolist()])
                    b = b.to(DEVICE)
                    sim = batch_sim(q, s["docs_t"], s["idx"][b])
                    for tau in taus:
                        tot[tau] += distill_loss(
                            sim, s["z"][b], T, tau, s["mask"][b]
                        ).item() * len(b)
                for tau in taus:
                    r.setdefault(str(tau), {}).setdefault(split, {})[name] = (
                        tot[tau] / len(s["texts"])
                    )
        return r

    t0 = time.time()
    out["loss"]["base"] = losses(student(0))
    for seed in K1_SEEDS:
        model = None
        gc.collect()
        model = SentenceTransformer(
            DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
        )
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        out["loss"][f"k1_seed{seed}"] = losses(model)
        print("seed", seed, out["loss"][f"k1_seed{seed}"], flush=True)
    out["seconds"]["losses"] = time.time() - t0
    loss = out["loss"]
    loss["k1_mean"] = {
        t: {
            sp: {
                n: mean(loss[f"k1_seed{s}"][t][sp][n] for s in K1_SEEDS)
                for n in DATASETS
            }
            for sp in by
        }
        for t, by in loss["base"].items()
    }
    out["reduction"] = {
        a: {
            t: {
                sp: {
                    n: (loss["base"][t][sp][n] - loss[a][t][sp][n])
                    / loss["base"][t][sp][n]
                    for n in DATASETS
                }
                for sp in by
            }
            for t, by in loss["base"].items()
        }
        for a in loss
        if a != "base"
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, f"runs/fit_diag_{teachers}.json")
    peak_memory()
    for a, r in out["loss"].items():
        print(
            f"{a:<12}",
            {
                t: {
                    sp: {n: round(v, 4) for n, v in by.items()}
                    for sp, by in bt.items()
                }
                for t, bt in r.items()
            },
        )
    for t, bt in out["reduction"]["k1_mean"].items():
        print(
            f"reduction k1_mean, tau {t}:",
            {
                sp: {n: f"{100 * v:.1f}%" for n, v in by.items()}
                for sp, by in bt.items()
            },
        )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


ROCCHIO = [{"k": k, "a": a} for k in (3, 5, 10) for a in (0.9, 0.7, 0.5)]
CSLS = [0.25, 0.5, 1.0]
CSLS_K = 10


def _base_dev(model, name, d):
    """Return dev qids and base query and document embeddings.

    Dev qids, base dev query embeddings and the cached base document
    embeddings of one dataset.
    """
    import numpy as np

    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        cache_path,
    )

    dev = list(d["qrels"]["dev"])
    path = cache_path(DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `run.py baselines` first")
    docs = np.load(path)
    q = model.encode(
        [d["queries"][x] for x in dev],
        prompt=DENSE_QUERY_PROMPT,
        batch_size=DENSE_BATCH,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return dev, q, docs


def query_baselines():
    """Run training-free query-side baselines on base.

    Training-free query-side baselines on the base model, dense-only,
    dev: vector Rocchio PRF (experts.rocchio, grid ROCCHIO) and a
    CSLS-style hubness correction (experts.csls_hub over the
    same-dataset train-question bank of base embeddings, grid CSLS).
    Each family picked both ways on the dev halves (two_way), p vs base.
    Train questions are used as texts only (no train labels).

    The CSLS score uses [q, -g] . [d, hub] = q.d - g * hub.
    """
    cap_vram()
    from statistics import mean

    import numpy as np

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import csls_hub, rocchio, student
    from moe_lora.index import DENSE_BATCH, DENSE_QUERY_PROMPT, search, to_run

    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "grid_space": {"rocchio": ROCCHIO, "csls_g": CSLS, "csls_k": CSLS_K},
        "settings": {
            "base": "student(0), untrained adapter",
            "rocchio": "q' = a q + (1 - a) mean of the base top-k document "
            "embeddings, re-normalized, then dense top-1000",
            "csls": "score = q.d - g * mean of d's top-10 cosine to the "
            "same-dataset train-question bank (base embeddings)",
            "selection": "two_way per family, ref = base",
        },
        "halves": {},
        "bank_size": {},
        "seconds": {},
    }
    model = student(0)
    pq, halves = {}, {}
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        dev, q, docs = _base_dev(model, name, d)
        qrels, halves[name] = d["qrels"]["dev"], dev_halves(name, dev)
        out["halves"][name] = {h: len(x) for h, x in halves[name].items()}

        def score(qmat, dmat):
            """Return dev per-query nDCG@10 of a search."""
            return ndcg10(
                qrels, to_run(dev, d["doc_ids"], search(qmat, dmat))
            )[1]

        pq.setdefault("base", {})[name] = score(q, docs)
        for c in ROCCHIO:
            pq.setdefault(f"rocchio_k{c['k']}_a{c['a']}", {})[name] = score(
                rocchio(q, docs, c["k"], c["a"]), docs
            )
        bank = model.encode(
            [d["queries"][x] for x in d["qrels"]["train"]],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        out["bank_size"][name] = len(bank)
        hub = csls_hub(docs, bank, CSLS_K)
        dmat = np.hstack([docs, hub[:, None]]).astype(np.float32)
        for g in CSLS:
            pq.setdefault(f"csls_g{g}", {})[name] = score(
                np.hstack([q, np.full((len(q), 1), -g, np.float32)]), dmat
            )
        out["seconds"][name] = time.time() - t0
        print(
            name,
            {k: round(100 * mean(v[name].values()), 2) for k, v in pq.items()},
            flush=True,
        )
    peak_memory()
    out["two_way"] = {
        fam: two_way(
            {k: v for k, v in pq.items() if k.startswith(fam)},
            halves,
            ref=pq["base"],
        )
        for fam in ["rocchio", "csls"]
    }
    out["per_query_dense"] = pq
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, "runs/query_baselines.json")
    peak_memory()
    for fam, tw in out["two_way"].items():
        _print_two_way(fam, tw)
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


TWOSTAGE_LAMS = [0.25, 0.5, 1.0]


def twostage_scaled(teachers):
    """Scale the 3b twostage adapters by lambda (node A5).

    Node A5: the phase 3b twostage adapters
    (cache/adapters/3b_twostage_<teachers>_seed*, sha256 checked against
    runs/lora_3b_<teachers>.json) with the LoRA delta scaled by lambda
    in TWOSTAGE_LAMS; dense-only dev, seed mean per query, lambda picked
    both ways (two_way), p vs base. lambda 1 must reproduce the 3b
    twostage report macro (CPU here vs T4 there).
    """
    cap_vram()
    import gc
    from statistics import mean

    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import scale_lora, student
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        search,
        to_run,
    )

    src = f"runs/lora_3b_{teachers}.json"
    with open(src) as f:
        ref3b = json.load(f)
    expected = {
        r["seed"]: r["adapter_sha256"] for r in ref3b["losses"]["twostage"]
    }
    adapters = {
        seed: f"cache/adapters/3b_twostage_{teachers}_seed{seed}"
        for seed in K1_SEEDS
    }
    hashes = {
        seed: _sha256(f"{p}/adapter_model.safetensors")
        for seed, p in adapters.items()
    }
    for seed, h in hashes.items():
        if expected.get(seed) != h:
            raise SystemExit(
                f"{adapters[seed]} has sha256 {h}, {src} recorded "
                f"{expected.get(seed)}"
            )
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": ref3b["teachers"],
        "lams": TWOSTAGE_LAMS,
        "adapter_sha256": hashes,
        "twostage_pick_3b": ref3b["picks"]["twostage"],
        "settings": {
            "retrieval": "dense top-1000, dev",
            "seed_mean": "per-query nDCG@10 averaged over K1_SEEDS before the "
            "halves",
            "selection": "two_way over lambda, ref = base (student(0))",
        },
        "halves": {},
        "seconds": {},
    }
    data, halves = {}, {}
    model = student(0)
    pq_base = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        dev, q, docs = _base_dev(model, name, d)
        data[name] = (
            dev,
            [d["queries"][x] for x in dev],
            docs,
            d["doc_ids"],
            d["qrels"]["dev"],
        )
        halves[name] = dev_halves(name, dev)
        out["halves"][name] = {h: len(x) for h, x in halves[name].items()}
        pq_base[name] = ndcg10(
            data[name][4], to_run(dev, d["doc_ids"], search(q, docs))
        )[1]
    del d

    def per_query(m):
        """Return dev per-query nDCG@10 of m."""
        r = {}
        for name, (dev, texts, docs, ids, qrels) in data.items():
            q = m.encode(
                texts,
                prompt=DENSE_QUERY_PROMPT,
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            r[name] = ndcg10(qrels, to_run(dev, ids, search(q, docs)))[1]
        return r

    by_seed = {str(lam): [] for lam in TWOSTAGE_LAMS}
    for seed in K1_SEEDS:
        model = None
        gc.collect()
        model = SentenceTransformer(
            DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
        )
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        for lam in TWOSTAGE_LAMS:
            scale_lora(model, lam)
            by_seed[str(lam)].append(per_query(model))
        print("seed", seed, "done", flush=True)
    peak_memory()
    pq = {
        lam: {
            n: {q: mean(p[n][q] for p in ps) for q in ps[0][n]}
            for n in DATASETS
        }
        for lam, ps in by_seed.items()
    }
    out["two_way"] = two_way(pq, halves, ref=pq_base)

    def half_macro(p):
        """Return the report-half macro of p."""
        return mean(
            100 * mean(p[n][q] for q in halves[n]["report"]) for n in DATASETS
        )

    mine, theirs = (
        out["two_way"]["grid"]["1.0"]["report"]["macro"],
        ref3b["report"]["twostage"]["macro"]["mean"],
    )
    out["check_lambda1"] = {
        "report_macro_cpu": mine,
        "report_macro_3b": theirs,
        "diff": mine - theirs,
        "pass": abs(mine - theirs) <= 0.05,
        "seeds_3b": ref3b["report"]["twostage"]["macro"]["seeds"],
    }
    out["report_per_seed"] = {
        lam: [half_macro(p) for p in ps] for lam, ps in by_seed.items()
    }
    out["per_query_dense"] = {"base": pq_base, **pq}
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, f"runs/twostage_scaled_{teachers}.json")
    peak_memory()
    for lam, g in out["two_way"]["grid"].items():
        print(
            f"lambda {lam}: select {g['select']['macro']:.2f} report "
            f"{g['report']['macro']:.2f}",
            {n: round(g["report"][n], 2) for n in DATASETS},
        )
    _print_two_way(f"twostage-scaled {teachers}", out["two_way"])
    print(
        "lambda 1 check:",
        out["check_lambda1"],
        "| per-seed report macro:",
        out["report_per_seed"],
    )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


BGE_BASE, BGE_BASE_REVISION = (
    "BAAI/bge-base-en-v1.5",
    "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
)
TIMING_DOCS = 1000


def _cpu_name():
    """Return the CPU model name (registry on Windows)."""
    import platform

    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def cpu_timing():
    """Time on this CPU the pieces of a CPU-only plan.

    Wall seconds on this CPU for the pieces a CPU-only plan would run:
    prepare per dataset (train questions, ensemble), fit_free on all
    train questions (60 steps, as the memory uses), one epoch of train()
    with the phase 3 pick on student(1), and encoding TIMING_DOCS FiQA
    documents with bge-small and bge-base (extrapolated to the three
    corpora). Model loading is not timed.

    fit_free runs with the 3b / phase 4 settings: 60 steps.
    """
    cap_vram()
    import gc

    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import BATCH, fit_free, prepare, student, train
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
    )
    from moe_lora.teacher import ENSEMBLE

    with open("runs/lora_k1_ensemble.json") as f:
        k1 = json.load(f)["pick"]
    pick = {k: k1[k] for k in ["lr", "tau", "n_neg", "epochs"]}
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": DEVICE,
        "k1_pick": pick,
        "bge_base_revision": BGE_BASE_REVISION,
        "settings": {
            "timing": "time.time() wall seconds, model loading excluded",
            "encode": f"first {TIMING_DOCS} FiQA documents, batch "
            "DENSE_BATCH, "
            "max length MAX_LENGTH, fp32, normalized",
            "train_epoch": "first epoch of experts.train(student(1), sets, "
            "**k1 "
            "pick)",
        },
        "corpus": {},
        "queries_train": {},
        "seconds": {"prepare": {}, "encode_train_base": {}, "fit_free_60": {}},
    }
    sets = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        t0 = time.time()
        sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        out["seconds"]["prepare"][name] = time.time() - t0
        out["corpus"][name], out["queries_train"][name] = (
            len(d["docs"]),
            len(sets[name]["texts"]),
        )
        if name == "fiqa":
            fiqa_docs = d["docs"][:TIMING_DOCS]
        print(
            name,
            "prepare",
            round(out["seconds"]["prepare"][name], 1),
            flush=True,
        )
    del d
    peak_memory()

    model = student(0)
    for name, s in sets.items():
        t0 = time.time()
        q0 = model.encode(
            s["texts"],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        out["seconds"]["encode_train_base"][name] = time.time() - t0
        t0 = time.time()
        fit_free(q0, s)
        out["seconds"]["fit_free_60"][name] = time.time() - t0
        print(
            name,
            "encode",
            round(out["seconds"]["encode_train_base"][name], 1),
            "fit_free",
            round(out["seconds"]["fit_free_60"][name], 1),
            flush=True,
        )
    _save(out, "runs/cpu_timing.json")

    model = None
    model = student(1)
    t0 = time.time()
    _, out["train_epoch1_loss"] = next(train(model, sets, **pick))
    out["seconds"]["train_one_epoch"] = time.time() - t0
    out["train_steps_one_epoch"] = sum(
        -(-len(s["texts"]) // BATCH) for s in sets.values()
    )
    print("one epoch", round(out["seconds"]["train_one_epoch"], 1), flush=True)
    _save(out, "runs/cpu_timing.json")

    model = None
    del sets
    gc.collect()
    total = sum(out["corpus"].values())
    out["encode_docs"] = {}
    for m, rev in [
        (DENSE_MODEL, DENSE_REVISION),
        (BGE_BASE, BGE_BASE_REVISION),
    ]:
        enc = SentenceTransformer(m, revision=rev, device=DEVICE)
        enc.max_seq_length = MAX_LENGTH
        t0 = time.time()
        enc.encode(
            fiqa_docs,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        sec = time.time() - t0
        out["encode_docs"][m] = {
            "docs": len(fiqa_docs),
            "seconds": sec,
            "docs_per_second": len(fiqa_docs) / sec,
            "extrapolated_hours_all_corpora": sec
            / len(fiqa_docs)
            * total
            / 3600,
            "all_corpora_docs": total,
        }
        print(m, out["encode_docs"][m], flush=True)
        del enc
        gc.collect()
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, "runs/cpu_timing.json")
    peak_memory()
    print(json.dumps(out["seconds"], indent=1))
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


COS_BINS = [
    (">=0.95", 0.95, 2.0),
    ("[0.90,0.95)", 0.90, 0.95),
    ("[0.80,0.90)", 0.80, 0.90),
    ("<0.80", -2.0, 0.80),
]
SMOOTH_NEIGHBOURS, SMOOTH_RANDOM_PAIRS, SMOOTH_SEED = 20, 20_000, 0
JACCARD_NEAR = 0.8
CACHE_RULE = (
    "Pre-registered before the memory-lab run: the memory is "
    "labelled cache-like if >= 70% of the LOO macro gain "
    "(hybrid if the hybrid select->report pick kept a positive "
    "macro delta over base hybrid on report, else dense) "
    "comes from questions whose nearest other log question has "
    "cosine >= 0.90, OR from the top quintile of that "
    "cosine (per dataset). Share = sum over those questions of w * "
    "gain / sum over all of w * gain, w = 1 / (3 x "
    "dataset size), i.e. its part of the macro gain. The rule "
    "applies only when that macro gain is > 0."
)


def paired_stats(mem, ref, qids):
    """Return paired gains, CIs and sign-flip p per dataset.

    qids {name: [qid]} -> per dataset and macro: gain x100, 95% normal
    CI of the mean per-query difference, paired sign-flip p (macro:
    weights 1 / (datasets x n_dataset), as macro_w).
    """
    from statistics import NormalDist, mean, stdev

    from moe_lora.evaluate import paired_randomization

    z, names = NormalDist().inv_cdf(0.975), list(qids)
    r, sds = {}, {}
    for n in names:
        d = [mem[n][x] - ref[n][x] for x in qids[n]]
        sd = stdev(d)
        sds[n] = (sd, len(d))
        r[n] = {
            "n": len(d),
            "gain": 100 * mean(d),
            "ci95": [
                100 * (mean(d) - z * sd / len(d) ** 0.5),
                100 * (mean(d) + z * sd / len(d) ** 0.5),
            ],
            "p": paired_randomization(
                [mem[n][x] for x in qids[n]], [ref[n][x] for x in qids[n]]
            ),
        }

    def w(p):
        """Return the macro-weighted values of p over qids."""
        return [
            p[n][x] / (len(names) * len(qids[n]))
            for n in names
            for x in qids[n]
        ]

    g = mean(r[n]["gain"] for n in names)
    half = (
        100 * z * sum(sd**2 / k for sd, k in sds.values()) ** 0.5 / len(names)
    )
    r["macro"] = {
        "gain": g,
        "ci95": [g - half, g + half],
        "p": paired_randomization(w(mem), w(ref)),
    }
    return r


def sweep(dmat, bm, qids, s, qrels, chunk=1000, alphas=None, dense=False):
    """Return hybrid nDCG@10 of dense embeddings at every alpha.

    Hybrid nDCG@10 of dense embeddings dmat (numpy, rows = qids) fused
    with the BM25 runs bm at every index.ALPHAS (or the given alphas):
    {alpha: {qid: nDCG@10}}. s: a prepare() set (docs, doc_ids). dense:
    also r["dense"], the dense-only nDCG@10 of the same search.
    """
    from moe_lora.index import ALPHAS, convex, search, to_run

    alphas = ALPHAS if alphas is None else alphas
    r = {a: {} for a in alphas} | ({"dense": {}} if dense else {})
    for c in range(0, len(qids), chunk):
        d, ids = search(dmat[c : c + chunk], s["docs"]), qids[c : c + chunk]
        q = {x: qrels[x] for x in ids}
        if dense:
            r["dense"].update(ndcg10(q, to_run(ids, s["doc_ids"], d))[1])
        for a in alphas:
            r[a].update(
                ndcg10(
                    q,
                    to_run(ids, s["doc_ids"], convex(d, bm[c : c + chunk], a)),
                )[1]
            )
    return r


def loo_mask(rows, n):
    """Return the leave-one-out mask for experts.memory.

    Leave-one-out mask for experts.memory: query i (log row rows[i]) may
    use every one of the n log rows except its own.
    """
    import torch

    return torch.arange(n)[None] != torch.as_tensor(rows)[:, None]


def knn_stats(q, keys, k, temp=0.05, mask=None):
    """Return the neighbour lookup statistics of the memory.

    The neighbour lookup of experts.memory (top-k keys by cosine, masked
    keys excluded, softmax(sim / temp)): per query the cosine of the
    nearest allowed key, the entropy of the weights (LADER's ENT(Q)) and
    the top-k row indices. Torch in, numpy out.
    """
    import torch

    sim = q @ keys.T
    if mask is not None:
        sim = sim.masked_fill(~mask, float("-inf"))
    top, i = sim.topk(k, dim=1)
    w = torch.softmax(top / temp, -1)
    return (
        top[:, 0].numpy(),
        -(w * torch.log(w.clamp_min(1e-30))).sum(1).numpy(),
        i.numpy(),
    )


def strata(gain, nn):
    """Group per-query gains of one dataset by neighbour cosine.

    Per-query gains of one dataset grouped by nearest-neighbour cosine
    nn: rank quintiles (the stable ascending order cut in 5 by
    np.array_split; the last is the top) and COS_BINS. Per group: count,
    mean gain, share helped (gain > 0) and hurt (gain < 0). Returns
    (table, top-quintile mask).
    """
    import numpy as np

    gain, nn = np.asarray(gain, float), np.asarray(nn, float)

    def row(m):
        """Summarize the gains of the queries selected by m."""
        if not m.any():
            return {"n": 0, "mean_gain": None, "help": None, "hurt": None}
        return {
            "n": int(m.sum()),
            "mean_gain": float(gain[m].mean()),
            "help": float((gain[m] > 0).mean()),
            "hurt": float((gain[m] < 0).mean()),
        }

    quint, top = [], None
    for g in np.array_split(np.argsort(nn, kind="stable"), 5):
        top = np.zeros(len(gain), bool)
        top[g] = True
        quint.append(
            {
                "nn_cos_min": float(nn[g].min()),
                "nn_cos_max": float(nn[g].max()),
                **row(top),
            }
        )
    return {
        "quintiles": quint,
        "bins": {lab: row((nn >= lo) & (nn < hi)) for lab, lo, hi in COS_BINS},
    }, top


def memory_lab(teachers):
    """Study what the pooled memory does (nodes A1 and A4).

    Nodes A1 and A4: what the pooled memory does. Setup exactly as
    memory_moe (base = student(0), free vectors by fit_free, pooled log
    of the three train sets). dense: MEMORY grid on dev, two_way vs
    base. hybrid: the same dense runs fused with BM25 (convex, alpha
    fixed to runs/teacher_dev.json), two_way vs base hybrid. loo: every
    train question as a query with its own log row masked, at the dense
    and hybrid select->report picks, scored with the train qrels
    (evaluation only). strata: gain by nearest-neighbour cosine;
    CACHE_RULE. smoothness: cosine of residuals vs cosine of questions
    among near neighbours of the train log, and random pairs.

    The rule is saved to disk before any result. Candidates are built
    exactly as phase 3; the BM25 indexes of the train sets serve the LOO
    evaluation only. Sections, in order: dense and hybrid on dev; the
    same configuration as memory_moe's pick (CPU and T4 residuals differ
    in the last digits, so the pick itself can flip on a near-tie and is
    recorded separately), with one search per config feeding both dense
    and hybrid; loo; strata; smoothness (A4); and hybrid_alpha, the
    fusion weight swept (formerly the scratch alpha_sweep.py /
    analyze.py), stored as [split][arm][name][alpha] = {qid: nDCG@10}
    with al {name: alpha}, first wins ties. The sweep at the deployed
    alpha must give the loo hybrid numbers when both picks are the same
    configuration.
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    import torch

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import fit_free, memory, prepare, student
    from moe_lora.index import (
        ALPHAS,
        DENSE_BATCH,
        DENSE_QUERY_PROMPT,
        bm25,
        convex,
        search,
        to_run,
    )
    from moe_lora.teacher import ENSEMBLE

    members = K1_TEACHERS[teachers] or ENSEMBLE
    with open("runs/teacher_dev.json") as f:
        alpha = json.load(f)["alpha"]
    with open(f"runs/memory_moe_{teachers}.json") as f:
        moe = json.load(f)
    moe_ref, moe_pick = (
        moe["report"]["memory_pooled"]["macro"]["mean"],
        moe["picks"]["memory_pooled"],
    )
    del moe
    start = t0 = time.time()
    path = f"runs/memory_lab_{teachers}.json"
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "teachers": members,
        "grid_space": {"memory": MEMORY},
        "cache_rule": CACHE_RULE,
        "alpha": alpha,
        "settings": {
            "setup": "as memory_moe: prepare on the train questions of the "
            "three datasets, base = student(0), free "
            "vectors experts.fit_free defaults (60 steps), pooled "
            "log: keys = base train embeddings, residual = free - "
            "base train embedding, softmax(sim / 0.05) over the top k",
            "dense": "dense top-1000, dev; two_way over MEMORY, ref = base",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha) with "
            "alpha = runs/teacher_dev.json alpha[name], the "
            "deployed hybrid's weight, the same for base and "
            "memory; that alpha was picked on the full dev before "
            "this "
            "work; two_way over MEMORY on the hybrid metric, ref = "
            "base hybrid",
            "loo": "every train question as a query, its own log row "
            "masked (experts.memory mask), (k, lambda) = the "
            "select->report picks of dense and hybrid (never picked "
            "on LOO); duplicates of a question's text stay in the "
            "log",
            "train qrels": "evaluation of LOO only; the log, residuals and "
            "picks "
            "never read them",
            "ci": "95% normal CI of the mean per-query difference, mean "
            "+- z * sd / sqrt(n) (sample sd); macro: weights "
            "1 / (3 x n_dataset), sd = sqrt(sum over datasets of "
            "sd_n^2 / n_n) / 3",
            "p": "paired_randomization (10,000 sign flips, seed 0); "
            "macro over the concatenated weighted values as macro_w",
            "strata": "dev: report half at the select->report picks (gain = "
            "memory - base nDCG@10, x100); loo: all train "
            "questions; nn_cos = cosine of the nearest log key "
            "(LOO: excluding the own row); entropy of the softmax "
            "weights over the pick's top k; quintiles per dataset",
            "jaccard": "share of dev questions (all dev) with a train "
            "question "
            "of the pooled log at token Jaccard >= "
            f"{JACCARD_NEAR} (lowercased whitespace tokens)",
            "hybrid_alpha": "see hybrid_alpha.settings",
            "smoothness": "per dataset's train log: each question's "
            f"{SMOOTH_NEIGHBOURS} nearest other questions by base "
            "cosine (ordered pairs, both directions kept), binned "
            "by question cosine in bins of 0.05 from 0.5 to 1.0 "
            "(bin index floor((cos - 0.5) / 0.05) clipped to 9; "
            "below 0.5 apart); mean cos(residual_i, residual_j); "
            f"baseline {SMOOTH_RANDOM_PAIRS} random same-dataset "
            f"pairs i != j, np.random.default_rng({SMOOTH_SEED})",
        },
        "queries_train": {},
        "missing_pairs": {},
        "halves": {},
        "seconds": {},
        "losses": {},
    }
    _save(out, path)
    sets, halves, train_bm25, train_qrels = {}, {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = s = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        if s["alpha"] != alpha[name]:
            raise ValueError("alpha differs from runs/teacher_dev.json")
        halves[name] = dev_halves(name, s["dev_qids"])
        train_bm25[name] = bm25(d["docs"], s["texts"])
        train_qrels[name] = {q: d["qrels"]["train"][q] for q in s["qids"]}
        out["queries_train"][name], out["missing_pairs"][name] = (
            len(s["texts"]),
            s["missing_pairs"],
        )
        out["halves"][name] = {h: len(q) for h, q in halves[name].items()}
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as normalized embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {n: (enc(s["dev_texts"]), enc(s["texts"])) for n, s in sets.items()}
    model = None
    free = {}
    for n, s in sets.items():
        free[n], out["losses"][n] = fit_free(base[n][1], s)
    keys = torch.from_numpy(np.concatenate([base[n][1] for n in DATASETS]))
    res = torch.from_numpy(
        np.concatenate([free[n] - base[n][1] for n in DATASETS])
    )
    n_keys = len(keys)
    offset = dict(
        zip(
            DATASETS,
            np.cumsum(
                [0] + [len(sets[n]["texts"]) for n in DATASETS]
            ).tolist(),
        )
    )
    out["seconds"]["base_and_free"] = time.time() - t0
    print("free fit loss", out["losses"], flush=True)

    def score(dmat, bm, qids, s, qrels, a, chunk=1000):
        """Return (dense, hybrid) {qid: nDCG@10} of a run."""
        dense, hyb = {}, {}
        for c in range(0, len(qids), chunk):
            r, ids = (
                search(dmat[c : c + chunk], s["docs"]),
                qids[c : c + chunk],
            )
            q = {x: qrels[x] for x in ids}
            dense.update(ndcg10(q, to_run(ids, s["doc_ids"], r))[1])
            hyb.update(
                ndcg10(
                    q,
                    to_run(ids, s["doc_ids"], convex(r, bm[c : c + chunk], a)),
                )[1]
            )
        return dense, hyb

    def dev_scores(dmat):
        """Map {name: dev embeddings} to (dense pq, hybrid pq)."""
        r = {
            n: score(
                dmat[n],
                s["dev_bm25"],
                s["dev_qids"],
                s,
                s["dev_qrels"],
                alpha[n],
            )
            for n, s in sets.items()
        }
        return {n: v[0] for n, v in r.items()}, {n: v[1] for n, v in r.items()}

    def dev_memory(k, lam):
        """Return dev embeddings with the memory added."""
        return {
            n: memory(
                torch.from_numpy(base[n][0]),
                torch.from_numpy(base[n][0]),
                keys,
                res,
                k,
                lam,
            ).numpy()
            for n in DATASETS
        }

    def rnd(p):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            n: {q: round(v, 6) for q, v in x.items()} for n, x in p.items()
        }

    def cfg_name(g):
        """Return the name of memory config g."""
        return f"k{g['k']}_lam{g['lam']}"

    t0 = time.time()
    base_dense, base_hyb = dev_scores({n: base[n][0] for n in DATASETS})
    grid_dense, grid_hyb = {}, {}
    for g in MEMORY:
        grid_dense[cfg_name(g)], grid_hyb[cfg_name(g)] = dev_scores(
            dev_memory(**g)
        )
    zero_dense, zero_hyb = dev_scores(dev_memory(MEMORY[0]["k"], 0.0))
    out["check_lambda0"] = {
        m: max(abs(z[n][q] - b[n][q]) for n in DATASETS for q in b[n])
        for m, z, b in [
            ("dense", zero_dense, base_dense),
            ("hybrid", zero_hyb, base_hyb),
        ]
    }
    out["dense"] = {"two_way": two_way(grid_dense, halves, ref=base_dense)}
    mine = out["dense"]["two_way"]["grid"][cfg_name(moe_pick)]["report"][
        "macro"
    ]
    out["dense"]["reproduction"] = {
        "config": cfg_name(moe_pick),
        "report_macro_here": mine,
        "report_macro_memory_moe": moe_ref,
        "diff": mine - moe_ref,
        "pass": abs(mine - moe_ref) <= 0.05,
        "pick_here": out["dense"]["two_way"]["select->report"]["pick"],
        "same_pick": out["dense"]["two_way"]["select->report"]["pick"]
        == cfg_name(moe_pick),
    }
    out["hybrid"] = {"two_way": two_way(grid_hyb, halves, ref=base_hyb)}
    out["seconds"]["dense_and_hybrid"] = time.time() - t0
    out["per_query_dev"] = {
        "dense": {
            "base": rnd(base_dense),
            **{c: rnd(p) for c, p in grid_dense.items()},
        },
        "hybrid": {
            "base": rnd(base_hyb),
            **{c: rnd(p) for c, p in grid_hyb.items()},
        },
    }
    _print_two_way("dense", out["dense"]["two_way"])
    _print_two_way("hybrid", out["hybrid"]["two_way"])
    print(
        "reproduction",
        out["dense"]["reproduction"],
        "| lambda 0 check",
        out["check_lambda0"],
        flush=True,
    )
    _save(out, path)

    def parse(c):
        """Parse a memory config name back to k and lambda."""
        return {
            "k": int(c.split("_")[0][1:]),
            "lam": float(c.split("_lam")[1]),
        }

    picks = {
        m: parse(out[m]["two_way"]["select->report"]["pick"])
        for m in ["dense", "hybrid"]
    }
    out["picks"] = picks
    hybrid_gain = (
        out["hybrid"]["two_way"]["select->report"]["delta"]["macro"] > 0
    )

    t0 = time.time()
    loo_pq = {m: {"base": {}, "memory": {}} for m in ["dense", "hybrid"]}
    loo_knn = {m: {} for m in ["dense", "hybrid"]}
    out["loo"] = {
        "duplicate_texts": {
            n: len(s["texts"]) - len(set(s["texts"])) for n, s in sets.items()
        },
        "picks": picks,
    }
    for n, s in sets.items():
        q = torch.from_numpy(base[n][1])
        mask = loo_mask(torch.arange(offset[n], offset[n] + len(q)), n_keys)
        b = score(
            base[n][1], train_bm25[n], s["qids"], s, train_qrels[n], alpha[n]
        )
        done = {}
        for m, i in [("dense", 0), ("hybrid", 1)]:
            key = (picks[m]["k"], picks[m]["lam"])
            if key not in done:
                done[key] = score(
                    memory(q, q, keys, res, *key, mask=mask).numpy(),
                    train_bm25[n],
                    s["qids"],
                    s,
                    train_qrels[n],
                    alpha[n],
                )
            loo_pq[m]["base"][n], loo_pq[m]["memory"][n] = b[i], done[key][i]
            nn, ent, _ = knn_stats(q, keys, picks[m]["k"], mask=mask)
            loo_knn[m][n] = {
                "nn_cos": dict(zip(s["qids"], nn.tolist())),
                "entropy": dict(zip(s["qids"], ent.tolist())),
            }
        print(n, "loo done", flush=True)
    del mask

    all_train = {n: s["qids"] for n, s in sets.items()}
    for m in ["dense", "hybrid"]:
        out["loo"][m] = paired_stats(
            loo_pq[m]["memory"], loo_pq[m]["base"], all_train
        )
    out["per_query_loo"] = {
        m: {
            "base": rnd(v["base"]),
            "memory": rnd(v["memory"]),
            "nn_cos": rnd({n: x["nn_cos"] for n, x in loo_knn[m].items()}),
            "entropy": rnd({n: x["entropy"] for n, x in loo_knn[m].items()}),
        }
        for m, v in loo_pq.items()
    }
    out["seconds"]["loo"] = time.time() - t0
    print(
        "loo",
        {
            m: {
                c: round(out["loo"][m][c]["gain"], 3)
                for c in [*DATASETS, "macro"]
            }
            for m in ["dense", "hybrid"]
        },
        flush=True,
    )
    _save(out, path)

    t0 = time.time()
    rep = {n: halves[n]["report"] for n in DATASETS}
    dev_pos = {
        n: {x: i for i, x in enumerate(s["dev_qids"])} for n, s in sets.items()
    }
    out["strata"] = {"dev": {}, "loo": {}}
    for m in ["dense", "hybrid"]:
        c = cfg_name(picks[m])
        mem_dev = (grid_dense if m == "dense" else grid_hyb)[c]
        ref_dev = base_dense if m == "dense" else base_hyb
        for split, qids, mem, ref, knn in [
            ("dev", rep, mem_dev, ref_dev, None),
            (
                "loo",
                all_train,
                loo_pq[m]["memory"],
                loo_pq[m]["base"],
                loo_knn[m],
            ),
        ]:
            per, wg, wg90, wgtop = {}, 0.0, 0.0, 0.0
            for n in DATASETS:
                if knn is None:
                    nn, ent, _ = knn_stats(
                        torch.from_numpy(base[n][0]), keys, picks[m]["k"]
                    )
                    nn, ent = (
                        nn[[dev_pos[n][x] for x in qids[n]]],
                        ent[[dev_pos[n][x] for x in qids[n]]],
                    )
                else:
                    nn, ent = (
                        np.array([knn[n]["nn_cos"][x] for x in qids[n]]),
                        np.array([knn[n]["entropy"][x] for x in qids[n]]),
                    )
                gain = 100 * np.array([mem[n][x] - ref[n][x] for x in qids[n]])
                table, top = strata(gain, nn)
                w = 1 / (len(DATASETS) * len(gain))
                wg, wg90, wgtop = (
                    wg + w * gain.sum(),
                    wg90 + w * gain[nn >= 0.90].sum(),
                    wgtop + w * gain[top].sum(),
                )
                per[n] = {
                    "mean_nn_cos": float(nn.mean()),
                    "mean_entropy": float(ent.mean()),
                    "share_nn_cos_ge_0.90": float((nn >= 0.90).mean()),
                    **table,
                    "by_entropy_quintile": strata(gain, ent)[0]["quintiles"],
                }
            out["strata"][split][m] = {
                "pick": picks[m],
                "per_dataset": per,
                "macro_gain": wg,
                "share_of_macro_gain_nn_cos_ge_0.90": wg90 / wg
                if wg
                else None,
                "share_of_macro_gain_top_quintile": wgtop / wg if wg else None,
            }

    def tok(t):
        """Return the set of lower-cased words of t."""
        return set(t.lower().split())

    log_tokens = [tok(t) for n in DATASETS for t in sets[n]["texts"]]

    def jac(a, b):
        """Return the Jaccard similarity of two sets."""
        return len(a & b) / len(a | b) if a | b else 1.0

    out["strata"]["dev_near_duplicate_jaccard"] = {
        n: mean(
            any(jac(tok(t), b) >= JACCARD_NEAR for b in log_tokens)
            for t in s["dev_texts"]
        )
        for n, s in sets.items()
    }
    basis = "hybrid" if hybrid_gain else "dense"
    lo = out["strata"]["loo"][basis]
    s90, stop = (
        lo["share_of_macro_gain_nn_cos_ge_0.90"],
        lo["share_of_macro_gain_top_quintile"],
    )
    out["cache_like"] = {
        "basis": basis,
        "hybrid_kept_gain": hybrid_gain,
        "loo_macro_gain": lo["macro_gain"],
        "share_nn_cos_ge_0.90": s90,
        "share_top_quintile": stop,
        "cache_like": bool(
            lo["macro_gain"] > 0 and (s90 >= 0.7 or stop >= 0.7)
        ),
    }
    out["seconds"]["strata"] = time.time() - t0
    print("cache rule", out["cache_like"], flush=True)
    _save(out, path)

    t0 = time.time()
    out["smoothness"] = {}
    rng = np.random.default_rng(SMOOTH_SEED)
    for n in DATASETS:
        qmat = base[n][1]
        resid = res[offset[n] : offset[n] + len(qmat)].numpy()
        resid = resid / np.linalg.norm(resid, axis=1, keepdims=True)
        sim = qmat @ qmat.T
        np.fill_diagonal(sim, -np.inf)
        j = np.argpartition(-sim, SMOOTH_NEIGHBOURS - 1, axis=1)[
            :, :SMOOTH_NEIGHBOURS
        ]
        i = np.repeat(np.arange(len(qmat)), SMOOTH_NEIGHBOURS)
        j = j.ravel()
        qc, rc = sim[i, j], (resid[i] * resid[j]).sum(1)
        b = np.clip(np.floor((qc - 0.5) / 0.05).astype(int), 0, 9)
        bins = {
            f"[{0.5 + 0.05 * k:.2f},"
            f"{0.55 + 0.05 * k:.2f}{']' if k == 9 else ')'}": {
                "n": int(((b == k) & (qc >= 0.5)).sum()),
                "mean_residual_cos": float(rc[(b == k) & (qc >= 0.5)].mean())
                if ((b == k) & (qc >= 0.5)).any()
                else None,
            }
            for k in range(10)
        }
        low = qc < 0.5
        ri = rng.integers(len(qmat), size=SMOOTH_RANDOM_PAIRS)
        rj = (
            ri + 1 + rng.integers(len(qmat) - 1, size=SMOOTH_RANDOM_PAIRS)
        ) % len(qmat)
        out["smoothness"][n] = {
            "bins": bins,
            "below_0.5": {
                "n": int(low.sum()),
                "mean_residual_cos": float(rc[low].mean())
                if low.any()
                else None,
            },
            "neighbour_pairs": {
                "n": len(qc),
                "mean_question_cos": float(qc.mean()),
                "mean_residual_cos": float(rc.mean()),
            },
            "random_pairs": {
                "n": SMOOTH_RANDOM_PAIRS,
                "mean_question_cos": float(
                    (qmat[ri] * qmat[rj]).sum(1).mean()
                ),
                "mean_residual_cos": float(
                    (resid[ri] * resid[rj]).sum(1).mean()
                ),
            },
        }
        del sim
    out["seconds"]["smoothness"] = time.time() - t0
    _save(out, path)

    t0 = time.time()
    k, lam = picks["dense"]["k"], picks["dense"]["lam"]
    sw = {sp: {"base": {}, "memory": {}} for sp in ["dev", "loo"]}
    for n, s in sets.items():
        e, q = torch.from_numpy(base[n][0]), torch.from_numpy(base[n][1])
        sw["dev"]["base"][n] = sweep(
            base[n][0], s["dev_bm25"], s["dev_qids"], s, s["dev_qrels"]
        )
        sw["dev"]["memory"][n] = sweep(
            memory(e, e, keys, res, k, lam).numpy(),
            s["dev_bm25"],
            s["dev_qids"],
            s,
            s["dev_qrels"],
        )
        sw["loo"]["base"][n] = sweep(
            base[n][1], train_bm25[n], s["qids"], s, train_qrels[n]
        )
        mask = loo_mask(torch.arange(offset[n], offset[n] + len(q)), n_keys)
        sw["loo"]["memory"][n] = sweep(
            memory(q, q, keys, res, k, lam, mask=mask).numpy(),
            train_bm25[n],
            s["qids"],
            s,
            train_qrels[n],
        )
        del mask
        print(n, "alpha swept", flush=True)

    def at(sp, arm, al):
        """Return the sweep values at the alphas al."""
        return {n: sw[sp][arm][n][al[n]] for n in DATASETS}

    def every(a):
        """Return a for every dataset."""
        return {n: a for n in DATASETS}

    def m100(sp, arm, n, a, ids):
        """Return 100 x the mean sweep value over ids."""
        return 100 * mean(sw[sp][arm][n][a][x] for x in ids)

    def best(sp, arm, ids):
        """Return the best alpha per dataset over ids."""
        return {
            n: max(ALPHAS, key=lambda a: m100(sp, arm, n, a, ids[n]))
            for n in DATASETS
        }

    sel = {n: halves[n]["select"] for n in DATASETS}
    pick_sel = {arm: best("dev", arm, sel) for arm in ["base", "memory"]}
    orc_dev = {arm: best("dev", arm, rep) for arm in ["base", "memory"]}
    orc_loo = {arm: best("loo", arm, all_train) for arm in ["base", "memory"]}
    ha = out["hybrid_alpha"] = {
        "settings": {
            "memory": f"the dense select->report pick (k {k}, lambda {lam}) "
            "for every alpha; base = untrained student",
            "alphas": ALPHAS,
            "alpha_choice": "per dataset and per arm, best mean hybrid "
            "nDCG@10 on "
            "the named questions, "
            "first alpha wins ties",
            "stats": "paired_stats as loo (gain x100, 95% normal CI, "
            "sign-flip p; macro weighted)",
            "optimistic": "rows marked optimistic pick alpha on the very "
            "questions they report (oracle), an upper bound",
        },
        "curves": {
            sp: {
                arm: {
                    str(a): {
                        h: {
                            **{
                                n: m100(sp, arm, n, a, ids[n])
                                for n in DATASETS
                            },
                            "macro": mean(
                                m100(sp, arm, n, a, ids[n]) for n in DATASETS
                            ),
                        }
                        for h, ids in hs.items()
                    }
                    for a in ALPHAS
                }
                for arm in ["base", "memory"]
            }
            for sp, hs in [
                ("dev", {"select": sel, "report": rep}),
                ("loo", {"all": all_train}),
            ]
        },
        "a_select_alpha_report": {
            "alpha": pick_sel,
            "optimistic": False,
            **paired_stats(
                at("dev", "memory", pick_sel["memory"]),
                at("dev", "base", pick_sel["base"]),
                rep,
            ),
        },
        "b_loo_at_dev_select_alpha": {
            "alpha": pick_sel,
            "optimistic": False,
            **paired_stats(
                at("loo", "memory", pick_sel["memory"]),
                at("loo", "base", pick_sel["base"]),
                all_train,
            ),
        },
        "c_shared_alpha": {
            str(a): {
                "report": paired_stats(
                    at("dev", "memory", every(a)),
                    at("dev", "base", every(a)),
                    rep,
                ),
                "loo": paired_stats(
                    at("loo", "memory", every(a)),
                    at("loo", "base", every(a)),
                    all_train,
                ),
            }
            for a in ALPHAS
        },
        "oracle_report_alpha": {
            "alpha": orc_dev,
            "optimistic": True,
            **paired_stats(
                at("dev", "memory", orc_dev["memory"]),
                at("dev", "base", orc_dev["base"]),
                rep,
            ),
        },
        "oracle_loo_alpha": {
            "alpha": orc_loo,
            "optimistic": True,
            **paired_stats(
                at("loo", "memory", orc_loo["memory"]),
                at("loo", "base", orc_loo["base"]),
                all_train,
            ),
        },
    }
    ha["check_loo_hybrid_max_abs_diff"] = (
        max(
            abs(sw["loo"][arm][n][alpha[n]][x] - loo_pq["hybrid"][arm][n][x])
            for arm in ["base", "memory"]
            for n in DATASETS
            for x in sets[n]["qids"]
        )
        if picks["hybrid"] == picks["dense"]
        else None
    )
    out["seconds"]["hybrid_alpha"] = time.time() - t0
    for key in [
        "a_select_alpha_report",
        "b_loo_at_dev_select_alpha",
        "oracle_report_alpha",
        "oracle_loo_alpha",
    ]:
        r = ha[key]
        print(
            "hybrid_alpha",
            key,
            "optimistic" if r["optimistic"] else "",
            r["alpha"],
            {c: round(r[c]["gain"], 3) for c in [*DATASETS, "macro"]},
            "CI",
            [round(x, 3) for x in r["macro"]["ci95"]],
            "p",
            round(r["macro"]["p"], 4),
            flush=True,
        )
    for a, r in ha["c_shared_alpha"].items():
        print(
            "hybrid_alpha shared",
            a,
            {
                sp: (
                    round(r[sp]["macro"]["gain"], 3),
                    [round(x, 3) for x in r[sp]["macro"]["ci95"]],
                )
                for sp in r
            },
            flush=True,
        )
    print(
        "hybrid_alpha check vs loo hybrid",
        ha["check_loo_hybrid_max_abs_diff"],
        flush=True,
    )
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print(
        "smoothness",
        {
            n: {
                "neighbours": v["neighbour_pairs"],
                "random": v["random_pairs"],
            }
            for n, v in out["smoothness"].items()
        },
    )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


MV_RULE = (
    "One variant is picked on the dev `select` half by hybrid "
    "nDCG@10 macro at the dev-select alpha (alpha picked per "
    "dataset and arm on `select`, as hybrid_alpha row (a)). Path M "
    "(memory as method) reopens only if that variant's "
    "hybrid gain vs base is ≥ +0.2 macro on `report` AND its LOO "
    "hybrid gain (at the same dev-select alphas) has a 95% CI "
    "above 0. Otherwise path E stands and these variants go to the "
    "paper as a negative robustness table."
)
MV_TEMPS = (0.01, 0.025, 0.05, 0.1, 0.2)
MV_PCA = (8, 32, 128, "full")
MV_THETAS = (0.6, 0.7, 0.8, 0.9)
MV_AGREE_Q = (0.25, 0.5, 0.75)
MV_K_OTHERS = 50
MV_GRID = [{**g, "w": t} for g in MEMORY for t in [*MV_TEMPS, "uniform"]] + [
    {**g, "w": 0.05, **x}
    for g in MEMORY
    if g["k"] == MV_K_OTHERS
    for x in [
        *({"pca": p} for p in MV_PCA),
        *(
            {"gate": s, "theta": t}
            for s in ("hard", "soft")
            for t in MV_THETAS
        ),
        *({"agree_q": a} for a in MV_AGREE_Q),
    ]
]


def _mv_name(c):
    """Return the arm name of one memory-variants config."""
    tail = {
        "pca": f"_pca{c.get('pca')}",
        "gate": f"_{c.get('gate')}{c.get('theta')}",
        "agree_q": f"_agree{c.get('agree_q')}",
    }
    return (
        f"k{c['k']}_lam{c['lam']}_"
        + ("uniform" if c["w"] == "uniform" else f"T{c['w']}")
        + "".join(v for k, v in tail.items() if k in c)
    )


def memory_variants(teachers="ensemble"):
    """Evaluate outside-review variants of the memory.

    Outside-review variants of the pooled query memory (memory_lab
    setup): softmax temperature and uniform weights, residuals projected
    on their top-p principal components, and per-query gates
    (nearest-key cosine, hard and soft; agreement = mean pairwise cosine
    of the top-k residuals). MV_GRID on dev, dense and hybrid (alpha
    picked per dataset and arm on the select half, sweep), the MV_RULE
    pick, its LOO over the train log (train qrels for evaluation only).

    The rule is saved to disk before any result. The train BM25 serves
    only the LOO and is built there; the LOO sets serve evaluation only.
    Sections, in order: agreement thresholds (quantiles over the select
    half, no labels); the dev grid; the pick and its numbers (first wins
    ties); the LOO of the pick.
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    import torch
    import torch.nn.functional as functional

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import (
        fit_free,
        gate,
        memory,
        pca_residuals,
        prepare,
        student,
    )
    from moe_lora.index import ALPHAS, DENSE_BATCH, DENSE_QUERY_PROMPT, bm25
    from moe_lora.teacher import ENSEMBLE

    members = K1_TEACHERS[teachers] or ENSEMBLE
    path = "runs/memory_variants.json"
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": False,
        "teachers": members,
        "grid_space": {_mv_name(c): c for c in MV_GRID},
        "settings": {
            "rule": MV_RULE,
            "breaks_premise": False,
            "setup": "as memory_lab: prepare on the train questions of the "
            "three datasets, base = student(0), free vectors "
            "experts.fit_free defaults, pooled log keys = base "
            "train embeddings, residual = free - base",
            "grid": "(k, lambda) in MEMORY; weights softmax(sim / T), T in "
            f"{MV_TEMPS}, or uniform (mean of the top-k "
            f"residuals), at every (k, lambda); at k {MV_K_OTHERS} "
            f"only (shrunk for time), T 0.05: pca p in {MV_PCA}, "
            f"gates hard / soft on s1 at theta in {MV_THETAS}, "
            "agreement gate at the select-half quantiles "
            f"{MV_AGREE_Q}",
            "pca": "experts.pca_residuals: centred PCA of all 8,789 train "
            "residuals (the mean kept), top-p components; "
            "the same basis in LOO (it includes each question's own "
            "residual: one row of 8,789, not re-fitted per question)",
            "gate": "experts.gate: lambda(q) = lambda * 1[s1 >= theta] "
            "(hard) or lambda * clip((s1 - theta) / (1 - theta), "
            "0, 1) (soft); s1 = cosine of the nearest log key (LOO: "
            "own row masked)",
            "agreement": "mean pairwise cosine of the unit top-k residuals "
            "(unweighted, = (|sum|^2 - k) / (k (k - 1))); "
            "hard gate at thresholds = numpy quantiles of that "
            "value over the select-half dev questions of the three "
            "datasets pooled; the same thresholds in LOO",
            "dense": "dense top-1000 nDCG@10 on dev; two_way over MV_GRID, "
            "ref = base",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha) at every "
            "index.ALPHAS (sweep); alpha per dataset and per "
            "config (and for base) = best mean on the select half, "
            "first wins ties (memory_lab hybrid_alpha row a). "
            "hybrid.two_way: alphas picked on select (its "
            "select->report is the rule's pick and report gain); "
            "hybrid.two_way_alpha_on_report: alphas picked on "
            "report, for an honest report->select direction",
            "loo": "the pick only: every train question as a query, its "
            "own log row masked; hybrid at the dev-select alphas "
            "of the pick and of base (memory_lab hybrid_alpha row "
            "b); paired_stats (95% normal CI, sign-flip p, macro "
            "weighted 1 / (3 x n))",
            "train qrels": "evaluation of LOO only; the log, residuals, "
            "gates, "
            "thresholds and the pick never read them",
            "lambda0": "k 50, lambda 0: dense and every hybrid alpha must "
            "equal base exactly (assert)",
            "paid_calls": "none",
        },
        "queries_train": {},
        "halves": {},
        "seconds": {},
        "losses": {},
    }
    _save(out, path)
    sets, halves, corpus, train_qrels = {}, {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = s = prepare(
            d, name, list(d["qrels"]["train"]), members, f"{name}-train"
        )
        halves[name] = dev_halves(name, s["dev_qids"])
        corpus[name] = d["docs"]
        train_qrels[name] = {q: d["qrels"]["train"][q] for q in s["qids"]}
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as normalized embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {n: (enc(s["dev_texts"]), enc(s["texts"])) for n, s in sets.items()}
    model = None
    free = {}
    for n, s in sets.items():
        free[n], out["losses"][n] = fit_free(base[n][1], s)
    keys = torch.from_numpy(np.concatenate([base[n][1] for n in DATASETS]))
    res = torch.from_numpy(
        np.concatenate([free[n] - base[n][1] for n in DATASETS])
    )
    del free
    n_keys = len(keys)
    offset = dict(
        zip(
            DATASETS,
            np.cumsum(
                [0] + [len(sets[n]["texts"]) for n in DATASETS]
            ).tolist(),
        )
    )
    pcs = {
        p: pca_residuals(res, res.shape[1] if p == "full" else p)
        for p in MV_PCA
    }
    out["pca_full_max_abs_diff"] = float((pcs["full"] - res).abs().max())
    out["seconds"]["base_and_free"] = time.time() - t0

    def agreement(i, k):
        """Return the agreement of top-k residuals.

        Return the mean pairwise cosine of the unit residuals of the
        top-k key rows i (numpy).
        """
        r = functional.normalize(res[torch.from_numpy(i)], dim=-1).sum(1)
        return ((r * r).sum(-1) - k) / (k * (k - 1))

    def emb(c, q, rows=None, chunk=1000):
        """Return memory embeddings of base embeddings q.

        Return memory embeddings of base embeddings q (torch); rows are
        the queries' own log rows (LOO).
        """
        parts = []
        for a in range(0, len(q), chunk):
            qq = q[a : a + chunk]
            mask = (
                None if rows is None else loo_mask(rows[a : a + chunk], n_keys)
            )
            nn, _, i = knn_stats(qq, keys, c["k"], mask=mask)
            lam = c["lam"]
            if "gate" in c:
                lam = gate(
                    torch.from_numpy(nn), lam, c["theta"], c["gate"] == "soft"
                )
            if "agree_q" in c:
                lam = gate(
                    agreement(i, c["k"]),
                    lam,
                    thresholds[c["k"]][str(c["agree_q"])],
                )
            resid = pcs[c["pca"]] if "pca" in c else res
            parts.append(
                memory(
                    qq,
                    qq,
                    keys,
                    resid,
                    c["k"],
                    lam,
                    temp=None if c["w"] == "uniform" else c["w"],
                    mask=mask,
                )
            )
        return torch.cat(parts).numpy()

    sel = {n: halves[n]["select"] for n in DATASETS}
    rep = {n: halves[n]["report"] for n in DATASETS}

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    def best(sw, ids):
        """Return the best alpha per dataset over ids."""
        return {
            n: max(ALPHAS, key=lambda a: m100(sw[n][a], ids[n]))
            for n in DATASETS
        }

    def dev_cfg(
        dmat,
    ):
        """Return dev per-query values of one config.

        Return dense pq and hybrid pq at the select- and report-picked
        alphas, and the alphas, for {name: dev embeddings}.
        """
        sw = {
            n: sweep(
                dmat[n],
                s["dev_bm25"],
                s["dev_qids"],
                s,
                s["dev_qrels"],
                dense=True,
            )
            for n, s in sets.items()
        }
        a_sel, a_rep = best(sw, sel), best(sw, rep)
        return (
            {n: sw[n]["dense"] for n in DATASETS},
            {n: sw[n][a_sel[n]] for n in DATASETS},
            {n: sw[n][a_rep[n]] for n in DATASETS},
            {"select": a_sel, "report": a_rep},
            sw,
        )

    dev_t = {n: torch.from_numpy(base[n][0]) for n in DATASETS}
    pos = {
        n: {x: j for j, x in enumerate(s["dev_qids"])} for n, s in sets.items()
    }
    thresholds = {}
    for k in sorted({c["k"] for c in MV_GRID if "agree_q" in c}):
        v = np.concatenate(
            [
                agreement(knn_stats(dev_t[n], keys, k)[2], k).numpy()[
                    [pos[n][x] for x in sel[n]]
                ]
                for n in DATASETS
            ]
        )
        thresholds[k] = {str(a): float(np.quantile(v, a)) for a in MV_AGREE_Q}
    out["agreement_thresholds"] = thresholds

    t0 = time.time()
    b_dense, b_sel, b_rep, b_alpha, b_sw = dev_cfg(
        {n: base[n][0] for n in DATASETS}
    )
    z = dev_cfg(
        {n: emb({"k": 50, "lam": 0.0, "w": 0.05}, dev_t[n]) for n in DATASETS}
    )[4]
    out["check_lambda0"] = max(
        abs(z[n][a][x] - b_sw[n][a][x])
        for n in DATASETS
        for a in z[n]
        for x in z[n][a]
    )
    assert out["check_lambda0"] == 0.0, out["check_lambda0"]
    del z, b_sw
    g_dense, g_sel, g_rep, g_alpha = {}, {}, {}, {}
    for c in MV_GRID:
        name = _mv_name(c)
        g_dense[name], g_sel[name], g_rep[name], g_alpha[name], _ = dev_cfg(
            {n: emb(c, dev_t[n]) for n in DATASETS}
        )
        print(
            name,
            f"{time.time() - t0:.0f} s",
            "select hybrid macro",
            round(mean(m100(g_sel[name][n], sel[n]) for n in DATASETS), 3),
            flush=True,
        )
    out["alpha"] = {"base": b_alpha, **g_alpha}
    out["dense"] = {"two_way": two_way(g_dense, halves, ref=b_dense)}
    out["hybrid"] = {
        "two_way": two_way(g_sel, halves, ref=b_sel),
        "two_way_alpha_on_report": two_way(g_rep, halves, ref=b_rep),
        "note": "two_way report->select picks alpha on select and reports "
        "on select (selection-biased); "
        "the honest report->select direction is two_way_alpha_on_report",
    }
    with open(f"runs/memory_lab_{teachers}.json") as f:
        lab = json.load(f)
    lab_dense = lab["per_query_dev"]["dense"]["k50_lam0.25"]
    out["check_vs_memory_lab"] = {
        "dense_k50_lam0.25_T0.05_max_abs_diff": max(
            abs(g_dense["k50_lam0.25_T0.05"][n][x] - lab_dense[n][x])
            for n in DATASETS
            for x in lab_dense[n]
        )
    }
    out["seconds"]["dev_grid"] = time.time() - t0
    _print_two_way("dense", out["dense"]["two_way"])
    _print_two_way("hybrid", out["hybrid"]["two_way"])
    _save(out, path)

    pick = out["hybrid"]["two_way"]["select->report"]["pick"]
    pc = out["grid_space"][pick]
    out["pick"] = {
        "config": pick,
        **pc,
        "alpha": g_alpha[pick],
        "base_alpha": b_alpha,
        "dense": {
            "two_way": two_way({pick: g_dense[pick]}, halves, ref=b_dense),
            "report": paired_stats(g_dense[pick], b_dense, rep),
        },
        "hybrid": {
            "select->report": two_way({pick: g_sel[pick]}, halves, ref=b_sel)[
                "select->report"
            ],
            "report->select_alpha_on_report": two_way(
                {pick: g_rep[pick]}, halves, ref=b_rep
            )["report->select"],
            "report": paired_stats(g_sel[pick], b_sel, rep),
        },
    }

    def rnd(p):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            n: {q: round(v, 6) for q, v in x.items()} for n, x in p.items()
        }

    def on(p, ids):
        """Restrict per-query values to ids per dataset."""
        return {n: {x: p[n][x] for x in ids[n]} for n in DATASETS}

    out["per_query_report"] = {
        "dense": {
            "base": rnd(on(b_dense, rep)),
            "pick": rnd(on(g_dense[pick], rep)),
        },
        "hybrid_dev_select_alpha": {
            "base": rnd(on(b_sel, rep)),
            "pick": rnd(on(g_sel[pick], rep)),
        },
    }
    _save(out, path)

    t0 = time.time()
    loo = {m: {"base": {}, "pick": {}} for m in ["dense", "hybrid"]}
    for n, s in sets.items():
        bm = bm25(corpus.pop(n), s["texts"])
        q = torch.from_numpy(base[n][1])
        for arm, dmat, a in [
            ("base", base[n][1], b_alpha["select"][n]),
            (
                "pick",
                emb(pc, q, torch.arange(offset[n], offset[n] + len(q))),
                g_alpha[pick]["select"][n],
            ),
        ]:
            r = sweep(
                dmat, bm, s["qids"], s, train_qrels[n], alphas=[a], dense=True
            )
            loo["dense"][arm][n], loo["hybrid"][arm][n] = r["dense"], r[a]
        del bm
        print(n, "loo done", f"{time.time() - t0:.0f} s", flush=True)
    all_train = {n: s["qids"] for n, s in sets.items()}
    out["loo"] = {
        m: paired_stats(loo[m]["pick"], loo[m]["base"], all_train) for m in loo
    }
    lab_loo = lab["per_query_loo"]["dense"]["base"]
    out["check_vs_memory_lab"]["loo_dense_base_max_abs_diff"] = max(
        abs(loo["dense"]["base"][n][x] - lab_loo[n][x])
        for n in DATASETS
        for x in lab_loo[n]
    )
    del lab
    out["per_query_loo"] = {
        m: {arm: rnd(v) for arm, v in by.items()} for m, by in loo.items()
    }
    out["seconds"]["loo"] = time.time() - t0

    gain, ci = (
        out["pick"]["hybrid"]["select->report"]["delta"]["macro"],
        out["loo"]["hybrid"]["macro"]["ci95"],
    )
    out["decision"] = {
        "pick": pick,
        "report_hybrid_gain_macro": gain,
        "report_gain_ge_0.2": gain >= 0.2,
        "loo_hybrid_gain_macro": out["loo"]["hybrid"]["macro"]["gain"],
        "loo_hybrid_ci95": ci,
        "loo_ci_above_0": ci[0] > 0,
        "path": "M" if gain >= 0.2 and ci[0] > 0 else "E",
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    def pr(r):
        """Round gain, CI and p of a paired_stats result for printing."""
        return {
            c: (
                round(r[c]["gain"], 3),
                [round(x, 3) for x in r[c]["ci95"]],
                round(r[c]["p"], 4),
            )
            for c in [*DATASETS, "macro"]
        }

    print(
        "pick",
        pick,
        "alpha",
        g_alpha[pick]["select"],
        "base alpha",
        b_alpha["select"],
    )
    print("pick dense report:", pr(out["pick"]["dense"]["report"]))
    print("pick hybrid report:", pr(out["pick"]["hybrid"]["report"]))
    print("loo dense:", pr(out["loo"]["dense"]))
    print("loo hybrid:", pr(out["loo"]["hybrid"]))
    print(
        "checks",
        out["check_lambda0"],
        out["check_vs_memory_lab"],
        "pca full",
        out["pca_full_max_abs_diff"],
    )
    print("decision", out["decision"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


CONTROL_LRS = (1e-4, 3e-4, 1e-3)
CONTROL_EPOCHS = 4
BT_GRID = [{"lr": lr} for lr in (2e-5, 5e-5)]
BT_EPOCHS = 3
BT_TAU = 0.05
BT_DOC_LEN = 256
SMOKE_QUESTIONS, SMOKE_DOCS = (
    64,
    500,
)


def _grid_seeds(
    out, path, grid, epochs, make, fit, evalpq, halves, base_pq, seeds=K1_SEEDS
):
    """Run a control's grid at seed 0, then seeds at its pick.

    Shared by the controls: grid at seed 0 with dense dev after every
    epoch, the select->report pick of two_way (vs base_pq), then seeds
    at that pick. make(seed) -> model; fit(model, cfg, epochs) yields
    (epoch, mean loss); evalpq(model) -> {name: {qid: dense nDCG@10}} on
    all of dev. Saves after every grid point and seed. Returns the
    seed-mean per-query values of the pick.

    model = None before each new student lets make() free the previous
    one. The grid survives a budget stop on disk. For one configuration,
    select->report is the seed mean on report and report->select the
    seed mean on select; this is fair only if the grid's report->select
    pick is the same configuration, recorded in same_pick_both_ways.
    """
    from statistics import mean, stdev

    pq, configs, sec = {}, {}, out["seconds"]
    out["grid"] = []
    sec["fit_epochs"], sec["evals"] = [], []

    def timed(gen):
        """Yield fit() epochs with their wall seconds."""
        t = time.time()
        for e, loss in gen:
            sec["fit_epochs"].append(time.time() - t)
            yield e, loss
            t = time.time()

    def ev(model):
        """Evaluate model and record the wall seconds."""
        t = time.time()
        r = evalpq(model)
        sec["evals"].append(time.time() - t)
        return r

    for cfg in grid:
        model = None
        model = make(0)
        hist = []
        for e, loss in timed(fit(model, cfg, epochs)):
            key = "_".join(f"{k}{v}" for k, v in cfg.items()) + f"_ep{e}"
            configs[key], pq[key] = (cfg, e), ev(model)
            hist.append({"epoch": e, "loss": loss})
        out["grid"].append({**cfg, "epochs": hist})
        out["two_way"] = two_way(pq, halves, ref=base_pq)
        print(
            cfg,
            [(h["epoch"], round(h["loss"], 4)) for h in hist],
            "select macro",
            [
                round(g["select"]["macro"], 2)
                for k, g in out["two_way"]["grid"].items()
                if configs[k][0] == cfg
            ],
            flush=True,
        )
        _save(out, path)
    _print_two_way("grid seed 0", out["two_way"])
    cfg, ep = configs[out["two_way"]["select->report"]["pick"]]
    out["pick"] = {**cfg, "epochs": ep}
    runs, out["seeds"] = {}, []
    for seed in seeds:
        model = None
        model = make(seed)
        out["seeds"].append(
            {
                "seed": seed,
                "loss": [loss for _, loss in timed(fit(model, cfg, ep))],
            }
        )
        runs[f"seed{seed}"] = ev(model)
        out["seeds"][-1].update(
            two_way({"s": runs[f"seed{seed}"]}, halves)["grid"]["s"]
        )
        _save(out, path)
    model = None
    by_seed = two_way(runs, halves)["grid"]
    out["seed_std"] = {
        h: {
            c: stdev(v[h][c] for v in by_seed.values())
            if len(runs) > 1
            else None
            for c in next(iter(by_seed.values()))[h]
        }
        for h in ["select", "report"]
    }
    avg = {
        n: {q: mean(p[n][q] for p in runs.values()) for q in base_pq[n]}
        for n in base_pq
    }
    out["per_query_dense_seed_mean"] = {"base": base_pq, "pick": avg}
    out["seed_mean"] = two_way({"pick": avg}, halves, ref=base_pq)
    out["same_pick_both_ways"] = (
        out["two_way"]["select->report"]["pick"]
        == out["two_way"]["report->select"]["pick"]
    )
    _print_two_way("seed mean", out["seed_mean"])
    print(
        "seed std",
        {
            h: {c: round(v, 2) for c, v in r.items() if v is not None}
            for h, r in out["seed_std"].items()
        },
        flush=True,
    )
    return avg


def _control_out(breaks, settings):
    """Return the shared head of a control's run JSON."""
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": breaks,
        "settings": {
            "breaks_premise": breaks,
            "halves": "data.dev_halves",
            "selection": "two_way over "
            "(config, epoch) at seed 0 on dense dev nDCG@10, "
            "select->report pick (first wins ties); then K1_SEEDS "
            "at that pick",
            "report": "seed_mean: two_way of the seed-mean per-query values "
            "vs base (delta, paired sign-flip p per dataset and "
            "macro-weighted); seed_std: sample std over seeds of "
            "the half means",
            **settings,
        },
        "queries_train": {},
        "halves": {},
        "seconds": {},
    }


def _reference_3b(halves, avg):
    """Compare a control's seed mean with the 3b references.

    bge-small base and label-free k1 (ensemble) on the report half, read
    from runs/lora_3b_ensemble.json, and the control's seed mean vs that
    k1 (paired, report half).
    """
    with open("runs/lora_3b_ensemble.json") as f:
        j = json.load(f)
    k1 = j["per_query_dense_seed_mean"]["k1"]
    return {
        "source": "runs/lora_3b_ensemble.json report half, seed mean",
        "base_bge_small": {
            c: v["mean"] for c, v in j["report"]["base"].items()
        },
        "k1_label_free": {c: v["mean"] for c, v in j["report"]["k1"].items()},
        "this_vs_k1": two_way({"pick": avg}, halves, ref=k1)["select->report"],
    }


def lora_supervised():
    """Train the phase 3 LoRA on oracle targets (A7).

    Node A7 (breaks the label-free premise: reads TRAIN qrels to train):
    the phase 3 LoRA, training loop and data path, with the target
    replaced by the oracle (experts.oracle_targets: grades of the train
    qrels over the candidates, missing relevant documents appended). Dev
    only.
    """
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import (
        BATCH,
        LORA,
        T,
        WARMUP,
        dev_eval,
        oracle_targets,
        prepare,
        student,
        train,
    )
    from moe_lora.teacher import ENSEMBLE

    grid = [{"lr": lr, "tau": 0.05, "n_neg": 256} for lr in CONTROL_LRS]
    path = "runs/lora_supervised.json"
    start = t0 = time.time()
    out = _control_out(
        "TRAIN qrels read to train: the target is the oracle grade "
        "distribution, not teacher scores",
        {
            "target": "experts.oracle_targets: per train question, p = grade "
            "/ sum of grades over its relevant documents (grade > "
            "0) "
            "among its prepare() candidates plus every relevant "
            "document missing from them (appended), 0 elsewhere; "
            "questions "
            "without a relevant document dropped",
            "data": "prepare() exactly as phase 3 (ensemble cache read for "
            "the candidate "
            "lists), z / idx / mask replaced",
            "training": f"experts.train, batch {BATCH}, warmup {WARMUP}, "
            "teacher "
            f"T {T}, seed 0 grid",
        },
    )
    out.update(
        lora=LORA,
        grid_space=grid,
        epochs_max=CONTROL_EPOCHS,
        seeds=K1_SEEDS,
        dropped_no_relevant={},
        appended_relevant={},
        max_list={},
    )
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        s = sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        new, st = oracle_targets(s, d["qrels"]["train"])
        s.update(new)
        halves[name] = dev_halves(name, s["dev_qids"])
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        (
            out["dropped_no_relevant"][name],
            out["appended_relevant"][name],
            out["max_list"][name],
        ) = st["dropped"], st["appended"], st["max_list"]
        print(name, "ready", st, flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def evalpq(m):
        """Return the dense dev per-query values of model m."""
        return dev_eval(m, sets, hybrid=False)["per_query"]

    base = evalpq(student(0))
    avg = _grid_seeds(
        out,
        path,
        grid,
        CONTROL_EPOCHS,
        student,
        lambda m, cfg, ep: train(m, sets, epochs=ep, **cfg),
        evalpq,
        halves,
        base,
    )
    out["reference"] = _reference_3b(halves, avg)
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print("reference", out["reference"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def _smoke_docs(idx, mask):
    """Return the first SMOKE_DOCS distinct candidate docs.

    --smoke: the first SMOKE_DOCS distinct candidate documents (question
    order, then rank).
    """
    return list(
        dict.fromkeys(
            i
            for row, m in zip(idx.tolist(), mask.tolist())
            for i, ok in zip(row, m)
            if ok
        )
    )[:SMOKE_DOCS]


def lora_k1_base(smoke=False):
    """Apply the phase 3 recipe to bge-base (node B1).

    Node B1 (scale): the phase 3 label-free recipe (ensemble teacher
    scores already cached over the bge-small hybrid candidates) on
    bge-base: its own document embeddings, LoRA as phase 3, lr grid at
    the phase 3 pick's tau and n_neg. Dev only. smoke: SMOKE_QUESTIONS
    train questions per dataset, the first grid point, 1 epoch, 1 seed,
    only SMOKE_DOCS documents encoded (the rest zero rows, never
    cached): numbers meaningless, it only checks that the command runs.

    The base arm is an untrained adapter: bge-base itself.
    """
    cap_vram()
    import numpy as np
    import torch

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import BATCH, LORA, dev_eval, prepare, student, train
    from moe_lora.index import doc_embeddings
    from moe_lora.teacher import ENSEMBLE

    with open("runs/lora_k1_ensemble.json") as f:
        k1 = json.load(f)["pick"]
    grid = [
        {"lr": lr, "tau": k1["tau"], "n_neg": k1["n_neg"]}
        for lr in CONTROL_LRS
    ]
    epochs, seeds = (1, K1_SEEDS[:1]) if smoke else (CONTROL_EPOCHS, K1_SEEDS)
    grid = grid[:1] if smoke else grid
    path = (
        "cache/lora_k1_base_smoke.json" if smoke else "runs/lora_k1_base.json"
    )
    start = t0 = time.time()
    out = _control_out(
        False,
        {
            "premise_note": "label-free, as phase 3; changes the encoder: "
            "bge-base "
            "instead of bge-small",
            "encoder": f"{BGE_BASE} at {BGE_BASE_REVISION}, its own document "
            "embeddings (index.doc_embeddings, cached)",
            "teacher": "ensemble z-scores over the bge-small hybrid top-50 "
            "(the existing cache, no new pair scored)",
            "training": f"experts.train, LoRA {LORA}, gradient checkpointing, "
            f"batch {BATCH}, tau and n_neg of the phase 3 ensemble "
            f"pick {k1}",
        },
    )
    out.update(
        smoke=smoke,
        grid_space=grid,
        epochs_max=epochs,
        seeds=seeds,
        batch=BATCH,
    )
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        qids = (
            list(d["qrels"]["train"])[:SMOKE_QUESTIONS]
            if smoke
            else list(d["qrels"]["train"])
        )
        s = sets[name] = prepare(d, name, qids, ENSEMBLE, f"{name}-train")
        t = time.time()
        if smoke:
            sub = _smoke_docs(s["idx"], s["mask"])
            docs = np.zeros((len(d["docs"]), 768), np.float32)
            docs[sub] = doc_embeddings(
                BGE_BASE,
                BGE_BASE_REVISION,
                name,
                [d["docs"][i] for i in sub],
                cache=False,
            )
            s["pool"] = torch.tensor(sub, device=DEVICE)
        else:
            docs = doc_embeddings(BGE_BASE, BGE_BASE_REVISION, name, d["docs"])
        out["seconds"].setdefault("doc_embeddings", {})[name] = time.time() - t
        s["docs"], s["docs_t"] = docs, torch.from_numpy(docs).to(DEVICE)
        halves[name] = dev_halves(name, s["dev_qids"])
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", docs.shape, flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def make(seed):
        """Build a bge-base student with gradient checkpointing.

        Checkpointing keeps the same math (dropout RNG replayed) and
        recomputes activations in backward: bge-base at batch 32 ran out
        of the 1.75 GB cap in training (kernel moe-lora-b1-base v2).
        """
        m = student(seed, model=BGE_BASE, revision=BGE_BASE_REVISION)
        m[0].auto_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        return m

    def evalpq(m):
        """Return the dense dev per-query values of model m."""
        return dev_eval(m, sets, hybrid=False)["per_query"]

    base = evalpq(make(0))
    avg = _grid_seeds(
        out,
        path,
        grid,
        epochs,
        make,
        lambda m, cfg, ep: train(m, sets, epochs=ep, **cfg),
        evalpq,
        halves,
        base,
        seeds,
    )
    out["reference"] = _reference_3b(halves, avg)
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print("reference", out["reference"])
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def both_towers(smoke=False):
    """Fine-tune both towers on the train qrels (node B3).

    Node B3, the labelled reference that also breaks the frozen index:
    full fine-tune of bge-small (one shared encoder for questions and
    documents, no LoRA) on the train qrels, InfoNCE at BT_TAU over
    in-batch positives and one hard negative per question (a
    non-relevant document of its hybrid top-50); the corpus is
    re-encoded for every dev evaluation (never cached). Dev only. smoke:
    as lora_k1_base, with the corpus cut to SMOKE_DOCS documents
    (dev-relevant first) for every encoding.

    A deliberate cut: one seed at the pick, to fit the 3 h Kaggle budget
    (a reference control); the seed noise is borrowed from A7.
    """
    cap_vram()
    import random

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from sentence_transformers.util import batch_to_device

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import BATCH, WARMUP, embed, student
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        cache_path,
        search,
        to_run,
    )
    from moe_lora.teacher import candidates

    epochs, seeds = (1, K1_SEEDS[:1]) if smoke else (BT_EPOCHS, K1_SEEDS[:1])
    grid = BT_GRID[:1] if smoke else BT_GRID
    path = "cache/both_towers_smoke.json" if smoke else "runs/both_towers.json"
    start = t0 = time.time()
    out = _control_out(
        "train qrels and re-indexing",
        {
            "model": f"{DENSE_MODEL} full fine-tune (both towers, shared "
            "weights, no LoRA), fp32, gradient checkpointing, "
            "backbone dropout on",
            "loss": f"InfoNCE at tau {BT_TAU}: each question against the "
            "batch's positives (one relevant document drawn per "
            "question) "
            "and hard negatives (one non-relevant document of its "
            "hybrid top-50 drawn per question, none if all 50 are "
            "relevant); "
            "documents relevant to the question other than its own "
            "positive column are masked",
            "optimizer": "AdamW, weight decay 0, linear warmup over "
            f"{WARMUP} of "
            f"the first epoch, then constant; batch {BATCH} "
            "questions of one dataset",
            "doc_length": f"training documents truncated to {BT_DOC_LEN} "
            "tokens; "
            f"evaluation at {MAX_LENGTH}",
            "evaluation": "every dev evaluation re-encodes the corpus with "
            "the "
            "current model (no cache written)",
        },
    )
    out.update(
        smoke=smoke,
        grid_space=grid,
        epochs_max=epochs,
        seeds=seeds,
        dropped_no_relevant={},
        checks={},
    )
    data, ev_sets, halves = {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        pos = {doc: i for i, doc in enumerate(d["doc_ids"])}
        qrels = d["qrels"]["train"]
        rel = {
            q: {pos[doc] for doc, g in r.items() if g > 0 and doc in pos}
            for q, r in qrels.items()
        }
        qids = [q for q in qrels if rel[q]]
        out["dropped_no_relevant"][name] = len(qrels) - len(qids)
        qids = qids[:SMOKE_QUESTIONS] if smoke else qids
        _, cands = candidates(d, name, qids)
        data[name] = {
            "texts": [d["queries"][q] for q in qids],
            "rel": [rel[q] for q in qids],
            "pos": [sorted(rel[q]) for q in qids],
            "neg": [
                [pos[doc] for doc in cands[q] if pos[doc] not in rel[q]]
                for q in qids
            ],
            "docs": d["docs"],
        }
        dev = list(d["qrels"]["dev"])
        keep = list(range(len(d["docs"])))
        if smoke:
            dev_rel = {
                pos[doc]
                for q in dev
                for doc in d["qrels"]["dev"][q]
                if doc in pos
            }
            keep = sorted(
                sorted(dev_rel)[:SMOKE_DOCS]
                + [i for i in keep if i not in dev_rel][
                    : max(0, SMOKE_DOCS - len(dev_rel))
                ]
            )
        ev_sets[name] = {
            "docs": [d["docs"][i] for i in keep],
            "doc_ids": [d["doc_ids"][i] for i in keep],
            "dev_qids": dev,
            "dev_texts": [d["queries"][q] for q in dev],
            "dev_qrels": d["qrels"]["dev"],
            "cache": None
            if smoke
            else cache_path(
                DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy"
            ),
        }
        halves[name] = dev_halves(name, dev)
        out["queries_train"][name], out["halves"][name] = (
            len(qids),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(
            name,
            "ready",
            len(qids),
            "train questions,",
            len(keep),
            "documents",
            flush=True,
        )
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def make(seed):
        """Build a full fine-tune student with gradient checkpointing."""
        model = student(seed, lora=None)
        model[0].auto_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        return model

    def fit(model, cfg, n_epochs):
        """Train one model and yield (epoch, mean loss).

        A column relevant to the question is a false negative unless it
        is the question's own positive column, so it is masked.
        """
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=0.0
        )
        warm = max(
            1,
            math.ceil(
                WARMUP
                * sum(
                    math.ceil(len(s["texts"]) / BATCH) for s in data.values()
                )
            ),
        )
        step = 0
        for epoch in range(1, n_epochs + 1):
            batches = [
                (n, b.tolist())
                for n, s in data.items()
                for b in torch.randperm(len(s["texts"])).split(BATCH)
            ]
            random.shuffle(batches)
            model.train()
            total = 0.0
            for n, b in batches:
                step += 1
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * min(1.0, step / warm)
                s = data[n]
                cols = [random.choice(s["pos"][i]) for i in b] + [
                    random.choice(s["neg"][i]) for i in b if s["neg"][i]
                ]
                q = embed(model, [s["texts"][i] for i in b])
                model.max_seq_length = BT_DOC_LEN
                dmat = functional.normalize(
                    model(
                        batch_to_device(
                            model.preprocess([s["docs"][j] for j in cols]),
                            DEVICE,
                        )
                    )["sentence_embedding"],
                    dim=-1,
                )
                model.max_seq_length = MAX_LENGTH
                fn = torch.tensor(
                    [
                        [
                            j in s["rel"][i] and c != r
                            for c, j in enumerate(cols)
                        ]
                        for r, i in enumerate(b)
                    ],
                    device=DEVICE,
                )
                loss = functional.cross_entropy(
                    (q @ dmat.T / BT_TAU).masked_fill(fn, float("-inf")),
                    torch.arange(len(b), device=DEVICE),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            yield epoch, total / len(batches)

    def evalpq(model):
        """Return dev per-query values of a model.

        The first evaluation is base: it must match the cached index.
        """
        model.eval()
        out_pq = {}
        for n, s in ev_sets.items():
            t = time.time()
            docs = model.encode(
                s["docs"],
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            out["seconds"].setdefault("reencode", []).append(
                {
                    "dataset": n,
                    "docs": len(s["docs"]),
                    "seconds": time.time() - t,
                }
            )
            q = model.encode(
                s["dev_texts"],
                prompt=DENSE_QUERY_PROMPT,
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            out_pq[n] = ndcg10(
                s["dev_qrels"],
                to_run(s["dev_qids"], s["doc_ids"], search(q, docs)),
            )[1]
            if s["cache"] is not None and n not in out["checks"]:
                out["checks"][n] = {
                    "base_vs_cache_max_abs_diff": float(
                        np.abs(docs - np.load(s["cache"])).max()
                    )
                }
        return out_pq

    base = evalpq(make(0))
    avg = _grid_seeds(
        out, path, grid, epochs, make, fit, evalpq, halves, base, seeds
    )
    out["reference"] = _reference_3b(halves, avg)
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def k1_dropout():
    """Test whether backbone dropout holds the student back.

    Control: does the frozen backbone's dropout during LoRA training
    hold the phase 3 student back? The phase 3 ensemble pick
    (runs/lora_k1_ensemble.json), LoRA, teacher ENSEMBLE and data path
    as phase 3; two arms, experts.train(dropout=True) as phase 3 and
    dropout=False (backbone in eval mode), K1_SEEDS each, both trained
    in this run on this machine. No grid. Dev only.

    model = None before each new student lets student() free the
    previous one. The check compares the CPU dropout_on arm with the T4
    phase 3 seeds.
    """
    cap_vram()
    from statistics import mean, stdev

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import (
        BATCH,
        LORA,
        T,
        WARMUP,
        dev_eval,
        prepare,
        student,
        train,
    )
    from moe_lora.teacher import ENSEMBLE

    with open("runs/lora_k1_ensemble.json") as f:
        k1 = json.load(f)["pick"]
    cfg = {k: k1[k] for k in ["lr", "tau", "n_neg"]}
    path = "runs/k1_dropout.json"
    start = t0 = time.time()
    out = _control_out(
        False,
        {
            "premise_note": "label-free, as phase 3",
            "selection": "none: the phase 3 ensemble pick, no grid",
            "arms": "dropout_on: experts.train(dropout=True), phase 3 "
            "(model.train(), bge config dropout active); "
            "dropout_off: "
            "dropout=False (the frozen backbone in eval mode while "
            "the LoRA trains); same seeds and LoRA init; on CPU the "
            "dropout "
            "masks share the global torch generator, so negatives "
            "and later batch orders diverge after the first dropout "
            "draw",
            "training": f"experts.train, LoRA {LORA}, batch {BATCH}, warmup "
            f"{WARMUP}, teacher T {T}, pick {k1}",
            "report": "per arm: seed_mean = two_way of the seed-mean "
            "per-query dense values vs base (select->report reports "
            "the "
            "report half, report->select the select half); "
            "seed_std: sample std over seeds of the half means; "
            "off_vs_on: two_way "
            "of the dropout_off seed mean with ref = the dropout_on "
            "seed mean (paired per query)",
        },
    )
    out.update(pick=k1, seeds=K1_SEEDS, missing_pairs={}, arms={})
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        s = sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        halves[name] = dev_halves(name, s["dev_qids"])
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        out["missing_pairs"][name] = s["missing_pairs"]
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    def evalpq(m):
        """Return the dense dev per-query values of model m."""
        return dev_eval(m, sets, hybrid=False)["per_query"]

    base = evalpq(student(0))
    avg = {}
    for arm, flag in [("dropout_on", True), ("dropout_off", False)]:
        runs, a = (
            {},
            out["arms"].setdefault(arm, {"dropout": flag, "seeds": []}),
        )
        for seed in K1_SEEDS:
            model = None
            model = student(seed)
            t = time.time()
            loss = [
                x
                for _, x in train(
                    model, sets, epochs=k1["epochs"], dropout=flag, **cfg
                )
            ]
            sec = time.time() - t
            runs[f"seed{seed}"] = evalpq(model)
            a["seeds"].append(
                {
                    "seed": seed,
                    "loss": loss,
                    "train_seconds": sec,
                    **two_way({"s": runs[f"seed{seed}"]}, halves)["grid"]["s"],
                }
            )
            print(
                arm,
                "seed",
                seed,
                f"{sec:.0f} s",
                "loss",
                [round(x, 4) for x in loss],
                {
                    h: round(a["seeds"][-1][h]["macro"], 2)
                    for h in ["select", "report"]
                },
                flush=True,
            )
            _save(out, path)
        by_seed = two_way(runs, halves)["grid"]
        a["seed_std"] = {
            h: {
                c: stdev(v[h][c] for v in by_seed.values())
                for c in next(iter(by_seed.values()))[h]
            }
            for h in ["select", "report"]
        }
        avg[arm] = {
            n: {q: mean(p[n][q] for p in runs.values()) for q in base[n]}
            for n in base
        }
        a["seed_mean"] = two_way({"pick": avg[arm]}, halves, ref=base)
        _print_two_way(f"{arm} seed mean vs base", a["seed_mean"])
    model = None
    out["per_query_dense_seed_mean"] = {"base": base, **avg}
    out["off_vs_on"] = two_way(
        {"off": avg["dropout_off"]}, halves, ref=avg["dropout_on"]
    )
    out["reference"] = _reference_3b(halves, avg["dropout_on"])
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    _print_two_way("off vs on", out["off_vs_on"])
    print(
        "seed std",
        {
            arm: {
                h: {c: round(v, 2) for c, v in r.items()}
                for h, r in a["seed_std"].items()
            }
            for arm, a in out["arms"].items()
        },
    )
    print("reference", out["reference"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


ADAPTER_VARIANTS = [
    {"kind": "lowrank", "r": 16},
    {"kind": "lowrank", "r": 64},
    {"kind": "mlp"},
]
ADAPTER_LRS = (1e-3, 3e-3)
ADAPTER_EPOCHS, ADAPTER_EVERY = (
    20,
    5,
)


def output_adapter(balanced=False):
    """Train a map on the frozen output embedding (D20).

    Node D20 / A3 (Q-REACT-style parametric control for the query
    memory): a learned map on the frozen base output embedding, q' =
    normalize(q + f(q)) (experts.OutputAdapter), one map shared by the
    three datasets, trained by experts.fit_adapter (fit_free's loss and
    chunks, shared parameters) on the base embeddings of the train
    questions; no encoder forward in training. Grid ADAPTER_VARIANTS x
    ADAPTER_LRS at the phase 3 pick's tau and n_neg, picked by
    _grid_seeds. Then: paired vs the pooled query memory (per-query
    values of runs/memory_lab_ensemble.json), hybrid at the dev-select
    alpha per arm (memory_lab hybrid_alpha row a), and the distillation
    loss reduction vs base on train and dev questions (as fit_diag). Dev
    only. balanced: no grid; K1_SEEDS at the pick of
    runs/output_adapter.json with experts.adapter_batches balanced
    (equal chunks per dataset), paired vs that run's proportional seed
    mean and vs base; writes runs/output_adapter_balanced.json.

    The losses are a diagnostic only (fit_diag). The f = 0 arm is the
    base. Sections, in order: vs the pooled memory (dense, report half);
    hybrid at the dev-select alpha per arm; loss reduction vs base
    (fit_diag).
    """
    cap_vram()
    import random
    from statistics import mean

    import numpy as np
    import torch

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import (
        T,
        OutputAdapter,
        batch_sim,
        distill_loss,
        fit_adapter,
        prepare,
        student,
    )
    from moe_lora.index import (
        ALPHAS,
        DENSE_BATCH,
        DENSE_QUERY_PROMPT,
        search,
        to_run,
    )
    from moe_lora.teacher import ENSEMBLE

    with open("runs/lora_k1_ensemble.json") as f:
        k1 = json.load(f)["pick"]
    with open("runs/memory_lab_ensemble.json") as f:
        lab = json.load(f)
    mem_cfg = "k{k}_lam{lam}".format(**lab["picks"]["dense"])
    mem_pq, mem_base = (
        lab["per_query_dev"]["dense"][mem_cfg],
        lab["per_query_dev"]["dense"]["base"],
    )
    mem_hyb_a = {
        c: lab["hybrid_alpha"]["a_select_alpha_report"][c]
        for c in [*DATASETS, "macro", "alpha"]
    }
    del lab
    with open("runs/fit_diag_ensemble.json") as f:
        k1_reduction = json.load(f)["reduction"]["k1_mean"]
    grid = [
        {**v, "lr": lr, "tau": k1["tau"], "n_neg": k1["n_neg"]}
        for v in ADAPTER_VARIANTS
        for lr in ADAPTER_LRS
    ]
    taus = sorted({0.05, k1["tau"]})
    path = (
        "runs/output_adapter_balanced.json"
        if balanced
        else "runs/output_adapter.json"
    )
    start = t0 = time.time()
    out = _control_out(
        False,
        {
            "premise_note": "label-free, as phase 3; the encoder is never "
            "run in "
            "training (base embeddings of the train questions)",
            "adapter": "experts.OutputAdapter: q' = normalize(q + f(q)); "
            "lowrank f = U V^T q (U zero, V torch default init), "
            "mlp f = "
            "W2 GELU(W1 q), hidden = dim (W2 zero), no biases; one "
            "adapter shared by the three datasets",
            "training": "experts.fit_adapter: Adam (no warmup, no weight "
            "decay) "
            "over chunks of 512 train questions of one dataset, "
            "shuffled each epoch; n_neg random pool negatives per "
            f"step shared by the chunk; distill_loss with T {T}, "
            "padding "
            "masked; tau and n_neg of the phase 3 ensemble pick "
            f"{k1}; dev every {ADAPTER_EVERY} epochs up to "
            f"{ADAPTER_EPOCHS}",
            "base": "an untrained adapter (f = 0) on student(0)'s query "
            "embeddings",
            "vs_memory": "paired_stats of the seed-mean per-query dense "
            "values "
            "vs the pooled memory at its dense select->report pick "
            f"({mem_cfg}), per-query values read from "
            "runs/memory_lab_ensemble.json per_query_dev (rounded "
            "to 6 decimals there), report half",
            "hybrid_alpha_a": "as memory_lab hybrid_alpha row a: convex "
            "fusion with "
            "BM25 at every index.ALPHAS; adapter = per-query "
            "hybrid averaged over seeds at each alpha; alpha per "
            "dataset and per arm picked on the select half (first "
            "wins ties); "
            "paired_stats on the report half",
            "loss_diag": "as fit_diag: experts.distill_loss over the "
            "candidates "
            "only (no random negatives), no_grad, mean over "
            "questions; train = phase 3 train sets, dev = prepare "
            "on the dev questions (teacher-dev cache); reduction = "
            "(base - "
            "adapter) / base, adapter = mean over seeds",
        },
    )
    out.update(
        pick_k1=k1,
        grid_space=grid,
        epochs_max=ADAPTER_EPOCHS,
        eval_every=ADAPTER_EVERY,
        seeds=K1_SEEDS,
        missing_pairs={},
    )
    sets, dev_sets, halves = {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        s = sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        if not balanced:
            dev_sets[name] = prepare(
                d, name, list(d["qrels"]["dev"]), ENSEMBLE, name
            )
        halves[name] = dev_halves(name, s["dev_qids"])
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        out["missing_pairs"][name] = {
            "train": s["missing_pairs"],
            "dev": dev_sets[name]["missing_pairs"] if not balanced else None,
        }
        print(name, "ready", flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as embeddings on DEVICE."""
        return torch.from_numpy(
            model.encode(
                texts,
                prompt=DENSE_QUERY_PROMPT,
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        ).to(DEVICE)

    q0 = {n: enc(s["texts"]) for n, s in sets.items()}
    e0 = {n: enc(s["dev_texts"]) for n, s in sets.items()}
    model = None
    dev_rows = {
        n: [s["dev_qids"].index(q) for q in dev_sets[n]["qids"]]
        for n, s in sets.items()
        if n in dev_sets
    }
    dim = next(iter(q0.values())).shape[1]
    out["seconds"]["base_embeddings"] = time.time() - t0

    made = {}

    def make(
        seed,
    ):
        """Seed python, numpy and torch and return the seed's slot.

        The adapter architecture depends on the config, so fit() builds
        the adapter after this seeding.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        made[seed] = {}
        return made[seed]

    def fit(m, cfg, epochs):
        """Train a fresh adapter, yielding every few epochs."""
        m["adapter"] = OutputAdapter(dim, cfg["kind"], cfg.get("r")).to(DEVICE)
        for e, loss in fit_adapter(
            m["adapter"],
            sets,
            q0,
            cfg["lr"],
            cfg["tau"],
            cfg["n_neg"],
            epochs,
            balanced=balanced,
        ):
            if e % ADAPTER_EVERY == 0 or e == epochs:
                yield e, loss

    def dev_emb(m):
        """Return the adapted dev query embeddings."""
        with torch.no_grad():
            return {n: m["adapter"](e).cpu().numpy() for n, e in e0.items()}

    def evalpq(m):
        """Return the dense dev per-query values of m."""
        dmat = dev_emb(m)
        return {
            n: ndcg10(
                s["dev_qrels"],
                to_run(
                    s["dev_qids"], s["doc_ids"], search(dmat[n], s["docs"])
                ),
            )[1]
            for n, s in sets.items()
        }

    base_m = {"adapter": OutputAdapter(dim, "lowrank", 1).to(DEVICE)}
    base = evalpq(base_m)
    out["check_base_vs_memory_lab_base"] = max(
        abs(base[n][q] - mem_base[n][q]) for n in DATASETS for q in base[n]
    )
    if balanced:
        _adapter_balanced(out, path, start, halves, base, make, fit, evalpq)
        return
    avg = _grid_seeds(
        out, path, grid, ADAPTER_EPOCHS, make, fit, evalpq, halves, base
    )
    rep = {n: halves[n]["report"] for n in DATASETS}
    sel = {n: halves[n]["select"] for n in DATASETS}

    out["vs_memory"] = {
        "memory_config": mem_cfg,
        "adapter_minus_memory": paired_stats(avg, mem_pq, rep),
        "memory_minus_base": paired_stats(mem_pq, base, rep),
    }

    t0 = time.time()
    seeds_d = [dev_emb(made[seed]) for seed in K1_SEEDS]
    base_d = dev_emb(base_m)
    sw = {"base": {}, "adapter": {}}
    for n, s in sets.items():
        sw["base"][n] = sweep(
            base_d[n], s["dev_bm25"], s["dev_qids"], s, s["dev_qrels"]
        )
        per = [
            sweep(dmat[n], s["dev_bm25"], s["dev_qids"], s, s["dev_qrels"])
            for dmat in seeds_d
        ]
        sw["adapter"][n] = {
            a: {q: mean(p[a][q] for p in per) for q in s["dev_qids"]}
            for a in ALPHAS
        }

    def m100(arm, n, a, ids):
        """Return 100 x the mean sweep value over ids."""
        return 100 * mean(sw[arm][n][a][x] for x in ids)

    pick = {
        arm: {
            n: max(ALPHAS, key=lambda a: m100(arm, n, a, sel[n]))
            for n in DATASETS
        }
        for arm in sw
    }

    def at(arm):
        """Return the sweep values of arm at its picks."""
        return {n: sw[arm][n][pick[arm][n]] for n in DATASETS}

    out["hybrid_alpha_a"] = {
        "alpha": pick,
        **paired_stats(at("adapter"), at("base"), rep),
        "memory_row_a_from_memory_lab": mem_hyb_a,
    }
    out["per_query_hybrid_dev_select_alpha"] = {arm: at(arm) for arm in sw}
    out["seconds"]["hybrid"] = time.time() - t0

    def losses(adapter, chunk=512):
        """Return {tau: {split: {name: mean loss}}}."""
        r = {}
        with torch.no_grad():
            for split, smat, qmat in [
                ("train", sets, q0),
                ("dev", dev_sets, {n: e0[n][dev_rows[n]] for n in DATASETS}),
            ]:
                for n, s in smat.items():
                    tot = dict.fromkeys(taus, 0.0)
                    for c in range(0, len(s["texts"]), chunk):
                        sim = batch_sim(
                            adapter(qmat[n][c : c + chunk]),
                            s["docs_t"],
                            s["idx"][c : c + chunk],
                        )
                        for tau in taus:
                            tot[tau] += distill_loss(
                                sim,
                                s["z"][c : c + chunk],
                                T,
                                tau,
                                s["mask"][c : c + chunk],
                            ).item() * len(sim)
                    for tau in taus:
                        r.setdefault(str(tau), {}).setdefault(split, {})[n] = (
                            tot[tau] / len(s["texts"])
                        )
        return r

    loss_table = {
        "base": losses(base_m["adapter"]),
        **{f"seed{seed}": losses(made[seed]["adapter"]) for seed in K1_SEEDS},
    }
    loss_table["mean"] = {
        t: {
            sp: {
                n: mean(loss_table[f"seed{s}"][t][sp][n] for s in K1_SEEDS)
                for n in DATASETS
            }
            for sp in by
        }
        for t, by in loss_table["base"].items()
    }
    out["loss"] = loss_table
    out["loss_reduction"] = {
        t: {
            sp: {
                n: (
                    loss_table["base"][t][sp][n] - loss_table["mean"][t][sp][n]
                )
                / loss_table["base"][t][sp][n]
                for n in DATASETS
            }
            for sp in by
        }
        for t, by in loss_table["base"].items()
    }
    out["loss_reduction_k1_lora_reference"] = {
        "source": "runs/fit_diag_ensemble.json reduction.k1_mean",
        **k1_reduction,
    }
    made.clear()
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    def pr(r):
        """Round gain, CI and p of a paired_stats result for printing."""
        return {
            c: (
                round(r[c]["gain"], 2),
                [round(x, 2) for x in r[c]["ci95"]],
                round(r[c]["p"], 4),
            )
            for c in [*DATASETS, "macro"]
        }

    print("base check vs memory_lab", out["check_base_vs_memory_lab_base"])
    print(
        "adapter - memory (report):",
        pr(out["vs_memory"]["adapter_minus_memory"]),
    )
    print(
        "hybrid row a adapter - base (report):",
        pick,
        pr(out["hybrid_alpha_a"]),
    )
    for t, bt in out["loss_reduction"].items():
        print(
            f"loss reduction, tau {t}:",
            {
                sp: {n: f"{100 * v:.1f}%" for n, v in by.items()}
                for sp, by in bt.items()
            },
        )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def _adapter_balanced(out, path, start, halves, base, make, fit, evalpq):
    """Run output-adapter --balanced at the pick.

    output-adapter --balanced: K1_SEEDS at the proportional run's pick,
    balanced batches.
    """
    from statistics import mean, stdev

    with open("runs/output_adapter.json") as f:
        prop = json.load(f)
    cfg, prop_pq = prop["pick"], prop["per_query_dense_seed_mean"]["pick"]
    out["settings"].update(
        selection="none: the pick of runs/output_adapter.json, no grid",
        balanced=(
            "experts.adapter_batches balanced: per epoch round(19 "
            "proportional chunks / 3) = 6 full chunks of 512 per "
            "dataset (18 steps "
            "vs 19), cut from reshuffled passes over the dataset's "
            "questions (SciFact and NFCorpus repeat questions, FiQA "
            "uses 3,072 "
            "of 5,500 per epoch)"
        ),
        report="vs_proportional: two_way of the balanced seed-mean "
        "per-query dense values with ref = the "
        "proportional seed mean of runs/output_adapter.json "
        "(select->report on report, report->select on select) and "
        "paired_stats on "
        "report; vs_base: the same with ref = base",
    )
    out.update(
        pick=cfg,
        proportional_source={
            "path": "runs/output_adapter.json",
            "git_commit": prop["git_commit"],
            "seed_mean": prop["seed_mean"],
        },
    )
    out["check_base_vs_proportional_base"] = max(
        abs(base[n][q] - prop["per_query_dense_seed_mean"]["base"][n][q])
        for n in base
        for q in base[n]
    )
    del prop
    runs, out["seeds"] = {}, []
    for seed in K1_SEEDS:
        t = time.time()
        m = make(seed)
        loss = [x for _, x in fit(m, cfg, cfg["epochs"])]
        runs[f"seed{seed}"] = evalpq(m)
        out["seeds"].append(
            {
                "seed": seed,
                "loss": loss,
                "train_seconds": time.time() - t,
                **two_way({"s": runs[f"seed{seed}"]}, halves)["grid"]["s"],
            }
        )
        print(
            "balanced seed",
            seed,
            [round(x, 4) for x in loss],
            {
                h: round(out["seeds"][-1][h]["macro"], 2)
                for h in ["select", "report"]
            },
            flush=True,
        )
        _save(out, path)
    by_seed = two_way(runs, halves)["grid"]
    out["seed_std"] = {
        h: {
            c: stdev(v[h][c] for v in by_seed.values())
            for c in next(iter(by_seed.values()))[h]
        }
        for h in ["select", "report"]
    }
    avg = {
        n: {q: mean(p[n][q] for p in runs.values()) for q in base[n]}
        for n in base
    }
    rep = {n: halves[n]["report"] for n in base}
    out["per_query_dense_seed_mean"] = {
        "base": base,
        "proportional": prop_pq,
        "balanced": avg,
    }
    out["vs_proportional"] = {
        "two_way": two_way({"balanced": avg}, halves, ref=prop_pq),
        "report": paired_stats(avg, prop_pq, rep),
    }
    out["vs_base"] = {
        "two_way": two_way({"balanced": avg}, halves, ref=base),
        "report": paired_stats(avg, base, rep),
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    def pr(r):
        """Round gain, CI and p of a paired_stats result for printing."""
        return {
            c: (
                round(r[c]["gain"], 2),
                [round(x, 2) for x in r[c]["ci95"]],
                round(r[c]["p"], 4),
            )
            for c in r
        }

    _print_two_way(
        "balanced vs proportional", out["vs_proportional"]["two_way"]
    )
    _print_two_way("balanced vs base", out["vs_base"]["two_way"])
    print(
        "report, balanced - proportional:",
        pr(out["vs_proportional"]["report"]),
        "| balanced - base:",
        pr(out["vs_base"]["report"]),
    )
    print(
        "base check",
        out["check_base_vs_proportional_base"],
        "| seed std",
        out["seed_std"],
    )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def label_free(points, members):
    """Test whether a judge could have made the selection.

    Could a judge have made the stage A selection without labels?
    points: one dict per (config, epoch) with dense, macro_dense, judge
    and macro_judge from dev_eval. Per judge: rank agreement of its nDCG
    with the real one, the point it would pick (first wins ties) and the
    regret = real macro of the label pick minus real macro of the judge
    pick (>= 0).

    A NaN rank agreement (constant input) is stored as None, since NaN
    is not valid JSON.
    """
    from scipy.stats import kendalltau, spearmanr

    from moe_lora.experts import JUDGES

    real = [p["macro_dense"] for p in points]
    best = max(real)

    def num(r):
        """Return a statistic as a float, NaN as None."""
        return None if math.isnan(r.statistic) else float(r.statistic)

    out = {}
    for j, ms in JUDGES.items():
        est = [p["macro_judge"][j] for p in points]
        pick = max(points, key=lambda p: p["macro_judge"][j])
        out[j] = {
            "kendall_tau": num(kendalltau(est, real)),
            "spearman_rho": num(spearmanr(est, real)),
            "kendall_tau_per_dataset": {
                n: num(
                    kendalltau(
                        [p["judge"][j][n] for p in points],
                        [p["dense"][n] for p in points],
                    )
                )
                for n in points[0]["dense"]
            },
            "pick": {
                k: pick[k]
                for k in ["lr", "tau", "n_neg", "epoch", "macro_dense"]
            },
            "regret": best - pick["macro_dense"],
            "trained_on": set(ms) <= set(members),
            "independent": not set(ms) & set(members),
        }
    return out


MD_RULE = (
    "Items 1 and 4 statistics are descriptive. Among the memory "
    "arms of items 2–4 (tfidf, fused, filter10, filter25, "
    "weight, avg_subsets) one is picked on the dev `select` half by "
    "hybrid nDCG@10 macro at the dev-select alpha. Path M "
    "reopens only if that arm's hybrid gain vs base is ≥ +0.2 macro "
    "on `report` AND its LOO hybrid gain has a 95% CI "
    "above 0. Otherwise path E stands."
)
MD_K, MD_LAM, MD_T = 50, 0.25, 0.05
MD_RRF = 60
MD_SUBSET_SEEDS, MD_SUBSET_FRAC = (0, 1, 2), 0.8
MD_FILTER = {"filter10": 0.10, "filter25": 0.25}
MD_RULE_ARMS = (
    "tfidf",
    "fused",
    "filter10",
    "filter25",
    "weight",
    "avg_subsets",
)


def memory_at(e, q, keys, res, idx, lam, temp=0.05, wmul=None):
    """Apply experts.memory with the neighbours given.

    experts.memory with the neighbours given (idx: queries x k log rows)
    instead of the top-k by cosine: weights softmax(cos(q, key) / temp)
    over them; wmul (one value per log row): weights multiplied by
    wmul[idx] and renormalized (all zero: no shift). Torch, rows are
    questions.
    """
    import torch
    import torch.nn.functional as functional

    w = torch.softmax(torch.einsum("nd,nkd->nk", q, keys[idx]) / temp, -1)
    if wmul is not None:
        w = w * wmul[idx]
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    return functional.normalize(
        e + lam * torch.einsum("nk,nkd->nd", w, res[idx]), dim=-1
    )


def md_neighbours(dense, tfidf, space, k, rows=None):
    """Return k log rows per query in one neighbour space.

    k log rows per query (torch, queries x k) in neighbour space "dense"
    (dense cosine), "tfidf" or "fused" (reciprocal-rank fusion of both
    rankings, sum of 1 / (MD_RRF + rank), rank 1 = best). dense, tfidf:
    queries x log similarities (tfidf may be None for "dense"); rows:
    each query's own log row (LOO), dropped before ranking, never
    returned.

    rank() is 0-based (0 = best), hence MD_RRF + 1 + rank.
    """
    import torch

    def drop(s):
        """Mask each query's own log row out of s."""
        if s is None or rows is None:
            return s
        return s.index_put(
            (torch.arange(len(s)), torch.as_tensor(rows)),
            torch.tensor(float("-inf")),
        )

    d, t = drop(dense), drop(tfidf)
    if space == "fused":

        def rank(x):
            """Return the 0-based rank of every entry per row."""
            return (
                x.argsort(dim=1, descending=True, stable=True)
                .argsort(dim=1)
                .float()
            )

        s = drop(1 / (MD_RRF + 1 + rank(d)) + 1 / (MD_RRF + 1 + rank(t)))
    else:
        s = {"dense": d, "tfidf": t}[space]
    return s.topk(k, dim=1).indices


def zrows(x, mask):
    """Return per-row z-scores over the True entries of mask.

    Per-row z-scores over the True entries of mask, as teacher.znorm
    (population std; a row of equal values gives 0); 0 off the mask.
    Torch.
    """
    import torch

    m = mask.to(x.dtype)
    n = m.sum(1, keepdim=True)
    mu = (x * m).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2) * m).sum(1, keepdim=True).div(n).sqrt()
    const = x.masked_fill(~mask, float("-inf")).amax(
        1, keepdim=True
    ) <= x.masked_fill(~mask, float("inf")).amin(1, keepdim=True)
    return torch.where(const, torch.zeros_like(x), (x - mu) / sd) * m


def subset_mask(mask, frac, seed):
    """Keep a random fraction of each row's True entries.

    mask with round(frac x valid) of each row's True entries kept (numpy
    default_rng(seed), without replacement, rows in order).
    """
    import numpy as np
    import torch

    rng, out = np.random.default_rng(seed), torch.zeros_like(mask)
    for i, m in enumerate(mask):
        v = m.nonzero().flatten().numpy()
        out[
            i,
            torch.from_numpy(
                rng.choice(v, round(frac * len(v)), replace=False)
            ),
        ] = True
    return out


def memory_diagnostics():
    """Run diagnostics of the pooled query memory.

    Diagnostics of the pooled query memory (memory_lab setup) at its
    fixed dense pick (k MD_K, lambda MD_LAM, T MD_T):
    leave-one-dataset-out memories, neighbour spaces (tf-idf, RRF
    fusion), teacher agreement (Kendall tau gte vs granite, per-teacher
    residuals; filter / weight memories), residual stability over
    candidate subsets (avg_subsets memory). Every arm dense and hybrid
    (alpha per dataset and arm on the select half) on both dev halves
    and LOO; MD_RULE decides.

    The rule is saved to disk before any result; the LOO sets serve
    evaluation only. zrows / subset_mask work on CPU tensors. Sections,
    in order: base embeddings and free vectors (ensemble, per teacher,
    candidate subsets; Kendall tau); descriptive statistics (teacher
    agreement and residual stability); the neighbour space (tf-idf fit
    on the train log only); dev, dense and hybrid at the select-picked
    alpha, stored as [split][metric][arm][name] = {qid: nDCG@10}, first
    wins ties; LOO at the dev-select alphas; lodo_own assembled from the
    diagonal, and the stats; the rule.
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from scipy.stats import kendalltau
    from sklearn.feature_extraction.text import TfidfVectorizer

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.experts import fit_free, memory, prepare, student
    from moe_lora.index import ALPHAS, DENSE_BATCH, DENSE_QUERY_PROMPT, bm25
    from moe_lora.teacher import ENSEMBLE, teacher_run

    path = "runs/memory_diagnostics.json"
    arms = [
        *(f"lodo_{x}" for x in [*DATASETS, "others", "all"]),
        *MD_RULE_ARMS,
    ]
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": False,
        "teachers": ENSEMBLE,
        "arms": [*arms, "lodo_own"],
        "settings": {
            "rule": MD_RULE,
            "breaks_premise": False,
            "setup": "as memory_lab: prepare on the train questions of the "
            "three datasets, base = student(0), free vectors "
            "experts.fit_free defaults (60 steps, seed 0), pooled "
            "log keys = base train embeddings, residual = free - "
            "base",
            "memory": f"fixed dense pick k {MD_K}, lambda {MD_LAM}, T {MD_T} "
            "for every arm, no grid",
            "lodo": "lodo_<dataset>: the log restricted to that dataset's "
            "rows; lodo_others: the two datasets other than "
            "the target; lodo_all: the full log (= the standard "
            "memory); lodo_own: lodo_<target> assembled per target "
            "(no extra run). Descriptive, never selected",
            "own_share": "full memory: per query the share of its top-k "
            "neighbours and of their softmax weight from its "
            "own dataset (dev: all dev questions; LOO: own row masked)",
            "tfidf": "neighbours = top-k by cosine of sklearn "
            "TfidfVectorizer() defaults vectors, fit on the 8,789 "
            "train "
            "questions (pooled log) only; weights still "
            "softmax(dense cosine / T) of the selected neighbours",
            "fused": "neighbours = top-k of the reciprocal-rank fusion 1 / "
            f"({MD_RRF} + rank) of the dense and tfidf "
            "rankings over the whole log (stable argsort ranks; "
            "LOO: own row removed before ranking)",
            "teacher_agreement": "per train question Kendall tau-b (scipy) "
            "between the "
            "raw gte and granite scores over its "
            "candidates (NaN -> 0, counted); per-teacher z = "
            "per-question z-score of that teacher's scores (prepare "
            "with "
            "one teacher), free vectors by fit_free with the same "
            "settings; residual cosines and norms",
            "filter": f"log rows with tau below the {MD_FILTER} quantile "
            "(numpy) of tau over the pooled log are never "
            "neighbours (experts.memory mask)",
            "weight": "dense top-k as the standard memory, softmax weights "
            "multiplied by max(tau, 0) and renormalized "
            "(all zero: no shift)",
            "stability": f"per train question {len(MD_SUBSET_SEEDS)} random "
            f"subsets of round({MD_SUBSET_FRAC} x n) of its "
            "n candidates (40 of 50; subset_mask, numpy seeds "
            f"{MD_SUBSET_SEEDS}), ensemble z rebuilt on the subset "
            "from the stored teacher scores as prepare does (z of "
            "each teacher, mean, z again), fit_free; all 8,789 rows",
            "avg_subsets": "residual = mean of the subset residuals",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha) at every "
            "index.ALPHAS on dev; alpha per dataset and per "
            "arm (and base) = best mean on the select half, first "
            "wins ties (memory_lab hybrid_alpha row a); LOO at "
            "those "
            "alphas (row b)",
            "stats": "paired_stats vs base on select, report and LOO (gain "
            "x100, 95% normal CI, sign-flip p, macro "
            "weighted 1 / (3 x n))",
            "loo": "every train question as a query, its own log row "
            "masked; train qrels for evaluation only",
            "train qrels": "evaluation of LOO only; the log, residuals, tau, "
            "filters, neighbours and the pick never read them",
            "paid_calls": "none",
        },
        "queries_train": {},
        "halves": {},
        "seconds": {},
        "losses": {},
        "checks": {},
    }
    _save(out, path)
    sets, halves, corpus, train_qrels, raw = {}, {}, {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = s = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        halves[name] = dev_halves(name, s["dev_qids"])
        corpus[name] = d["docs"]
        train_qrels[name] = {q: d["qrels"]["train"][q] for q in s["qids"]}
        cands = {
            q: [s["doc_ids"][j] for j in s["idx"][i][s["mask"][i]].tolist()]
            for i, q in enumerate(s["qids"])
        }
        width = s["z"].shape[1]
        raw[name] = [
            torch.tensor(
                [
                    [r[q][doc] for doc in cands[q]]
                    + [0.0] * (width - len(cands[q]))
                    for q in s["qids"]
                ],
                dtype=torch.float64,
            )
            for r in (
                teacher_run(
                    m,
                    d,
                    {q: dict.fromkeys(c) for q, c in cands.items()},
                    f"{name}-train",
                )[0]
                for m in ENSEMBLE
            )
        ]
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", flush=True)
    del d, cands
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as normalized embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {n: (enc(s["dev_texts"]), enc(s["texts"])) for n, s in sets.items()}
    model = None
    kinds = [
        "ensemble",
        "gte",
        "granite",
        *(f"sub{x}" for x in MD_SUBSET_SEEDS),
    ]
    free, tau = {k: {} for k in kinds}, {}
    for n, s in sets.items():
        gmat, resid, m = (
            *raw.pop(n),
            s["mask"].cpu(),
        )
        zg, zr = zrows(gmat, m), zrows(resid, m)
        out["checks"].setdefault("z_rebuild_max_abs_diff", {})[n] = float(
            (zrows((zg + zr) / 2, m).float() - s["z"].cpu()).abs().max()
        )
        zs = {
            "ensemble": (s["z"].cpu(), m),
            "gte": (zg.float(), m),
            "granite": (zr.float(), m),
        }
        for x in MD_SUBSET_SEEDS:
            ms = subset_mask(m, MD_SUBSET_FRAC, x)
            zs[f"sub{x}"] = (
                zrows((zrows(gmat, ms) + zrows(resid, ms)) / 2, ms).float(),
                ms,
            )
        for k, (z, mk) in zs.items():
            free[k][n], out["losses"].setdefault(k, {})[n] = fit_free(
                base[n][1],
                {
                    **s,
                    "z": z.to(s["mask"].device),
                    "mask": mk.to(s["mask"].device),
                },
            )
        tau[n] = np.array(
            [
                kendalltau(g[v], r[v]).statistic
                for g, r, v in zip(gmat.numpy(), resid.numpy(), m.numpy())
            ]
        )
        print(n, "free vectors", f"{time.time() - t0:.0f} s", flush=True)
    del zs, gmat, resid
    keys = torch.from_numpy(np.concatenate([base[n][1] for n in DATASETS]))
    res = {
        k: torch.from_numpy(
            np.concatenate([free[k][n] - base[n][1] for n in DATASETS])
        )
        for k in kinds
    }
    del free
    res["avg_subsets"] = torch.stack(
        [res[f"sub{x}"] for x in MD_SUBSET_SEEDS]
    ).mean(0)
    n_keys = len(keys)
    offset = dict(
        zip(
            DATASETS,
            np.cumsum(
                [0] + [len(sets[n]["texts"]) for n in DATASETS]
            ).tolist(),
        )
    )

    def span(n):
        """Return the log rows of dataset n."""
        return slice(offset[n], offset[n] + len(sets[n]["texts"]))

    in_ds = {
        n: torch.zeros(n_keys, dtype=torch.bool).index_fill(
            0, torch.arange(offset[n], offset[n] + len(sets[n]["texts"])), True
        )
        for n in DATASETS
    }
    tau_log = np.concatenate([tau[n] for n in DATASETS])
    out["checks"]["tau_nan"] = {
        n: int(np.isnan(tau[n]).sum()) for n in DATASETS
    }
    tau_log = np.nan_to_num(tau_log, nan=0.0)
    tau_t = torch.from_numpy(tau_log).float()
    out["seconds"]["base_and_free"] = time.time() - t0

    def dist(v):
        """Return the mean and quantiles of v."""
        return {
            "mean": float(np.mean(v)),
            **{
                f"q{round(100 * p)}": float(np.quantile(v, p))
                for p in (0.1, 0.25, 0.5, 0.75, 0.9)
            },
        }

    def cos(a, b):
        """Return the row-wise cosine of a and b."""
        return (
            functional.normalize(a, dim=-1) * functional.normalize(b, dim=-1)
        ).sum(-1)

    c_tg = cos(res["gte"], res["granite"]).numpy()
    sub = torch.stack([res[f"sub{x}"] for x in MD_SUBSET_SEEDS])
    pair = (
        torch.stack(
            [
                cos(sub[i], sub[j])
                for i in range(len(sub))
                for j in range(i + 1, len(sub))
            ]
        )
        .mean(0)
        .numpy()
    )
    to_full = (
        torch.stack([cos(x, res["ensemble"]) for x in sub]).mean(0).numpy()
    )
    norms = sub.norm(dim=-1)
    cv = (norms.std(0, unbiased=False) / norms.mean(0)).numpy()
    del sub, norms
    out["teacher_agreement"] = {
        n: {
            "kendall_tau": dist(tau_log[span(n)]),
            "residual_cos_gte_granite": dist(c_tg[span(n)]),
            "residual_norm": {
                k: dist(res[k][span(n)].norm(dim=-1).numpy())
                for k in ["ensemble", "gte", "granite", "avg_subsets"]
            },
            "residual_cos_ensemble_vs": {
                k: dist(cos(res["ensemble"], res[k])[span(n)].numpy())
                for k in ["gte", "granite"]
            },
        }
        for n in DATASETS
    }

    def md(v):
        """Return the mean and median of v."""
        return {"mean": float(np.mean(v)), "median": float(np.median(v))}

    out["residual_stability"] = {
        n: {
            "cos_between_subsets": md(pair[span(n)]),
            "cos_subset_to_full": md(to_full[span(n)]),
            "norm_cv": md(cv[span(n)]),
        }
        for n in DATASETS
    }
    out["filter_thresholds"] = {
        a: float(np.quantile(tau_log, q)) for a, q in MD_FILTER.items()
    }

    def r4(v):
        """Round the values of v to 4 decimals."""
        return [round(float(x), 4) for x in v]

    out["per_question_train"] = {
        n: {
            "qids": sets[n]["qids"],
            "kendall_tau": r4(tau_log[span(n)]),
            "residual_cos_gte_granite": r4(c_tg[span(n)]),
            "stability_cos_between_subsets": r4(pair[span(n)]),
            "stability_cos_to_full": r4(to_full[span(n)]),
            "stability_norm_cv": r4(cv[span(n)]),
        }
        for n in DATASETS
    }
    print(
        "teacher agreement",
        {
            n: {
                k: round(v[k]["q50"], 3)
                for k in ["kendall_tau", "residual_cos_gte_granite"]
            }
            for n, v in out["teacher_agreement"].items()
        },
    )
    print("stability", out["residual_stability"], flush=True)
    _save(out, path)

    log_texts = [t for n in DATASETS for t in sets[n]["texts"]]
    vec = TfidfVectorizer().fit(log_texts)
    tlog = vec.transform(log_texts)
    tdev = {n: vec.transform(s["dev_texts"]) for n, s in sets.items()}

    def spec(arm, n):
        """Return the memory of an arm for target dataset n."""
        cols, space, wmul, resid = None, "dense", None, res["ensemble"]
        if arm.startswith("lodo_"):
            src = arm[5:]
            cols = (
                None
                if src == "all"
                else ~in_ds[n]
                if src == "others"
                else in_ds[src]
            )
        elif arm in MD_FILTER:
            cols = tau_t >= out["filter_thresholds"][arm]
        elif arm in ("tfidf", "fused"):
            space = arm
        elif arm == "weight":
            wmul = tau_t.clamp_min(0)
        elif arm == "avg_subsets":
            resid = res["avg_subsets"]
        return cols, space, wmul, resid

    def emb(arm, n, q, tq, rows=None, chunk=1000):
        """Return memory embeddings of base embeddings.

        Return memory embeddings: q are base embeddings (torch), tq
        their tf-idf rows; rows are the own log rows (LOO).
        """
        cols, space, wmul, resid = spec(arm, n)
        parts = []
        for a in range(0, len(q), chunk):
            qq, r = (
                q[a : a + chunk],
                None if rows is None else rows[a : a + chunk],
            )
            if space == "dense" and wmul is None:
                mask = None if r is None else loo_mask(r, n_keys)
                if cols is not None:
                    mask = cols[None] if mask is None else mask & cols[None]
                parts.append(
                    memory(
                        qq, qq, keys, resid, MD_K, MD_LAM, temp=MD_T, mask=mask
                    )
                )
            else:
                tf = (
                    None
                    if space == "dense"
                    else torch.from_numpy(
                        (tq[a : a + chunk] @ tlog.T)
                        .toarray()
                        .astype(np.float32)
                    )
                )
                parts.append(
                    memory_at(
                        qq,
                        qq,
                        keys,
                        resid,
                        md_neighbours(qq @ keys.T, tf, space, MD_K, r),
                        MD_LAM,
                        MD_T,
                        wmul,
                    )
                )
        return torch.cat(parts).numpy()

    def own_share(q, n, rows=None, chunk=1000):
        """Return the own-dataset neighbour share.

        Return the share of the top-k neighbours, and of their weight,
        that come from dataset n in the full memory.
        """
        k_sh, w_sh = [], []
        for a in range(0, len(q), chunk):
            sim = q[a : a + chunk] @ keys.T
            if rows is not None:
                sim = sim.masked_fill(
                    ~loo_mask(rows[a : a + chunk], n_keys), float("-inf")
                )
            top, i = sim.topk(MD_K, dim=1)
            own = in_ds[n][i].float()
            k_sh.append(own.mean(1))
            w_sh.append((torch.softmax(top / MD_T, -1) * own).sum(1))
        return torch.cat(k_sh).numpy(), torch.cat(w_sh).numpy()

    sel = {n: halves[n]["select"] for n in DATASETS}
    rep = {n: halves[n]["report"] for n in DATASETS}

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    t0 = time.time()
    pq = {sp: {m: {} for m in ["dense", "hybrid"]} for sp in ["dev", "loo"]}
    alpha = {}
    for arm in ["base", *arms]:
        for m in ["dense", "hybrid"]:
            pq["dev"][m][arm] = {}
        alpha[arm] = {}
        for n, s in sets.items():
            e = torch.from_numpy(base[n][0])
            dmat = base[n][0] if arm == "base" else emb(arm, n, e, tdev[n])
            sw = sweep(
                dmat,
                s["dev_bm25"],
                s["dev_qids"],
                s,
                s["dev_qrels"],
                dense=True,
            )
            a = alpha[arm][n] = max(ALPHAS, key=lambda x: m100(sw[x], sel[n]))
            pq["dev"]["dense"][arm][n], pq["dev"]["hybrid"][arm][n] = (
                sw["dense"],
                sw[a],
            )
        print(
            arm,
            "dev",
            f"{time.time() - t0:.0f} s",
            "select hybrid macro",
            round(
                mean(
                    m100(pq["dev"]["hybrid"][arm][n], sel[n]) for n in DATASETS
                ),
                3,
            ),
            flush=True,
        )
    out["alpha"] = alpha
    out["own_share"] = {"dev": {}, "loo": {}}
    per_share = {"dev": {}, "loo": {}}
    for n, s in sets.items():
        k_sh, w_sh = own_share(torch.from_numpy(base[n][0]), n)
        per_share["dev"][n] = {
            "neighbours": dict(zip(s["dev_qids"], r4(k_sh))),
            "weight": dict(zip(s["dev_qids"], r4(w_sh))),
        }
        out["own_share"]["dev"][n] = {
            "neighbours": md(k_sh),
            "weight": md(w_sh),
        }
    out["seconds"]["dev"] = time.time() - t0
    _save(out, path)

    t0 = time.time()
    for m in ["dense", "hybrid"]:
        pq["loo"][m] = {arm: {} for arm in ["base", *arms]}
    for n, s in sets.items():
        bm = bm25(corpus.pop(n), s["texts"])
        q = torch.from_numpy(base[n][1])
        rows = torch.arange(offset[n], offset[n] + len(q))
        for arm in ["base", *arms]:
            dmat = (
                base[n][1]
                if arm == "base"
                else emb(arm, n, q, tlog[span(n)], rows)
            )
            r = sweep(
                dmat,
                bm,
                s["qids"],
                s,
                train_qrels[n],
                alphas=[alpha[arm][n]],
                dense=True,
            )
            pq["loo"]["dense"][arm][n], pq["loo"]["hybrid"][arm][n] = (
                r["dense"],
                r[alpha[arm][n]],
            )
        k_sh, w_sh = own_share(q, n, rows)
        per_share["loo"][n] = {
            "neighbours": dict(zip(s["qids"], r4(k_sh))),
            "weight": dict(zip(s["qids"], r4(w_sh))),
        }
        out["own_share"]["loo"][n] = {
            "neighbours": md(k_sh),
            "weight": md(w_sh),
        }
        del bm
        print(n, "loo done", f"{time.time() - t0:.0f} s", flush=True)
    out["seconds"]["loo"] = time.time() - t0

    t0 = time.time()
    alpha["lodo_own"] = {n: alpha[f"lodo_{n}"][n] for n in DATASETS}
    for sp in pq:
        for m in pq[sp]:
            pq[sp][m]["lodo_own"] = {
                n: pq[sp][m][f"lodo_{n}"][n] for n in DATASETS
            }
    all_train = {n: s["qids"] for n, s in sets.items()}
    ids = {"select": sel, "report": rep, "loo": all_train}
    out["stats"] = {
        arm: {
            "alpha": alpha[arm],
            **{
                m: {
                    h: paired_stats(
                        pq["loo" if h == "loo" else "dev"][m][arm],
                        pq["loo" if h == "loo" else "dev"][m]["base"],
                        q,
                    )
                    for h, q in ids.items()
                }
                for m in ["dense", "hybrid"]
            },
        }
        for arm in out["arms"]
    }
    out["lodo_matrix"] = {
        m: {
            h: {
                n: {
                    src: out["stats"][f"lodo_{src}"][m][h][n]["gain"]
                    for src in [*DATASETS, "others", "all"]
                }
                for n in DATASETS
            }
            for h in ids
        }
        for m in ["dense", "hybrid"]
    }
    with open("runs/memory_lab_ensemble.json") as f:
        lab = json.load(f)

    def diff(a, b):
        """Return the largest absolute difference."""
        return max(abs(a[n][x] - b[n][x]) for n in DATASETS for x in b[n])

    out["checks"].update(
        dev_dense_lodo_all_vs_memory_lab=diff(
            pq["dev"]["dense"]["lodo_all"],
            lab["per_query_dev"]["dense"]["k50_lam0.25"],
        ),
        loo_dense_lodo_all_vs_memory_lab=diff(
            pq["loo"]["dense"]["lodo_all"],
            lab["per_query_loo"]["dense"]["memory"],
        ),
        loo_dense_base_vs_memory_lab=diff(
            pq["loo"]["dense"]["base"], lab["per_query_loo"]["dense"]["base"]
        ),
    )
    del lab

    tw = two_way(
        {a: pq["dev"]["hybrid"][a] for a in MD_RULE_ARMS},
        halves,
        ref=pq["dev"]["hybrid"]["base"],
    )
    pick = tw["select->report"]["pick"]
    gain, ci = (
        tw["select->report"]["delta"]["macro"],
        out["stats"][pick]["hybrid"]["loo"]["macro"]["ci95"],
    )
    out["rule_two_way_hybrid"] = tw
    out["settings"]["note_selection_bias"] = (
        "hybrid report->select rows (rule_two_way_hybrid, "
        "stats[*].hybrid.select) pick alpha on "
        "select and report on select: selection-biased, descriptive only"
    )
    out["decision"] = {
        "pick": pick,
        "report_hybrid_gain_macro": gain,
        "report_gain_ge_0.2": gain >= 0.2,
        "loo_hybrid_gain_macro": out["stats"][pick]["hybrid"]["loo"]["macro"][
            "gain"
        ],
        "loo_hybrid_ci95": ci,
        "loo_ci_above_0": ci[0] > 0,
        "path": "M" if gain >= 0.2 and ci[0] > 0 else "E",
    }

    def rnd(p):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            n: {x: round(v, 6) for x, v in by.items()} for n, by in p.items()
        }

    out["per_query"] = {
        sp: {
            m: {arm: rnd(p) for arm, p in by.items() if arm != "lodo_own"}
            for m, by in pq[sp].items()
        }
        for sp in pq
    }
    out["per_query_own_share"] = per_share
    out["seconds"]["stats"] = time.time() - t0
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    def g(arm, m, h):
        """Return the macro gain, CI and p of one cell."""
        return (
            round(out["stats"][arm][m][h]["macro"]["gain"], 3),
            [round(x, 3) for x in out["stats"][arm][m][h]["macro"]["ci95"]],
            round(out["stats"][arm][m][h]["macro"]["p"], 4),
        )

    for m in ["dense", "hybrid"]:
        print(
            f"LODO {m} LOO gain (target x source):",
            {
                n: {k: round(v, 3) for k, v in r.items()}
                for n, r in out["lodo_matrix"][m]["loo"].items()
            },
        )
    print("own share", out["own_share"])
    for arm in out["arms"]:
        print(
            arm,
            {
                f"{m} {h}": g(arm, m, h)
                for m in ["dense", "hybrid"]
                for h in ids
            },
            flush=True,
        )
    print("checks", out["checks"])
    print("decision", out["decision"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


RR_RULE = (
    "The best arm is picked on select by dev macro nDCG@10; it is "
    "reported on report and LOO; it becomes the candidate "
    "method for the pre-registered final test only if its report "
    "gain over hybrid is ≥ +0.5 macro with p < 0.05 and LOO CI "
    "above 0."
)
RR_BREAKS = "teacher at query time (allowed by the owner on 2026-11-29)"
RR_BETAS = [i / 10 for i in range(11)]
RR_FRACTIONS = [i / 10 for i in range(11)]
RR_SHARES = (0.5, 0.8, 0.95)
RR_MEMORY = {
    "k": 50,
    "lam": 0.25,
    "temp": 0.05,
}
RR_ENTROPY_T = 0.05
RR_CPU_PAIRS, RR_CPU_BATCH = 100, 16


def first_stage_top(d, bm, s, a, k, chunk=1000, qids=None):
    """Return the top-k of the dense+BM25 convex fusion.

    Top-k of convex(dense top-1000 of the query embeddings d, BM25 runs
    bm, a), the run sweep scores: (doc ids per query, [n, k] numpy
    scores, each row descending). qids (the query id per row of d):
    a document whose id equals its query's id is dropped first, the
    BEIR / MTEB ignore_identical_ids rule (external validation only).
    """
    import numpy as np

    from moe_lora.index import convex, search

    ids, sc = [], []
    for c in range(0, len(d), chunk):
        for j, r in enumerate(
            convex(search(d[c : c + chunk], s["docs"]), bm[c : c + chunk], a)
        ):
            if qids is not None:
                r = {
                    i: v
                    for i, v in r.items()
                    if s["doc_ids"][i] != qids[c + j]
                }
            top = sorted(r, key=r.get, reverse=True)[:k]
            assert len(top) == k, "fewer than k fused documents"
            ids.append([s["doc_ids"][i] for i in top])
            sc.append([r[i] for i in top])
    return ids, np.array(sc)


def fuse_order(fs, t, beta):
    """Return the column order of first stage plus teacher.

    Column order per row of [n, k] first-stage scores fs (rows
    descending) fused with teacher scores t (NaN: pair not in the
    cache): cached columns by (1 - beta) z(fs) + beta z(t), z per row
    over the cached columns (zrows = teacher.znorm), ties by first-stage
    position; uncached columns after them in first-stage order. beta 0
    with every pair cached: the identity.
    """
    import numpy as np
    import torch

    m = ~np.isnan(t)

    def z(x):
        """Return per-row z-scores of x over the cached entries m."""
        return zrows(
            torch.from_numpy(np.where(m, x, 0.0)), torch.from_numpy(m)
        ).numpy()

    s = np.where(m, (1 - beta) * z(fs) + beta * z(t), -np.inf)
    return np.lexsort(
        (np.broadcast_to(np.arange(fs.shape[1]), fs.shape), -s), axis=-1
    )


def cascade(first, fused, u, f):
    """Fuse the most uncertain queries, keep the rest as is.

    Per-query values: fused for the round(f x n) queries with the
    highest uncertainty u (stable order on ties), first for the rest.
    """
    import numpy as np

    first = np.asarray(first, float)
    pick = np.zeros(len(first), bool)
    pick[
        np.argsort(-np.asarray(u, float), kind="stable")[
            : round(f * len(first))
        ]
    ] = True
    return np.where(pick, np.asarray(fused, float), first)


def uncertainty(fs):
    """Return label-free uncertainty signals per query.

    Label-free signals from [n, k] first-stage scores (rows descending),
    higher = less sure: margin = -(top-1 - top-10 score), entropy of
    softmax(fs / RR_ENTROPY_T) over the k.
    """
    import numpy as np

    x = fs / RR_ENTROPY_T
    p = np.exp(x - x.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return {
        "margin": -(fs[:, 0] - fs[:, 9]),
        "entropy": -(p * np.log(np.clip(p, 1e-300, None))).sum(1),
    }


def rerank_dev():
    """Evaluate first stage plus teacher on dev and LOO.

    First stage + teacher on dev and LOO (the teacher at query time,
    allowed by the owner): hybrid and hybrid_memory first stages (alpha
    per dataset on select), rerank of the hybrid top-50 by each teacher,
    z-score fusion of first stage and teacher (beta per dataset on
    select), cascades by label-free uncertainty, latency from recorded
    and CPU-measured throughputs. Teacher scores come from the sqlite
    caches only (strict reads); RR_RULE decides.

    The rule is saved to disk before any result. Teacher reads are
    strict and raise past MISSING_MAX. The LOO sets serve evaluation
    only. The cached lists: train = prepare's rows, dev = prepare's dev
    judge pool (its strict dev reads, all candidates). A map gives each
    first stage its fuse arm suffix.

    Sections, in order: first stages (alpha on select by the dev sweep,
    first wins ties; top-50 lists on dev and LOO, stored as
    [split][first][name] = (qids, ids, scores)); teacher matrices over
    each first stage's top-50 and the fusion curves, stored as
    [split][arm][name] = {qid: nDCG@10}, [arm][beta][split][name] and
    [split][first][name] = {signal: per-query array}; beta picks (first
    wins ties, and the report->select direction picks beta on report),
    arms and stats; cascades; latency (the recorded GPU throughputs,
    then the CPU measured here after a warm-up that is not timed). curve
    is set to None, not deleted, because closures above refer to it; for
    the same reason the large objects are set to None, not deleted, to
    free RAM for the CPU teachers.
    """
    cap_vram()
    import gc
    from statistics import mean

    import numpy as np
    import torch

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import fit_free, memory, prepare, student
    from moe_lora.index import ALPHAS, DENSE_BATCH, DENSE_QUERY_PROMPT, bm25
    from moe_lora.teacher import (
        CANDIDATES,
        ENSEMBLE,
        MISSING_MAX,
        TEACHERS,
        teacher_run,
    )

    path = "runs/rerank_dev.json"
    tnames = dict(zip(["gte", "granite"], ENSEMBLE))
    teachers = [*tnames, "ensemble"]
    firsts = {
        "hybrid": "",
        "hybrid_memory": "_memory",
    }
    fuse_arms = {
        f"fuse_{t}{sfx}": (first, t)
        for first, sfx in firsts.items()
        for t in teachers
    }
    arms = [
        "hybrid",
        "hybrid_memory",
        *(f"rerank_{t}" for t in teachers),
        *fuse_arms,
    ]
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": RR_BREAKS,
        "teachers": ENSEMBLE,
        "arms": arms,
        "settings": {
            "rule": RR_RULE,
            "breaks_premise": RR_BREAKS,
            "rule_candidates": f"every arm in `arms` ({', '.join(arms)}); "
            "cascades are "
            "curves, not arms",
            "setup": "as memory_lab: prepare on the train questions of the "
            "three datasets (teacher scores read strictly "
            "from the cache), base = student(0), free vectors "
            "experts.fit_free defaults, pooled log keys = base "
            "train "
            "embeddings, residual = free - base",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha), alpha "
            "per dataset = best mean nDCG@10 on the select "
            "half over index.ALPHAS, first wins ties (memory_lab "
            "hybrid_alpha row a); LOO at the same alpha (row b)",
            "hybrid_memory": "the same with the pooled memory on the query (k "
            f"{RR_MEMORY['k']}, lambda {RR_MEMORY['lam']}, "
            f"T {RR_MEMORY['temp']}; LOO: own log row masked) and "
            "its own select alpha",
            "candidates": f"the first stage's top-{CANDIDATES}; teacher "
            "scores "
            "exist only for the cached pairs (the base "
            "hybrid top-50 at the runs/teacher_dev.json alpha); a "
            "first-stage candidate without a cached pair is dropped "
            "from the reranking and kept below the reranked ones in "
            "first-stage order (counted in `dropped`)",
            "ensemble": "per query mean of the z-scores (over the cached "
            "candidates of that list) of gte and granite",
            "rerank": "rerank_<t>: the hybrid top-50 ordered by the teacher "
            "score, ties by hybrid score (= fuse beta 1)",
            "fuse": "fuse_<t>[_memory]: (1 - beta) z(first stage) + beta "
            "z(teacher), z per query over the cached "
            "candidates (teacher.znorm), ties by first-stage order; "
            f"beta in {RR_BETAS} per dataset on select (first "
            "wins ties); the report->select direction re-picks beta "
            "on report (alpha stays select-picked)",
            "cascade": "for each fuse arm at its select beta: the fusion "
            "applied to the round(f x n) most uncertain "
            "queries of each dataset's evaluated set (select half, "
            f"report half or LOO), f in {RR_FRACTIONS}, the rest "
            "keep "
            "the first stage; signals (higher = less sure): margin "
            "= -(top-1 - top-10 first-stage score), entropy of "
            f"softmax(first-stage top-50 / {RR_ENTROPY_T}), and for "
            "the memory first stage nn_cos = -(cosine of the "
            "nearest log key, LOO: own row masked); f_for_share: "
            "smallest f whose macro gain over f 0 reaches the share "
            "of the f 1 gain (None if the f 1 gain <= 0); a random "
            "order would need f = share in expectation",
            "stats": "every arm vs hybrid: dev two_way (delta, paired "
            "sign-flip p, macro weighted 1 / (3 x n)); LOO "
            "paired_stats (gain x100, 95% normal CI, sign-flip p); "
            "per-query values of every arm stored",
            "latency": "seconds per query at top-50 = 50 / recorded pairs per "
            "second (teacher forward passes only, "
            "batched; first stage excluded); ensemble = gte + "
            "granite; cascade cost = f x that",
            "cpu": f"{RR_CPU_PAIRS} cached-text dev pairs per dataset "
            "(first dev questions' candidate lists in order), "
            f"CrossEncoder on CPU, fp32, batch {RR_CPU_BATCH}, one "
            "untimed warm-up batch, time.time() wall seconds, "
            "model loading excluded; other processes share the CPU",
            "loo": "every train question as a query, its own log row "
            "masked; train qrels for evaluation only",
            "train qrels": "evaluation of LOO only; the log, residuals, "
            "alphas, "
            "betas, signals and the pick never read them",
            "test": "never read (check_leakage only compares query ids and "
            "texts across splits)",
            "paid_calls": "none",
        },
        "queries_train": {},
        "halves": {},
        "missing_pairs": {},
        "seconds": {},
        "losses": {},
        "checks": {},
    }
    _save(out, path)

    sets, halves, corpus, train_qrels, teach, cpu_pairs = (
        {},
        {},
        {},
        {},
        {},
        {},
    )
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = s = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        halves[name] = dev_halves(name, s["dev_qids"])
        corpus[name] = d["docs"]
        train_qrels[name] = {q: d["qrels"]["train"][q] for q in s["qids"]}
        cands = {
            q: [s["doc_ids"][j] for j in s["idx"][i][s["mask"][i]].tolist()]
            for i, q in enumerate(s["qids"])
        }
        cands |= {q: list(r) for q, r in s["judge_qrels"]["ensemble"].items()}
        teach[name] = {
            t: teacher_run(
                m,
                d,
                {q: dict.fromkeys(c) for q, c in cands.items()},
                f"{name}-train",
            )[0]
            for t, m in tnames.items()
        }
        n_pairs = sum(map(len, cands.values()))
        got = {t: sum(map(len, r.values())) for t, r in teach[name].items()}
        if any(g != n_pairs for g in got.values()):
            raise RuntimeError(
                f"{name}: teacher cache lost pairs on re-read {got} "
                f"of {n_pairs}"
            )
        miss = s["missing_pairs"]
        out["missing_pairs"][name] = {
            **miss,
            "share_train": miss["train"]
            / (CANDIDATES * len(d["qrels"]["train"])),
            "share_dev": miss["dev"] / (CANDIDATES * len(s["dev_qids"])),
            "max": MISSING_MAX,
        }
        text = dict(zip(d["doc_ids"], d["docs"]))
        pairs = [(q, doc) for q in s["dev_qids"] for doc in cands[q]][
            :RR_CPU_PAIRS
        ]
        cpu_pairs[name] = (
            [(d["queries"][q], text[doc]) for q, doc in pairs],
            {t: [teach[name][t][q][doc] for q, doc in pairs] for t in tnames},
        )
        out["queries_train"][name], out["halves"][name] = (
            len(s["texts"]),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(name, "ready", out["missing_pairs"][name], flush=True)
    del d, text, cands
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as normalized embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {n: (enc(s["dev_texts"]), enc(s["texts"])) for n, s in sets.items()}
    model = None
    free = {}
    for n, s in sets.items():
        free[n], out["losses"][n] = fit_free(base[n][1], s)
    keys = torch.from_numpy(np.concatenate([base[n][1] for n in DATASETS]))
    res = torch.from_numpy(
        np.concatenate([free[n] - base[n][1] for n in DATASETS])
    )
    del free
    n_keys = len(keys)
    offset = dict(
        zip(
            DATASETS,
            np.cumsum(
                [0] + [len(sets[n]["texts"]) for n in DATASETS]
            ).tolist(),
        )
    )
    out["seconds"]["base_and_free"] = time.time() - t0

    def mem(q, rows=None, chunk=1000):
        """Return memory embeddings and nearest-key cosines.

        Return memory embeddings (numpy) and the nearest-key cosine;
        rows are the own log rows (LOO).
        """
        e, nn = [], []
        for a in range(0, len(q), chunk):
            qq, mask = (
                q[a : a + chunk],
                None
                if rows is None
                else loo_mask(rows[a : a + chunk], n_keys),
            )
            e.append(
                memory(
                    qq,
                    qq,
                    keys,
                    res,
                    RR_MEMORY["k"],
                    RR_MEMORY["lam"],
                    temp=RR_MEMORY["temp"],
                    mask=mask,
                )
            )
            nn.append(knn_stats(qq, keys, 1, mask=mask)[0])
        return torch.cat(e).numpy(), np.concatenate(nn)

    sel = {n: halves[n]["select"] for n in DATASETS}
    rep = {n: halves[n]["report"] for n in DATASETS}
    all_train = {n: s["qids"] for n, s in sets.items()}

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    t0 = time.time()
    stages = {sp: {first: {} for first in firsts} for sp in ["dev", "loo"]}
    nn_cos, alpha, sweep_check = (
        {"dev": {}, "loo": {}},
        {first: {} for first in firsts},
        {},
    )
    for n, s in sets.items():
        dm, nn_cos["dev"][n] = mem(torch.from_numpy(base[n][0]))
        for first, dmat in [("hybrid", base[n][0]), ("hybrid_memory", dm)]:
            sw = sweep(dmat, s["dev_bm25"], s["dev_qids"], s, s["dev_qrels"])
            a = alpha[first][n] = max(
                ALPHAS, key=lambda x: m100(sw[x], sel[n])
            )
            stages["dev"][first][n] = (
                s["dev_qids"],
                *first_stage_top(dmat, s["dev_bm25"], s, a, CANDIDATES),
            )
            sweep_check[(first, n)] = sw[a]
        bm = bm25(corpus.pop(n), s["texts"])
        q = torch.from_numpy(base[n][1])
        dm, nn_cos["loo"][n] = mem(
            q, torch.arange(offset[n], offset[n] + len(q))
        )
        for first, dmat in [("hybrid", base[n][1]), ("hybrid_memory", dm)]:
            stages["loo"][first][n] = (
                s["qids"],
                *first_stage_top(dmat, bm, s, alpha[first][n], CANDIDATES),
            )
        del bm, dm
        print(n, "first stages", f"{time.time() - t0:.0f} s", flush=True)
    out["alpha"] = alpha
    with open("runs/memory_lab_ensemble.json") as f:
        lab_alpha = json.load(f)["hybrid_alpha"]["a_select_alpha_report"][
            "alpha"
        ]
    out["checks"]["alpha_vs_memory_lab_row_a"] = {
        "memory_lab": lab_alpha,
        "same": lab_alpha
        == {"base": alpha["hybrid"], "memory": alpha["hybrid_memory"]},
    }
    out["seconds"]["first_stages"] = time.time() - t0
    peak_memory()

    t0 = time.time()
    tsplits = {
        "dev": lambda n: sets[n]["dev_qrels"],
        "loo": lambda n: train_qrels[n],
    }

    def ndcg_of(qids, ids, qrels, order=None, fs=None):
        """Return per-query nDCG@10 of an order.

        order is a column order per row (fs None) or the first-stage
        scores.
        """
        run = (
            {q: dict(zip(i, map(float, r))) for q, i, r in zip(qids, ids, fs)}
            if order is None
            else {
                q: {i[j]: float(len(o) - p) for p, j in enumerate(o)}
                for q, i, o in zip(qids, ids, order)
            }
        )
        return ndcg10({q: qrels[q] for q in qids}, run)[1]

    pq = {sp: {a: {} for a in arms} for sp in ["dev", "loo"]}
    curve = {
        a: {b: {sp: {} for sp in ["dev", "loo"]} for b in RR_BETAS}
        for a in fuse_arms
    }
    signals = {sp: {first: {} for first in firsts} for sp in ["dev", "loo"]}
    out["dropped"] = {
        sp: {first: {} for first in firsts} for sp in ["dev", "loo"]
    }
    for sp, qr in tsplits.items():
        for first in firsts:
            for n in DATASETS:
                qids, ids, fs = stages[sp][first][n]
                tmat = {
                    t: np.array(
                        [
                            [teach[n][t][q].get(doc, np.nan) for doc in i]
                            for q, i in zip(qids, ids)
                        ]
                    )
                    for t in tnames
                }
                m = ~np.isnan(tmat["gte"]) & ~np.isnan(tmat["granite"])

                def zt(x):
                    """Return row z-scores of x over the cached entries m."""
                    return zrows(
                        torch.from_numpy(np.where(m, x, 0.0)),
                        torch.from_numpy(m),
                    ).numpy()

                tmat = {t: np.where(m, v, np.nan) for t, v in tmat.items()}
                tmat["ensemble"] = np.where(
                    m, (zt(tmat["gte"]) + zt(tmat["granite"])) / 2, np.nan
                )
                out["dropped"][sp][first][n] = {
                    "pairs": int((~m).sum()),
                    "of": int(m.size),
                    "queries_with_drop": int((~m).any(1).sum()),
                    "top10_positions_uncached": int((~m[:, :10]).sum()),
                    "queries": len(qids),
                    "qids_top10_uncached": [
                        q for q, r in zip(qids, m) if (~r[:10]).any()
                    ],
                }
                pq[sp][first][n] = ndcg_of(qids, ids, qr(n), fs=fs)
                signals[sp][first][n] = {
                    **uncertainty(fs),
                    **(
                        {"nn_cos": -nn_cos[sp][n]}
                        if first == "hybrid_memory"
                        else {}
                    ),
                }
                for t in teachers:
                    if first == "hybrid":
                        pq[sp][f"rerank_{t}"][n] = ndcg_of(
                            qids, ids, qr(n), fuse_order(fs, tmat[t], 1.0)
                        )
                    for b in RR_BETAS:
                        curve[f"fuse_{t}{firsts[first]}"][b][sp][n] = ndcg_of(
                            qids, ids, qr(n), fuse_order(fs, tmat[t], b)
                        )
            print(sp, first, "fused", f"{time.time() - t0:.0f} s", flush=True)
    del teach
    out["checks"]["dev_first_stage_top50_vs_sweep_max_abs_diff"] = {
        f"{first} {n}": max(abs(pq["dev"][first][n][x] - v[x]) for x in v)
        for (first, n), v in sweep_check.items()
    }
    out["checks"]["beta0_vs_first_stage_max_abs_diff"] = {
        f"{sp} {first}": max(
            abs(
                curve[f"fuse_gte{firsts[first]}"][0.0][sp][n][x]
                - pq[sp][first][n][x]
            )
            for n in DATASETS
            for x in pq[sp][first][n]
        )
        for sp in tsplits
        for first in firsts
    }
    out["seconds"]["fusion"] = time.time() - t0

    beta = {
        a: {
            h: {
                n: max(
                    RR_BETAS, key=lambda b: m100(curve[a][b]["dev"][n], ids[n])
                )
                for n in DATASETS
            }
            for h, ids in [("select", sel), ("report", rep)]
        }
        for a in fuse_arms
    }
    out["beta"] = beta
    dev_rep = {}
    for a in fuse_arms:
        for sp in tsplits:
            pq[sp][a] = {
                n: curve[a][beta[a]["select"][n]][sp][n] for n in DATASETS
            }
        dev_rep[a] = {
            n: curve[a][beta[a]["report"][n]]["dev"][n] for n in DATASETS
        }

    def macro(p, ids):
        """Return 100 x the mean per dataset and macro."""
        return {
            **{n: m100(p[n], ids[n]) for n in DATASETS},
            "macro": mean(m100(p[n], ids[n]) for n in DATASETS),
        }

    out["beta_curves"] = {
        a: {
            str(b): {
                "select": macro(curve[a][b]["dev"], sel),
                "report": macro(curve[a][b]["dev"], rep),
                "loo": macro(curve[a][b]["loo"], all_train),
            }
            for b in RR_BETAS
        }
        for a in fuse_arms
    }
    curve = None
    ref = pq["dev"]["hybrid"]
    out["two_way"] = {
        a: {
            "select->report": two_way({a: pq["dev"][a]}, halves, ref=ref)[
                "select->report"
            ],
            "report->select": two_way(
                {a: dev_rep.get(a, pq["dev"][a])}, halves, ref=ref
            )["report->select"],
        }
        for a in arms
        if a != "hybrid"
    }
    out["loo"] = {
        a: paired_stats(pq["loo"][a], pq["loo"]["hybrid"], all_train)
        for a in arms
        if a != "hybrid"
    }
    out["loo_means"] = {a: macro(pq["loo"][a], all_train) for a in arms}
    tw = two_way({a: pq["dev"][a] for a in arms}, halves, ref=ref)
    pick = tw["select->report"]["pick"]
    out["rule_two_way"] = tw
    gain, p = (
        tw["select->report"]["delta"]["macro"],
        tw["select->report"]["p"]["macro"],
    )
    loo = out["loo"].get(pick)
    ci = loo["macro"]["ci95"] if loo else [0.0, 0.0]
    out["decision"] = {
        "pick": pick,
        "report_gain_macro": gain,
        "report_p_macro": p,
        "loo_gain_macro": loo["macro"]["gain"] if loo else 0.0,
        "loo_ci95": ci,
        "gain_ge_0.5": gain >= 0.5,
        "p_lt_0.05": p < 0.05,
        "loo_ci_above_0": ci[0] > 0,
        "candidate_for_test": bool(gain >= 0.5 and p < 0.05 and ci[0] > 0),
    }
    _save(out, path)

    t0 = time.time()
    on = {
        "select": ("dev", sel),
        "report": ("dev", rep),
        "loo": ("loo", all_train),
    }
    out["cascade"] = {}
    for a, (first, _) in fuse_arms.items():
        out["cascade"][a] = {}
        for sig in signals["dev"][first]["nfcorpus"]:
            cur = {}
            for f in RR_FRACTIONS:
                cur[str(f)] = {}
                for h, (sp, ids) in on.items():
                    by = {}
                    for n in DATASETS:
                        pos = {
                            x: i for i, x in enumerate(stages[sp][first][n][0])
                        }
                        u = signals[sp][first][n][sig][
                            [pos[x] for x in ids[n]]
                        ]
                        by[n] = (
                            100
                            * cascade(
                                [pq[sp][first][n][x] for x in ids[n]],
                                [pq[sp][a][n][x] for x in ids[n]],
                                u,
                                f,
                            ).mean()
                        )
                    cur[str(f)][h] = {**by, "macro": mean(by.values())}
            reach = {}
            for h in on:

                def g(f):
                    """Return the macro gain of beta f over beta 0."""
                    return cur[str(f)][h]["macro"] - cur["0.0"][h]["macro"]

                reach[h] = {
                    str(x): next(
                        (f for f in RR_FRACTIONS if g(f) >= x * g(1.0)), None
                    )
                    if g(1.0) > 0
                    else None
                    for x in RR_SHARES
                }
            out["cascade"][a][sig] = {"curve": cur, "f_for_share": reach}
    out["seconds"]["cascade"] = time.time() - t0

    def rnd(p):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            n: {x: round(float(v), 6) for x, v in by.items()}
            for n, by in p.items()
        }

    out["per_query"] = {
        "dev": {a: rnd(v) for a, v in pq["dev"].items()},
        "loo": {a: rnd(v) for a, v in pq["loo"].items()},
        "dev_beta_on_report": {a: rnd(v) for a, v in dev_rep.items()},
    }
    out["per_query_signals"] = {
        sp: {
            first: {
                n: {
                    sig: dict(
                        zip(
                            stages[sp][first][n][0],
                            map(lambda v: round(float(v), 6), arr),
                        )
                    )
                    for sig, arr in by.items()
                }
                for n, by in fs.items()
            }
            for first, fs in v.items()
        }
        for sp, v in signals.items()
    }
    _save(out, path)

    sets = base = keys = res = stages = signals = pq = dev_rep = None
    gc.collect()
    with open("runs/teacher_dev.json") as f:
        tdev = json.load(f)["teachers"]
    lab = {}
    for t, m in tnames.items():
        with open(f"runs/label_train_{t}.json") as f:
            lab[t] = json.load(f)["teachers"][m]["pairs_per_second"]
    rates = {
        "GTX 1650": {
            t: tdev[m]["pairs_per_second"] for t, m in tnames.items()
        },
        "T4": {"granite": lab["granite"], "gte": {"fiqa": lab["gte"]["fiqa"]}},
    }
    sources = {
        "GTX 1650": "runs/teacher_dev.json teachers[<model>].pairs_per_second "
        "(dev labelling, batch 16, fp32)",
        "T4": "runs/label_train_granite.json "
        "teachers[granite].pairs_per_second (all T4, research log "
        "D10; SciFact 200 of "
        "35,250 pairs of unrecorded origin, 7.8); "
        "runs/label_train_gte.json "
        "teachers[gte].pairs_per_second['fiqa'] only "
        "(268,835 of 274,979 pairs on the T4, 7.8); its NFCorpus "
        "and SciFact rows are GTX 1650 rows, left out",
    }

    from sentence_transformers import CrossEncoder

    t0 = time.time()
    out["cpu_throughput"] = {
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": DEVICE,
        "teachers": {},
    }
    rates["CPU"] = {}
    for t, m in tnames.items():
        cfg = TEACHERS[m]
        ce = CrossEncoder(
            m,
            revision=cfg["revision"],
            device="cpu",
            max_length=cfg["max_length"],
            model_kwargs={"dtype": torch.float32},
        )
        kw = {
            "batch_size": RR_CPU_BATCH,
            "activation_fn": torch.nn.Identity(),
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        ce.predict(cpu_pairs["scifact"][0][:RR_CPU_BATCH], **kw)
        r = out["cpu_throughput"]["teachers"][t] = {}
        for n, (pairs, cached) in cpu_pairs.items():
            t1 = time.time()
            v = ce.predict(pairs, **kw).astype(np.float64)
            sec = time.time() - t1
            r[n] = {
                "pairs": len(pairs),
                "seconds": sec,
                "pairs_per_second": len(pairs) / sec,
                "max_abs_diff_vs_cache": float(
                    np.abs(v - np.array(cached[t])).max()
                ),
            }
        rates["CPU"][t] = {n: x["pairs_per_second"] for n, x in r.items()}
        print(t, "cpu", r, flush=True)
        del ce
        gc.collect()
    out["seconds"]["cpu_throughput"] = time.time() - t0
    spq = {
        dev: {
            t: {n: CANDIDATES / v for n, v in by.items() if v}
            for t, by in r.items()
        }
        for dev, r in rates.items()
    }
    for by in spq.values():
        by["ensemble"] = {
            n: by["gte"][n] + by["granite"][n]
            for n in DATASETS
            if n in by["gte"] and n in by["granite"]
        }
    out["latency"] = {
        "pairs_per_second": rates,
        "sources": sources,
        "seconds_per_query_top50": spq,
        "cascade_seconds_per_query": {
            dev: {
                t: {
                    n: {str(f): f * v for f in RR_FRACTIONS}
                    for n, v in by.items()
                }
                for t, by in r.items()
            }
            for dev, r in spq.items()
        },
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    def pr(r):
        """Round gain, CI and p of a paired_stats result for printing."""
        return (
            round(r["gain"], 3),
            [round(x, 3) for x in r["ci95"]],
            round(r["p"], 4),
        )

    print(f"{'arm':<24}{'report delta':>14}{'p':>8}{'LOO gain, CI, p':>40}")
    for a in arms[1:]:
        r = out["two_way"][a]["select->report"]
        print(
            f"{a:<24}{r['delta']['macro']:>14.3f}{r['p']['macro']:>8.4f} "
            f"  {pr(out['loo'][a]['macro'])}"
        )
    print(
        "alpha",
        alpha,
        "| beta select",
        {a: v["select"] for a, v in beta.items()},
    )
    print(
        "dropped",
        {
            sp: {
                first: {n: x["pairs"] for n, x in v.items()}
                for first, v in by.items()
            }
            for sp, by in out["dropped"].items()
        },
    )
    print("checks", out["checks"])
    for a, by in out["cascade"].items():
        print("cascade", a, {sig: v["f_for_share"] for sig, v in by.items()})
    print(
        "seconds/query top-50",
        {
            dev: {
                t: {n: round(v, 2) for n, v in by.items()}
                for t, by in r.items()
            }
            for dev, r in spq.items()
        },
    )
    print("decision", out["decision"])
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


LQ_KS = (1, 3, 5)
LC_FRACS = (0.01, 0.1, 1.0)
LC_SUBSET_SEED = 0
LC_GRID = [{"lr": lr} for lr in (1e-5, 3e-5)]
LC_EPOCHS = 2
LC_MIN_STEPS = 200
LC_HARD_NEG = 7
LC_SEEDS = {1.0: K1_SEEDS[:2], 0.1: K1_SEEDS[:1], 0.01: K1_SEEDS[:1]}
LC_TUNE_LR_SMALL = False
LC_CUTS = {
    "epochs": "max 2 instead of 3: epoch 3 untested",
    "seeds": "2 at p = 1.0 instead of 3, 1 at p = 0.1 and 0.01 instead of 2: "
    "no seed std below p = 1.0, a 2-seed one at p = 1.0",
    "lr_small_fractions": "p = 0.1 and 0.01 train at the p = 1.0 pick's lr "
    "instead of the "
    "lr grid (epochs still picked per fraction)",
    "budget": "the full design is ~4.6-5.4 T4 hours, the cut ~2.4-2.8, "
    "against <= 2.75 h of the 3 h kaggle_run BUDGET_S: "
    "runs/both_towers.json "
    "T4 rates x the step-cost ratio measured on the GTX 1650 (3.95, "
    "fp32) / an UNMEASURED T4 fp16 speedup of 2.5-3x",
}
LC_VRAM_GB = 12


def label_metrics(order, qrels, ks=LQ_KS):
    """Score a labeller's ranking of candidate lists.

    A labeller's ranking of candidate lists against qrels. order {qid:
    [doc ids, best first]}. Over the questions with a relevant document
    (grade > 0; the others are counted, not scored): nDCG@10
    (pytrec_eval on rank scores, so ties never reorder), per k precision
    and recall of "top-k = positive" (recall over all the question's
    relevant documents, in the list or not), top1_relevant (= p@1) and
    pool_recall (share of the relevant documents inside the list). Means
    x100; also the per-query nDCG@10.
    """
    from statistics import mean

    rel = {
        q: {doc for doc, g in qrels.get(q, {}).items() if g > 0} for q in order
    }
    qs = [q for q in order if rel[q]]
    _, nd = ndcg10(
        {q: qrels[q] for q in qs},
        {
            q: {
                doc: float(len(order[q]) - i) for i, doc in enumerate(order[q])
            }
            for q in qs
        },
    )
    out = {
        "queries": len(qs),
        "no_relevant": len(order) - len(qs),
        "ndcg10": 100 * mean(nd.values()),
    }
    for k in ks:
        hit = {q: len(set(order[q][:k]) & rel[q]) for q in qs}
        out[f"p@{k}"] = 100 * mean(hit[q] / k for q in qs)
        out[f"r@{k}"] = 100 * mean(hit[q] / len(rel[q]) for q in qs)
    out["top1_relevant"] = 100 * mean(order[q][0] in rel[q] for q in qs)
    out["pool_recall"] = 100 * mean(
        len(set(order[q]) & rel[q]) / len(rel[q]) for q in qs
    )
    return out, nd


def label_quality():
    """Measure how good the teachers are as labellers (L1).

    L1: how good are the teachers as labellers? Train and dev questions
    of the three datasets, their hybrid top-50 (teacher.candidates, the
    cached lists) scored by gte, granite and the ensemble (cache reads
    only): label_metrics of each teacher ordering, of the first-stage
    order and of the oracle order, against the qrels of the split;
    Kendall tau-b between gte and granite per question. Pure
    measurement: no training, no selection. Train qrels for evaluation
    only.

    Only the cached candidate lists are used: other lists would not be
    in the cache.
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    from scipy.stats import kendalltau

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.experts import scored_only
    from moe_lora.teacher import (
        ENSEMBLE,
        candidates,
        ensemble,
        oracle,
        teacher_run,
    )

    path = "runs/label_quality.json"
    breaks = "reads train qrels for evaluation only"
    tnames = dict(zip(["gte", "granite"], ENSEMBLE))
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": breaks,
        "teachers": ENSEMBLE,
        "settings": {
            "breaks_premise": breaks,
            "candidates": "teacher.candidates: hybrid top-50 at the "
            "teacher-dev "
            "alpha, train and dev "
            "questions in one pass (the lists the teachers scored); "
            "pairs missing from either teacher's cache dropped "
            "(experts.scored_only, strict reads, counted in missing_pairs)",
            "orderings": "first_stage: fusion score order; gte / granite: raw "
            "score, ties by fusion order; ensemble: mean of "
            "the per-question z-scores (teacher.ensemble); oracle: "
            "qrels grade (the list's ceiling)",
            "metrics": f"label_metrics, k in {list(LQ_KS)}, against the "
            "split's "
            "qrels, grade > 0 = relevant; questions without "
            "a relevant document left out (no_relevant)",
            "agreement": "per question Kendall tau-b (scipy) between the raw "
            "gte "
            "and granite scores over its list; NaN "
            "(a constant list) counted and left out of the distribution",
            "teacher_dev_match": "the dev rows match runs/teacher_dev.json "
            "except "
            "NFCorpus, off by 0.02-0.05: duplicate "
            "documents tie, broken here by fusion order (rank "
            "scores) and there by doc id inside pytrec_eval",
            "test": "never read (check_leakage, candidates refuses test ids)",
            "paid_calls": "none",
        },
        "metrics": {},
        "macro": {},
        "agreement": {},
        "missing_pairs": {},
        "per_query_ndcg10": {},
        "seconds": {},
    }

    def dist(v):
        """Return the mean and quantiles of v."""
        return {
            "mean": float(np.mean(v)),
            **{
                f"q{round(100 * p)}": float(np.quantile(v, p))
                for p in (0.1, 0.25, 0.5, 0.75, 0.9)
            },
        }

    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        splits = {
            "train": (list(d["qrels"]["train"]), f"{name}-train"),
            "dev": (list(d["qrels"]["dev"]), name),
        }
        alpha, cands = candidates(
            d,
            name,
            list(
                dict.fromkeys([q for qids, _ in splits.values() for q in qids])
            ),
        )
        with open("runs/teacher_dev.json") as f:
            if alpha != json.load(f)["alpha"][name]:
                raise ValueError(
                    "fusion weight differs from the teacher-dev run"
                )
        for sp, (qids, tag) in splits.items():
            c, runs, miss = scored_only(
                {q: cands[q] for q in qids},
                [
                    teacher_run(m, d, {q: cands[q] for q in qids}, tag)[0]
                    for m in ENSEMBLE
                ],
            )
            c = {q: v for q, v in c.items() if v}
            runs = dict(zip(tnames, runs)) | {
                "ensemble": ensemble(runs),
                "oracle": oracle(c, d["qrels"][sp]),
            }
            orders = {"first_stage": {q: list(v) for q, v in c.items()}}
            orders |= {
                t: {
                    q: sorted(v, key=lambda doc, r=r[q]: -r[doc])
                    for q, v in c.items()
                }
                for t, r in runs.items()
            }
            out["missing_pairs"].setdefault(sp, {})[name] = {
                "pairs": miss,
                "of": sum(len(cands[q]) for q in qids),
            }
            res = {
                t: label_metrics(o, d["qrels"][sp]) for t, o in orders.items()
            }
            out["metrics"].setdefault(sp, {})[name] = {
                t: r[0] for t, r in res.items()
            }
            out["per_query_ndcg10"].setdefault(sp, {})[name] = {
                t: {q: round(v, 4) for q, v in r[1].items()}
                for t, r in res.items()
            }
            g, r = runs["gte"], runs["granite"]
            tau = np.array(
                [
                    kendalltau(
                        [g[q][doc] for doc in v], [r[q][doc] for doc in v]
                    ).statistic
                    for q, v in c.items()
                ]
            )
            out["agreement"].setdefault(sp, {})[name] = {
                "kendall_tau_gte_granite": dist(tau[~np.isnan(tau)]),
                "nan": int(np.isnan(tau).sum()),
            }
            print(
                name,
                sp,
                {
                    t: round(m["ndcg10"], 2)
                    for t, m in out["metrics"][sp][name].items()
                },
                flush=True,
            )
        out["seconds"][name] = time.time() - t0
        _save(out, path)
        del d, cands
    keys = [
        "ndcg10",
        *(f"{m}@{k}" for k in LQ_KS for m in "pr"),
        "top1_relevant",
        "pool_recall",
    ]
    out["macro"] = {
        sp: {
            t: {k: mean(by[n][t][k] for n in DATASETS) for k in keys}
            for t in by[DATASETS[0]]
        }
        for sp, by in out["metrics"].items()
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    for sp, by in out["macro"].items():
        print(
            sp,
            "macro",
            {
                t: {
                    k: round(v, 1)
                    for k, v in m.items()
                    if k in ("ndcg10", "p@1", "r@5")
                }
                for t, m in by.items()
            },
        )
    print(
        f"peak RAM {out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def nested_subsets(qids, fracs, seed):
    """Return nested random subsets of qids per fraction.

    {p: the first max(1, round(p x n)) of one fixed random order of the
    sorted qids}: nested across fractions (a smaller p is a prefix of a
    larger one) and deterministic in seed.
    """
    import numpy as np

    order = [
        str(q) for q in np.random.default_rng(seed).permutation(sorted(qids))
    ]
    return {p: order[: max(1, round(p * len(order)))] for p in fracs}


def lc_negatives(cands, rel):
    """Return the hard-negative pool of one question.

    Hard-negative pool of one question: its candidate documents that are
    not relevant to it.
    """
    return [doc for doc in cands if doc not in rel]


def lc_batch(b, s, k):
    """Return the columns of one label-curve step.

    Columns of one label-curve step for the question indices b of a set
    s (pos, neg, rel per question): one relevant document drawn per
    question (column r is question r's positive), then up to k of its
    hard negatives drawn without replacement; and the in-batch
    false-negative mask, True where a column is relevant to the row's
    question but is not its own positive.
    """
    import random

    cols = [random.choice(s["pos"][i]) for i in b] + [
        j
        for i in b
        for j in random.sample(s["neg"][i], min(k, len(s["neg"][i])))
    ]
    return cols, [
        [j in s["rel"][i] and c != r for c, j in enumerate(cols)]
        for r, i in enumerate(b)
    ]


def label_curve(smoke=False):
    """Measure the label-efficiency curve (L3).

    L3: label-efficiency curve of the supervised first stage. bge-small,
    both towers (shared weights, full fine-tune, re-indexed) as
    both_towers, with LC_HARD_NEG hard negatives per question from its
    hybrid top-50 plus in-batch, in-batch relevant columns masked, fp16
    autocast on CUDA; trained on nested fractions LC_FRACS of each
    dataset's train questions. Per fraction: lr grid at seed 0 with
    dense dev after every epoch, two_way pick, then LC_SEEDS at the pick
    with dense, hybrid (alpha on select) and hybrid top-50 + gte fusion
    (beta on select; dev pairs missing from the cache scored on the
    GPU). smoke: SMOKE_QUESTIONS // 8 per dataset, corpus cut to
    SMOKE_DOCS, one grid point, one epoch, one seed, teacher cache only
    (missing pairs left unscored).

    Under --smoke (CPU) no teacher runs on the GPU, so reads are
    cache-only and every missing pair stays unscored; the smoke question
    count is an eighth of SMOKE_QUESTIONS because 16 questions took 4.2
    GB RAM on CPU with 8 documents per question. td is teacher_run's
    view of d. Order: grid and first seed of every fraction (largest
    first), then the extra seeds, so a budget stop costs those.
    """
    cap_vram(gb=LC_VRAM_GB)
    import random
    from statistics import mean, stdev

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from sentence_transformers.util import batch_to_device

    import moe_lora.teacher as teacher
    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import BATCH, WARMUP, embed, student
    from moe_lora.index import (
        ALPHAS,
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        bm25,
        cache_path,
        search,
        to_run,
    )
    from moe_lora.teacher import CANDIDATES, ENSEMBLE, candidates, teacher_run

    amp = DEVICE == "cuda"
    grid, epochs = (LC_GRID[:1], 1) if smoke else (LC_GRID, LC_EPOCHS)
    min_steps = 3 if smoke else LC_MIN_STEPS
    seeds = {p: K1_SEEDS[:1] for p in LC_FRACS} if smoke else LC_SEEDS
    if smoke:
        teacher.MISSING_MAX = 1.0
    path = "cache/label_curve_smoke.json" if smoke else "runs/label_curve.json"
    breaks = "train qrels and re-indexing (allowed by D22)"
    start = t0 = time.time()
    out = _control_out(
        breaks,
        {
            "model": f"{DENSE_MODEL} full fine-tune (both towers, shared "
            "weights, no LoRA), gradient checkpointing, backbone "
            "dropout on, "
            f"fp16 autocast with a GradScaler on CUDA ({amp} here), "
            f"VRAM cap {LC_VRAM_GB} GB",
            "loss": f"InfoNCE at tau {BT_TAU}: each question against the "
            "batch's positives (one relevant document drawn per "
            "question) and "
            f"hard negatives (up to {LC_HARD_NEG} per question, "
            "drawn without replacement every step from the "
            "non-relevant documents of its "
            "hybrid top-50, teacher.candidates); a column relevant "
            "to the question other than its own positive is masked "
            "(lc_batch)",
            "fractions": f"p in {list(LC_FRACS)} of each dataset's train "
            "questions with a relevant document: nested_subsets "
            "(seed "
            f"{LC_SUBSET_SEED}, the 1% inside the 10% inside the 100%)",
            "epochs": f"up to {epochs}, dense dev after each; an epoch is "
            "`passes` reshuffled passes over the subset, passes = "
            "max(1, "
            f"ceil({min_steps} / ({epochs} x steps per pass))) so "
            f"the smallest p still trains >= {min_steps} steps",
            "optimizer": "AdamW, weight decay 0, linear warmup over "
            f"{WARMUP} of "
            f"the first epoch, then constant; batch {BATCH} "
            "questions of "
            f"one dataset; doc length {BT_DOC_LEN} in training, "
            f"{MAX_LENGTH} in evaluation",
            "grid": grid,
            "grid_small_fractions": "the same grid"
            if LC_TUNE_LR_SMALL or smoke
            else "the lr of the p = 1.0 pick only (run first); "
            "epochs still picked per fraction",
            "order": "fractions from the largest down; the JSON is saved "
            "after every grid point and seed",
            "seeds": {str(p): v for p, v in seeds.items()},
            "evaluation": "every dev evaluation re-encodes the corpus (fp16 "
            "autocast on CUDA, no cache written); base = the "
            "untrained model "
            "evaluated the same way in this run",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha), alpha "
            "per dataset and model = best mean on the select half "
            "over "
            "index.ALPHAS (first wins ties), used in both two_way "
            "directions (as rerank_dev)",
            "fuse_gte": f"the hybrid top-{CANDIDATES} reordered by (1 - beta) "
            "z(hybrid) + beta z(gte) (rerank_dev.fuse_order), beta "
            "in "
            f"{RR_BETAS} per dataset and model on select (first wins "
            "ties); report->select re-picks beta on report; dev "
            "pairs missing from "
            "the gte cache are scored on the GPU (dev only)",
            "reference": "this run's own base (untrained model, same "
            "pipeline) "
            "is the reference; runs/rerank_dev.json per_query dev "
            "fuse_gte "
            "and dev_beta_on_report fuse_gte are also compared when "
            "present, and "
            "checks.base_fuse_vs_rerank_dev_mean_abs_diff is a "
            "sanity "
            "check only: rerank_dev dropped uncached pairs (masked "
            "on both teachers) and used the fp32 cached index, this "
            "run scores them and "
            "encodes in fp16",
            "cuts": LC_CUTS,
            "test": "never read",
            "paid_calls": "none",
        },
    )
    out.update(
        smoke=smoke,
        fracs=list(LC_FRACS),
        dropped_no_relevant={},
        checks={},
        curve={},
        sizes={},
        teacher_pairs_scored=[],
    )
    data, ev, halves, td = {}, {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        pos = {doc: i for i, doc in enumerate(d["doc_ids"])}
        qrels = d["qrels"]["train"]
        rel = {
            q: {pos[doc] for doc, g in r.items() if g > 0 and doc in pos}
            for q, r in qrels.items()
        }
        qids = [q for q in qrels if rel[q]]
        out["dropped_no_relevant"][name] = len(qrels) - len(qids)
        qids = qids[: SMOKE_QUESTIONS // 8] if smoke else qids
        _, cands = candidates(d, name, qids)
        data[name] = {
            "qids": qids,
            "texts": [d["queries"][q] for q in qids],
            "rel": [rel[q] for q in qids],
            "pos": [sorted(rel[q]) for q in qids],
            "neg": [
                lc_negatives([pos[doc] for doc in cands[q]], rel[q])
                for q in qids
            ],
            "docs": d["docs"],
        }
        at = {q: i for i, q in enumerate(qids)}
        data[name]["subset"] = {
            p: sorted(at[q] for q in v)
            for p, v in nested_subsets(qids, LC_FRACS, LC_SUBSET_SEED).items()
        }
        dev = list(d["qrels"]["dev"])
        keep = list(range(len(d["docs"])))
        if smoke:
            dev_rel = {
                pos[doc]
                for q in dev
                for doc in d["qrels"]["dev"][q]
                if doc in pos
            }
            keep = sorted(
                sorted(dev_rel)[:SMOKE_DOCS]
                + [i for i in keep if i not in dev_rel][
                    : max(0, SMOKE_DOCS - len(dev_rel))
                ]
            )
        dev_texts = [d["queries"][q] for q in dev]
        ev[name] = {
            "docs": [d["docs"][i] for i in keep],
            "doc_ids": [d["doc_ids"][i] for i in keep],
            "dev_qids": dev,
            "dev_texts": dev_texts,
            "dev_qrels": d["qrels"]["dev"],
            "bm25": bm25([d["docs"][i] for i in keep], dev_texts),
            "cache": None
            if smoke
            else cache_path(
                DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy"
            ),
        }
        td[name] = {
            "queries": {q: d["queries"][q] for q in dev},
            "doc_ids": d["doc_ids"],
            "docs": d["docs"],
        }
        halves[name] = dev_halves(name, dev)
        out["queries_train"][name], out["halves"][name] = (
            len(qids),
            {h: len(q) for h, q in halves[name].items()},
        )
        out["sizes"][name] = {
            str(p): len(v) for p, v in data[name]["subset"].items()
        }
        print(
            name,
            "ready",
            len(qids),
            "train questions,",
            len(keep),
            "documents",
            out["sizes"][name],
            flush=True,
        )
    del d, cands
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0
    sel = {n: halves[n]["select"] for n in DATASETS}
    rep = {n: halves[n]["report"] for n in DATASETS}

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    sec = out["seconds"]
    sec.update(fit_epochs=[], encode=[], full_eval=[])

    def make(seed):
        """Build a full fine-tune student with gradient checkpointing."""
        model = student(seed, lora=None)
        model[0].auto_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        return model

    def fit(model, cfg, n_epochs, p, passes):
        """Train model on fraction p; yield epoch losses."""
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=0.0
        )
        scaler = torch.amp.GradScaler(DEVICE, enabled=amp)
        warm = max(
            1,
            math.ceil(
                WARMUP
                * passes
                * sum(
                    math.ceil(len(s["subset"][p]) / BATCH)
                    for s in data.values()
                )
            ),
        )
        step = 0
        for epoch in range(1, n_epochs + 1):
            t = time.time()
            sub = {n: torch.tensor(s["subset"][p]) for n, s in data.items()}
            batches = [
                (n, ix[b].tolist())
                for _ in range(passes)
                for n, ix in sub.items()
                for b in torch.randperm(len(ix)).split(BATCH)
            ]
            random.shuffle(batches)
            model.train()
            total = 0.0
            for n, b in batches:
                step += 1
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * min(1.0, step / warm)
                s = data[n]
                cols, fn = lc_batch(b, s, LC_HARD_NEG)
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=amp):
                    q = embed(model, [s["texts"][i] for i in b])
                    model.max_seq_length = BT_DOC_LEN
                    dmat = model(
                        batch_to_device(
                            model.preprocess([s["docs"][j] for j in cols]),
                            DEVICE,
                        )
                    )["sentence_embedding"]
                    model.max_seq_length = MAX_LENGTH
                dmat = functional.normalize(dmat.float(), dim=-1)
                logits = (q.float() @ dmat.T / BT_TAU).masked_fill(
                    torch.tensor(fn, device=DEVICE), float("-inf")
                )
                loss = functional.cross_entropy(
                    logits, torch.arange(len(b), device=DEVICE)
                )
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item()
            sec["fit_epochs"].append(
                {"p": p, "steps": len(batches), "seconds": time.time() - t}
            )
            yield epoch, total / len(batches)

    def encode(
        model,
    ):
        """Encode dev queries and documents per dataset.

        Return {name: (dev query embeddings, document embeddings)},
        numpy fp32.
        """
        model.eval()
        t, r = time.time(), {}
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=amp):
            for n, s in ev.items():
                kw = {
                    "batch_size": DENSE_BATCH,
                    "normalize_embeddings": True,
                    "convert_to_numpy": True,
                }
                r[n] = (
                    model.encode(
                        s["dev_texts"], prompt=DENSE_QUERY_PROMPT, **kw
                    ).astype(np.float32),
                    model.encode(s["docs"], **kw).astype(np.float32),
                )
        sec["encode"].append(time.time() - t)
        return r

    def dense_pq(enc):
        """Return dense dev per-query values per set."""
        return {
            n: ndcg10(
                s["dev_qrels"],
                to_run(
                    s["dev_qids"], s["doc_ids"], search(enc[n][0], enc[n][1])
                ),
            )[1]
            for n, s in ev.items()
        }

    def full_eval(model):
        """Return dense, hybrid and fuse_gte per-query values.

        dense, hybrid and fuse_gte per-query values of one model;
        fuse_rep: beta picked on report.

        The first evaluation is base: compare it with the fp32 cached
        index.
        """
        enc, t = encode(model), time.time()
        r = {
            k: {} for k in ["dense", "hybrid", "fuse_gte", "fuse_gte_rep"]
        } | {"alpha": {}, "beta": {}, "uncached_pairs": {}}
        for n, s in ev.items():
            q, docs = enc[n]
            idx = {"docs": docs, "doc_ids": s["doc_ids"]}
            sw = sweep(
                q, s["bm25"], s["dev_qids"], idx, s["dev_qrels"], dense=True
            )
            a = r["alpha"][n] = max(ALPHAS, key=lambda x: m100(sw[x], sel[n]))
            r["dense"][n], r["hybrid"][n] = sw["dense"], sw[a]
            ids, fs = first_stage_top(q, s["bm25"], idx, a, CANDIDATES)
            run, st = teacher_run(
                ENSEMBLE[0],
                td[n],
                {x: dict.fromkeys(i) for x, i in zip(s["dev_qids"], ids)},
                f"{n}-labelcurve",
                strict=smoke,
            )
            out["teacher_pairs_scored"].append(
                {
                    "dataset": n,
                    "new": st["new"],
                    "seconds_total_tag": st["seconds"],
                    "scored_total_tag": st["scored"],
                }
            )
            tmat = np.array(
                [
                    [run.get(x, {}).get(doc, np.nan) for doc in i]
                    for x, i in zip(s["dev_qids"], ids)
                ]
            )
            r["uncached_pairs"][n] = int(np.isnan(tmat).sum())
            curve = {}
            for b in RR_BETAS:
                o = fuse_order(fs, tmat, b)
                curve[b] = ndcg10(
                    s["dev_qrels"],
                    {
                        x: {i[j]: float(len(oo) - k) for k, j in enumerate(oo)}
                        for x, i, oo in zip(s["dev_qids"], ids, o)
                    },
                )[1]
            r["beta"][n] = {
                h: max(RR_BETAS, key=lambda b: m100(curve[b], ix[n]))
                for h, ix in [("select", sel), ("report", rep)]
            }
            r["fuse_gte"][n], r["fuse_gte_rep"][n] = (
                curve[r["beta"][n]["select"]],
                curve[r["beta"][n]["report"]],
            )
            if s["cache"] is not None and n not in out["checks"]:
                out["checks"][n] = {
                    "base_vs_cache_max_abs_diff": float(
                        np.abs(docs - np.load(s["cache"])).max()
                    )
                }
        sec["full_eval"].append(time.time() - t)
        return r

    def tw_fuse(pq, pq_rep, ref, ref_rep):
        """Fuse both ways on the dev halves.

        Fuse both ways: select->report at the select betas,
        report->select at the report betas.
        """
        return {
            "select->report": two_way({"p": pq}, halves, ref=ref)[
                "select->report"
            ],
            "report->select": two_way({"p": pq_rep}, halves, ref=ref_rep)[
                "report->select"
            ],
        }

    def tw_arms(pq, ref):
        """Compare one model's (or a seed mean's) arms against ref's."""
        return {
            a: two_way({"p": pq[a]}, halves, ref=ref[a])
            for a in ["dense", "hybrid"]
        } | {
            "fuse_gte": tw_fuse(
                pq["fuse_gte"],
                pq["fuse_gte_rep"],
                ref["fuse_gte"],
                ref["fuse_gte_rep"],
            )
        }

    base = full_eval(make(0))
    out["base"] = {k: base[k] for k in ["alpha", "beta", "uncached_pairs"]}
    try:
        with open("runs/rerank_dev.json") as f:
            rr = json.load(f)["per_query"]
        rr = {
            "fuse_gte": rr["dev"]["fuse_gte"],
            "fuse_gte_rep": rr["dev_beta_on_report"]["fuse_gte"],
        }
        out["checks"]["base_fuse_vs_rerank_dev_mean_abs_diff"] = {
            n: mean(
                abs(base["fuse_gte"][n][x] - rr["fuse_gte"][n][x])
                for x in base["fuse_gte"][n]
            )
            for n in DATASETS
        }
    except (FileNotFoundError, KeyError):
        rr = None
        out["checks"]["rerank_dev"] = (
            "runs/rerank_dev.json has no per_query yet: fuse_gte "
            "compared with this run's base only"
        )

    def rnd(pq):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            a: {
                n: {x: round(v, 6) for x, v in by.items()}
                for n, by in v.items()
            }
            for a, v in pq.items()
        }

    out["per_query"] = {
        "base": rnd(
            {
                a: base[a]
                for a in ["dense", "hybrid", "fuse_gte", "fuse_gte_rep"]
            }
        )
    }
    _save(out, path)

    runs, train_args = {p: [] for p in LC_FRACS}, {}

    def seed_runs(p, todo):
        """Train and evaluate seeds at p's pick.

        Train and evaluate the seeds todo at p's pick, then return the
        seed mean of every seed so far.
        """
        c, (cfg, ep, passes) = out["curve"][str(p)], train_args[p]
        for seed in todo:
            model = None
            model = make(seed)
            loss = [x for _, x in fit(model, cfg, ep, p, passes)]
            runs[p].append(full_eval(model))
            c["seeds"].append(
                {
                    "seed": seed,
                    "loss": loss,
                    **{
                        k: runs[p][-1][k]
                        for k in ["alpha", "beta", "uncached_pairs"]
                    },
                    "vs_base": tw_arms(runs[p][-1], base),
                }
            )
            model = None
            _save(out, path)
        avg = {
            a: {
                n: {x: mean(r[a][n][x] for r in runs[p]) for x in base[a][n]}
                for n in DATASETS
            }
            for a in ["dense", "hybrid", "fuse_gte", "fuse_gte_rep"]
        }
        out["per_query"][str(p)] = rnd(avg)
        c["seed_mean_vs_base"] = tw_arms(avg, base)
        if rr is not None:
            c["seed_mean_fuse_gte_vs_rerank_dev"] = tw_fuse(
                avg["fuse_gte"],
                avg["fuse_gte_rep"],
                rr["fuse_gte"],
                rr["fuse_gte_rep"],
            )

        def rep_macro(r, a):
            """Return the report macro of arm a."""
            return r["vs_base"][a]["select->report"]["reported"]["macro"]

        c["seed_std_report_macro"] = {
            a: stdev(rep_macro(s, a) for s in c["seeds"])
            if len(runs[p]) > 1
            else None
            for a in ["dense", "hybrid", "fuse_gte"]
        }
        out["summary_report_macro_delta"] = {
            str(q): {
                a: r["select->report"]["delta"]["macro"]
                for a, r in out["curve"][str(q)]["seed_mean_vs_base"].items()
            }
            for q in LC_FRACS
            if runs[q]
        }
        for a, r in c["seed_mean_vs_base"].items():
            _print_two_way(
                f"p {p} seeds {[s['seed'] for s in c['seeds']]} mean {a}", r
            )
        _save(out, path)

    top = max(LC_FRACS)
    for p in sorted(LC_FRACS, reverse=True):
        per_pass = sum(
            math.ceil(len(s["subset"][p]) / BATCH) for s in data.values()
        )
        passes = max(1, math.ceil(min_steps / (epochs * per_pass)))
        c = out["curve"][str(p)] = {
            "passes": passes,
            "steps_per_epoch": passes * per_pass,
            "grid": [],
        }
        pq, configs = {}, {}
        for cfg in (
            grid
            if p == top or LC_TUNE_LR_SMALL
            else [{"lr": out["curve"][str(top)]["pick"]["lr"]}]
        ):
            model = None
            model = make(0)
            hist = []
            for e, loss in fit(model, cfg, epochs, p, passes):
                key = f"lr{cfg['lr']}_ep{e}"
                configs[key], pq[key] = (cfg, e), dense_pq(encode(model))
                hist.append({"epoch": e, "loss": loss})
            c["grid"].append({**cfg, "epochs": hist})
            c["two_way"] = two_way(pq, halves, ref=base["dense"])
            _save(out, path)
        _print_two_way(f"p {p} grid seed 0", c["two_way"])
        cfg, ep = configs[c["two_way"]["select->report"]["pick"]]
        c["pick"] = {**cfg, "epochs": ep}
        c["same_pick_both_ways"] = (
            c["two_way"]["select->report"]["pick"]
            == c["two_way"]["report->select"]["pick"]
        )
        c["seeds"], train_args[p] = [], (cfg, ep, passes)
        model = None
        seed_runs(p, seeds[p][:1])
    for p in sorted(LC_FRACS, reverse=True):
        if seeds[p][1:]:
            seed_runs(p, seeds[p][1:])
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


GPL_BREAKS = "re-indexing (allowed by D22); label-free"
GPL_GEN, GPL_GEN_REVISION = (
    "BeIR/query-gen-msmarco-t5-base-v1",
    "f86569026d333fbf584ce9f8d86b49dc521a7db0",
)
GPL_TOKENIZER, GPL_TOKENIZER_REVISION = (
    "google-t5/t5-base",
    "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
)
GPL_GEN_ARGS = {
    "max_length": 64,
    "do_sample": True,
    "top_p": 0.95,
    "top_k": 25,
}
GPL_GEN_INPUT, GPL_GEN_BATCH = (
    512,
    32,
)
GPL_Q_PER_DOC = 3
GPL_DOCS = {"fiqa": 4000}
GPL_NEG, GPL_NEG_DEPTH = (
    2,
    50,
)
GPL_SEED = 0
GPL_LABELS = ("ensemble",)
GPL_LRS = (1e-5, 2e-5)
GPL_EPOCHS = 1
GPL_TAU = 0.05
GPL_SEEDS = K1_SEEDS[:2]
GPL_VRAM_GB = 13
GPL_MICRO = 16
GPL_CUTS = {
    "fiqa_documents": "4,000 sampled instead of 12,000: 12,000 puts "
    "gpl-train at ~4.5 "
    "h of T4, over the 3 h kaggle_run budget",
    "epochs": "max 1 instead of 2 (read at 0.5 and 1.0): 2 epochs add ~1.4 h "
    "to gpl-train",
    "labels": "ensemble only, the gte-only label variant dropped: ~1.1 h more "
    "at seed 0",
    "seeds": "2 seeds at the pick (K1_SEEDS[:2]) instead of 3: the third "
    "adds ~0.45 h",
    "budget": "each Kaggle run planned at <= 2.75 h of the 3 h BUDGET_S (T4 "
    "rates of runs/label_train_*.json, runs/both_towers.json)",
}
GPL_SMOKE = {
    "docs": 20,
    "q_per_doc": 1,
    "corpus": 300,
    "batch": 1,
    "rerank_per_half": 1,
}


def gpl_dedupe(rows, banned):
    """Drop empty, banned and repeated generated questions.

    rows [(doc id, generated text)] in generation order -> (kept rows,
    counts). Dropped in this order: empty texts, texts equal
    (data._norm: stripped, lower case) to a banned text (the dev and
    test question texts), repeats of a kept text (same or another
    document: the first one kept wins).
    """
    from moe_lora.data import _norm

    seen, kept, c = (
        set(),
        [],
        {
            "generated": len(rows),
            "empty": 0,
            "dev_test_text": 0,
            "duplicate": 0,
        },
    )
    for doc, q in rows:
        k = _norm(q)
        why = (
            "empty"
            if not k
            else "dev_test_text"
            if k in banned
            else "duplicate"
            if k in seen
            else None
        )
        if why:
            c[why] += 1
            continue
        seen.add(k)
        kept.append((doc, q.strip()))
    c["kept"] = len(kept)
    return kept, c


def gpl_margins(pos, neg, label):
    """Return the MarginMSE targets per teacher.

    MarginMSE targets. pos {teacher: [n]} scores of (question, its
    source document), neg {teacher: [n, k]} scores of (question,
    negative j). Per teacher, margin = pos - neg divided by its
    population std over all n x k entries (the whole training set);
    label "ensemble": mean of the scaled margins over the teachers, else
    that teacher's scaled margin. Returns ([n, k] numpy, {teacher:
    std}).
    """
    import numpy as np

    m = {
        t: np.asarray(pos[t], np.float64)[:, None]
        - np.asarray(neg[t], np.float64)
        for t in pos
    }
    sd = {t: float(v.std()) for t, v in m.items()}
    ts = list(m) if label == "ensemble" else [label]
    return sum(m[t] / sd[t] for t in ts) / len(ts), sd


def margin_mse(q, p, n, target, tau=GPL_TAU):
    """Return the MarginMSE loss.

    MarginMSE (Hofstätter et al., 2010.02666; GPL's loss): mean over
    rows of ((q.p - q.n) / tau - target)^2, with q, p, n unit rows
    (torch), so q.p is the cosine.
    """
    import torch.nn.functional as functional

    return functional.mse_loss(
        ((q * p).sum(-1) - (q * n).sum(-1)) / tau, target
    )


def _gpl_file(name, smoke):
    """Return the cache file of one dataset's GPL data.

    cache/ file of one dataset's generated questions and negatives,
    keyed by everything that changes them.
    """
    from moe_lora.data import REVISIONS
    from moe_lora.index import DENSE_REVISION

    cfg = [
        GPL_GEN_REVISION,
        GPL_TOKENIZER_REVISION,
        GPL_GEN_ARGS,
        GPL_GEN_INPUT,
        GPL_GEN_BATCH,
        GPL_NEG,
        GPL_NEG_DEPTH,
        DENSE_REVISION,
        REVISIONS[name],
        GPL_SMOKE if smoke else [GPL_Q_PER_DOC, GPL_DOCS.get(name)],
        "neg_text_differs",
    ]
    key = hashlib.sha1(json.dumps(cfg).encode()).hexdigest()[:12]
    return os.path.join(
        "cache",
        f"gpl__{GPL_GEN_REVISION[:12]}__seed{GPL_SEED}__"
        f"{name}__{key}{'_smoke' if smoke else ''}.json",
    )


def _gpl_smoke_teachers():
    """Redirect teacher scoring for --smoke runs.

    --smoke: teacher scores go to cache/smoke/ (never the real sqlite
    files), and without CUDA the cross-encoders run on the CPU
    (teacher.score_pairs pins cuda).

    A deliberate shortcut, smoke only: without CUDA,
    sentence_transformers.CrossEncoder is replaced by a wrapper that
    forces device="cpu", patched where score_pairs imports it.
    """
    import sentence_transformers

    from moe_lora import teacher
    from moe_lora.evaluate import DEVICE

    teacher.CACHE = os.path.join("cache", "smoke")
    if DEVICE == "cpu":
        ce = sentence_transformers.CrossEncoder
        sentence_transformers.CrossEncoder = lambda *a, device=None, **k: ce(
            *a, device="cpu", **k
        )


def _gpl_generate(docs, n):
    """Generate n questions per document.

    n questions per document (GPL_GEN_ARGS sampling, torch seeded with
    GPL_SEED), longest documents first in batches of GPL_GEN_BATCH. fp16
    on the GPU: transformers keeps T5's feed-forward output layer (wo)
    in fp32, the known fp16 overflow spot. Returns [[n texts] per
    document] in input order.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from moe_lora.evaluate import DEVICE

    tok = AutoTokenizer.from_pretrained(
        GPL_TOKENIZER, revision=GPL_TOKENIZER_REVISION
    )
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            GPL_GEN,
            revision=GPL_GEN_REVISION,
            dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        )
        .to(DEVICE)
        .eval()
    )
    torch.manual_seed(GPL_SEED)
    order, out = (
        sorted(range(len(docs)), key=lambda i: -len(docs[i])),
        [None] * len(docs),
    )
    for b in range(0, len(order), GPL_GEN_BATCH):
        idx = order[b : b + GPL_GEN_BATCH]
        x = tok(
            [docs[i] for i in idx],
            padding=True,
            truncation=True,
            max_length=GPL_GEN_INPUT,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            t = tok.batch_decode(
                model.generate(**x, **GPL_GEN_ARGS, num_return_sequences=n),
                skip_special_tokens=True,
            )
        for j, i in enumerate(idx):
            out[i] = t[j * n : (j + 1) * n]
    return out


def gpl_data(smoke=False):
    """Build the GPL data (block L2).

    Block L2, data (label-free: the dev and test question texts are read
    only to drop generated copies of them). Per dataset: GPL_Q_PER_DOC
    questions sampled per document (every NFCorpus and SciFact document,
    GPL_DOCS["fiqa"] FiQA documents drawn with GPL_SEED), deduplicated;
    GPL_NEG negatives per question drawn from its base bge-small dense
    top-GPL_NEG_DEPTH (cached document embeddings), source document
    excluded; gte and granite scores of (question, source) and
    (question, negative) through teacher.score_pairs (sqlite cache,
    commits every CHUNK pairs: a stopped run resumes). Questions and
    negatives are written to cache/ (_gpl_file) before any scoring, and
    reused by the next run. smoke: GPL_SMOKE (20 documents, 1 question
    each, negatives from a 300-document subsample, teacher scores in
    cache/smoke/, CPU if no CUDA), output in cache/gpl_data_smoke.json.

    Under --smoke the negatives come from a corpus subsample: the source
    documents and the first others. A negative must differ from the
    source in id and in text (corpora hold duplicate documents), so the
    search goes 2 x deeper and GPL_NEG_DEPTH candidates remain after
    dropping copies; each dict is in descending score order. One teacher
    is on the GPU at a time, as in label-train.
    """
    cap_vram(gb=GPL_VRAM_GB)
    import gc
    import random

    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, _norm, check_leakage, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        doc_embeddings,
        search,
    )
    from moe_lora.teacher import CHUNK, ENSEMBLE, TEACHERS, score_pairs

    if smoke:
        _gpl_smoke_teachers()
    q_per_doc = GPL_SMOKE["q_per_doc"] if smoke else GPL_Q_PER_DOC
    path = "cache/gpl_data_smoke.json" if smoke else "runs/gpl_data.json"
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": GPL_BREAKS,
        "smoke": smoke,
        "device": DEVICE,
        "settings": {
            "generator": f"{GPL_GEN} at {GPL_GEN_REVISION} (no licence on the "
            "model card; MS MARCO fine-tune), tokenizer "
            f"{GPL_TOKENIZER} at {GPL_TOKENIZER_REVISION} (identical "
            f"spiece.model), {GPL_GEN_ARGS}, input truncated to "
            f"{GPL_GEN_INPUT} tokens, batches of {GPL_GEN_BATCH} "
            f"documents longest first, torch seed {GPL_SEED}, fp16 "
            "weights "
            "on CUDA (T5 wo kept fp32 by transformers), fp32 on CPU",
            "documents": GPL_SMOKE
            if smoke
            else {
                "queries_per_doc": GPL_Q_PER_DOC,
                "sampled": GPL_DOCS,
                "rest": "all",
                "sample": f"random.Random({GPL_SEED}).sample, sorted",
            },
            "dedupe": "gpl_dedupe: empty, equal (stripped, lower case) to a "
            "dev or test question text of any of the three "
            "datasets, repeat of a kept text; first kept wins",
            "negatives": f"{GPL_NEG} per question, "
            f"random.Random({GPL_SEED}).sample of the base "
            f"{DENSE_MODEL} dense top-"
            f"{GPL_NEG_DEPTH} (cached document embeddings, query "
            "prompt as index.dense) without the source document and "
            "without any document whose text equals the source's",
            "labels": "teacher.score_pairs (fp32, as registered) of "
            "(question, source) and (question, negative) for "
            f"{ENSEMBLE}, "
            f"tag <dataset>-gpl; sqlite commits every {CHUNK} pairs",
            "qrels": "never read",
            "paid_calls": "none",
            "cuts": GPL_CUTS,
        },
        "teacher_config": {m: TEACHERS[m] for m in ENSEMBLE},
        "files": {},
        "counts": {},
        "examples": {},
        "teachers": {},
        "seconds": {"generation": {}, "negatives": {}, "teacher": {}},
    }
    _save(out, path)
    ds = {}
    for name in DATASETS:
        d = ds[name] = load(name)
        check_leakage(d["queries"], d["qrels"])
    banned = {
        _norm(d["queries"][q])
        for d in ds.values()
        for sp in ("dev", "test")
        for q in d["qrels"][sp]
    }
    out["seconds"]["load"] = time.time() - start

    rows, qenc = {}, None
    for name, d in ds.items():
        f = out["files"][name] = _gpl_file(name, smoke)
        if os.path.exists(f):
            with open(f) as fh:
                j = json.load(fh)
            rows[name], out["counts"][name] = (
                j["rows"],
                {**j["counts"], "reused_file": True},
            )
            (
                out["seconds"]["generation"][name],
                out["seconds"]["negatives"][name],
            ) = j["seconds"]["generation"], j["seconds"]["negatives"]
            out["examples"][name] = j["examples"]
            print(name, "reusing", f, flush=True)
            continue
        n_docs = GPL_SMOKE["docs"] if smoke else GPL_DOCS.get(name)
        src = (
            sorted(
                random.Random(GPL_SEED).sample(range(len(d["docs"])), n_docs)
            )
            if n_docs
            else list(range(len(d["docs"])))
        )
        t = time.time()
        gen = _gpl_generate([d["docs"][i] for i in src], q_per_doc)
        out["seconds"]["generation"][name] = {
            "seconds": time.time() - t,
            "documents": len(src),
            "documents_per_second": len(src) / (time.time() - t),
        }
        kept, counts = gpl_dedupe(
            [(d["doc_ids"][i], q) for i, qs in zip(src, gen) for q in qs],
            banned,
        )
        gc.collect()
        torch.cuda.empty_cache()
        t = time.time()
        if smoke:
            other = [i for i in range(GPL_SMOKE["corpus"]) if i not in src][
                : GPL_SMOKE["corpus"] - len(src)
            ]
            sub = sorted([*src, *other])
        else:
            sub = list(range(len(d["docs"])))
        dmat = doc_embeddings(
            DENSE_MODEL,
            DENSE_REVISION,
            name,
            [d["docs"][i] for i in sub],
            cache=not smoke,
        )
        if qenc is None:
            qenc = SentenceTransformer(
                DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
            )
            qenc.max_seq_length = MAX_LENGTH
        qmat = qenc.encode(
            [q for _, q in kept],
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        rng, rows[name], text_of = (
            random.Random(GPL_SEED),
            [],
            dict(zip(d["doc_ids"], d["docs"])),
        )
        for (doc, q), r in zip(kept, search(qmat, dmat, 2 * GPL_NEG_DEPTH)):
            cand = [
                x
                for x in (d["doc_ids"][sub[i]] for i in r)
                if x != doc and text_of[x] != text_of[doc]
            ][:GPL_NEG_DEPTH]
            rows[name].append(
                {"doc": doc, "q": q, "neg": rng.sample(cand, GPL_NEG)}
            )
        del dmat, qmat
        out["seconds"]["negatives"][name] = time.time() - t
        out["counts"][name] = counts
        out["examples"][name] = [r["q"] for r in rows[name][:6]]
        with open(f + ".tmp", "w") as fh:
            json.dump(
                {
                    "settings": out["settings"],
                    "device": DEVICE,
                    "counts": counts,
                    "examples": out["examples"][name],
                    "seconds": {
                        "generation": out["seconds"]["generation"][name],
                        "negatives": out["seconds"]["negatives"][name],
                    },
                    "rows": rows[name],
                },
                fh,
            )
        os.replace(f + ".tmp", f)
        _save(out, path)
        print(name, counts, out["seconds"]["generation"][name], flush=True)
    qenc = None
    gc.collect()
    torch.cuda.empty_cache()

    for t, m in zip(["gte", "granite"], ENSEMBLE):
        for name, d in ds.items():
            text = dict(zip(d["doc_ids"], d["docs"]))
            pairs = [
                (r["q"], text[doc])
                for r in rows[name]
                for doc in [r["doc"], *r["neg"]]
            ]
            t0 = time.time()
            _, st = score_pairs(m, pairs, f"{name}-gpl", strict=False)
            out["teachers"].setdefault(t, {"model": m})[name] = {
                **st,
                "pairs": len(pairs),
                "wall_seconds": time.time() - t0,
                "pairs_per_second": st["scored"] / st["seconds"]
                if st["seconds"]
                else None,
            }
            out["seconds"]["teacher"][f"{t} {name}"] = time.time() - t0
            _save(out, path)
            print(t, name, out["teachers"][t][name], flush=True)
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def gpl_train(smoke=False):
    """Train both towers on the GPL data (block L2).

    Block L2, training (label-free: no qrels in training; dev labels
    only to pick on select and report on report; test never read).
    bge-small both towers (full fine-tune, shared weights, as
    both_towers) on the gpl-data questions with MarginMSE (margin_mse)
    on the teacher margins (gpl_margins, label source a grid dimension),
    batch BATCH questions of one dataset, each with its source document
    and one of its GPL_NEG negatives drawn per epoch; training documents
    at BT_DOC_LEN tokens; dev evaluated every half epoch with the corpus
    re-encoded (_grid_seeds: two_way pick at seed 0, then GPL_SEEDS at
    the pick). Then hybrid (alpha per dataset on one half, reported on
    the other) vs base both ways, and the GPL hybrid top-50 of every
    seed reranked by rerank_dev's fuse_gte (beta per dataset on one
    half; dev (question, candidate) pairs not in the cache are scored by
    gte), compared on report with runs/rerank_dev.json. smoke: GPL_SMOKE
    (gpl-data --smoke files, 300-document dev corpora, batch 1, one grid
    point, one seed, one reranked question per half).

    Strict reads: NaN means the pair is not in the cache. Under --smoke,
    dev-relevant documents come first, as in both_towers. The (query,
    document) embeddings of the last evaluations are kept for the seeds
    at the end. Resume point: a budget stop after the seeds (hybrid,
    rerank) does not retrain; the .json next to the .npz is written
    last, so its presence means the .npz is complete. Hybrid runs both
    directions: alpha picked per dataset on one half, reported on the
    other (first wins ties). Then the GPL hybrid top-50 is reranked with
    gte and fused as rerank_dev's fuse_gte, kept per model as {n: {qid:
    nDCG@10}} at the beta picked on each half ([0] = base). Secondary:
    rerank_dev dropped the pairs it had no cached score for, so its
    fuse_gte is not like-for-like.
    """
    cap_vram(gb=GPL_VRAM_GB)
    import random
    from collections import deque
    from statistics import mean

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from sentence_transformers.util import batch_to_device

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import BATCH, WARMUP, embed, student
    from moe_lora.index import (
        ALPHAS,
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        MAX_LENGTH,
        bm25,
        cache_path,
    )
    from moe_lora.teacher import (
        CANDIDATES,
        ENSEMBLE,
        MISSING_MAX,
        TEACHERS,
        score_pairs,
    )

    if smoke:
        _gpl_smoke_teachers()
    tnames = dict(zip(["gte", "granite"], ENSEMBLE))
    grid = [{"label": lab, "lr": lr} for lab in GPL_LABELS for lr in GPL_LRS][
        : 1 if smoke else None
    ]
    seeds = K1_SEEDS[:1] if smoke else GPL_SEEDS
    batch = GPL_SMOKE["batch"] if smoke else BATCH
    path = "cache/gpl_train_smoke.json" if smoke else "runs/gpl_train.json"
    start = t0 = time.time()
    out = _control_out(
        GPL_BREAKS,
        {
            "data": "gpl-data files (_gpl_file); teacher scores read "
            "strictly from the sqlite caches (a row with a missing "
            "pair is "
            f"dropped, more than {MISSING_MAX} missing raises)",
            "model": f"{DENSE_MODEL} full fine-tune (both towers, shared "
            "weights, no LoRA), fp32, no gradient checkpointing "
            "(VRAM cap "
            f"{GPL_VRAM_GB} GB, D22), backbone dropout on; each "
            f"batch run as forward/backward passes of {GPL_MICRO} "
            "questions with "
            "gradients accumulated (the batch-mean MarginMSE "
            "gradient: the loss has no in-batch term)",
            "loss": "margin_mse: ((cos(q, source) - cos(q, negative)) / "
            f"{GPL_TAU} - target)^2; target = gpl_margins(label): "
            "per teacher "
            "margin = score(q, source) - score(q, negative) over "
            "its population std on the whole training set (three "
            "datasets "
            "pooled); ensemble = mean of gte and granite scaled margins",
            "labels_grid": list(GPL_LABELS),
            "optimizer": "AdamW, weight decay 0, linear warmup over "
            f"{WARMUP} of "
            f"the first epoch, then constant; batch {batch} "
            "questions "
            "of one dataset, batch order shuffled per epoch; one of "
            f"the {GPL_NEG} negatives drawn per question per epoch",
            "doc_length": f"training documents truncated to {BT_DOC_LEN} "
            "tokens; "
            f"evaluation at {MAX_LENGTH}",
            "evaluation": "every half epoch, corpus re-encoded with the "
            "current "
            "model (no cache written), dense top-1000",
            "hybrid": "convex(dense top-1000, BM25 top-1000, alpha), alpha "
            "per dataset and per model (base, each seed) = best "
            "mean "
            "nDCG@10 on one half over index.ALPHAS (first wins "
            "ties), reported on the other half; seed mean per query",
            "rerank": "the base hybrid and each seed's GPL hybrid (alpha on "
            f"select) top-{CANDIDATES} of every dev question, "
            "through the "
            "same loop: gte scores (dev pairs missing from the "
            "cache scored with strict=False, tag <dataset>-gpl-dev, "
            "and WRITTEN TO "
            "THE REAL gte sqlite cache), rerank_dev fuse_order, "
            "beta in RR_BETAS per dataset and model on one half "
            "(first wins "
            "ties). Primary reference: base hybrid + fuse_gte of "
            "this run (every pair scored). Secondary: "
            "runs/rerank_dev.json "
            "per_query fuse_gte, which dropped uncached pairs "
            "(1,901 NFCorpus / 414 SciFact dev pairs) and so is not "
            "like-for-like",
            "directions": "only select->report is clean for the hybrid and "
            "fuse "
            "comparisons unless same_pick_both_ways is true: "
            "report->select reuses the (config, epoch) and the "
            "seeds picked on select",
            "resume": "after the seeds, the base and seed (query, document) "
            "embeddings and this JSON are saved to cache/"
            "gpl_train_emb__<key> (key: commit, training config, "
            "gpl-data file hashes); a re-run with them present "
            "skips training",
            "test": "never read",
            "paid_calls": "none",
            "cuts": GPL_CUTS,
        },
    )
    out.update(
        smoke=smoke,
        grid_space=grid,
        epochs_max=GPL_EPOCHS,
        seeds=seeds,
        batch=batch,
        data={},
        checks={},
        teacher_config={m: TEACHERS[m] for m in ENSEMBLE},
    )
    data, ev_sets, halves = {}, {}, {}
    raw = {t: {"pos": [], "neg": []} for t in tnames}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        f = _gpl_file(name, smoke)
        if not os.path.exists(f):
            raise FileNotFoundError(
                f"{f}: run `run.py "
                f"gpl-data{' --smoke' if smoke else ''}` first"
            )
        with open(f) as fh:
            rows = json.load(fh)["rows"]
        text, pos = (
            dict(zip(d["doc_ids"], d["docs"])),
            {doc: i for i, doc in enumerate(d["doc_ids"])},
        )
        pairs = [
            (r["q"], text[doc]) for r in rows for doc in [r["doc"], *r["neg"]]
        ]
        sc = {
            t: score_pairs(m, pairs, f"{name}-gpl")[0].reshape(
                len(rows), 1 + GPL_NEG
            )
            for t, m in tnames.items()
        }
        ok = np.logical_and.reduce(
            [np.isfinite(v).all(1) for v in sc.values()]
        )
        rows = [r for r, k in zip(rows, ok) if k]
        data[name] = {
            "q": [r["q"] for r in rows],
            "pos": torch.tensor([pos[r["doc"]] for r in rows]),
            "neg": torch.tensor([[pos[x] for x in r["neg"]] for r in rows]),
            "docs": d["docs"],
            "m": {},
        }
        for t in tnames:
            raw[t]["pos"].append(sc[t][ok, 0])
            raw[t]["neg"].append(sc[t][ok, 1:])
        out["data"][name] = {
            "file": f,
            "sha256": _sha256(f),
            "questions": len(rows),
            "dropped_missing_pairs": int((~ok).sum()),
        }
        dev = list(d["qrels"]["dev"])
        keep = list(range(len(d["docs"])))
        if smoke:
            dev_rel = {
                pos[doc]
                for q in dev
                for doc in d["qrels"]["dev"][q]
                if doc in pos
            }
            n = GPL_SMOKE["corpus"]
            keep = sorted(
                sorted(dev_rel)[:n]
                + [i for i in keep if i not in dev_rel][
                    : max(0, n - len(dev_rel))
                ]
            )
        dev_texts = [d["queries"][q] for q in dev]
        ev_sets[name] = {
            "docs": [d["docs"][i] for i in keep],
            "doc_ids": [d["doc_ids"][i] for i in keep],
            "dev_qids": dev,
            "dev_texts": dev_texts,
            "dev_qrels": d["qrels"]["dev"],
            "bm25": bm25([d["docs"][i] for i in keep], dev_texts),
            "cache": None
            if smoke
            else cache_path(
                DENSE_MODEL, DENSE_REVISION, name, d["docs"], "npy"
            ),
        }
        halves[name] = dev_halves(name, dev)
        out["queries_train"][name], out["halves"][name] = (
            len(rows),
            {h: len(q) for h, q in halves[name].items()},
        )
        print(
            name,
            "ready",
            len(rows),
            "questions,",
            len(keep),
            "documents",
            flush=True,
        )
    del d, text
    cut = np.cumsum([len(data[n]["q"]) for n in DATASETS])[:-1]
    pos_all, neg_all = (
        {t: np.concatenate(v["pos"]) for t, v in raw.items()},
        {t: np.concatenate(v["neg"]) for t, v in raw.items()},
    )
    for lab in dict.fromkeys(c["label"] for c in grid):
        m, out["teacher_margin_std"] = gpl_margins(pos_all, neg_all, lab)
        for n, part in zip(DATASETS, np.split(m, cut)):
            data[n]["m"][lab] = torch.tensor(part, dtype=torch.float32)
            out["data"][n].setdefault("target_mean_std", {})[lab] = [
                float(part.mean()),
                float(part.std()),
            ]
    mg = {t: (pos_all[t][:, None] - neg_all[t]).ravel() for t in tnames}
    out["checks"]["teacher_margin_pearson_gte_granite"] = (
        float(np.corrcoef(mg["gte"], mg["granite"])[0, 1])
        if len(mg["gte"]) > 1
        else None
    )
    del raw, pos_all, neg_all, mg
    out["seconds"]["prepare"] = time.time() - t0
    _save(out, path)

    def make(seed):
        """Build a full fine-tune student (no LoRA)."""
        return student(seed, lora=None)

    def fit(model, cfg, n_epochs):
        """Train one model; yield (epoch, mean loss) every half epoch.

        It stops after n_epochs (a multiple of 0.5). MarginMSE has no
        in-batch term, so GPL_MICRO questions per backward, accumulated,
        give the batch-mean gradient. The model is set back to train
        mode after each dev evaluation, which leaves it in eval mode.
        """
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=0.0
        )
        warm = max(
            1,
            math.ceil(
                WARMUP
                * sum(math.ceil(len(s["q"]) / batch) for s in data.values())
            ),
        )
        step, half, total, k = 0, 0, 0.0, 0
        for _ in range(math.ceil(n_epochs)):
            batches = [
                (n, b)
                for n, s in data.items()
                for b in torch.randperm(len(s["q"])).split(batch)
            ]
            random.shuffle(batches)
            assert len(batches) >= 2, "half-epoch evaluation needs two batches"
            model.train()
            for i, (n, b) in enumerate(batches, 1):
                step += 1
                for g in opt.param_groups:
                    g["lr"] = cfg["lr"] * min(1.0, step / warm)
                s = data[n]
                j = torch.randint(GPL_NEG, (len(b),))
                opt.zero_grad()
                loss = 0.0
                for bb, jj in zip(b.split(GPL_MICRO), j.split(GPL_MICRO)):
                    cols = torch.cat([s["pos"][bb], s["neg"][bb, jj]]).tolist()
                    q = embed(model, [s["q"][x] for x in bb.tolist()])
                    model.max_seq_length = BT_DOC_LEN
                    dmat = functional.normalize(
                        model(
                            batch_to_device(
                                model.preprocess([s["docs"][x] for x in cols]),
                                DEVICE,
                            )
                        )["sentence_embedding"],
                        dim=-1,
                    )
                    model.max_seq_length = MAX_LENGTH
                    part = (
                        margin_mse(
                            q,
                            dmat[: len(bb)],
                            dmat[len(bb) :],
                            s["m"][cfg["label"]][bb, jj].to(DEVICE),
                        )
                        * len(bb)
                        / len(b)
                    )
                    part.backward()
                    loss += part.item()
                opt.step()
                total, k = total + loss, k + 1
                if i in (len(batches) // 2, len(batches)):
                    half += 1
                    yield half / 2, total / k
                    total, k = 0.0, 0
                    if half >= round(2 * n_epochs):
                        return
                    model.train()

    stash = deque(maxlen=len(seeds))

    def evalpq(model):
        """Return dev per-query values of a model.

        The first evaluation is base: it must match the cached index.
        """
        model.eval()
        res, emb = {}, {}
        for n, s in ev_sets.items():
            t = time.time()
            docs = model.encode(
                s["docs"],
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            out["seconds"].setdefault("reencode", []).append(
                {
                    "dataset": n,
                    "docs": len(s["docs"]),
                    "seconds": time.time() - t,
                }
            )
            q = model.encode(
                s["dev_texts"],
                prompt=DENSE_QUERY_PROMPT,
                batch_size=DENSE_BATCH,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            res[n] = sweep(
                q,
                s["bm25"],
                s["dev_qids"],
                {"docs": docs, "doc_ids": s["doc_ids"]},
                s["dev_qrels"],
                alphas=[],
                dense=True,
            )["dense"]
            emb[n] = (q, docs)
            if s["cache"] is not None and n not in out["checks"]:
                out["checks"][n] = {
                    "base_vs_cache_max_abs_diff": float(
                        np.abs(docs - np.load(s["cache"])).max()
                    )
                }
        stash.append(emb)
        return res

    key = hashlib.sha1(
        json.dumps(
            [
                out["git_commit"],
                grid,
                GPL_EPOCHS,
                seeds,
                batch,
                GPL_MICRO,
                GPL_TAU,
                BT_DOC_LEN,
                {n: out["data"][n]["sha256"] for n in DATASETS},
                smoke,
            ]
        ).encode()
    ).hexdigest()[:12]
    saved = os.path.join(
        "cache", f"gpl_train_emb__{key}{'_smoke' if smoke else ''}"
    )
    if os.path.exists(saved + ".json") and os.path.exists(saved + ".npz"):
        with open(saved + ".json") as fh:
            out.update(
                {
                    k: v
                    for k, v in json.load(fh).items()
                    if k not in ("git_commit", "git_dirty", "settings")
                }
            )
        z = np.load(saved + ".npz")

        def unpack(tag):
            """Return the saved embeddings of one evaluation."""
            return {
                n: (z[f"{tag}|{n}|q"], z[f"{tag}|{n}|docs"]) for n in DATASETS
            }

        base_emb, seed_emb = (
            unpack("base"),
            [unpack(f"seed{s}") for s in seeds],
        )
        out["settings"]["resumed"] = saved
        print("resumed from", saved, flush=True)
    else:
        base = evalpq(make(0))
        base_emb = stash[-1]
        _grid_seeds(
            out, path, grid, GPL_EPOCHS, make, fit, evalpq, halves, base, seeds
        )
        seed_emb = list(stash)
        stash.clear()
        out["settings"]["resumed"] = False
        np.savez(
            saved + ".tmp.npz",
            **{
                f"{tag}|{n}|{w}": a
                for tag, emb in [
                    ("base", base_emb),
                    *zip((f"seed{s}" for s in seeds), seed_emb),
                ]
                for n, qd in emb.items()
                for w, a in zip(("q", "docs"), qd)
            },
        )
        os.replace(saved + ".tmp.npz", saved + ".npz")
        with open(saved + ".json", "w") as fh:
            json.dump(out, fh)
    out["resume_file"] = saved
    _save(out, path)

    t0 = time.time()

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    def hyb(emb):
        """Return the hybrid alpha sweep per dataset."""
        return {
            n: sweep(
                q,
                ev_sets[n]["bm25"],
                ev_sets[n]["dev_qids"],
                {"docs": dmat, "doc_ids": ev_sets[n]["doc_ids"]},
                ev_sets[n]["dev_qrels"],
            )
            for n, (q, dmat) in emb.items()
        }

    def pick_a(sw, n, h):
        """Return the best alpha of dataset n on half h."""
        return max(ALPHAS, key=lambda a: m100(sw[n][a], halves[n][h]))

    def at(sw, h):
        """Return the sweep values at the half-h picks."""
        return {n: sw[n][pick_a(sw, n, h)] for n in DATASETS}

    sw_base, sw_seeds = hyb(base_emb), [hyb(e) for e in seed_emb]
    out["hybrid"] = {
        "alpha": {
            h: {
                "base": {n: pick_a(sw_base, n, h) for n in DATASETS},
                "seeds": [
                    {n: pick_a(sw, n, h) for n in DATASETS} for sw in sw_seeds
                ],
            }
            for h in ["select", "report"]
        }
    }
    hyb_pq = {}
    for on, rep in [("select", "report"), ("report", "select")]:
        b, g = at(sw_base, on), [at(sw, on) for sw in sw_seeds]
        hyb_pq[on] = {
            n: {x: mean(p[n][x] for p in g) for x in b[n]} for n in DATASETS
        }
        out["hybrid"][f"{on}->{rep}"] = two_way(
            {"gpl": hyb_pq[on]}, halves, ref=b
        )[f"{on}->{rep}"]
        out["hybrid"].setdefault("base_alpha_on", {})[on] = b
    _print_two_way(
        "hybrid seed mean",
        {k: out["hybrid"][k] for k in ["select->report", "report->select"]},
    )
    out["seconds"]["hybrid"] = time.time() - t0
    _save(out, path)

    t0 = time.time()
    rows = {n: list(range(len(s["dev_qids"]))) for n, s in ev_sets.items()}
    if smoke:
        k = GPL_SMOKE["rerank_per_half"]
        rows = {
            n: sorted(
                ev_sets[n]["dev_qids"].index(q)
                for h in halves[n].values()
                for q in h[:k]
            )
            for n in DATASETS
        }
    rr_halves = {
        n: {
            h: [
                q
                for q in ids
                if q in {ev_sets[n]["dev_qids"][r] for r in rows[n]}
            ]
            for h, ids in halves[n].items()
        }
        for n in DATASETS
    }
    fused = {h: [] for h in ["select", "report"]}
    out["rerank"] = {
        "beta": {h: [] for h in fused},
        "teacher": {},
        "check_beta0_vs_hybrid_max_abs_diff": [],
        "models": [],
    }
    for tag, emb, sw in [
        ("base", base_emb, sw_base),
        *zip((f"seed{s}" for s in seeds), seed_emb, sw_seeds),
    ]:
        curves = {}
        for n, (q, dmat) in emb.items():
            s, r = ev_sets[n], rows[n]
            qids, text = (
                [s["dev_qids"][x] for x in r],
                dict(zip(s["doc_ids"], s["docs"])),
            )
            ids, fs = first_stage_top(
                q[r],
                [s["bm25"][x] for x in r],
                {"docs": dmat, "doc_ids": s["doc_ids"]},
                pick_a(sw, n, "select"),
                CANDIDATES,
            )
            tmat, st = score_pairs(
                tnames["gte"],
                [
                    (s["dev_texts"][x], text[doc])
                    for x, li in zip(r, ids)
                    for doc in li
                ],
                f"{n}-gpl-dev",
                strict=False,
            )
            out["rerank"]["teacher"][f"{tag} {n}"] = st
            tmat = tmat.reshape(len(r), CANDIDATES)
            qr = {x: s["dev_qrels"][x] for x in qids}
            curves[n] = {
                b: ndcg10(
                    qr,
                    {
                        x: {
                            li[j]: float(CANDIDATES - p)
                            for p, j in enumerate(o)
                        }
                        for x, li, o in zip(qids, ids, fuse_order(fs, tmat, b))
                    },
                )[1]
                for b in RR_BETAS
            }
            out["rerank"]["check_beta0_vs_hybrid_max_abs_diff"].append(
                max(
                    abs(curves[n][0.0][x] - sw[n][pick_a(sw, n, "select")][x])
                    for x in qids
                )
            )
        out["rerank"]["models"].append(tag)
        for h in fused:
            beta = {
                n: max(
                    RR_BETAS, key=lambda b: m100(curves[n][b], rr_halves[n][h])
                )
                for n in DATASETS
            }
            out["rerank"]["beta"][h].append(beta)
            fused[h].append({n: curves[n][beta[n]] for n in DATASETS})
        _save(out, path)
    base_fq = {h: v[0] for h, v in fused.items()}
    fq = {
        h: {
            n: {x: mean(p[n][x] for p in v[1:]) for x in v[1][n]}
            for n in DATASETS
        }
        for h, v in fused.items()
    }
    out["rerank"]["vs_base_fuse_gte"] = {
        "select->report": two_way(
            {"gpl_fuse_gte": fq["select"]}, rr_halves, ref=base_fq["select"]
        )["select->report"],
        "report->select": two_way(
            {"gpl_fuse_gte": fq["report"]}, rr_halves, ref=base_fq["report"]
        )["report->select"],
    }
    _print_two_way(
        "gpl + fuse_gte vs base hybrid + fuse_gte (this run, primary)",
        out["rerank"]["vs_base_fuse_gte"],
    )
    try:
        with open("runs/rerank_dev.json") as fh:
            rr = json.load(fh)["per_query"]
        refs = {
            "fuse_gte": (
                rr["dev"]["fuse_gte"],
                rr["dev_beta_on_report"]["fuse_gte"],
            ),
            "hybrid": (rr["dev"]["hybrid"], rr["dev"]["hybrid"]),
        }
        out["rerank"]["vs_rerank_dev"] = {
            a: {
                "select->report": two_way(
                    {"gpl_fuse_gte": fq["select"]}, rr_halves, ref=sr
                )["select->report"],
                "report->select": two_way(
                    {"gpl_fuse_gte": fq["report"]}, rr_halves, ref=rs
                )["report->select"],
            }
            for a, (sr, rs) in refs.items()
        }
        for a, tw in out["rerank"]["vs_rerank_dev"].items():
            _print_two_way(f"gpl + fuse_gte vs rerank_dev {a}", tw)
    except (FileNotFoundError, KeyError) as e:
        out["rerank"]["vs_rerank_dev"] = (
            "not computed: runs/rerank_dev.json lacks per_query "
            f"({e!r}); per-query values are in per_query"
        )
        print(out["rerank"]["vs_rerank_dev"], flush=True)
    out["seconds"]["rerank"] = time.time() - t0

    def rnd(p):
        """Round per-query values to 6 decimals for the JSON."""
        return {
            n: {x: round(float(v), 6) for x, v in by.items()}
            for n, by in p.items()
        }

    out["per_query"] = {
        "hybrid_base": {h: rnd(at(sw_base, h)) for h in ["select", "report"]},
        "hybrid_gpl_seed_mean": {h: rnd(v) for h, v in hyb_pq.items()},
        "fuse_gte_gpl_seed_mean": {h: rnd(v) for h, v in fq.items()},
        "fuse_gte_base": {h: rnd(v) for h, v in base_fq.items()},
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


FT_ARMS = [
    "hybrid",
    "hybrid_memory",
    "rerank_gte",
    "rerank_ensemble",
    "fuse_gte",
    "fuse_ensemble",
    "fuse_gte_memory",
    "cascade_margin_fuse_gte_0.5",
]
FT_PRIMARY, FT_REF = "fuse_gte", "hybrid"
FT_FUSE = {
    "fuse_gte": ("hybrid", "gte"),
    "fuse_ensemble": ("hybrid", "ensemble"),
    "fuse_gte_memory": ("hybrid_memory", "gte"),
}
FT_CASCADE = {
    "arm": "cascade_margin_fuse_gte_0.5",
    "fused": "fuse_gte",
    "signal": "margin",
    "f": 0.5,
}
FT_FROZEN, FT_OUT, FT_PREREG = (
    "runs/final_frozen.json",
    "runs/final_test.json",
    "docs/preregistration.md",
)
FT_SMOKE = {
    "train": SMOKE_QUESTIONS,
    "dev": 4,
    "test": 2,
    "k": 10,
}


def ranked_ndcg(ranked, qrels):
    """Return nDCG@10 of ranked doc id lists, scored by rank.

    {qid: nDCG@10} of ranked doc id lists {qid: [doc ids, best first]},
    scored by rank (len - position, as rerank_dev's ndcg_of), so
    pytrec_eval never re-breaks ties.
    """
    return ndcg10(
        {q: qrels[q] for q in ranked},
        {
            q: {doc: float(len(r) - p) for p, doc in enumerate(r)}
            for q, r in ranked.items()
        },
    )[1]


def holm(ps):
    """Return Holm step-down adjusted p-values, in the input order."""
    order, adj, run = (
        sorted(range(len(ps)), key=lambda i: ps[i]),
        [0.0] * len(ps),
        0.0,
    )
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def freeze_test(smoke=False):
    """Freeze every system of the final test on train and dev.

    Freezes every system of the final test on train and dev only: setup
    as rerank_dev (prepare on the train questions, base = student(0),
    free vectors, pooled memory RR_MEMORY), alpha per dataset and first
    stage and beta per dataset and fuse arm on the whole dev,
    top-CANDIDATES lists of both first stages for every dev and test
    question, every (question, candidate) pair scored by gte and granite
    (score_pairs non-strict, then re-read strictly: nothing dropped),
    and the ranked list of every FT_ARMS arm per test question. Test
    qrels values are never read. smoke: FT_SMOKE questions, lists of
    FT_SMOKE["k"], teacher scores in cache/smoke/ (CPU if no CUDA), plus
    a dev-as-test section for final-test --smoke.

    Dev lists are stored only in smoke (dev-as-test for final-test
    --smoke). From the test qrels only ids are used: their values are
    never read. td is teacher_run's view of d.

    Sections, in order: first stages (alpha on the whole dev, first wins
    ties; lists for dev and test, stored as [split][first][name] =
    (qids, doc ids, [n, k] scores)); teacher scores, one teacher at a
    time, every pair of both first stages' lists, nothing dropped,
    stored as [split][name][teacher] = {qid: {doc: score}} and re-read
    strictly (under --smoke the scores go to cache/smoke/ only, after
    prepare read the real cache); orders of every arm per split, beta on
    the whole dev (first wins ties); dev nDCG@10 per arm at the frozen
    alpha and beta, and the lists (test, and dev in smoke); a sanity
    check on the same questions in rerank_dev (its select alpha and
    beta; it dropped uncached pairs).
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    import torch

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import fit_free, memory, prepare, student
    from moe_lora.index import ALPHAS, DENSE_BATCH, DENSE_QUERY_PROMPT, bm25
    from moe_lora.teacher import CANDIDATES, ENSEMBLE, TEACHERS, teacher_run

    k = FT_SMOKE["k"] if smoke else CANDIDATES
    path = "cache/final_frozen_smoke.json" if smoke else FT_FROZEN
    tnames = dict(zip(["gte", "granite"], ENSEMBLE))
    firsts = ["hybrid", "hybrid_memory"]

    def first_of(a):
        """Return the first stage arm a reranks."""
        return (
            "hybrid_memory"
            if a in ("hybrid_memory", "fuse_gte_memory")
            else "hybrid"
        )

    list_splits = ["dev", "test"] if smoke else ["test"]
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "breaks_premise": RR_BREAKS,
        "smoke": smoke,
        "device": DEVICE,
        "teachers": ENSEMBLE,
        "teacher_config": {m: TEACHERS[m] for m in ENSEMBLE},
        "arms": FT_ARMS,
        "primary": FT_PRIMARY,
        "reference": FT_REF,
        "settings": {
            "preregistration": FT_PREREG,
            "setup": "as rerank_dev: prepare on the train questions of the "
            "three datasets (ENSEMBLE teachers, strict cache "
            "reads), base = student(0), free vectors "
            "experts.fit_free defaults, pooled log keys = base "
            "train embeddings, "
            "residual = free - base; no LOO",
            "memory": f"k {RR_MEMORY['k']}, lambda {RR_MEMORY['lam']}, T "
            f"{RR_MEMORY['temp']} on the dev and test questions "
            "(none of them is in the log, so no mask)",
            "alpha": "per dataset and first stage (hybrid, hybrid_memory) = "
            "best mean nDCG@10 over index.ALPHAS on the WHOLE "
            "dev (both halves), first wins ties; rerank_dev's "
            "select picks are in checks",
            "candidates": f"top-{k} of convex(dense top-1000, BM25 top-1000, "
            "alpha) of each first stage (first_stage_top) "
            "for every dev and every test question, with "
            "first-stage scores (used in memory; the file keeps the "
            "doc ids and "
            "the margin signal per question); test lists built "
            "through first_stage_top "
            "directly (teacher.candidates refuses test ids by design)",
            "teacher": "every (question, candidate) pair of both first "
            "stages' "
            "lists scored by gte and granite with "
            "teacher.score_pairs(strict=False) (missing pairs "
            "scored and written to the sqlite cache), tags "
            "<dataset>-final-dev and <dataset>-final-test; then "
            "re-read strictly and asserted complete: no pair dropped",
            "arms": {
                "hybrid": "the hybrid list in first-stage order",
                "hybrid_memory": "the memory first stage's list in order",
                "rerank_<t>": "the hybrid list ordered by the teacher score, "
                "ties "
                "by first-stage order (fuse_order beta 1)",
                "fuse_<t>[_memory]": "(1 - beta) z(first stage) + beta "
                "z(teacher), z per "
                "query over the list (zrows), "
                "ties by first-stage order (fuse_order)",
                "ensemble": "per query mean of the z-scores of gte and "
                "granite "
                "over the list (as rerank_dev)",
                FT_CASCADE[
                    "arm"
                ]: "fuse_gte on the round(0.5 n) questions of each "
                "dataset with the highest margin "
                "uncertainty (-(top-1 - top-10 hybrid score), "
                "rerank_dev.uncertainty, stable order on ties), "
                "the rest keep the hybrid order; n = that dataset's "
                "evaluated questions (test, or dev for the dev "
                "numbers)",
            },
            "beta": "per dataset and fuse arm = best mean nDCG@10 over "
            f"{RR_BETAS} on the whole dev, first wins ties; the "
            "cascade arm uses fuse_gte's beta",
            "ranked_lists": f"per test question the top-{k} doc ids of every "
            "arm; "
            "final-test needs nothing else (no model, "
            "no GPU, no teacher)",
            "test": "test question ids and texts from d['qrels']['test'] "
            "keys (as baselines()); right after load() the "
            "test qrels values are replaced by None, so test qrels "
            "are never read; teacher.candidates and prepare "
            "still refuse test ids",
            "smoke": FT_SMOKE if smoke else None,
            "paid_calls": "none",
        },
        "queries": {},
        "pairs": {},
        "teacher_runs": {},
        "seconds": {},
        "losses": {},
        "checks": {},
    }
    _save(out, path)

    sets, test, td = {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        d["qrels"]["test"] = dict.fromkeys(d["qrels"]["test"])
        train = list(d["qrels"]["train"])
        sets[name] = s = prepare(
            d,
            name,
            train[: FT_SMOKE["train"]] if smoke else train,
            ENSEMBLE,
            f"{name}-train",
        )
        tq = (
            list(d["qrels"]["test"])[: FT_SMOKE["test"]]
            if smoke
            else list(d["qrels"]["test"])
        )
        texts = [d["queries"][q] for q in tq]
        test[name] = {
            "qids": tq,
            "texts": texts,
            "bm25": bm25(d["docs"], texts),
        }
        td[name] = {
            "queries": d["queries"],
            "doc_ids": d["doc_ids"],
            "docs": d["docs"],
        }
        out["queries"][name] = {
            "train": len(s["texts"]),
            "dev": len(s["dev_qids"]),
            "test": len(tq),
        }
        print(name, "ready", out["queries"][name], flush=True)
    del d
    out["seconds"]["prepare"] = time.time() - t0
    _save(out, path)

    t0 = time.time()
    model = student(0)

    def enc(texts):
        """Encode query texts as normalized embeddings (numpy)."""
        return model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {
        n: {
            "train": enc(s["texts"]),
            "dev": enc(s["dev_texts"]),
            "test": enc(test[n]["texts"]),
        }
        for n, s in sets.items()
    }
    model = None
    free = {}
    for n, s in sets.items():
        free[n], out["losses"][n] = fit_free(base[n]["train"], s)
    keys = torch.from_numpy(
        np.concatenate([base[n]["train"] for n in DATASETS])
    )
    res = torch.from_numpy(
        np.concatenate([free[n] - base[n]["train"] for n in DATASETS])
    )
    del free

    def mem(q):
        """Return query embeddings with the memory added."""
        return torch.cat(
            [
                memory(
                    c,
                    c,
                    keys,
                    res,
                    RR_MEMORY["k"],
                    RR_MEMORY["lam"],
                    temp=RR_MEMORY["temp"],
                )
                for c in torch.from_numpy(q).split(1000)
            ]
        ).numpy()

    out["seconds"]["base_and_free"] = time.time() - t0

    t0 = time.time()

    def m100(pq, ids):
        """Return 100 x the mean of pq over ids."""
        return 100 * mean(pq[x] for x in ids)

    stages = {sp: {first: {} for first in firsts} for sp in ["dev", "test"]}
    alpha = {first: {} for first in firsts}
    sweep_dev = {}
    for n, s in sets.items():
        nd = FT_SMOKE["dev"] if smoke else len(s["dev_qids"])
        emb = {
            sp: {"hybrid": base[n][sp], "hybrid_memory": mem(base[n][sp])}
            for sp in ["dev", "test"]
        }
        for first in firsts:
            sw = sweep(
                emb["dev"][first],
                s["dev_bm25"],
                s["dev_qids"],
                s,
                s["dev_qrels"],
            )
            a = alpha[first][n] = max(
                ALPHAS, key=lambda x: m100(sw[x], s["dev_qids"])
            )
            sweep_dev[(first, n)] = sw[a]
            stages["dev"][first][n] = (
                s["dev_qids"][:nd],
                *first_stage_top(
                    emb["dev"][first][:nd], s["dev_bm25"][:nd], s, a, k
                ),
            )
            stages["test"][first][n] = (
                test[n]["qids"],
                *first_stage_top(emb["test"][first], test[n]["bm25"], s, a, k),
            )
        print(
            n,
            "first stages",
            alpha["hybrid"][n],
            alpha["hybrid_memory"][n],
            f"{time.time() - t0:.0f} s",
            flush=True,
        )
    del base, keys, res
    out["alpha"] = alpha
    with open("runs/rerank_dev.json") as f:
        rr = json.load(f)
    out["checks"]["alpha_full_dev_vs_rerank_dev_select"] = {
        "full_dev": alpha,
        "select_rerank_dev": rr["alpha"],
        "same": alpha == rr["alpha"],
    }
    out["seconds"]["first_stages"] = time.time() - t0
    _save(out, path)

    t0 = time.time()
    if smoke:
        _gpl_smoke_teachers()
    tmat = {sp: {n: {} for n in DATASETS} for sp in ["dev", "test"]}
    for t, m in tnames.items():
        for sp in ["dev", "test"]:
            for n in DATASETS:
                cands = {}
                for first in firsts:
                    for q, ids in zip(*stages[sp][first][n][:2]):
                        cands.setdefault(q, {}).update(dict.fromkeys(ids))
                n_pairs, t1 = sum(map(len, cands.values())), time.time()
                _, st = teacher_run(
                    m, td[n], cands, f"{n}-final-{sp}", strict=False
                )
                run, _ = teacher_run(m, td[n], cands, f"{n}-final-{sp}")
                got = sum(map(len, run.values()))
                if got != n_pairs:
                    raise RuntimeError(
                        f"{t} {n} {sp}: {n_pairs - got} of {n_pairs} "
                        "pairs missing after scoring"
                    )
                tmat[sp][n][t] = run
                out["pairs"].setdefault(sp, {})[n] = {
                    "pairs": n_pairs,
                    "questions": len(cands),
                    "missing_after_scoring": 0,
                }
                out["teacher_runs"].setdefault(t, {}).setdefault(sp, {})[n] = {
                    **st,
                    "wall_seconds": time.time() - t1,
                    "pairs_per_second": st["scored"] / st["seconds"]
                    if st["seconds"]
                    else None,
                }
                _save(out, path)
                print(t, sp, n, out["teacher_runs"][t][sp][n], flush=True)
    out["seconds"]["teacher"] = time.time() - t0

    t0 = time.time()

    def tmats(sp, n):
        """Return the teacher score matrices.

        Return {first: {teacher: [n, k] scores}} over each first stage's
        lists.
        """
        r = {}
        for first in firsts:
            qids, ids, _ = stages[sp][first][n]
            r[first] = {
                t: np.array(
                    [
                        [tmat[sp][n][t][q][doc] for doc in i]
                        for q, i in zip(qids, ids)
                    ]
                )
                for t in tnames
            }
            ones = torch.ones(r[first]["gte"].shape, dtype=torch.bool)

            def z(x):
                """Return per-row z-scores of x."""
                return zrows(torch.from_numpy(x), ones).numpy()

            r[first]["ensemble"] = (
                z(r[first]["gte"]) + z(r[first]["granite"])
            ) / 2
        return r

    def orders(sp, n, beta):
        """Return the column order of every arm.

        Return {arm: [n, k] column order into first_of(arm)'s list} and
        the cascade pick.
        """
        tm, fs = (
            tmats(sp, n),
            {first: stages[sp][first][n][2] for first in firsts},
        )
        ident = np.broadcast_to(np.arange(k), fs["hybrid"].shape)
        o = {
            "hybrid": ident,
            "hybrid_memory": ident,
            "rerank_gte": fuse_order(fs["hybrid"], tm["hybrid"]["gte"], 1.0),
            "rerank_ensemble": fuse_order(
                fs["hybrid"], tm["hybrid"]["ensemble"], 1.0
            ),
        }
        for a, (first, t) in FT_FUSE.items():
            o[a] = (
                {b: fuse_order(fs[first], tm[first][t], b) for b in RR_BETAS}
                if beta is None
                else fuse_order(fs[first], tm[first][t], beta[a][n])
            )
        u = uncertainty(fs["hybrid"])[FT_CASCADE["signal"]]
        pick = cascade(
            np.zeros(len(u)), np.ones(len(u)), u, FT_CASCADE["f"]
        ).astype(bool)
        if beta is not None:
            o[FT_CASCADE["arm"]] = np.where(
                pick[:, None], o[FT_CASCADE["fused"]], ident
            )
        return o, u, pick

    def ranked(sp, n, a, order):
        """Return ranked doc id lists of arm a."""
        qids, ids, _ = stages[sp][first_of(a)][n]
        return {q: [i[j] for j in r] for q, i, r in zip(qids, ids, order)}

    dev_qrels = {n: s["dev_qrels"] for n, s in sets.items()}
    beta, curve = {a: {} for a in FT_FUSE}, {a: {} for a in FT_FUSE}
    for n in DATASETS:
        o, _, _ = orders("dev", n, None)
        for a in FT_FUSE:
            cur = {
                b: ranked_ndcg(ranked("dev", n, a, o[a][b]), dev_qrels[n])
                for b in RR_BETAS
            }
            curve[a][n] = {
                str(b): 100 * mean(v.values()) for b, v in cur.items()
            }
            beta[a][n] = max(RR_BETAS, key=lambda b: mean(cur[b].values()))
    out["beta"], out["dev_beta_curves"] = beta, curve
    out["checks"]["beta_full_dev_vs_rerank_dev_select"] = {
        a: {"full_dev": beta[a], "select_rerank_dev": rr["beta"][a]["select"]}
        for a in FT_FUSE
    }

    dev_pq, out["lists"], out["cascade_changed"] = (
        {a: {} for a in FT_ARMS},
        {sp: {} for sp in list_splits},
        {},
    )
    for sp in ["dev", "test"]:
        for n in DATASETS:
            o, u, pick = orders(sp, n, beta)
            ranks = {a: ranked(sp, n, a, o[a]) for a in FT_ARMS}
            changed = sum(
                ranks[FT_CASCADE["arm"]][q] != ranks["hybrid"][q]
                for q in ranks["hybrid"]
            )
            out["cascade_changed"].setdefault(sp, {})[n] = {
                "fused": int(pick.sum()),
                "of": len(pick),
                "list_differs": changed,
            }
            if sp == "dev":
                for a in FT_ARMS:
                    dev_pq[a][n] = ranked_ndcg(ranks[a], dev_qrels[n])
            if sp in list_splits:
                cand = {
                    first: dict(
                        zip(stages[sp][first][n][0], stages[sp][first][n][1])
                    )
                    for first in firsts
                }
                out["lists"][sp][n] = {
                    q: {
                        "candidates": {
                            first: cand[first][q] for first in firsts
                        },
                        "margin": round(float(u[i]), 6),
                        "cascade_fused": bool(pick[i]),
                        "arms": {a: ranks[a][q] for a in FT_ARMS},
                    }
                    for i, q in enumerate(stages[sp]["hybrid"][n][0])
                }

    def macro(p):
        """Return 100 x the mean per dataset and macro."""
        return {
            **{n: 100 * mean(p[n].values()) for n in DATASETS},
            "macro": mean(100 * mean(p[n].values()) for n in DATASETS),
        }

    out["dev_ndcg10"] = {a: macro(dev_pq[a]) for a in FT_ARMS}
    out["dev_per_query"] = {
        a: {n: {q: round(v, 6) for q, v in by.items()} for n, by in p.items()}
        for a, p in dev_pq.items()
    }
    rr_pq = rr["per_query"]["dev"]
    out["checks"]["dev_vs_rerank_dev"] = {
        a: {
            n: {
                "final_frozen": 100 * mean(dev_pq[a][n].values()),
                "rerank_dev": 100 * mean(rr_pq[a][n][q] for q in dev_pq[a][n]),
                "diff": 100
                * mean(dev_pq[a][n][q] - rr_pq[a][n][q] for q in dev_pq[a][n]),
            }
            for n in DATASETS
        }
        for a in FT_ARMS
        if a in rr_pq
    }
    out["checks"]["dev_hybrid_top_k_vs_sweep_max_abs_diff"] = {
        f"{first} {n}": max(
            abs(dev_pq[first][n][q] - sweep_dev[(first, n)][q])
            for q in dev_pq[first][n]
        )
        for first in firsts
        for n in DATASETS
    }
    out["checks"]["beta0_vs_first_stage_dev"] = {
        a: {
            n: curve[a][n]["0.0"] - out["dev_ndcg10"][FT_FUSE[a][0]][n]
            for n in DATASETS
        }
        for a in FT_FUSE
    }
    out["seconds"]["orders"] = time.time() - t0
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()

    print("alpha", alpha, "\nbeta", beta)
    print(f"{'arm':<30}" + "".join(f"{n:>10}" for n in [*DATASETS, "macro"]))
    for a, v in out["dev_ndcg10"].items():
        print(
            f"{a:<30}"
            + "".join(f"{v[n]:>10.2f}" for n in [*DATASETS, "macro"])
        )
    print(
        "checks",
        {c: v for c, v in out["checks"].items() if c != "dev_vs_rerank_dev"},
    )
    print(
        "dev fuse_gte vs rerank_dev",
        {
            n: round(v["diff"], 3)
            for n, v in out["checks"]["dev_vs_rerank_dev"]["fuse_gte"].items()
        },
    )
    print("pairs", out["pairs"], "\ncascade", out["cascade_changed"])
    print(
        f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM "
        f"{out['peak_ram_gb']:.2f} GB, "
        f"{out['seconds']['total'] / 60:.1f} min"
    )


def _final_guards(out_path, frozen_path, prereg_path, dirty):
    """Refuse final-test unless its preconditions hold.

    final-test refuses to run if out_path exists, if the tree is dirty,
    or if prereg_path does not hold exactly one line `frozen_sha256:
    <hex>` equal to the sha256 of frozen_path. Returns the sha256 of
    prereg_path.
    """
    import re

    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists: the test is read once")
    if dirty:
        raise RuntimeError("git tree is dirty (outside runs/): commit first")
    with open(prereg_path, encoding="utf-8") as f:
        found = re.findall(
            r"^frozen_sha256:\s*([0-9a-f]{64})\s*$", f.read(), re.M
        )
    sha = _sha256(frozen_path)
    if found != [sha]:
        raise ValueError(
            f"{prereg_path} frozen_sha256 {found} does not match "
            f"{frozen_path} ({sha})"
        )
    return _sha256(prereg_path)


def final_test(smoke=False):
    """Read the test qrels once and score every frozen arm.

    The only reader of the test qrels: per-query nDCG@10 of every frozen
    arm (ranked_ndcg of runs/final_frozen.json's lists), primary
    fuse_gte vs hybrid and every other arm vs hybrid (paired_stats:
    delta per dataset and macro with weights 1 / (3 n_dataset),
    sign-flip p with 10,000 permutations seed 0, 95% CI), Holm over the
    secondaries' macro p. Refuses to run twice, on a dirty tree, or
    without the matching frozen_sha256 line in docs/preregistration.md.
    smoke: cache/final_frozen_smoke.json's dev lists stand in for test
    (dev qrels), guards skipped, test qrels never read.

    Under --smoke dev stands in for test, so the test qrels are never
    touched. Outside smoke a check reads the phase 1 hybrid on the same
    test questions (its alpha was also picked on the whole dev).
    """
    from statistics import mean

    from moe_lora.data import DATASETS, load

    frozen_path = "cache/final_frozen_smoke.json" if smoke else FT_FROZEN
    path = "cache/final_test_smoke.json" if smoke else FT_OUT
    dirty = bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs"))
    if smoke:
        print(
            "smoke: guards skipped (existing output, dirty tree, "
            "preregistration sha256); dev questions stand in for "
            "test"
        )
        prereg = None
    else:
        prereg = {
            "path": FT_PREREG,
            "sha256": _final_guards(path, frozen_path, FT_PREREG, dirty),
            "commit": _git("log", "-1", "--format=%H", "--", FT_PREREG),
        }
    with open(frozen_path) as f:
        fr = json.load(f)
    sp = "dev" if smoke else "test"
    arms = fr["arms"]
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "smoke": smoke,
        "preregistration": prereg,
        "frozen": {
            "path": frozen_path,
            "sha256": _sha256(frozen_path),
            "git_commit": fr["git_commit"],
            "git_dirty": fr["git_dirty"],
        },
        "alpha": fr["alpha"],
        "beta": fr["beta"],
        "arms": arms,
        "primary": FT_PRIMARY,
        "reference": FT_REF,
        "settings": {
            "evaluated": f"{sp} questions of the frozen lists"
            + (" (dev as test: smoke)" if smoke else ""),
            "metric": "nDCG@10 (pytrec_eval) of each arm's frozen ranked "
            "list, scored by rank (ranked_ndcg)",
            "stats": "paired_stats vs hybrid: delta x100 per dataset and "
            "macro (mean of the per-dataset deltas = "
            "questions weighted 1 / (3 n_dataset)), 95% normal CI, "
            "paired sign-flip p (10,000 permutations, seed 0)",
            "secondary": "every arm but hybrid and fuse_gte; Holm correction "
            "over their macro p (p_holm)",
            "test_qrels": "never read (smoke)"
            if smoke
            else "read here only, once",
        },
    }
    pq = {a: {} for a in arms}
    for n in DATASETS:
        d = load(n)
        if smoke:
            d["qrels"].pop("test")
        qrels, lists = d["qrels"][sp], fr["lists"][sp][n]
        if not smoke and set(lists) != set(qrels):
            raise ValueError(
                f"{n}: frozen test questions differ from the test qrels"
            )
        for a in arms:
            pq[a][n] = ranked_ndcg(
                {q: v["arms"][a] for q, v in lists.items()}, qrels
            )
    del d
    qids = {n: list(fr["lists"][sp][n]) for n in DATASETS}
    out["ndcg10"] = {
        a: {
            **{n: 100 * mean(pq[a][n].values()) for n in DATASETS},
            "macro": mean(100 * mean(pq[a][n].values()) for n in DATASETS),
        }
        for a in arms
    }
    out["primary_stats"] = paired_stats(pq[FT_PRIMARY], pq[FT_REF], qids)
    sec = [a for a in arms if a not in (FT_REF, FT_PRIMARY)]
    out["secondary_stats"] = {
        a: paired_stats(pq[a], pq[FT_REF], qids) for a in sec
    }
    for a, p in zip(
        sec, holm([out["secondary_stats"][a]["macro"]["p"] for a in sec])
    ):
        out["secondary_stats"][a]["macro"]["p_holm"] = p
    out["per_query"] = {
        a: {n: {q: round(v, 6) for q, v in by.items()} for n, by in p.items()}
        for a, p in pq.items()
    }
    if not smoke:
        with open("runs/baselines.json") as f:
            b = json.load(f)
        out["checks"] = {
            "hybrid_vs_baselines": {
                n: {
                    "alpha_frozen": fr["alpha"]["hybrid"][n],
                    "alpha_baselines": b["alpha"]["dense+bm25_convex"][n],
                    "comparable": fr["alpha"]["hybrid"][n]
                    == b["alpha"]["dense+bm25_convex"][n],
                    "final_test": out["ndcg10"][FT_REF][n],
                    "baselines": b["ndcg10_test"]["dense+bm25_convex"][n],
                    "diff": out["ndcg10"][FT_REF][n]
                    - b["ndcg10_test"]["dense+bm25_convex"][n],
                }
                for n in DATASETS
            }
        }
        if os.path.exists(path):
            raise FileExistsError(path)
    _save(out, path)

    r = out["primary_stats"]["macro"]
    print(
        f"PRIMARY {FT_PRIMARY} vs {FT_REF}: macro {r['gain']:+.2f} "
        f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] p {r['p']:.4f} |",
        {n: round(out["primary_stats"][n]["gain"], 2) for n in DATASETS},
    )
    for a in sec:
        r = out["secondary_stats"][a]["macro"]
        print(
            f"{a:<30} macro {r['gain']:+.2f} [{r['ci95'][0]:.2f}, "
            f"{r['ci95'][1]:.2f}] p {r['p']:.4f} p_holm "
            f"{r['p_holm']:.4f}"
        )
    print(f"{'arm':<30}" + "".join(f"{n:>10}" for n in [*DATASETS, "macro"]))
    for a, v in out["ndcg10"].items():
        print(
            f"{a:<30}"
            + "".join(f"{v[n]:>10.2f}" for n in [*DATASETS, "macro"])
        )
    if "checks" in out:
        print("checks", out["checks"])


E5_MODEL, E5_REVISION = (
    "intfloat/e5-small-v2",
    "ffb93f3bd4047442299a41ebb6fa998a38507c52",
)
E5_QUERY, E5_PASSAGE = "query: ", "passage: "
E5_RULE = (
    "Pre-registered before the memory-encoder run, memory fixed at "
    "RR_MEMORY (no grid): the finding 'the memory gains in dense "
    "retrieval and the gain vanishes in the hybrid' replicates on "
    "e5-small-v2 if the dense LOO macro gain has its 95% CI above 0 "
    "AND the hybrid LOO macro gain is below half of the dense LOO "
    "macro gain."
)


def memory_encoder():
    """Repeat the memory's dense-vs-hybrid result on e5-small-v2.

    The A1 finding (memory_lab: LOO +0.94 dense, +0.08 hybrid) on a
    second encoder family, as lora_k1_base swapped the encoder: the
    candidates and teacher targets stay those of prepare() (ensemble
    z-scores over the bge-small hybrid top-50, all cached, no new pair
    scored); the documents are re-embedded by e5-small-v2 ("passage: "
    prefix, index.doc_embeddings) and the questions too ("query: ").
    Base = e5 itself; free vectors by experts.fit_free (defaults);
    pooled log of the three train sets; experts.memory at RR_MEMORY,
    fixed, no grid. Hybrid alpha per dataset: best whole-dev nDCG@10 of
    the base e5 hybrid over index.ALPHAS (first wins ties), as the
    bge-small hybrid's alpha was picked; both arms use it. Reported: the
    report half of dev (descriptive; alpha saw it) and LOO over the
    train questions (own log row masked), dense and hybrid, with
    paired_stats; the lambda 0 check; E5_RULE, saved before any result.
    """
    cap_vram()
    from statistics import mean

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE
    from moe_lora.experts import fit_free, memory, prepare
    from moe_lora.index import (
        ALPHAS,
        DENSE_BATCH,
        MAX_LENGTH,
        bm25,
        doc_embeddings,
    )
    from moe_lora.teacher import ENSEMBLE

    path = "runs/memory_encoder_e5.json"
    start = t0 = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "encoder": {"model": E5_MODEL, "revision": E5_REVISION},
        "memory": RR_MEMORY,
        "rule": E5_RULE,
        "settings": {
            "candidates": "prepare(): ensemble z-scores over the bge-small "
            "hybrid top-50 of the train questions (teacher cache only)",
            "encoder": f"{E5_MODEL}: documents '{E5_PASSAGE}' + text, "
            f"questions '{E5_QUERY}' + text, normalized, max length "
            f"{MAX_LENGTH}",
            "memory": "fit_free defaults; pooled log keys = base train "
            f"embeddings, residuals = free - base; memory at {RR_MEMORY}",
            "alpha": "per dataset, best whole-dev nDCG@10 of the base e5 "
            "hybrid over ALPHAS, first wins ties; both arms",
            "report": "dev report half; descriptive (alpha picked on the "
            "whole dev)",
            "loo": "every train question, its own log row masked; train "
            "qrels for evaluation only",
            "stats": "paired_stats (gain x100, 95% normal CI, sign-flip p "
            "10,000 seed 0, macro weights 1 / (3 n_dataset))",
        },
        "queries_train": {},
        "missing_pairs": {},
        "seconds": {},
        "losses": {},
    }
    _save(out, path)
    sets, halves, train_bm25, train_qrels = {}, {}, {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        s = sets[name] = prepare(
            d, name, list(d["qrels"]["train"]), ENSEMBLE, f"{name}-train"
        )
        docs = doc_embeddings(
            E5_MODEL, E5_REVISION, name, [E5_PASSAGE + x for x in d["docs"]]
        )
        s["docs"], s["docs_t"] = docs, torch.from_numpy(docs).to(DEVICE)
        halves[name] = dev_halves(name, s["dev_qids"])
        train_bm25[name] = bm25(d["docs"], s["texts"])
        train_qrels[name] = {q: d["qrels"]["train"][q] for q in s["qids"]}
        out["queries_train"][name] = len(s["texts"])
        out["missing_pairs"][name] = s["missing_pairs"]
        print(name, "ready", docs.shape, flush=True)
    del d
    peak_memory()
    out["seconds"]["prepare"] = time.time() - t0

    t0 = time.time()
    model = SentenceTransformer(E5_MODEL, revision=E5_REVISION, device=DEVICE)
    model.max_seq_length = MAX_LENGTH

    def enc(texts):
        """Encode question texts with the e5 query prefix (numpy)."""
        return model.encode(
            texts,
            prompt=E5_QUERY,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    base = {n: (enc(s["dev_texts"]), enc(s["texts"])) for n, s in sets.items()}
    model = None
    free = {}
    for n, s in sets.items():
        free[n], out["losses"][n] = fit_free(base[n][1], s)
    keys = torch.from_numpy(np.concatenate([base[n][1] for n in DATASETS]))
    res = torch.from_numpy(
        np.concatenate([free[n] - base[n][1] for n in DATASETS])
    )
    offset = dict(
        zip(
            DATASETS,
            np.cumsum(
                [0] + [len(sets[n]["texts"]) for n in DATASETS]
            ).tolist(),
        )
    )
    out["seconds"]["base_and_free"] = time.time() - t0
    print("free fit loss", out["losses"], flush=True)

    def mem(e, mask=None, lam=RR_MEMORY["lam"]):
        """Return embeddings e moved by the memory (numpy in and out)."""
        x = torch.from_numpy(e)
        return memory(
            x,
            x,
            keys,
            res,
            RR_MEMORY["k"],
            lam,
            RR_MEMORY["temp"],
            mask,
        ).numpy()

    t0 = time.time()
    alpha, dev = (
        {},
        {m: {"base": {}, "memory": {}} for m in ["dense", "hybrid"]},
    )
    lam0 = 0.0
    for n, s in sets.items():
        args = (s["dev_bm25"], s["dev_qids"], s, s["dev_qrels"])
        sw = sweep(base[n][0], *args, dense=True)
        a = alpha[n] = max(
            ALPHAS, key=lambda x: mean(sw[x][q] for q in s["dev_qids"])
        )
        dev["dense"]["base"][n], dev["hybrid"]["base"][n] = sw["dense"], sw[a]
        sm = sweep(mem(base[n][0]), *args, alphas=[a], dense=True)
        dev["dense"]["memory"][n], dev["hybrid"]["memory"][n] = (
            sm["dense"],
            sm[a],
        )
        z = sweep(mem(base[n][0], lam=0.0), *args, alphas=[a], dense=True)
        lam0 = max(
            lam0, *(abs(z["dense"][q] - sw["dense"][q]) for q in sw["dense"])
        )
    out["alpha"], out["check_lambda0"] = alpha, lam0
    report = {n: halves[n]["report"] for n in DATASETS}
    out["base_dev_macro"] = {
        m: mean(100 * mean(dev[m]["base"][n].values()) for n in DATASETS)
        for m in dev
    }
    out["report"] = {
        m: paired_stats(dev[m]["memory"], dev[m]["base"], report) for m in dev
    }
    out["seconds"]["dev"] = time.time() - t0
    _save(out, path)
    print("alpha", alpha, "lambda0", lam0, "base dev", out["base_dev_macro"])

    t0 = time.time()
    loo = {m: {"base": {}, "memory": {}} for m in ["dense", "hybrid"]}
    for n, s in sets.items():
        args = (train_bm25[n], s["qids"], s, train_qrels[n])
        mask = loo_mask(
            torch.arange(offset[n], offset[n] + len(s["qids"])), len(keys)
        )
        b = sweep(base[n][1], *args, alphas=[alpha[n]], dense=True)
        m = sweep(mem(base[n][1], mask), *args, alphas=[alpha[n]], dense=True)
        loo["dense"]["base"][n], loo["hybrid"]["base"][n] = (
            b["dense"],
            b[alpha[n]],
        )
        loo["dense"]["memory"][n], loo["hybrid"]["memory"][n] = (
            m["dense"],
            m[alpha[n]],
        )
        print(n, "loo done", flush=True)
    all_train = {n: s["qids"] for n, s in sets.items()}
    out["loo"] = {
        m: paired_stats(loo[m]["memory"], loo[m]["base"], all_train)
        for m in loo
    }
    out["seconds"]["loo"] = time.time() - t0
    dg, hg = out["loo"]["dense"]["macro"], out["loo"]["hybrid"]["macro"]
    out["rule_result"] = {
        "dense_ci_above_0": dg["ci95"][0] > 0,
        "hybrid_below_half_dense": hg["gain"] < dg["gain"] / 2,
        "replicates": dg["ci95"][0] > 0 and hg["gain"] < dg["gain"] / 2,
    }
    with open("runs/memory_lab_ensemble.json") as f:
        ref = json.load(f)["loo"]
    out["reference_bge_small_loo"] = {
        m: {"gain": ref[m]["macro"]["gain"], "ci95": ref[m]["macro"]["ci95"]}
        for m in ["dense", "hybrid"]
    }
    out["per_query"] = {
        sp: {
            m: {
                arm: {
                    n: {q: round(v, 6) for q, v in by.items()}
                    for n, by in x.items()
                }
                for arm, x in v.items()
            }
            for m, v in r.items()
        }
        for sp, r in [("dev", dev), ("loo", loo)]
    }
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    for sp in ["report", "loo"]:
        for m in ["dense", "hybrid"]:
            r = out[sp][m]
            print(
                f"{sp:<7}{m:<7} macro {r['macro']['gain']:+.2f} "
                f"[{r['macro']['ci95'][0]:.2f}, {r['macro']['ci95'][1]:.2f}]"
                f" p {r['macro']['p']:.4f} |",
                {n: round(r[n]["gain"], 2) for n in DATASETS},
            )
    print(
        "rule",
        out["rule_result"],
        "| bge-small",
        out["reference_bge_small_loo"],
    )


EX_ALPHA, EX_BETA, EX_K = 0.7, 0.6, 50
EX_ARMS = ["hybrid", "rerank_gte", "fuse_gte", "cascade_margin_fuse_gte_0.5"]
EX_PRIMARY, EX_REF = "fuse_gte", "hybrid"
EX_SECONDARY = {
    "fuse_gte_vs_rerank_gte": ("fuse_gte", "rerank_gte"),
    "cascade_vs_hybrid": ("cascade_margin_fuse_gte_0.5", "hybrid"),
}
EX_HARNESS = ["bm25", "dense"]
EX_PUBLISHED = {
    "bm25": {
        "scidocs": 15.8,
        "arguana": 49.3,
        "trec-covid": 62.3,
        "touche2020": 33.1,
    },
    "dense": {
        "scidocs": 20.52,
        "arguana": 59.55,
        "trec-covid": 75.90,
        "touche2020": 26.04,
    },
}
EX_FROZEN, EX_OUT, EX_PREREG = (
    "runs/external_frozen.json",
    "runs/external_test.json",
    "docs/preregistration-external.md",
)
EX_SMOKE = {"datasets": ["arguana"], "questions": 4, "k": 10}


def _drop_same_id(run, qid, doc_ids, k):
    """Return the top-k doc ids of run without the query's own id.

    run {document index: score}; the BEIR / MTEB ignore_identical_ids
    rule, as in first_stage_top(qids=...).
    """
    keep = {i: v for i, v in run.items() if doc_ids[i] != qid}
    return [doc_ids[i] for i in sorted(keep, key=keep.get, reverse=True)[:k]]


def freeze_external(smoke=False):
    """Freeze every external-validation arm without reading any grade.

    The held-out datasets (data.EXTERNAL, docs/preregistration-
    external.md): bge-small dense + BM25 convex at EX_ALPHA, top EX_K
    (first_stage_top, the query's own id dropped), every pair scored by
    gte (score_pairs non-strict, then re-read strictly: nothing
    dropped), and the ranked lists of EX_ARMS: hybrid, rerank_gte
    (fuse_order beta 1), fuse_gte (beta EX_BETA) and the cascade that
    fuses only the half of the questions with the smallest first-stage
    margin (uncertainty, cascade). Also the BM25 and dense top-10 for
    the harness check against EX_PUBLISHED. Only the query ids of the
    test qrels are read (data.test_qids), never a grade. Saved after
    each dataset, Touché last: past the 8 GB RAM cap it raises and the
    other datasets stay on disk. smoke: EX_SMOKE (one small dataset, a
    few questions, top 10), written to cache/.
    """
    cap_vram()
    import numpy as np
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import EXTERNAL, load_external, test_qids
    from moe_lora.evaluate import DEVICE
    from moe_lora.index import (
        DENSE_BATCH,
        DENSE_MODEL,
        DENSE_QUERY_PROMPT,
        DENSE_REVISION,
        bm25,
        doc_embeddings,
        search,
    )
    from moe_lora.teacher import ENSEMBLE, teacher_run

    gte = ENSEMBLE[0]
    names = EX_SMOKE["datasets"] if smoke else list(EXTERNAL)
    k = EX_SMOKE["k"] if smoke else EX_K
    path = "cache/external_frozen_smoke.json" if smoke else EX_FROZEN
    start = time.time()
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(
            _git("status", "--porcelain", "-uall", "--", ".", ":!runs")
        ),
        "smoke": smoke,
        "datasets": {n: EXTERNAL[n] for n in names},
        "alpha": EX_ALPHA,
        "beta": EX_BETA,
        "k": k,
        "arms": EX_ARMS,
        "teacher": gte,
        "settings": {
            "first_stage": f"{DENSE_MODEL} (query prompt, fp32, "
            "normalized) top-1000 + BM25 (index.bm25) top-1000, "
            f"convex at alpha {EX_ALPHA}, top {k}; documents with the "
            "query's own id dropped (ignore_identical_ids)",
            "arms": "hybrid = first-stage order; rerank_gte = "
            "fuse_order beta 1; fuse_gte = fuse_order beta "
            f"{EX_BETA}; cascade_margin_fuse_gte_0.5 = fuse_gte on "
            "the half of the questions with the largest "
            "-(top-1 - top-10) first-stage score, hybrid elsewhere",
            "harness": "BM25 and dense top-10 per question, own id "
            "dropped, for the check against EX_PUBLISHED",
            "qrels": "grades never read; question ids from the test "
            "qrels file (data.test_qids)",
        },
        "questions": {},
        "pairs": {},
        "teacher_runs": {},
        "cascade_fused": {},
        "lists": {},
        "harness": {},
        "seconds": {},
    }
    _save(out, path)
    model = SentenceTransformer(
        DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE
    )
    for n in names:
        t0 = time.time()
        d = load_external(n, qrels=False)
        qids = test_qids(n)
        qids = qids[: EX_SMOKE["questions"]] if smoke else qids
        texts = [d["queries"][q] for q in qids]
        docs = doc_embeddings(DENSE_MODEL, DENSE_REVISION, n, d["docs"])
        q = model.encode(
            texts,
            prompt=DENSE_QUERY_PROMPT,
            batch_size=DENSE_BATCH,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        bm = bm25(d["docs"], texts)
        s = {"docs": docs, "doc_ids": d["doc_ids"]}
        ids, fs = first_stage_top(q, bm, s, EX_ALPHA, k, qids=qids)
        dn = search(q, docs, k=11)
        out["harness"][n] = {
            "bm25": {
                x: _drop_same_id(r, x, d["doc_ids"], 10)
                for x, r in zip(qids, bm)
            },
            "dense": {
                x: _drop_same_id(r, x, d["doc_ids"], 10)
                for x, r in zip(qids, dn)
            },
        }
        out["seconds"].setdefault("first_stage", {})[n] = time.time() - t0
        t0 = time.time()
        cands = {x: dict.fromkeys(i) for x, i in zip(qids, ids)}
        n_pairs = sum(map(len, cands.values()))
        _, st = teacher_run(gte, d, cands, f"{n}-external", strict=False)
        run, _ = teacher_run(gte, d, cands, f"{n}-external")
        if sum(map(len, run.values())) != n_pairs:
            raise RuntimeError(f"{n}: pairs missing after scoring")
        out["questions"][n], out["pairs"][n] = len(qids), n_pairs
        out["teacher_runs"][n] = {
            **st,
            "wall_seconds": time.time() - t0,
            "pairs_per_second": st["scored"] / st["seconds"]
            if st["seconds"]
            else None,
        }
        tm = np.array([[run[x][doc] for doc in i] for x, i in zip(qids, ids)])
        ident = np.broadcast_to(np.arange(k), fs.shape)
        fuse = fuse_order(fs, tm, EX_BETA)
        pick = cascade(
            np.zeros(len(qids)),
            np.ones(len(qids)),
            uncertainty(fs)["margin"],
            0.5,
        ).astype(bool)
        orders = {
            "hybrid": ident,
            "rerank_gte": fuse_order(fs, tm, 1.0),
            "fuse_gte": fuse,
            "cascade_margin_fuse_gte_0.5": np.where(
                pick[:, None], fuse, ident
            ),
        }
        out["lists"][n] = {
            x: {"arms": {a: [i[j] for j in o[r]] for a, o in orders.items()}}
            for r, (x, i) in enumerate(zip(qids, ids))
        }
        out["cascade_fused"][n] = int(pick.sum())
        out["seconds"].setdefault("teacher", {})[n] = time.time() - t0
        peak_memory()
        _save(out, path)
        print(n, len(qids), "questions", out["teacher_runs"][n], flush=True)
        del d, docs, bm, s
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    print("sha256", _sha256(path))


def external_test(smoke=False):
    """Read the external test grades once and score every frozen arm.

    The only reader of the external grades: per-query nDCG@10 of every
    arm of runs/external_frozen.json (ranked_ndcg), primary fuse_gte vs
    hybrid and EX_SECONDARY (paired_stats, macro weights 1 / (datasets
    x n_dataset), sign-flip p 10,000 permutations seed 0, 95% CI), Holm
    over the secondaries, and the BM25 / dense harness check against
    EX_PUBLISHED within TOLERANCE. Refuses to run twice, on a dirty
    tree, or without the matching frozen_sha256 line in
    docs/preregistration-external.md (_final_guards). smoke: the smoke
    frozen file, guards skipped, and stand-in grades (the hybrid's top
    document relevant): no grade is read, the numbers mean nothing.
    """
    from statistics import mean

    from moe_lora.data import load_external

    frozen_path = "cache/external_frozen_smoke.json" if smoke else EX_FROZEN
    path = "cache/external_test_smoke.json" if smoke else EX_OUT
    dirty = bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs"))
    prereg = (
        None
        if smoke
        else {
            "path": EX_PREREG,
            "sha256": _final_guards(path, frozen_path, EX_PREREG, dirty),
            "commit": _git("log", "-1", "--format=%H", "--", EX_PREREG),
        }
    )
    with open(frozen_path) as f:
        fr = json.load(f)
    names = list(fr["lists"])
    out = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "smoke": smoke,
        "preregistration": prereg,
        "frozen": {
            "path": frozen_path,
            "sha256": _sha256(frozen_path),
            "git_commit": fr["git_commit"],
            "git_dirty": fr["git_dirty"],
        },
        "datasets": names,
        "primary": EX_PRIMARY,
        "reference": EX_REF,
        "settings": {
            "metric": "nDCG@10 (pytrec_eval) of each frozen ranked list, "
            "scored by rank (ranked_ndcg)",
            "stats": "paired_stats: delta x100 per dataset and macro "
            "(questions weighted 1 / (datasets x n_dataset)), 95% "
            "normal CI, paired sign-flip p (10,000, seed 0)",
            "secondary": f"{EX_SECONDARY}; Holm over their macro p",
            "grades": "stand-in (smoke)" if smoke else "read here only, once",
        },
    }
    pq = {a: {} for a in [*EX_ARMS, *EX_HARNESS]}
    for n in names:
        lists = fr["lists"][n]
        if smoke:
            qrels = {q: {v["arms"]["hybrid"][0]: 1} for q, v in lists.items()}
        else:
            qrels = load_external(n)["qrels"]["test"]
            if set(lists) != set(qrels):
                raise ValueError(f"{n}: frozen questions differ from qrels")
        for a in EX_ARMS:
            pq[a][n] = ranked_ndcg(
                {q: v["arms"][a] for q, v in lists.items()}, qrels
            )
        for h in EX_HARNESS:
            pq[h][n] = ranked_ndcg(fr["harness"][n][h], qrels)
    qids = {n: list(fr["lists"][n]) for n in names}
    out["ndcg10"] = {
        a: {
            **{n: 100 * mean(pq[a][n].values()) for n in names},
            "macro": mean(100 * mean(pq[a][n].values()) for n in names),
        }
        for a in pq
    }
    out["primary_stats"] = paired_stats(pq[EX_PRIMARY], pq[EX_REF], qids)
    out["secondary_stats"] = {
        c: paired_stats(pq[a], pq[b], qids)
        for c, (a, b) in EX_SECONDARY.items()
    }
    for c, p in zip(
        EX_SECONDARY,
        holm([out["secondary_stats"][c]["macro"]["p"] for c in EX_SECONDARY]),
    ):
        out["secondary_stats"][c]["macro"]["p_holm"] = p
    out["harness_check"] = {
        h: {
            n: {
                "here": out["ndcg10"][h][n],
                "published": EX_PUBLISHED[h][n],
                "diff": out["ndcg10"][h][n] - EX_PUBLISHED[h][n],
                "pass": abs(out["ndcg10"][h][n] - EX_PUBLISHED[h][n])
                <= TOLERANCE,
            }
            for n in names
        }
        for h in EX_HARNESS
    }
    out["per_query"] = {
        a: {n: {q: round(v, 6) for q, v in by.items()} for n, by in p.items()}
        for a, p in pq.items()
    }
    if not smoke and os.path.exists(path):
        raise FileExistsError(path)
    _save(out, path)

    r = out["primary_stats"]["macro"]
    print(
        f"PRIMARY {EX_PRIMARY} vs {EX_REF}: macro {r['gain']:+.2f} "
        f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] p {r['p']:.4f} |",
        {n: round(out["primary_stats"][n]["gain"], 2) for n in names},
    )
    for c in EX_SECONDARY:
        r = out["secondary_stats"][c]["macro"]
        print(
            f"{c:<26} macro {r['gain']:+.2f} [{r['ci95'][0]:.2f}, "
            f"{r['ci95'][1]:.2f}] p {r['p']:.4f} p_holm {r['p_holm']:.4f}"
        )
    print(f"{'arm':<30}" + "".join(f"{n:>12}" for n in [*names, "macro"]))
    for a, v in out["ndcg10"].items():
        print(
            f"{a:<30}" + "".join(f"{v[n]:>12.2f}" for n in [*names, "macro"])
        )
    print("harness", out["harness_check"])


def _git(*args):
    """Return the stripped stdout of a git command."""
    return subprocess.run(
        ["git", *args], capture_output=True, text=True
    ).stdout.strip()


def _save(out, path):
    """Write out to path atomically, with the memory peaks so far.

    Write out as it stands (overwriting path), with the memory peaks so
    far: a run that dies later still leaves its finished parts on disk.

    The file is written to a temporary path and renamed, so a kill
    mid-write leaves the previous file, not a truncated one.
    """
    out.update(peak_memory(check=False))
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)


def _sha256(path):
    """Return the sha256 hex digest of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "baselines",
            "teacher-dev",
            "label-train",
            "lora-k1",
            "drift",
            "fusion-dev",
            "lora-3b",
            "memory-moe",
            "free-ceiling",
            "fit-diag",
            "query-baselines",
            "twostage-scaled",
            "cpu-timing",
            "memory-lab",
            "lora-supervised",
            "lora-k1-base",
            "both-towers",
            "k1-dropout",
            "output-adapter",
            "memory-variants",
            "memory-diagnostics",
            "rerank-dev",
            "label-quality",
            "label-curve",
            "gpl-data",
            "gpl-train",
            "freeze-test",
            "final-test",
            "freeze-external",
            "external-test",
            "memory-encoder",
        ],
    )
    parser.add_argument(
        "--teachers",
        choices=list(K1_TEACHERS),
        default="ensemble",
        help="lora-k1, drift, lora-3b, memory-moe, free-ceiling, "
        "fit-diag, twostage-scaled and memory-lab only",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="lora-k1-base, both-towers, label-curve, gpl-data, "
        "gpl-train, freeze-test, final-test, freeze-external and "
        "external-test only: a crash check on a small subsample",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="output-adapter only: equal batches per dataset, at the "
        "existing pick",
    )
    args = parser.parse_args()
    if args.smoke and args.command not in [
        "lora-k1-base",
        "both-towers",
        "label-curve",
        "gpl-data",
        "gpl-train",
        "freeze-test",
        "final-test",
        "freeze-external",
        "external-test",
    ]:
        parser.error(
            "--smoke is for lora-k1-base, both-towers, label-curve, "
            "gpl-data, gpl-train, freeze-test, final-test, "
            "freeze-external and external-test only"
        )
    if args.balanced and args.command != "output-adapter":
        parser.error("--balanced is for output-adapter only")
    {
        "baselines": baselines,
        "teacher-dev": teacher_dev,
        "label-train": label_train,
        "fusion-dev": fusion_dev,
        "lora-k1": lambda: lora_k1(args.teachers),
        "drift": lambda: drift(args.teachers),
        "lora-3b": lambda: lora_3b(args.teachers),
        "memory-moe": lambda: memory_moe(args.teachers),
        "free-ceiling": lambda: free_ceiling(args.teachers),
        "fit-diag": lambda: fit_diag(args.teachers),
        "query-baselines": query_baselines,
        "twostage-scaled": lambda: twostage_scaled(args.teachers),
        "cpu-timing": cpu_timing,
        "memory-lab": lambda: memory_lab(args.teachers),
        "lora-supervised": lora_supervised,
        "lora-k1-base": lambda: lora_k1_base(args.smoke),
        "both-towers": lambda: both_towers(args.smoke),
        "k1-dropout": k1_dropout,
        "output-adapter": lambda: output_adapter(args.balanced),
        "memory-variants": memory_variants,
        "memory-diagnostics": memory_diagnostics,
        "rerank-dev": rerank_dev,
        "label-quality": label_quality,
        "label-curve": lambda: label_curve(args.smoke),
        "gpl-data": lambda: gpl_data(args.smoke),
        "gpl-train": lambda: gpl_train(args.smoke),
        "freeze-test": lambda: freeze_test(args.smoke),
        "final-test": lambda: final_test(args.smoke),
        "freeze-external": lambda: freeze_external(args.smoke),
        "external-test": lambda: external_test(args.smoke),
        "memory-encoder": memory_encoder,
    }[args.command]()
