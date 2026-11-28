import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from importlib.metadata import version

from moe_lora.evaluate import cap_vram, ndcg10, peak_memory, pick_weight

# Published nDCG@10 on the test split: bm25s paper (arXiv 2407.03618, Table 3, Lucene k1=1.5
# b=0.75), bge-small-en-v1.5 and opensearch doc-v3-distill model cards.
PUBLISHED = {
    "bm25": {"nfcorpus": 32.1, "scifact": 68.7, "fiqa": 25.1},
    "dense": {"nfcorpus": 34.3, "scifact": 71.3, "fiqa": 40.3},
    "sparse": {"nfcorpus": 34.5, "scifact": 70.8, "fiqa": 35.6},
}
GATED = ["bm25", "dense"]
TOLERANCE = 0.5
LIBS = ["torch", "sentence-transformers", "transformers", "bm25s", "PyStemmer", "datasets", "pytrec-eval-terrier", "numpy", "scipy", "peft"]


def baselines():
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import bm25, convex, dense, dev_alpha, learned_sparse, rrf, to_run

    out = {"ndcg10_test": {}, "per_query_test": {}, "alpha": {}, "ndcg10_dev_at_alpha": {}, "queries": {}, "corpus": {},
           "dropped_duplicate_queries": {}, "seconds": {}}
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        out["corpus"][name] = len(d["docs"])
        out["queries"][name] = {s: len(q) for s, q in d["qrels"].items()}
        out["dropped_duplicate_queries"][name] = d["dropped"]
        dev, test = d["qrels"]["dev"], d["qrels"]["test"]
        qids = list(dev) + list(test)  # dev and test in one pass; documents are encoded once
        texts = [d["queries"][q] for q in qids]
        seconds = {"load": time.time() - t0}

        results = {}
        for system, fn in [("bm25", lambda: bm25(d["docs"], texts)),
                           ("dense", lambda: dense(d["docs"], texts, name)),
                           ("sparse", lambda: learned_sparse(d["docs"], texts, name))]:
            t0 = time.time()
            results[system] = fn()
            seconds[system] = time.time() - t0

        t0 = time.time()
        n_dev = len(dev)

        def score(res, qrels):  # the test part of the run
            return ndcg10(qrels, to_run(qids[n_dev:], d["doc_ids"], res[n_dev:]))

        runs = dict(results)
        for other in ["bm25", "sparse"]:
            runs[f"dense+{other}_rrf"] = rrf(results["dense"], results[other])
            alpha, dev_score = dev_alpha(results["dense"][:n_dev], results[other][:n_dev], qids[:n_dev], d["doc_ids"], dev)
            out["alpha"].setdefault(f"dense+{other}_convex", {})[name] = alpha
            out["ndcg10_dev_at_alpha"].setdefault(f"dense+{other}_convex", {})[name] = 100 * dev_score
            runs[f"dense+{other}_convex"] = convex(results["dense"], results[other], alpha)
        for system, res in runs.items():
            mean, per_query = score(res, test)
            out["ndcg10_test"].setdefault(system, {})[name] = 100 * mean
            out["per_query_test"].setdefault(system, {})[name] = per_query
        seconds["fusion_and_eval"] = time.time() - t0
        out["seconds"][name] = seconds
        print(name, {k: round(v, 1) for k, v in seconds.items()}, flush=True)

    out.update(peak_memory())
    out["git_commit"] = _git("rev-parse", "HEAD")
    out["git_dirty"] = bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs"))  # runs/ is output
    out["versions"] = {lib: version(lib) for lib in LIBS}
    from moe_lora.data import REVISIONS
    from moe_lora.index import DENSE_BATCH, DENSE_MODEL, DENSE_REVISION, MAX_LENGTH, SPARSE_BATCH, SPARSE_MODEL, SPARSE_REVISION
    out["revisions"] = {**{f"mteb/{n}": r for n, r in REVISIONS.items()}, DENSE_MODEL: DENSE_REVISION, SPARSE_MODEL: SPARSE_REVISION}
    out["settings"] = {"dense_batch": DENSE_BATCH, "sparse_batch": SPARSE_BATCH, "max_length": MAX_LENGTH, "precision": "fp32"}
    os.makedirs("runs", exist_ok=True)
    with open("runs/baselines.json", "w") as f:
        json.dump(out, f, indent=1)

    print(f"\n{'system':<22}{'dataset':<10}{'nDCG@10':>8}{'published':>10}{'diff':>7}  gate")
    for system, by_ds in out["ndcg10_test"].items():
        for name, v in by_ds.items():
            pub = PUBLISHED.get(system, {}).get(name)
            if pub is None:
                print(f"{system:<22}{name:<10}{v:>8.2f}")
                continue
            gate = ("PASS" if abs(v - pub) <= TOLERANCE else "FAIL") if system in GATED else "info"
            print(f"{system:<22}{name:<10}{v:>8.2f}{pub:>10.1f}{v - pub:>+7.2f}  {gate}")
    print("\nalpha (dev):", out["alpha"])
    print(f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM {out['peak_ram_gb']:.2f} GB")


GATE_POINTS = 1.0  # phase-2 gate: beat the best base hybrid on dev by this much ...
GATE_DATASETS = 2  # ... on at least this many of the three datasets
FP16_SAMPLE = 512  # pairs for the fp32-vs-fp16 agreement check


def teacher_dev():
    """Rerank the dev top-50 of the dense+BM25 fusion with each candidate teacher. Dev split only:
    no test query or test label is used here."""
    cap_vram()
    import torch

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import ALPHAS, convex
    from moe_lora.teacher import CANDIDATES, TEACHERS, candidates, ensemble, fp16_agreement, oracle, teacher_run

    with open("runs/baselines.json") as f:  # reference only: best base hybrid nDCG@10 on dev
        ref = json.load(f)["ndcg10_dev_at_alpha"]
    best_base = {n: max(ref[s][n] for s in ref) for n in DATASETS}

    out = {"candidates": CANDIDATES, "alpha": {}, "queries_dev": {}, "queries_train": {}, "best_base_hybrid_dev": best_base,
           "ndcg10_dev": {}, "per_query_dev": {}, "mix_weight": {}, "teachers": {}, "seconds": {}}

    def record(row, name, run):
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
        out["queries_dev"][name], out["queries_train"][name] = len(dev), len(d["qrels"]["train"])
        record("fusion (dense+bm25 convex, top-50)", name, cands)
        record("oracle ceiling of the top-50", name, oracle(cands, dev))
        out["seconds"][f"candidates_{name}"] = time.time() - t0
        print(name, "candidates ready", flush=True)

    # fp16 safety on this card: compare against fp32 on the models small enough to run both ways
    d, cands = data["fiqa"]
    text = dict(zip(d["doc_ids"], d["docs"]))
    sample = [(d["queries"][q], text[doc]) for q in cands for doc in cands[q]][:FP16_SAMPLE]
    out["fp16_check"] = {m: fp16_agreement(m, sample) for m, c in TEACHERS.items() if c["precision"] == "fp32"}
    print("fp16 check", out["fp16_check"], flush=True)

    runs = {}
    for model, cfg in TEACHERS.items():
        torch.cuda.reset_peak_memory_stats()
        info = {**cfg, "pairs_per_second": {}, "scored_pairs": {}, "gpu_seconds": {}}
        for name in cfg.get("datasets", DATASETS):
            d, cands = data[name]
            runs.setdefault(model, {})[name], stats = teacher_run(model, d, cands, name, strict=False)
            record(model, name, runs[model][name])
            info["scored_pairs"][name], info["gpu_seconds"][name] = stats["scored"], stats["seconds"]
            info["pairs_per_second"][name] = stats["scored"] / stats["seconds"] if stats["scored"] else None
            print(model, name, f"{out['ndcg10_dev'][model][name]:.2f}", stats, flush=True)
        pps, seconds = info["pairs_per_second"], sum(info["gpu_seconds"].values())
        if seconds:  # train labelling time at the dev-measured rate: per dataset, else the model's overall
            rate = sum(info["scored_pairs"].values()) / seconds
            info["train_labelling_hours_est"] = sum(out["queries_train"][n] * CANDIDATES / (pps.get(n) or rate) for n in DATASETS) / 3600
        info.update(peak_memory())  # VRAM peak is this teacher's; RAM peak is process-wide so far
        out["teachers"][model] = info

    # (a) ensemble of the two teachers with the best mean dev nDCG@10 over the three datasets
    full = [m for m in TEACHERS if "datasets" not in TEACHERS[m]]  # scored on all three
    mean_score = {m: sum(out["ndcg10_dev"][m].values()) / len(DATASETS) for m in full}
    top2 = sorted(full, key=mean_score.get, reverse=True)[:2]
    ens_row = "ensemble: " + " + ".join(top2)
    out["ensemble_members"] = top2
    for name in DATASETS:
        runs.setdefault(ens_row, {})[name] = ensemble([runs[m][name] for m in top2])
        record(ens_row, name, runs[ens_row][name])

    # (b) teacher (or ensemble) mixed with the fusion score, weight picked on the same dev set
    for model in [*full, ens_row]:
        row = f"mix[dev-tuned w]: {model} + fusion"
        for name in DATASETS:
            d, cands = data[name]
            qids = list(cands)
            mix = lambda w: dict(zip(qids, convex([runs[model][name][q] for q in qids], [cands[q] for q in qids], w)))
            w, _ = pick_weight(ALPHAS, mix, d["qrels"]["dev"])
            out["mix_weight"].setdefault(row, {})[name] = w
            record(row, name, mix(w))

    out["gate"] = {row: sum(v.get(n, 0) >= best_base[n] + GATE_POINTS for n in DATASETS) >= GATE_DATASETS
                   for row, v in out["ndcg10_dev"].items()}
    out.update(peak_memory())
    out["git_commit"] = _git("rev-parse", "HEAD")
    out["git_dirty"] = bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs"))
    out["versions"] = {lib: version(lib) for lib in LIBS}
    with open("runs/teacher_dev.json", "w") as f:
        json.dump(out, f, indent=1)

    print(f"\n{'dev nDCG@10':<86}" + "".join(f"{n:>10}" for n in DATASETS) + "  gate")
    print(f"{'best base hybrid (runs/baselines.json)':<86}" + "".join(f"{best_base[n]:>10.2f}" for n in DATASETS))
    for row, v in out["ndcg10_dev"].items():
        print(f"{row:<86}" + "".join(f"{v[n]:>10.2f}" if n in v else f"{'-':>10}" for n in DATASETS) + ("  PASS" if out["gate"][row] else "  fail"))
    print(f"\ngate: >= {GATE_POINTS} point over the best base hybrid on >= {GATE_DATASETS} of {len(DATASETS)} datasets.")
    print("mix rows pick their weight on the same dev set they are reported on: optimistic. oracle and fusion are references.")
    for model, info in out["teachers"].items():
        print(model, {k: info[k] for k in ["precision", "max_length", "batch", "pairs_per_second", "train_labelling_hours_est", "peak_vram_gb"] if k in info})


def label_train():
    """Score the top-50 candidates of every train question with the chosen teachers, so later
    phases read the labels from cache/. Only train query ids are used: no train label is read,
    and candidates() refuses test query ids."""
    cap_vram()
    import torch

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.teacher import CANDIDATES, ENSEMBLE, TEACHERS, candidates, teacher_run

    # git state at the start: the run takes hours and the repo moves on meanwhile
    out = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs")),
           "candidates": CANDIDATES, "alpha": {}, "queries_train": {}, "pairs_train": {}, "teachers": {}}
    data = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        out["alpha"][name], cands = candidates(d, name, list(d["qrels"]["train"]))
        data[name] = (d, cands)
        out["queries_train"][name], out["pairs_train"][name] = len(cands), sum(map(len, cands.values()))
        print(name, "candidates ready", flush=True)
    # fail here, before the GPU hours: RAM peaks while building candidates, and the lists must
    # come from the same fusion the teachers were measured on
    peak_memory()
    with open("runs/teacher_dev.json") as f:
        if out["alpha"] != json.load(f)["alpha"]:
            raise ValueError("fusion weight differs from the teacher-dev run")

    for model in ENSEMBLE:  # one teacher at a time on the GPU
        torch.cuda.reset_peak_memory_stats()
        info = out["teachers"][model] = {**TEACHERS[model], "pairs_per_second": {}, "scored_pairs": {}, "gpu_seconds": {}, "new_pairs": {}}
        for name, (d, cands) in data.items():
            _, stats = teacher_run(model, d, cands, f"{name}-train", strict=False)  # dev used the bare name
            info["scored_pairs"][name], info["gpu_seconds"][name], info["new_pairs"][name] = stats["scored"], stats["seconds"], stats["new"]
            info["pairs_per_second"][name] = stats["scored"] / stats["seconds"] if stats["scored"] else None
            print(model, name, stats, flush=True)
            _save(out, "runs/label_train.json")
        info.update(peak_memory())  # VRAM peak is this teacher's; RAM peak is process-wide so far
        if not sum(info["new_pairs"].values()):  # all from cache: nothing ran, the number is only the context headroom
            info["peak_vram_gb"] = None

    out.update(peak_memory())
    out["versions"] = {lib: version(lib) for lib in LIBS}
    with open("runs/label_train.json", "w") as f:
        json.dump(out, f, indent=1)


K1_SEEDS = [1, 2, 3]  # not the stage A seed: no gate run is the one the selection picked
K1_TEACHERS = {"ensemble": None, "gte": ["Alibaba-NLP/gte-reranker-modernbert-base"]}  # None: teacher.ENSEMBLE
K1_GATE = ("seed-mean dense-only dev nDCG@10 above the base dense on >= 2 of the 3 datasets AND the macro-average "
           "above the base macro-average; p-values are reported, not part of the gate")


def lora_k1(teachers):
    """One generalist query LoRA (K=1) distilled from the teachers on the train questions of the
    three datasets; dev only. Stage A: GRID at seed 0, picks (lr, tau, n_neg, epochs) by the
    macro-average dense dev nDCG@10. Stage B: the pick with seeds K1_SEEDS. No test query is
    retrieved or evaluated."""
    cap_vram()
    from statistics import mean, stdev

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import paired_randomization
    from moe_lora.experts import BATCH, EPOCHS, GRID, LORA, T, WARMUP, dev_eval, prepare, student, train
    from moe_lora.teacher import ENSEMBLE

    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = t0 = time.time()
    # git state at the start: the run takes hours and the repo moves on meanwhile
    out = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs")),
           "teachers": members, "lora": LORA, "settings": {"batch": BATCH, "warmup_first_epoch": WARMUP, "teacher_T": T,
           "optimizer": "AdamW, constant LR after warmup, weight decay 0", "precision": "fp32",
           "backbone_dropout": "model.train() during training: bge config dropout active, LoRA dropout 0",
           "selection": "stage A seed 0, best macro-average dense dev nDCG@10 over every (config, epoch); first wins ties",
           "std": "sample std over seeds (n-1)", "p_value": "paired sign-flip test, 10000 permutations, seed 0, "
           "seed-averaged per-query dense dev nDCG@10 vs base dense"},
           "grid_space": GRID, "epochs_stage_a": EPOCHS, "seeds_stage_b": K1_SEEDS, "gate_rule": K1_GATE,
           "alpha_candidates": {}, "queries_train": {}, "missing_pairs": {}, "seconds": {}}
    path = f"runs/lora_k1_{teachers}.json"
    sets = {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = prepare(d, name, list(d["qrels"]["train"]), members, f"{name}-train")  # dev used the bare name
        out["alpha_candidates"][name], out["queries_train"][name] = sets[name]["alpha"], len(sets[name]["texts"])
        out["missing_pairs"][name] = sets[name]["missing_pairs"]
        print(name, "ready", flush=True)
    del d
    peak_memory()  # fail before the training hours if building the candidates went past the RAM limit
    out["seconds"]["prepare"] = time.time() - t0

    strip = lambda r: {k: v for k, v in r.items() if k != "per_query"}
    base = dev_eval(student(0), sets)  # untrained adapter (B = 0): the base model, same code path
    out["base"], out["base_per_query_dense"] = strip(base), base["per_query"]

    t0 = time.time()
    out["grid"] = []
    for cfg in GRID:
        model = None  # lets student() free the previous one
        model = student(0)
        hist = [{"epoch": e, "loss": loss, **strip(dev_eval(model, sets, hybrid=False))} for e, loss in train(model, sets, epochs=EPOCHS, **cfg)]
        out["grid"].append({**cfg, "epochs": hist})
        print(cfg, [round(h["macro_dense"], 2) for h in hist], flush=True)
    best, best_ep = max(((g, h) for g in out["grid"] for h in g["epochs"]), key=lambda x: x[1]["macro_dense"])
    cfg = {k: best[k] for k in ["lr", "tau", "n_neg"]}
    out["pick"] = {**cfg, "epochs": best_ep["epoch"], "macro_dense_stage_a": best_ep["macro_dense"]}
    out["seconds"]["stage_a"] = time.time() - t0
    points = [{**{k: g[k] for k in ["lr", "tau", "n_neg"]}, **h} for g in out["grid"] for h in g["epochs"]]
    out["label_free"] = label_free(points, members)
    out["settings"]["judge"] = {"points": len(points), "note": "label-free judge nDCG@10 on dev (teacher pseudo-qrels) "
                                "is observational: never used for the stage A selection or the gate"}
    for j, r in out["label_free"].items():
        print("judge", j, {k: r[k] for k in ["kendall_tau", "spearman_rho", "regret", "trained_on", "independent"]},
              "pick", r["pick"], flush=True)
    _save(out, path)  # stage A on disk before stage B

    t0 = time.time()
    runs = []
    for seed in K1_SEEDS:
        model = None  # lets student() free the previous one
        model = student(seed)
        losses = [loss for _, loss in train(model, sets, epochs=out["pick"]["epochs"], **cfg)]
        runs.append({"seed": seed, "loss": losses, **dev_eval(model, sets)})
        adapter = f"cache/adapters/k1_{teachers}_seed{seed}"
        model.transformers_model.save_pretrained(adapter)  # PEFT adapter only
        runs[-1]["adapter_sha256"] = _sha256(f"{adapter}/adapter_model.safetensors")  # checked by drift
        print("seed", seed, {k: runs[-1][k] for k in ["dense", "hybrid"]}, flush=True)
    out["seconds"]["stage_b"] = time.time() - t0
    out["stage_b"] = [strip(r) for r in runs]

    k1, out["per_query_dense_seed_mean"], out["p_value_dense"] = {}, {}, {}
    for name in DATASETS:
        for kind in ["dense", "hybrid"]:
            v = [r[kind][name] for r in runs]
            k1.setdefault(kind, {})[name] = {"seeds": v, "mean": mean(v), "std": stdev(v)}
        qids = list(base["per_query"][name])
        avg = out["per_query_dense_seed_mean"][name] = {q: mean(r["per_query"][name][q] for r in runs) for q in qids}
        out["p_value_dense"][name] = paired_randomization([avg[q] for q in qids], [base["per_query"][name][q] for q in qids])
    out["k1"] = k1
    above = [n for n in DATASETS if k1["dense"][n]["mean"] > base["dense"][n]]
    macro = mean(k1["dense"][n]["mean"] for n in DATASETS)
    out["gate"] = {"datasets_above_base": above, "macro_k1": macro, "macro_base": base["macro_dense"],
                   "pass": len(above) >= 2 and macro > base["macro_dense"]}
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()  # the RAM limit still fails the run, after the results are on disk

    print(f"\n{'dev nDCG@10':<28}" + "".join(f"{n:>10}" for n in DATASETS) + f"{'macro':>10}")
    for kind in ["dense", "hybrid"]:
        b, m = [base[kind][n] for n in DATASETS], [k1[kind][n]["mean"] for n in DATASETS]
        print(f"{'base ' + kind:<28}" + "".join(f"{x:>10.2f}" for x in b) + f"{mean(b):>10.2f}")
        print(f"{'K=1 ' + kind + ' (seed mean)':<28}" + "".join(f"{x:>10.2f}" for x in m) + f"{mean(m):>10.2f}")
    print(f"{'p (dense, paired)':<28}" + "".join(f"{out['p_value_dense'][n]:>10.4f}" for n in DATASETS))
    print("teachers:", teachers, members, "| pick:", out["pick"])
    print("gate:", "PASS" if out["gate"]["pass"] else "FAIL", "-", K1_GATE)
    print(f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM {out['peak_ram_gb']:.2f} GB, {out['seconds']['total'] / 60:.0f} min")


SNAPSHOT = 0.7  # share of each corpus the drift adapter trains on; the rest is indexed "later"


def restrict(qrels, docs):
    """qrels with only the judgments of documents in docs, keeping the queries left with at least
    one relevant document (grade > 0)."""
    out = {q: {doc: g for doc, g in r.items() if doc in docs} for q, r in qrels.items()}
    return {q: r for q, r in out.items() if any(g > 0 for g in r.values())}


def drift(teachers):
    """Corpus change: does an adapter trained on a 70% snapshot of each corpus help on documents
    indexed later, with no retraining and no re-embedding? Per seed in K1_SEEDS: a random snapshot,
    one adapter trained on it with the phase 3 pick, and three systems (base, snapshot adapter,
    phase 3 full-corpus adapter of the same seed) retrieving over the FULL corpus, dense-only, dev
    only, scored against the dev qrels restricted to the old and to the new documents. No gate."""
    cap_vram()
    import gc
    from statistics import mean, stdev

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.evaluate import DEVICE, paired_randomization
    from moe_lora.experts import prepare, student, train
    from moe_lora.index import DENSE_BATCH, DENSE_MODEL, DENSE_QUERY_PROMPT, DENSE_REVISION, MAX_LENGTH, search, to_run
    from moe_lora.teacher import ENSEMBLE

    k1, adapters, hashes = _k1_adapters(teachers, "drift")
    pick = {k: k1["pick"][k] for k in ["lr", "tau", "n_neg", "epochs"]}
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = time.time()
    # git state at the start: the run takes hours and the repo moves on meanwhile
    out = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs")),
           "teachers": members, "pick": pick, "snapshot": SNAPSHOT, "seeds": K1_SEEDS,
           "settings": {"snapshot": "per dataset and seed, np.random.default_rng(seed).permutation over document indices, "
                        "first round(snapshot * corpus) are the snapshot", "retrieval": "dense-only top-1000 over the full "
                        "corpus, dev only", "groups": "dev qrels restricted to old (snapshot) or new documents, queries "
                        "with a relevant document left", "std": "sample std over seeds (n-1)", "p_value": "paired sign-flip "
                        "test, 10000 permutations, seed 0, per-query new-group nDCG@10, snapshot adapter vs base, per seed"},
           "adapter_sha256": hashes, "train": {}, "loss": {}, "ndcg10_dev": {}, "p_value_new": {}}
    out_path = f"runs/drift_{teachers}.json"
    data = {}
    for name in DATASETS:
        data[name] = load(name)
        check_leakage(data[name]["queries"], data[name]["qrels"])

    def dense_run(model, s):  # the dense part of experts.dev_eval
        q = model.encode(s["dev_texts"], prompt=DENSE_QUERY_PROMPT, batch_size=DENSE_BATCH, normalize_embeddings=True,
                         convert_to_numpy=True)
        return to_run(s["dev_qids"], s["doc_ids"], search(q, s["docs"]))

    per_query = {}  # (name, group, system) -> per-query nDCG@10 of each seed
    for seed in K1_SEEDS:
        sets, groups = {}, {}
        for name, d in data.items():
            ids, qids = d["doc_ids"], list(d["qrels"]["train"])
            keep = {ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:round(SNAPSHOT * len(ids))]}
            # ponytail: prepare reruns per seed (fusion candidates rebuilt, teacher scores read from cache)
            sets[name] = s = prepare(d, name, qids, members, f"{name}-train", keep=keep)
            groups[name] = {"old": restrict(d["qrels"]["dev"], keep), "new": restrict(d["qrels"]["dev"], set(ids) - keep)}
            out["train"].setdefault(name, []).append({"seed": seed, "questions": len(s["texts"]), "dropped": len(qids) - len(s["texts"]),
                                                      "mean_list_length": s["mask"].sum(1).float().mean().item(),
                                                      "missing_pairs": s["missing_pairs"]})
            print(seed, name, out["train"][name][-1], flush=True)
        peak_memory()

        model = student(seed)  # untrained adapter (B = 0): the base model, same code path
        runs = {"base": {n: dense_run(model, s) for n, s in sets.items()}}
        out["loss"][seed] = [loss for _, loss in train(model, sets, **pick)]
        runs["snapshot"] = {n: dense_run(model, s) for n, s in sets.items()}
        del model
        gc.collect()  # one model on the GPU at a time
        torch.cuda.empty_cache()
        model = SentenceTransformer(DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE)
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        runs["full"] = {n: dense_run(model, s) for n, s in sets.items()}
        del model

        for name in sets:
            for group, qrels in groups[name].items():
                row = out["ndcg10_dev"].setdefault(name, {}).setdefault(group, {"queries": []})
                row["queries"].append(len(qrels))
                for system, r in runs.items():
                    m, per_query[name, group, system] = ndcg10(qrels, r[name])
                    row.setdefault(system, {"seeds": []})["seeds"].append(100 * m)
            new = groups[name]["new"]
            out["p_value_new"].setdefault(name, []).append(paired_randomization(
                [per_query[name, "new", "snapshot"][q] for q in new], [per_query[name, "new", "base"][q] for q in new]))
        print("seed", seed, {n: {g: {k: round(v["seeds"][-1], 2) for k, v in r.items() if k != "queries"} for g, r in by.items()}
                             for n, by in out["ndcg10_dev"].items()}, flush=True)
        _save(out, out_path)  # the seeds done so far

    for by in out["ndcg10_dev"].values():
        for row in by.values():
            for system in runs:
                row[system].update(mean=mean(row[system]["seeds"]), std=stdev(row[system]["seeds"]))
    out["seconds"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, out_path)
    peak_memory()  # the RAM limit still fails the run, after the results are on disk

    print(f"\n{'dev nDCG@10 (full-corpus dense)':<34}{'queries':>16}" + "".join(f"{'seed ' + str(s):>9}" for s in K1_SEEDS) + f"{'mean':>9}{'std':>7}")
    for name, by in out["ndcg10_dev"].items():
        for group, row in by.items():
            for system in runs:
                print(f"{name + ' ' + group + ' ' + system:<34}{'/'.join(map(str, row['queries'])):>16}"
                      + "".join(f"{v:>9.2f}" for v in row[system]["seeds"]) + f"{row[system]['mean']:>9.2f}{row[system]['std']:>7.2f}")
        print(f"{name + ' new: p snapshot vs base':<50}" + "".join(f"{p:>9.4f}" for p in out["p_value_new"][name]))
    print("teachers:", teachers, members, "| pick:", pick, "| snapshot:", SNAPSHOT)
    print(f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM {out['peak_ram_gb']:.2f} GB, {out['seconds'] / 60:.0f} min")


def _k1_adapters(teachers, command):
    """The phase 3 run JSON, its adapter paths per seed and their sha256, checked against the
    hashes the run recorded. Stops with a message when the run or an adapter is missing, the run
    is partial or a hash differs: checked before the training hours."""
    path = f"runs/lora_k1_{teachers}.json"
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `run.py lora-k1 --teachers {teachers}` first ({command} reuses its outputs)")
    with open(path) as f:
        k1 = json.load(f)
    adapters = {seed: f"cache/adapters/k1_{teachers}_seed{seed}" for seed in K1_SEEDS}
    missing = [p for p in adapters.values() if not os.path.isdir(p)]
    if missing:
        raise SystemExit(f"phase 3 adapters missing: {missing}; run `run.py lora-k1 --teachers {teachers}` first")
    if "stage_b" not in k1:  # a partial save of a lora-k1 run that died: the adapters on disk are not its own
        raise SystemExit(f"{path} is a partial lora-k1 run (no stage_b); rerun `run.py lora-k1 --teachers {teachers}`")
    expected = {r["seed"]: r.get("adapter_sha256") for r in k1["stage_b"]}
    hashes = {seed: _sha256(f"{p}/adapter_model.safetensors") for seed, p in adapters.items()}
    for seed, h in hashes.items():
        if expected.get(seed) is None:  # lora_k1 JSONs written before the hashes were recorded
            print(f"warning: {path} has no adapter hash for seed {seed}; {adapters[seed]} unchecked, sha256 {h} recorded", flush=True)
        elif expected[seed] != h:
            raise SystemExit(f"{adapters[seed]} has sha256 {h}, {path} recorded {expected[seed]}: not the adapter that run saved")
    return k1, adapters, hashes


def fusion_dev():
    """Dev evidence for the candidate list the teachers rerank: per dataset, for dense, BM25 and
    the two convex fusions with dense (alpha picked on dev as in the baselines), dev nDCG@10, the
    recall of the relevant judgments (grade > 0) in the top-50 and the oracle nDCG@10 of the
    top-50 (the ceiling of a perfect reranker on that list). Documents an existing choice."""
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import bm25, convex, dense, dev_alpha, learned_sparse, to_run
    from moe_lora.teacher import CANDIDATES, oracle

    out = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs")),
           "candidates": CANDIDATES, "recall": "micro: relevant (grade > 0) judgments in the top-k over all relevant judgments",
           "alpha": {}, "queries_dev": {}, "ndcg10_dev": {}, "recall_dev": {}, "oracle_ndcg10_dev": {}, "seconds": {}}
    for name in DATASETS:
        t0 = time.time()
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        qrels = d["qrels"]["dev"]
        dev = list(qrels)
        texts = [d["queries"][q] for q in dev]
        den, bm, spa = dense(d["docs"], texts, name), bm25(d["docs"], texts), learned_sparse(d["docs"], texts, name)
        lists = {"dense": den, "bm25": bm}
        for label, other in [("dense+bm25_convex", bm), ("dense+sparse_convex", spa)]:
            out["alpha"].setdefault(label, {})[name], _ = dev_alpha(den, other, dev, d["doc_ids"], qrels)
            lists[label] = convex(den, other, out["alpha"][label][name])
        rel = {q: {doc for doc, g in r.items() if g > 0} for q, r in qrels.items()}
        for label, res in lists.items():
            run = to_run(dev, d["doc_ids"], res)
            top = {q: dict(sorted(r.items(), key=lambda x: -x[1])[:CANDIDATES]) for q, r in run.items()}
            out["ndcg10_dev"].setdefault(label, {})[name] = 100 * ndcg10(qrels, run)[0]
            out["recall_dev"].setdefault(label, {})[name] = 100 * sum(len(rel[q] & top[q].keys()) for q in dev) / sum(map(len, rel.values()))
            out["oracle_ndcg10_dev"].setdefault(label, {})[name] = 100 * ndcg10(qrels, oracle(top, qrels))[0]
        out["queries_dev"][name], out["seconds"][name] = len(dev), time.time() - t0
        print(name, "done", flush=True)
    out.update(peak_memory())
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, "runs/fusion_dev.json")

    print(f"\n{f'dev: nDCG@10 / recall@{CANDIDATES} / oracle nDCG@10 of top-{CANDIDATES}':<36}" + "".join(f"{n:>24}" for n in out["queries_dev"]))
    for label in out["ndcg10_dev"]:
        print(f"{label:<36}" + "".join(f"{out['ndcg10_dev'][label][n]:>8.2f}{out['recall_dev'][label][n]:>8.2f}"
                                       f"{out['oracle_ndcg10_dev'][label][n]:>8.2f}" for n in out["queries_dev"]))
    print("alpha:", out["alpha"])


# Phase 3b grids (selection on the select half of dev, seed 0; then the pick with K1_SEEDS)
WISE = [0.5, 1.0, 1.5, 2.0]  # LoRA delta scale on the phase 3 adapters (1 = phase 3 itself, kept so wise never drops below k1 by construction)
GRID_3B = [{"lr": lr, "tau": tau, "n_neg": n} for lr in (1e-4, 3e-4, 1e-3) for tau in (0.05, 0.1) for n in (0, 256)]
TWOSTAGE = [{"lr": lr} for lr in (1e-4, 3e-4, 1e-3)]
MEMORY = [{"k": k, "lam": lam} for k in (20, 50) for lam in (0.25, 0.5)]
LORA_3B = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0, "use_dora": False, "use_rslora": False,
           # every linear layer of the BERT encoder on the query path; the pooler (pooler.dense) is not matched
           "target_modules": ["query", "key", "value", "attention.output.dense", "intermediate.dense", "output.dense"]}


def lora_3b(teachers):
    """A better student before the experts: arms base, k1 (phase 3 adapters), wise (k1 delta
    scaled), capacity (bigger LoRA, no backbone dropout), twostage (regression to per-question
    free vectors) and memory (kNN residuals of the train questions, on base and on the best
    trained arm). Every choice is made on the select half of dev; every reported number and
    p-value uses only the report half. Training data exactly as phase 3. No gate."""
    cap_vram()
    import gc
    from statistics import mean, stdev

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from moe_lora.data import DATASETS, check_leakage, dev_halves, load
    from moe_lora.evaluate import DEVICE, paired_randomization
    from moe_lora.experts import EPOCHS, LORA, fit_free, lora_modules, memory, prepare, scale_lora, student, train
    from moe_lora.index import DENSE_BATCH, DENSE_MODEL, DENSE_QUERY_PROMPT, DENSE_REVISION, MAX_LENGTH, search, to_run
    from moe_lora.teacher import ENSEMBLE

    k1, adapters, hashes = _k1_adapters(teachers, "lora-3b")
    members = K1_TEACHERS[teachers] or ENSEMBLE
    start = t0 = time.time()
    # git state at the start: the run takes hours and the repo moves on meanwhile
    out = {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "-uall", "--", ".", ":!runs")),
           "teachers": members, "k1_pick": k1["pick"], "k1_adapter_sha256": hashes, "lora_capacity": LORA_3B, "seeds": K1_SEEDS,
           "grid_space": {"wise": WISE, "capacity": GRID_3B, "twostage": TWOSTAGE, "memory": MEMORY, "epochs": EPOCHS},
           "settings": {"halves": "data.dev_halves: dev qids sorted by sha1('name:qid'), first half select, second report",
                        "selection": "best macro over datasets of dense nDCG@10 on the select half (seed 0 for the grids, "
                        "seed mean for wise and memory); first wins ties",
                        "report": "report half only; std = sample std over seeds (n-1); p = paired sign-flip test, 10000 "
                        "permutations, seed 0, per-query seed-mean dense nDCG@10",
                        "capacity": "backbone in eval mode while training (no dropout), LoRA dropout 0",
                        "twostage": "stage 1 experts.fit_free from the base query embeddings (Adam 3e-3, 60 steps, tau 0.05, "
                        "256 negatives, seed 0); stage 2 the phase 3 LoRA and its training (backbone dropout on), loss "
                        "mean(1 - cos(student, free))",
                        "memory": "log = train questions of all datasets pooled; keys = base embeddings, residual = free - "
                        "train embedding under the system; neighbours by base cosine, softmax(sim / 0.05) over top k"},
           "alpha_candidates": {}, "queries_train": {}, "missing_pairs": {}, "halves": {}, "seconds": {},
           "grids": {}, "picks": {}, "select": {}, "losses": {}, "checks": {}}
    path = f"runs/lora_3b_{teachers}.json"
    sets, halves = {}, {}
    for name in DATASETS:
        d = load(name)
        check_leakage(d["queries"], d["qrels"])
        sets[name] = prepare(d, name, list(d["qrels"]["train"]), members, f"{name}-train")  # exactly as phase 3
        halves[name] = dev_halves(name, sets[name]["dev_qids"])
        out["alpha_candidates"][name], out["queries_train"][name] = sets[name]["alpha"], len(sets[name]["texts"])
        out["missing_pairs"][name], out["halves"][name] = sets[name]["missing_pairs"], {h: len(q) for h, q in halves[name].items()}
        print(name, "ready", flush=True)
    del d
    peak_memory()  # fail before the training hours if building the candidates went past the RAM limit
    out["seconds"]["prepare"] = time.time() - t0

    enc = lambda model, texts: model.encode(texts, prompt=DENSE_QUERY_PROMPT, batch_size=DENSE_BATCH, normalize_embeddings=True,
                                            convert_to_numpy=True)
    dev_emb = lambda model: {n: enc(model, s["dev_texts"]) for n, s in sets.items()}

    def per_query(E):  # E {name: dev query embeddings} -> {name: {qid: dense nDCG@10}}
        return {n: ndcg10(s["dev_qrels"], to_run(s["dev_qids"], s["doc_ids"], search(E[n], s["docs"])))[1] for n, s in sets.items()}

    def half(p, which):  # 100 x nDCG@10 per dataset and macro on one half
        by = {n: 100 * mean(p[n][q] for q in halves[n][which]) for n in DATASETS}
        return {**by, "macro": mean(by.values())}

    def seed_mean(ps, which):  # half() averaged over seeds
        rows = [half(p, which) for p in ps]
        return {k: mean(r[k] for r in rows) for k in rows[0]}

    # per arm: per seed, per-query dense nDCG@10 on all of dev; emb: per seed {name: (dev, train) embeddings}
    pq, emb = {}, {}

    def system(arm, model):
        E = {n: (enc(model, s["dev_texts"]), enc(model, s["texts"])) for n, s in sets.items()}
        emb.setdefault(arm, []).append(E)
        pq.setdefault(arm, []).append(per_query({n: e[0] for n, e in E.items()}))

    t0 = time.time()
    model = student(0)  # untrained adapter (B = 0): the base model, same code path
    system("base", model)
    base_dev = {n: e[0] for n, e in emb["base"][0].items()}
    free, out["losses"]["free_fit"] = {}, {}
    for n, s in sets.items():  # stage 1 of twostage, also the memory's targets
        free[n], out["losses"]["free_fit"][n] = fit_free(emb["base"][0][n][1], s)
        s["free"] = torch.from_numpy(free[n]).to(DEVICE)
    out["select"]["base"] = seed_mean(pq["base"], "select")
    out["seconds"]["base_and_free"] = time.time() - t0
    print("base select", out["select"]["base"], "| free fit loss", out["losses"]["free_fit"], flush=True)

    # k1 and wise: the phase 3 adapters, delta scaled by lambda
    t0 = time.time()
    wise = {lam: [] for lam in WISE}
    for seed in K1_SEEDS:
        model = None
        gc.collect()  # the previous seed's model sits in a reference cycle: free it before loading the next
        torch.cuda.empty_cache()
        model = SentenceTransformer(DENSE_MODEL, revision=DENSE_REVISION, device=DEVICE)
        model.max_seq_length = MAX_LENGTH
        model.load_adapter(adapters[seed])
        system("k1", model)
        for lam in WISE:
            scale_lora(model, lam)
            wise[lam].append(per_query(dev_emb(model)))
        check = {}
        for lam, ref in [(1.0, {n: e[0] for n, e in emb["k1"][-1].items()}), (0.0, base_dev)]:
            scale_lora(model, lam)
            E = dev_emb(model)
            check[f"lambda{lam:g}"] = max(float(np.abs(E[n] - ref[n]).max()) for n in sets)
        out["checks"].setdefault("wise_max_abs_diff", {})[seed] = check  # lambda1 vs k1, lambda0 vs base
    out["select"]["k1"] = seed_mean(pq["k1"], "select")
    out["grids"]["wise"] = [{"lam": lam, "select": seed_mean(ps, "select")} for lam, ps in wise.items()]
    lam = max(out["grids"]["wise"], key=lambda g: g["select"]["macro"])["lam"]
    out["picks"]["wise"] = {"lam": lam}
    pq["wise"], out["select"]["wise"] = wise[lam], seed_mean(wise[lam], "select")
    out["seconds"]["k1_wise"] = time.time() - t0
    print("wise", out["grids"]["wise"], "checks", out["checks"]["wise_max_abs_diff"], flush=True)
    _save(out, path)

    def trained_arm(arm, configs, lora, **kw):
        """Grid at seed 0 picked on select (config, epochs), then K1_SEEDS at the pick; adapters saved."""
        t0 = time.time()
        grid = out["grids"][arm] = []
        for cfg in configs:
            model = None  # lets student() free the previous one
            model = student(0, lora)
            if not grid:
                out["checks"][f"{arm}_lora_modules"] = mods = lora_modules(model)
                out["checks"][f"{arm}_trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(arm, len(mods), "LoRA modules, e.g.", mods[:7], "| trainable", out["checks"][f"{arm}_trainable_params"], flush=True)
            grid.append({**cfg, "epochs": [{"epoch": e, "loss": loss, "select": half(per_query(dev_emb(model)), "select")}
                                           for e, loss in train(model, sets, epochs=EPOCHS, **cfg, **kw)]})
            print(arm, cfg, [round(h["select"]["macro"], 2) for h in grid[-1]["epochs"]], flush=True)
        best, ep = max(((g, h) for g in grid for h in g["epochs"]), key=lambda x: x[1]["select"]["macro"])
        cfg = {k: best[k] for k in configs[0]}
        out["picks"][arm] = {**cfg, "epochs": ep["epoch"], "select_seed0": ep["select"]}
        _save(out, path)  # the grid on disk before the seeds
        runs = out["losses"][arm] = []
        for seed in K1_SEEDS:
            model = None
            model = student(seed, lora)
            runs.append({"seed": seed, "loss": [loss for _, loss in train(model, sets, epochs=ep["epoch"], **cfg, **kw)]})
            adapter = f"cache/adapters/3b_{arm}_{teachers}_seed{seed}"
            model.transformers_model.save_pretrained(adapter)  # PEFT adapter only
            runs[-1]["adapter_sha256"] = _sha256(f"{adapter}/adapter_model.safetensors")
            system(arm, model)
        out["select"][arm] = seed_mean(pq[arm], "select")
        out["seconds"][arm] = time.time() - t0
        print(arm, "pick", out["picks"][arm], "| seeds select", out["select"][arm], flush=True)
        _save(out, path)

    model = None  # one model on the GPU at a time: student() frees this one
    trained_arm("capacity", GRID_3B, LORA_3B, dropout=False)
    trained_arm("twostage", TWOSTAGE, LORA, tau=None, n_neg=0, regress=True)

    # memory: on base and on the best trained arm by select (seed mean), each seed with its own embeddings
    t0 = time.time()
    keys = torch.from_numpy(np.concatenate([emb["base"][0][n][1] for n in DATASETS]))
    targets = np.concatenate([free[n] for n in DATASETS])

    def with_memory(E, k, lam):
        res = torch.from_numpy(targets - np.concatenate([E[n][1] for n in DATASETS]))
        return {n: memory(torch.from_numpy(E[n][0]), torch.from_numpy(base_dev[n]), keys, res, k, lam).numpy() for n in DATASETS}

    best = max(["k1", "capacity", "twostage"], key=lambda a: out["select"][a]["macro"])
    for arm, on in [("memory_base", "base"), ("memory_trained", best)]:
        grid = {(g["k"], g["lam"]): [per_query(with_memory(E, **g)) for E in emb[on]] for g in MEMORY}
        out["grids"][arm] = [{"k": k, "lam": lam, "select": seed_mean(ps, "select")} for (k, lam), ps in grid.items()]
        pick = max(out["grids"][arm], key=lambda g: g["select"]["macro"])
        out["picks"][arm] = {"on": on, "k": pick["k"], "lam": pick["lam"]}
        pq[arm] = grid[pick["k"], pick["lam"]]
        out["select"][arm] = pick["select"]
        E = with_memory(emb[on][0], MEMORY[0]["k"], 0.0)
        out["checks"][f"{arm}_lambda0_max_abs_diff"] = max(float(np.abs(E[n] - emb[on][0][n][0]).max()) for n in DATASETS)
        print(arm, "on", on, out["grids"][arm], flush=True)
    out["seconds"]["memory"] = time.time() - t0

    # report half only
    avg = {a: {n: {q: mean(p[n][q] for p in ps) for q in ps[0][n]} for n in DATASETS} for a, ps in pq.items()}
    out["report"], out["p_value_report"], out["per_query_dense_seed_mean"] = {}, {}, avg
    for a, ps in pq.items():
        rows = [half(p, "report") for p in ps]
        out["report"][a] = {k: {"seeds": [r[k] for r in rows], "mean": mean(r[k] for r in rows),
                                "std": stdev(r[k] for r in rows) if len(rows) > 1 else None} for k in rows[0]}
        out["p_value_report"][a] = {f"vs_{ref}": {n: paired_randomization([avg[a][n][q] for q in halves[n]["report"]],
                                                                        [avg[ref][n][q] for q in halves[n]["report"]]) for n in DATASETS}
                                    for ref in ["base", "k1"] if ref != a}
    out["seconds"]["total"] = time.time() - start
    out["versions"] = {lib: version(lib) for lib in LIBS}
    _save(out, path)
    peak_memory()  # the RAM limit still fails the run, after the results are on disk

    cols = [*DATASETS, "macro"]
    print(f"\n{'dense nDCG@10, report half':<30}" + "".join(f"{c:>16}" for c in cols) + f"{'select macro':>14}  p vs base / vs k1")
    for a, r in out["report"].items():
        cell = lambda c: f"{r[c]['mean']:.2f}" + (f" +-{r[c]['std']:.2f}" if r[c]["std"] is not None else "")
        p = out["p_value_report"][a]
        print(f"{a:<30}" + "".join(f"{cell(c):>16}" for c in cols) + f"{out['select'][a]['macro']:>14.2f}  "
              + " / ".join(",".join(f"{v:.3f}" for v in p[k].values()) if k in p else "-" for k in ["vs_base", "vs_k1"]))
    print("picks:", out["picks"])
    print("halves (select/report):", out["halves"])
    print(f"peak VRAM {out['peak_vram_gb']:.2f} GB, peak RAM {out['peak_ram_gb']:.2f} GB, {out['seconds']['total'] / 60:.0f} min")


def label_free(points, members):
    """Could a judge have made the stage A selection without labels? points: one dict per
    (config, epoch) with dense, macro_dense, judge and macro_judge from dev_eval. Per judge: rank
    agreement of its nDCG with the real one, the point it would pick (first wins ties) and the
    regret = real macro of the label pick minus real macro of the judge pick (>= 0)."""
    from scipy.stats import kendalltau, spearmanr

    from moe_lora.experts import JUDGES

    real = [p["macro_dense"] for p in points]
    best = max(real)
    num = lambda r: None if math.isnan(r.statistic) else float(r.statistic)  # NaN (constant input) is not valid JSON
    out = {}
    for j, ms in JUDGES.items():
        est = [p["macro_judge"][j] for p in points]
        pick = max(points, key=lambda p: p["macro_judge"][j])
        out[j] = {"kendall_tau": num(kendalltau(est, real)), "spearman_rho": num(spearmanr(est, real)),
                  "kendall_tau_per_dataset": {n: num(kendalltau([p["judge"][j][n] for p in points], [p["dense"][n] for p in points]))
                                              for n in points[0]["dense"]},
                  "pick": {k: pick[k] for k in ["lr", "tau", "n_neg", "epoch", "macro_dense"]}, "regret": best - pick["macro_dense"],
                  "trained_on": set(ms) <= set(members), "independent": not set(ms) & set(members)}
    return out


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def _save(out, path):
    """Write out as it stands (overwriting path), with the memory peaks so far: a run that dies
    later still leaves its finished parts on disk."""
    out.update(peak_memory(check=False))
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)  # a kill mid-write leaves the previous file, not a truncated one


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["baselines", "teacher-dev", "label-train", "lora-k1", "drift", "fusion-dev", "lora-3b"])
    parser.add_argument("--teachers", choices=list(K1_TEACHERS), default="ensemble", help="lora-k1, drift and lora-3b only")
    args = parser.parse_args()
    {"baselines": baselines, "teacher-dev": teacher_dev, "label-train": label_train, "fusion-dev": fusion_dev,
     "lora-k1": lambda: lora_k1(args.teachers), "drift": lambda: drift(args.teachers), "lora-3b": lambda: lora_3b(args.teachers)}[args.command]()
