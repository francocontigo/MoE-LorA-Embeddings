import argparse
import json
import os
import subprocess
import time
from importlib.metadata import version

from moe_lora.evaluate import cap_vram, ndcg10, peak_memory

# Published nDCG@10 on the test split: bm25s paper (arXiv 2407.03618, Table 3, Lucene k1=1.5
# b=0.75), bge-small-en-v1.5 and opensearch doc-v3-distill model cards.
PUBLISHED = {
    "bm25": {"nfcorpus": 32.1, "scifact": 68.7, "fiqa": 25.1},
    "dense": {"nfcorpus": 34.3, "scifact": 71.3, "fiqa": 40.3},
    "sparse": {"nfcorpus": 34.5, "scifact": 70.8, "fiqa": 35.6},
}
GATED = ["bm25", "dense"]
TOLERANCE = 0.5
ALPHAS = [i / 10 for i in range(11)]
LIBS = ["torch", "sentence-transformers", "transformers", "bm25s", "PyStemmer", "datasets", "pytrec-eval-terrier", "numpy", "scipy"]


def baselines():
    cap_vram()
    from moe_lora.data import DATASETS, check_leakage, load
    from moe_lora.index import bm25, convex, dense, learned_sparse, rrf, to_run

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

        def score(res, qrels, part):
            ids, res = (qids[:n_dev], res[:n_dev]) if part == "dev" else (qids[n_dev:], res[n_dev:])
            return ndcg10(qrels, to_run(ids, d["doc_ids"], res))

        runs = dict(results)
        for other in ["bm25", "sparse"]:
            runs[f"dense+{other}_rrf"] = rrf(results["dense"], results[other])
            dev_scores = [score(convex(results["dense"][:n_dev], results[other][:n_dev], a), dev, "dev")[0] for a in ALPHAS]
            best = max(range(len(ALPHAS)), key=dev_scores.__getitem__)
            out["alpha"].setdefault(f"dense+{other}_convex", {})[name] = ALPHAS[best]
            out["ndcg10_dev_at_alpha"].setdefault(f"dense+{other}_convex", {})[name] = 100 * dev_scores[best]
            runs[f"dense+{other}_convex"] = convex(results["dense"], results[other], ALPHAS[best])
        for system, res in runs.items():
            mean, per_query = score(res, test, "test")
            out["ndcg10_test"].setdefault(system, {})[name] = 100 * mean
            out["per_query_test"].setdefault(system, {})[name] = per_query
        seconds["fusion_and_eval"] = time.time() - t0
        out["seconds"][name] = seconds
        print(name, {k: round(v, 1) for k, v in seconds.items()}, flush=True)

    out.update(peak_memory())
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    out["git_commit"] = git("rev-parse", "HEAD")
    out["git_dirty"] = bool(git("status", "--porcelain", "-uall", "--", ".", ":!runs"))  # runs/ is output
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["baselines"])
    parser.parse_args()
    baselines()
