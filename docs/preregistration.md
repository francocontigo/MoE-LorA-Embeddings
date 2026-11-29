# Pre-registration of the final test

Status: binding from the commit that filled in the `frozen_sha256` line (2026-11-29). The test
split is read once, by `run.py final-test`, after that commit; the command refuses to run twice.

## What is tested

The candidate came out of the decision rules fixed before each dev run (research log 5.16,
`RR_RULE`): the base hybrid first stage (bge-small-en-v1.5 dense + BM25, convex fusion) with its
top-50 re-scored at query time by `Alibaba-NLP/gte-reranker-modernbert-base` and the two scores
fused, `(1 - beta) z(hybrid) + beta z(gte)` per query. On dev it gave +5.18 macro nDCG@10 over the
hybrid on the `report` half (p 0.0001) and +3.32 [2.90, 3.75] in LOO over the 8,789 train questions
(`runs/rerank_dev.json`). Every trained alternative failed its rule on dev (research log 5.13, 5.15,
5.18), so no trained model is a test arm.

This system uses the teacher at query time, which the original premises excluded; the owner dropped
that premise on 2026-11-29 (D22). It needs no labels and no training.

## Systems (all frozen in `runs/final_frozen.json` before the test labels are read)

| Arm | Role |
|---|---|
| `hybrid` | reference (base hybrid, alpha per dataset) |
| `fuse_gte` | **primary** |
| `rerank_gte` | secondary: pure re-ranking by gte |
| `rerank_ensemble` | secondary: re-ranking by the mean z-score of gte and granite |
| `fuse_ensemble` | secondary: fusion with the ensemble |
| `hybrid_memory` | secondary: the query memory (path E's best label-free first stage) |
| `fuse_gte_memory` | secondary: fusion with gte over the memory first stage |
| `cascade_margin_fuse_gte_0.5` | secondary: fusion only on the 50% least certain questions by first-stage margin |

Choices, all made on train and dev only (`run.py freeze-test`):
- alpha per dataset and first stage: best mean dev nDCG@10 over `index.ALPHAS`, whole dev, first
  wins ties;
- beta per dataset and fuse arm: best mean dev nDCG@10 over `RR_BETAS`, whole dev, first wins ties;
- memory: `RR_MEMORY` (k 50, lambda 0.25, T 0.05), log = the train questions of the three datasets;
- candidates: the first stage's top-50; every (question, candidate) pair scored by both teachers
  (no pair dropped);
- the test qrels are not read by `freeze-test`.

Frozen values (from `runs/final_frozen.json`, `freeze-test` on Kaggle at commit `65d4fff`, clean
tree, 0 teacher pairs missing on dev and test; stored in commit `3136d06`), per dataset NFCorpus /
SciFact / FiQA:

| | NFCorpus | SciFact | FiQA |
|---|---|---|---|
| alpha, `hybrid` | 0.5 | 0.7 | 0.8 |
| alpha, `hybrid_memory` | 0.7 | 0.9 | 0.8 |
| beta, `fuse_gte` | 0.6 | 0.6 | 0.8 |
| beta, `fuse_ensemble` | 0.8 | 0.8 | 0.8 |
| beta, `fuse_gte_memory` | 0.7 | 0.3 | 0.8 |

In-sample dev macro nDCG@10 at these picks: `hybrid` 50.19, `fuse_gte` 54.81 (+4.62); the other
arms are in `dev_ndcg10` of the same file. The `hybrid` alphas equal the phase 1 alphas
(`runs/baselines.json`), so `hybrid` should reproduce 36.46 / 72.92 / 41.50 on test.

Two departures from the dev comparison that passed the rule, stated before the test is read:
- `rerank_dev` picked alpha and beta on the `select` half and reported on `report`. The frozen
  system re-picks both on the whole dev (twice the questions, same grids, same tie rule), so its
  alpha and beta can differ from the 5.16 picks; both sets are recorded in `checks` of
  `runs/final_frozen.json`. The dev nDCG@10 at the frozen picks is in-sample and optimistic; the
  test is the only clean estimate.
- The reference arm's test score is not unseen. Phase 1 (`runs/baselines.json`, harness check)
  evaluated the dense + BM25 convex hybrid on the test splits (36.46 / 72.92 / 41.50); if the
  frozen hybrid alphas equal the phase 1 ones, `hybrid` reproduces those numbers. No other arm has
  touched the test split, and nothing in this design was chosen from those numbers.

## Hypotheses and analysis

- **Primary (H1):** `fuse_gte` has higher macro nDCG@10 than `hybrid` on the BEIR test splits of
  NFCorpus (323 questions), SciFact (300) and FiQA-2018 (648).
- **Metric:** nDCG@10 (pytrec_eval, graded qrels), macro mean over the three datasets, each
  question weighted 1 / (3 n_dataset), as in every dev comparison.
- **Test:** paired sign-flip randomization over questions, 10,000 permutations, seed 0, two-sided,
  alpha 0.05. Reported with the per-dataset deltas and a 95% CI.
- **Secondary:** every other arm against `hybrid`, same statistic, Holm correction over the six
  secondary comparisons. They describe the trade-offs (pure re-ranking, the second teacher, the
  memory, the cascade) and cannot change the primary conclusion.
- **Power:** from the per-question standard deviation of the `fuse_gte − hybrid` differences on
  dev (9.5 / 13.9 / 20.0 nDCG points) and in LOO (9.8 / 14.8 / 19.6), the smallest macro effect
  detectable at 80% power is 1.16 (dev) / 1.19 (LOO) points; power at a true +2 is 0.997. The
  dev and LOO estimates are +5.18 and +3.32, the first inflated by picking beta on the half it
  was measured on.
- **What would count against the method:** a primary delta below 0 or p ≥ 0.05. Then the paper
  reports the negative as the main result.
- **No re-runs:** if `final-test` crashes after reading the labels, the fix is a code change only
  (no change to `runs/final_frozen.json`), recorded in the research log.

## Reporting

`runs/final_test.json` is reported in full (every arm, every dataset), including arms that lose.
The published baselines and the base hybrid's test numbers from phase 1 (`runs/baselines.json`)
are shown next to it for reference.

frozen_sha256: 43d6596442fd96b6cea9f5c2190be91889d82e47c40a7b32776c3f151bcc2b0d
