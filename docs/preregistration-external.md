# Pre-registration of the external validation

Status: written and committed before `run.py freeze-external` runs and before any grade of these
datasets is read. It becomes binding at the commit that fills in the `frozen_sha256` line. The
grades are read once, by `run.py external-test`, after that commit; the command refuses to run
twice, on a dirty tree, or without the matching line.

## Why

The main test (`docs/preregistration.md`, `runs/final_test.json`) found `fuse_gte` +4.10 macro
nDCG@10 over `hybrid` on NFCorpus, SciFact and FiQA-2018. Those three datasets were used for every
choice in the project, and their test split is spent. This run asks whether the same system, with
no choice made on the new data, holds on BEIR datasets the project never touched.

## Datasets (test split, never used before)

| Dataset | Hub repo and revision | Documents | Questions |
|---|---|---|---|
| SciDocs | `mteb/scidocs` `490848228d0a9ca7a7244f5e77d8fe33e6df6974` | 25,657 | 1,000 |
| ArguAna | `mteb/arguana` `6c1bcf74b13dfd823aff056b79d4d93e702f19c7` | 8,674 | 1,406 |
| TREC-COVID | `mteb/trec-covid` `0724773f091de506941c2108e1647af956de07f7` | 171,332 | 50 |
| Touché-2020 | `mteb/touche2020` `a34f9a33db75fa0cbb21bb5cfc3dae8dc8bec93f` | 382,545 | 49 |

Pinned in `moe_lora/data.py` (`EXTERNAL`). The questions are the query ids of the test qrels file
(`data.test_qids` reads that column only, never a grade).

These four were chosen before any number was seen, as the BEIR test sets whose corpus fits the
8 GB RAM cap. MS MARCO, NQ, HotpotQA, DBPedia, FEVER, Climate-FEVER, Quora and CQADupStack were
left out: their corpora are too large for the cap, or Quora/CQADupStack are duplicate-question
tasks rather than retrieval from a document collection.

## Systems (frozen in `runs/external_frozen.json` before any grade is read)

There is no dev split for these datasets, so nothing is tuned. Every value is fixed here:

- First stage: `bge-small-en-v1.5` dense (query prompt, as everywhere in the project) + BM25
  (`index.bm25`), convex fusion with **alpha 0.7**, top 50. 0.7 is the median of the per-dataset
  alphas frozen for the main test (0.5 / 0.7 / 0.8).
- Teacher: `Alibaba-NLP/gte-reranker-modernbert-base`, every (question, candidate) pair scored, none
  dropped.
- **beta 0.6** for the fusion `(1 - beta) z(hybrid) + beta z(gte)` per query, the median of the
  frozen `fuse_gte` betas (0.6 / 0.6 / 0.8).
- A document whose id equals the question's id is removed before the top 50 is taken
  (BEIR / MTEB `ignore_identical_ids`; it matters for ArguAna).

| Arm | Role |
|---|---|
| `hybrid` | reference |
| `fuse_gte` | **primary** |
| `rerank_gte` | secondary: pure re-ranking by gte (beta 1) |
| `cascade_margin_fuse_gte_0.5` | secondary: `fuse_gte` only on the half of the questions with the smallest first-stage margin (top-1 minus top-10 score), `hybrid` elsewhere |

BM25 alone and dense alone (top 10, own id removed) are also frozen, only for the harness check.

## Hypotheses and analysis

- **Primary (H1-ext):** `fuse_gte` has higher macro nDCG@10 than `hybrid` over the four datasets.
- **Metric:** nDCG@10 (pytrec_eval, graded qrels as published), macro = mean of the per-dataset
  means, each question weighted 1 / (4 n_dataset).
- **Test:** paired sign-flip randomization over questions, 10,000 permutations, seed 0, two-sided,
  alpha 0.05; per-dataset deltas and 95% CIs reported.
- **Secondary, Holm over the two:** (S1) `fuse_gte` > `rerank_gte`, the claim that fusion beats pure
  re-ranking; (S2) the cascade > `hybrid`.
- **Harness check (descriptive):** BM25 and dense alone against published nDCG@10, tolerance 0.5 as
  in phase 1. BM25: the bm25s paper (arXiv 2407.03618, Table 3, Lucene k1 1.5 b 0.75): SciDocs 15.8,
  ArguAna 49.3, TREC-COVID 62.3, Touché 33.1. Dense: the bge-small-en-v1.5 model card (MTEB):
  SciDocs 20.52, ArguAna 59.55, TREC-COVID 75.90, Touché 26.04. A failed check is reported and
  explained; it does not change the primary analysis.
- **What would count against the method:** a primary delta below 0 or p ≥ 0.05. Then the external
  result is reported as a failure to generalise, next to the main test.
- **Expected weak points, stated before:** TREC-COVID and Touché have about 50 questions each, so
  their per-dataset CIs will be wide. Touché is a dataset where BM25 is known to beat dense models
  and re-rankers often do not help, so a loss there is plausible.

## Departures allowed before the grades are read

- If Touché-2020 breaks the 8 GB RAM cap in `freeze-external` (checked after each dataset, before
  any grade exists in the process), it is dropped and the analysis runs on the other three. This is
  recorded in the research log before `external-test` runs.
- If `external-test` crashes after reading the grades, the fix is a code change only, no change to
  the frozen file, and it is recorded in the research log.

## Reporting

`runs/external_test.json` is reported in full: every arm, every dataset, the harness check, and
arms that lose.

frozen_sha256: (filled in after freeze-external)
