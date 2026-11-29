# Results: what each idea gained, against what, and at what cost

This document collects every gain, null result and loss the project measured, in one place. The
reasoning behind each decision is in `docs/research-log.md` (English) and `docs/estado-e-decisao.md`
(Portuguese); this file only lists results. Every number comes from a file in `runs/` (read at
`HEAD`), cited next to it with the commit the research log gives for it.

Conventions: nDCG@10 x100. "Macro" is the unweighted mean of NFCorpus, SciFact and FiQA-2018.
Per-dataset values are written N / S / F. "Dev" is the labelled dev split. From phase 3b on, dev is
cut into a `select` half (used to pick) and a `report` half (used to measure): 161 / 50 / 250 and
162 / 50 / 250 questions. "LOO" is leave-one-out over the 8,789 train questions (train qrels read
for evaluation only). "Test" is the BEIR test split. p is a paired two-sided sign-flip test over
questions (10,000 permutations); CIs are 95% normal intervals. Rows marked **breaks premise** use
something the original label-free setting excluded (train qrels, re-indexing, or the teacher at
query time).

## 1. Summary

The setting is a frozen hybrid retriever: `bge-small-en-v1.5` (33M parameters) dense plus BM25,
convex score fusion, evaluated with nDCG@10 on three BEIR datasets (NFCorpus, SciFact, FiQA-2018).
The original plan was to adapt only the query tower with LoRA experts distilled from a local
cross-encoder over an unlabelled question log. That did not work. No query-side learner beat the
untrained base on the `report` half: not the LoRA (+0.06 / −0.04 macro for the two teachers), not a
mixture of LoRA experts (−0.10), not the controls with train labels, a 110M encoder, both towers
re-indexed, or an output-space map. A training-free memory of past questions gained in dense
retrieval (+0.94 LOO) but nothing once BM25 was fused in (+0.08 LOO, CI crosses 0). Training both
towers on 100% of the train labels or on 37,951 synthetic GPL questions did not help either. What
worked was using the teacher at query time: fusing the gte cross-encoder's score with the hybrid
score over the top-50 passed a rule fixed in advance on dev (+5.18 `report`, +3.32 LOO) and then
won the single pre-registered test run, +4.10 macro [3.30, 4.90], p 0.0001, positive on all three
datasets. That system needs no labels and no training, but it breaks the original premise of no
teacher at query time, and it costs about 1.1 to 3.8 s of GPU per question for 50 cross-encoder
pairs.

## 2. The final pre-registered test

Source: `runs/final_test.json` (run on CPU at `1cafdd0`, committed in `cf1947d`); frozen systems in
`runs/final_frozen.json` (run on Kaggle at `65d4fff`, committed in `3136d06`). Research log 5.19.

How it was protected:

- Every arm was fixed from train and dev only by `run.py freeze-test`, which wrote the top-50
  ranked list of every arm for every test question and did not read the test qrels.
- `docs/preregistration.md` holds the systems, the primary hypothesis (H1: `fuse_gte` > `hybrid`,
  macro nDCG@10, p < 0.05), the Holm correction over six secondaries, and the sha256 of the frozen
  file (`43d6596442fd96b6cea9f5c2190be91889d82e47c40a7b32776c3f151bcc2b0d`). It became binding at
  commit `1cafdd0`. `runs/final_test.json` records the same sha256 and that commit.
- `run.py final-test` refuses to run without that line, on a dirty tree, or twice. It ran once;
  the test qrels were read once (`settings.test_qrels`: "read here only, once").

Frozen choices (whole dev, first value wins ties): hybrid alpha 0.5 / 0.7 / 0.8 (equal to phase 1);
`fuse_gte` beta 0.6 / 0.6 / 0.8; `fuse_ensemble` beta 0.8 / 0.8 / 0.8; `fuse_gte_memory` beta
0.7 / 0.3 / 0.8; `hybrid_memory` alpha 0.7 / 0.9 / 0.8. Test candidates: 18,399 / 17,122 / 34,895
pairs, all scored by both teachers, 0 missing (`runs/final_frozen.json` `pairs`).

nDCG@10 on the test split (323 / 300 / 648 questions):

| Arm | Role | NFCorpus | SciFact | FiQA | Macro | Δ macro vs `hybrid` [95% CI] | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| `hybrid` | reference | 36.51 | 72.92 | 41.50 | 50.31 | | | |
| **`fuse_gte`** | **primary** | **37.77** | **77.85** | **47.61** | **54.41** | **+4.10 [3.30, 4.90]** | **0.0001** | (primary, no correction) |
| `fuse_ensemble` | secondary | 37.70 | 78.36 | 47.39 | 54.48 | +4.17 [3.27, 5.08] | 0.0001 | 0.0006 |
| `fuse_gte_memory` | secondary | 38.17 | 76.09 | 47.79 | 54.01 | +3.71 [2.96, 4.45] | 0.0001 | 0.0006 |
| `rerank_ensemble` | secondary | 37.08 | 78.18 | 46.37 | 53.88 | +3.57 [2.53, 4.60] | 0.0001 | 0.0006 |
| `rerank_gte` | secondary | 36.00 | 76.78 | 47.05 | 53.28 | +2.97 [1.80, 4.14] | 0.0001 | 0.0006 |
| `cascade_margin_fuse_gte_0.5` | secondary | 36.78 | 77.32 | 45.52 | 53.21 | +2.90 [2.19, 3.61] | 0.0001 | 0.0006 |
| `hybrid_memory` | secondary | 36.80 | 73.26 | 41.61 | 50.56 | +0.25 [−0.28, 0.78] | 0.36 | 0.36 |

Per-dataset deltas vs `hybrid` [95% CI] (p):

| Arm | NFCorpus | SciFact | FiQA |
|---|---|---|---|
| `fuse_gte` | +1.26 [0.49, 2.03] (0.0009) | +4.93 [3.17, 6.69] (0.0001) | +6.11 [4.67, 7.55] (0.0001) |
| `fuse_ensemble` | +1.20 [0.18, 2.22] (0.020) | +5.44 [3.35, 7.52] (0.0001) | +5.89 [4.49, 7.28] (0.0001) |
| `fuse_gte_memory` | +1.66 [0.73, 2.60] (0.0004) | +3.17 [1.75, 4.58] (0.0001) | +6.29 [4.84, 7.73] (0.0001) |
| `rerank_ensemble` | +0.57 [−0.74, 1.88] (0.40) | +5.26 [2.91, 7.61] (0.0001) | +4.87 [3.31, 6.42] (0.0001) |
| `rerank_gte` | −0.51 [−1.84, 0.83] (0.46) | +3.86 [1.09, 6.63] (0.0054) | +5.55 [3.87, 7.23] (0.0001) |
| `cascade_margin_fuse_gte_0.5` | +0.27 [−0.36, 0.91] (0.40) | +4.40 [2.76, 6.03] (0.0001) | +4.03 [2.81, 5.24] (0.0001) |
| `hybrid_memory` | +0.29 [−0.45, 1.02] (0.45) | +0.34 [−1.01, 1.69] (0.62) | +0.11 [−0.30, 0.52] (0.59) |

Reading:

- H1 holds. The test gain (+4.10) sits between the LOO estimate on train (+3.32) and the
  in-sample `report` estimate (+5.18).
- Fusion beats pure re-ranking with the same teacher (+4.10 vs +2.97). The difference is largest on
  NFCorpus, where gte alone is below the hybrid (−0.51).
- The second teacher adds almost nothing on top of fusion (+4.17 vs +4.10) and doubles the
  teacher cost.
- The cascade that fuses only the 50% least certain questions keeps 71% of the gain (+2.90 of
  +4.10) with half the teacher calls.
- The query memory stays non-significant (+0.25, p 0.36), as on dev.
- The reference reproduces phase 1 exactly on SciFact and FiQA and within 0.05 on NFCorpus
  (`checks.hybrid_vs_baselines`: 36.51 vs 36.46).
- The six secondaries are descriptive; five are significant after Holm.

## 3. Ledger of gains

One row per system or idea, in chronological order. "Δ" is the difference to the row's reference;
macro first, then N / S / F where the run gives them. "Rule" says whether the result passed the
decision rule fixed before its run, when there was one. Commits are "run at / committed in" as the
research log gives them.

### Phase 1: baselines (test, harness check only)

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| BM25 and dense bge-small reproduce the published numbers | published BM25 32.1 / 68.7 / 25.1, bge-small 34.3 / 71.3 / 40.3 | test | largest deviation 0.07 | gate: within 0.5 | harness accepted (gate passed) | `runs/baselines.json` (`b21eca6` / `f60b4d1`) |
| Dense + BM25 convex hybrid (36.46 / 72.92 / 41.50) | dense alone (34.30 / 71.27 / 40.35) | test | +1.65 (+2.15 / +1.65 / +1.15), computed from the file | no test run | gain; becomes the reference system | `runs/baselines.json` |
| Dense + BM25 RRF instead of convex | dense + BM25 convex | test | −1.95 (−0.09 / −0.56 / −5.20), computed | no test run | loss; convex kept (D5) | `runs/baselines.json` |
| Dense + learned sparse (doc-v3-distill) convex | dense + BM25 convex | test | −0.41 (−0.29 / −1.65 / +0.71), computed | no test run | no gain; not used | `runs/baselines.json` |

### Phase 2a: teachers (whole dev, re-ranking the hybrid top-50)

| Idea | Against | Split | Δ (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| ms-marco-MiniLM-L12-v2 (33M) | best base hybrid on dev (34.31 / 74.33 / 42.78) | dev | −2.84 / −5.46 / −3.31 | none | loss; gate failed | `runs/teacher_dev.json` (`30dd330` / `b804e9e`) |
| gte-reranker-modernbert-base (150M) | same | dev | −0.06 / +1.59 / +6.32 | none | gain on 2 of 3; gate passed | same |
| granite-embedding-reranker-english-r2 (150M) | same | dev | +0.32 / +3.23 / +2.62 | none | gain; gate passed | same |
| bge-reranker-v2-m3 (568M, fp16) | same | dev | −1.18 / +1.22 / not run | none | rejected (1.17 pairs/s, ~104 h to label train) | same |
| Ensemble gte + granite (mean z-score) | same | dev | +1.38 / +2.99 / +6.41 | none | gain on all 3; gate passed; adopted as teacher | same |
| Candidate list = dense + BM25 top-50 | dense + learned sparse top-50 | dev | oracle nDCG@10 of the top-50 75.82 vs 74.58 macro | none | supports the choice made before the measurement (D6) | `runs/fusion_dev.json` (`a5449a9` / `735c6fe`) |

### Phase 3: one generalist query LoRA, K=1 (whole dev; seeds 1-3)

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| Query LoRA distilled from gte | base dense (49.09) | dev (selected on the same dev) | +0.46 (+0.96 / +0.03 / +0.40) | p 0.043 / 0.986 / 0.545 | gate passed by its rule; significant only on NFCorpus; does not hold on `report` (3b) | `runs/lora_k1_gte.json` (`bfcbefd` / `9989883`) |
| Query LoRA distilled from the ensemble | base dense (49.09) | dev (selected on the same dev) | +0.49 (+0.43 / +1.50 / −0.45) | p 0.243 / 0.261 / 0.497 | gate passed by its rule; no significant difference | `runs/lora_k1_ensemble.json` (`7c6db02` / `be19465`) |
| Same LoRAs inside the hybrid | base hybrid (50.17) | dev | +0.42 (gte), +0.47 (ensemble) | none | no test | same files |
| Ext. 1: label-free judge (teacher picks the configuration) | real dev labels | dev, 96 grid points | Kendall tau 0.56-0.67 (gte run); picking by judge loses 0.22-0.60 of a 0.83 gain | none | partial | `runs/lora_k1_gte.json` `label_free` |
| Ext. 2: adapter trained on a 70% corpus snapshot, evaluated on documents added later (`new`) | base dense | dev, `new` group | gte +0.57 / +1.69 / −0.36; ensemble +0.47 / +1.24 / −0.71 | 18 per-seed p, 2 below 0.05 (one each way) | inconclusive | `runs/drift_gte.json` (`4d226f6` / `7d8cb07`), `runs/drift_ensemble.json` (run at `2abdb00`, dirty: README only) |

### Phase 3b: student arms (`report` half, dense, vs base dense 50.96)

Macro for both teachers (gte / ensemble), per dataset for the ensemble (the registered teacher).
p per dataset vs base; no macro p in these runs.

| Idea | Δ macro gte / ensemble | Δ N / S / F (ensemble) | p N / S / F (ensemble) | Verdict | Source |
|---|---|---|---|---|---|
| `k1`: phase 3 adapter | +0.06 / −0.04 | −0.05 / +0.40 / −0.48 | 0.92 / 0.83 / 0.58 | no change; the phase 3 gain came from selecting on dev | `runs/lora_3b_gte.json` (`de17234` / `9ec7d0e`), `runs/lora_3b_ensemble.json` (`de17234` / `60f45fe`) |
| `wise`: half of the LoRA delta (lambda 0.5) | +0.85 / +0.34 | +0.48 / −0.28 / +0.81 | 0.19 / 0.83 / 0.21 | small gain, not stable across teachers | same |
| `capacity`: r 16 on all linears, 1 epoch | +0.61 / −0.69 | +1.33 / −2.12 / −1.27 | 0.040 / 0.33 / 0.14 | unstable (sign flips between teachers) | same |
| `twostage`: regress to per-question free vectors | −0.87 / −0.47 | −1.05 / +0.91 / −1.28 | 0.089 / 0.71 / 0.11 | loss in both | same |
| `memory_base`: training-free memory of past questions | +0.69 / +0.60 | +0.92 / +0.63 / +0.26 | 0.005 / 0.62 / 0.45 | gain in both teachers; with the ensemble significant only on NFCorpus (with gte also FiQA, p 0.033) | same |
| `memory_trained`: memory on the best trained arm | +1.16 / +0.72 | +0.77 / +1.38 / +0.03 | 0.14 / 0.48 / 0.97 | best system in both runs; built on full-dev picks | same |

### Phase 4: memory experts (`report` half, dense, ensemble teacher, vs base dense 50.96)

Gate fixed before the run (`MOE_GATE`): clustered memory beats the pooled memory on `report`
macro with p < 0.05 and picked K > 1.

| Idea | Against | Δ macro (N / S / F) | p macro | Verdict | Source |
|---|---|---|---|---|---|
| Pooled memory (one log for all datasets) | base | +0.60 (+0.92 / +0.63 / +0.26) | 0.21 (NF 0.005) | gain, not significant on the macro | `runs/memory_moe_ensemble.json` (`dd22b01` / `ed66c6f`) |
| Clustered memory, K = 4 | pooled memory | +0.64 vs base; +0.04 vs pooled | 0.705 vs pooled | **gate failed**: one pooled memory suffices | same |
| Pooled memory with fallback to base | pooled memory | +0.50 vs base | 0.023 vs pooled (worse) | loss vs pooled | same |
| Random clusters | base | +0.25 | 0.54 | smaller gain: the memory needs real neighbours | same |
| Oracle dataset router | base | +0.60 | 0.23 | ties pooled: routing adds nothing | same |
| Lambda per cluster | base | +0.55 | 0.27 | no gain over pooled | same |
| Memory on the phase 3 LoRA | base | +0.59 | 0.41 | ties pooled | same |
| MoE of LoRA experts (original design) | base | −0.10 (+0.20 / −0.14 / −0.36) | 0.91 | no gain | same |
| MoE of LoRAs + memory | base | +0.68 | 0.31 | same as memory alone | same |
| Log size 10% / 25% / 50% / 100% | base | −0.30 / +0.23 / +0.30 / +0.60 (macro 50.66 / 51.19 / 51.26 / 51.56) | none | gain grows with the log; the 100% point is one draw and (k, λ) was picked on it | same, `log_size_curve` |

### Block A0: free-vector ceiling, Rocchio, CSLS, scaled twostage (`report` half, dense)

| Idea | Against | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|
| Free query vector per question fitted to the ensemble teacher (step 20) | base dense | +5.52 (+5.18 / +5.69 / +5.70); reverse +6.29 | p 0.0001 | ceiling, not a method (transductive: uses the teacher on the evaluated questions) | `runs/free_ceiling_ensemble.json` (`a5449a9` / `735c6fe`) |
| Same with gte (step 100) | base dense | +5.06 (+4.30 / +4.70 / +6.18); reverse +4.11 | p 0.0001 | ceiling | `runs/free_ceiling_gte.json` (same) |
| Vector Rocchio PRF (k 5, a 0.9) | base dense | +0.19 (+0.29 / +0.10 / +0.19); reverse −0.32 | p 0.12 | no significant change; kept as a baseline | `runs/query_baselines.json` (same) |
| CSLS hubness correction (g 0.25) | base dense | −0.22 (+0.61 / −0.97 / −0.32); reverse +0.75 (p 0.093) | p 0.69 | no significant change | same |
| `twostage` adapter shrunk (lambda 0.25), ensemble | base dense | −0.04 (+0.52 / −1.34 / +0.70) | p 0.90 | no gain; twostage closed | `runs/twostage_scaled_ensemble.json` (same) |
| Same, gte | base dense | −0.10 (+0.55 / −1.30 / +0.46) | p 0.78 | no gain | `runs/twostage_scaled_gte.json` (same) |

### Block A1: memory in the hybrid, LOO (ensemble teacher, memory k 50, λ 0.25)

Rule D21, fixed before the run: the memory framing stays only if the hybrid gain is ≥ +0.2 macro
and the LOO hybrid CI is above 0.

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| Memory, dense | base dense | `report` | +0.70 (+0.98 / +0.72 / +0.40) | p 0.137 | gain, not significant | `runs/memory_lab_ensemble.json` (`693f52e`, results `2d50bbc`) |
| Memory, dense | base dense | LOO | **+0.94** (+0.78 / +2.10 / −0.07) | [0.65, 1.23], p 0.0001 | gain (dense only) | same |
| Memory, hybrid at the deployed alpha | base hybrid | `report` | −0.01 (−0.18 / −0.11 / +0.24) | p 0.98 | no change | same |
| Memory, hybrid at the deployed alpha | base hybrid | LOO | +0.08 (+0.16 / +0.41 / −0.34) | [−0.12, 0.27], p 0.45 | no change; **rule D21 failed** (path E) | same |
| "Is it a cache?" (pre-registered `CACHE_RULE`, ≥ 70% of the LOO gain from neighbours at cosine ≥ 0.90) | — | LOO | 65.4% from cosine ≥ 0.90, 44.0% from the top quintile | rule threshold 70% | not a cache | same, `cache_like` |

### Hybrid alpha sensitivity of the memory

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| (a) alpha picked on `select` per arm and dataset | base hybrid at its own `select` alpha | `report` | +0.04 (+0.47 / −0.25 / −0.09) | [−0.37, 0.45], p 0.84 | no change | `runs/memory_lab_ensemble.json` `hybrid_alpha` (`693f52e` / `4d962d4`) |
| (b) the alphas of (a) | same | LOO | −0.09 (+0.29 / +0.25 / −0.82) | [−0.26, 0.08], p 0.29 | no change | same |
| Oracle alpha per arm (upper bound) | same | `report` / LOO | +0.47 / +0.15 | [−0.63, 1.57] / [−0.05, 0.36] | no significant change even with the oracle | same |
| One shared alpha = 0.9 (best of 11, chosen after seeing `report`) | same | `report` / LOO | +1.44 / +0.77 | [0.34, 2.53] p 0.006 / [0.50, 1.04] | not a result: measures the base away from its own best alpha | same |

### Memory on a second encoder: e5-small-v2 (rule `E5_RULE`, fixed before the run; research log 5.20)

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| Memory, dense | base e5 dense | `report` | +2.49 (+0.58 / +4.56 / +2.32) | [0.68, 4.29], p 0.0012 | gain | `runs/memory_encoder_e5.json` (`36542b3`, results `7034523`) |
| Memory, dense | base e5 dense | LOO | **+1.40** (+0.94 / +2.44 / +0.83) | [1.07, 1.74], p 0.0001 | gain | same |
| Memory, hybrid | base e5 hybrid | `report` | +0.09 (+0.18 / −0.17 / +0.25) | [−0.38, 0.55], p 0.71 | no change | same |
| Memory, hybrid | base e5 hybrid | LOO | +0.21 (+0.64 / +0.10 / −0.12) | [0.01, 0.40], p 0.04 | small; shrinks ~85% from dense; **`E5_RULE` passed** (replicates) | same |

### Memory variants (54 configurations; same rule as D21)

| Idea | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| Rule pick: k 50, λ 0.25, T 0.05, hard gate at cosine 0.7, hybrid | base hybrid | `report` | +0.01 (+0.43 / −0.30 / −0.09) | [−0.39, 0.42], p 0.96 | no change; **rule failed** | `runs/memory_variants.json` (run at `3516983`, committed `d5f111b`) |
| Same pick, hybrid | base hybrid | LOO | −0.10 | [−0.26, 0.06] | no change | same |
| Same pick, dense | base dense | `report` / LOO | +0.50 / +0.94 | p 0.27 / [0.65, 1.23] | dense gain as before | same |

### Memory diagnostics (same rule)

| Idea | Against | Split | Δ macro | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|
| Log of the question's own dataset only | base dense | LOO | +0.94 | [0.64, 1.24] | the gain is in-domain | `runs/memory_diagnostics.json` (run at `3516983`, committed `d5f111b`) |
| Log of the other two datasets only | base dense | LOO | +0.01 | [−0.14, 0.16] | no transfer across domains | same |
| Neighbours by TF-IDF | base dense | LOO | +1.15 | [0.82, 1.47] | a little better than dense neighbours (+0.94) in dense only | same |
| Neighbours by RRF of dense and TF-IDF (`fused`, rule pick) | base hybrid | `report` / LOO | +0.15 / +0.10 | p 0.47 / [−0.07, 0.26] | no change; **rule failed** | same |
| Filter or weight the log by teacher agreement | base hybrid | `report` / LOO | −0.01 to +0.06 / −0.15 to −0.09 | CIs cross 0 | no gain | same |
| Mean of residuals refitted on 40-of-50 subsets | base hybrid | `report` / LOO | −0.02 / −0.16 | [−0.32, 0.01] (LOO) | no gain | same |

### Controls for the phase 3 negative (`report` half, dense, seed mean, vs the untrained base of the same encoder)

| Idea | Breaks premise | Seeds | Δ macro (N / S / F) | p | Verdict | Source |
|---|---|---|---|---|---|---|
| A7: supervised query LoRA (train qrels as targets), bge-small | **yes** (train qrels) | 3 | −0.28 (−0.42 / −0.51 / +0.08) | 0.73 | no gain: labels are not what limits the LoRA | `runs/lora_supervised.json` (`693f52e` / `4d962d4`) |
| B1: label-free LoRA on bge-base (110M), vs bge-base | no | 3 | −0.94 (+0.09 / −2.93 / +0.02) | 0.14 | loss; scale is not the fix (bge-base itself is +0.97 over bge-small, 51.92 vs 50.96) | `runs/lora_k1_base.json` (`6ca27cb`) |
| B3: both towers, full fine-tune, supervised, corpus re-indexed | **yes** (train qrels, re-indexing) | **1** | −1.71 (+1.76 / −3.98 / −2.93) | 0.12 | loss (one seed) | `runs/both_towers.json` (`693f52e` / `4d962d4`) |
| Ext. 3: output-space map q' = norm(q + f(q)) (Q-REACT-style), MLP pick | no | 3 | 0.00 (+0.23 / −0.04 / −0.19) | 1.00 | no change; −0.70 [−1.50, 0.10] vs the memory (p 0.09); −0.24 in the hybrid | `runs/output_adapter.json` (run at `3516983`, committed `d5f111b`) |
| Output map with balanced dataset sampling, vs proportional | no | 3 | −0.06 (−0.28 / +0.35 / −0.25) | 0.80 | no change | `runs/output_adapter_balanced.json` (same) |
| Phase 3 LoRA with backbone dropout off, vs on | no | 3 | −0.30 (−1.16 / −0.12 / +0.39) | 0.47 (NF 0.001) | no gain | `runs/k1_dropout.json` (same) |

### Teacher at query time on dev (research log 5.16; every row except hybrid + memory **breaks premise**: teacher at query time)

Rule `RR_RULE`, fixed before the run: the arm picked on `select` becomes the test candidate only if
its `report` gain over the hybrid is ≥ +0.5 macro with p < 0.05 and its LOO CI is above 0. beta
picked per dataset on `select`.

| Idea | Against | `report` Δ macro (N / S / F), p | LOO Δ macro [CI] (N / S / F) | Verdict | Source |
|---|---|---|---|---|---|
| Hybrid + memory (no teacher, does not break premise) | hybrid | +0.04 (+0.47 / −0.25 / −0.09), 0.84 | −0.09 [−0.26, 0.08] (+0.29 / +0.25 / −0.82) | no change | `runs/rerank_dev.json` (run at `3516983`, committed `d5f111b`) |
| Re-rank top-50 with gte | hybrid | +4.50 (+1.07 / +7.22 / +5.21), 0.0008 | +1.55 [0.94, 2.16] (−0.86 / −0.38 / +5.89) | gain, but loses on NF and SF in LOO | same |
| Re-rank with granite | hybrid | +2.99 (+1.40 / +5.76 / +1.83), 0.002 | +0.80 [0.29, 1.30] (−0.32 / +1.00 / +1.71) | gain | same |
| Re-rank with the ensemble | hybrid | +5.31 (+2.14 / +8.39 / +5.39), 0.0001 | +2.61 [2.08, 3.14] (+0.26 / +1.67 / +5.90) | gain | same |
| **Fuse gte with the hybrid score (rule pick, beta 0.7 / 0.6 / 0.8)** | hybrid | **+5.18 (+2.70 / +6.21 / +6.64), 0.0001** | **+3.32 [2.90, 3.75] (+1.00 / +1.94 / +7.03)** | **gain; rule passed; test candidate** | same |
| Fuse granite | hybrid | +3.11 (+2.16 / +3.96 / +3.21), 0.0001 | +2.13 [1.74, 2.52] | gain | same |
| Fuse the ensemble | hybrid | +4.26 (+2.49 / +4.91 / +5.39), 0.0001 | +3.14 [2.77, 3.52] | gain | same |
| Fuse gte over the memory first stage | hybrid | +4.12 (+2.83 / +3.72 / +5.81), 0.0001 | +3.04 [2.70, 3.39] | gain; memory adds nothing over fuse gte | same |
| Fuse granite over the memory first stage | hybrid | +3.12, 0.0001 | +1.88 [1.48, 2.27] | gain | same |
| Fuse the ensemble over the memory first stage | hybrid | +5.42 (+2.48 / +8.15 / +5.64), 0.0001 | +3.16 [2.71, 3.61] | gain | same |
| Cascade: fuse gte only on the share f of questions with the smallest first-stage margin (top-1 minus top-10 score) | fuse gte on all questions | share of the full gain: 43 / 64 / 82% at f 0.2 / 0.3 / 0.5 | 36 / 44 / 69 / 85% at f 0.2 / 0.3 / 0.5 / 0.7 | keeps most of the gain at a fraction of the teacher calls | same, `cascade` |

### Block L: labels and synthetic questions

| Idea | Breaks premise | Against | Split | Δ macro (N / S / F) | CI or p | Verdict | Source |
|---|---|---|---|---|---|---|---|
| L1: quality of the teachers' orderings as pseudo-labels | reads train qrels for evaluation only | first stage (train macro 52.0) | train | gte 53.4, granite 52.6, ensemble 54.5 (+2.6); oracle of the top-50 75.6 | none (descriptive) | teachers barely better than the first stage, except on FiQA; gte below it on NFCorpus (35.1 vs 36.0) | `runs/label_quality.json` (`0819f4f` / `2b1c279`) |
| L3: both towers supervised with 1% of the train qrels (1 seed) | **yes** | untrained bge-small, same pipeline | `report` | dense −3.80, hybrid −1.01, hybrid + fuse gte −0.90 | p 0.0001 / 0.19 / 0.18 | loss | `runs/label_curve.json` (`2b1c279` / `5602e9d`) |
| L3: 10% (1 seed) | **yes** | same | `report` | dense −0.86, hybrid +0.51, hybrid + fuse gte −1.77 | p 0.36 / 0.48 / 0.042 | no gain; loss with the teacher | same |
| L3: 100% (2 seeds) | **yes** | same | `report` | dense −0.76, hybrid +1.14, hybrid + fuse gte −0.25 | p 0.52 / 0.15 / 0.75 | no significant change | same |
| L2: GPL, both towers trained with MarginMSE on 37,951 synthetic questions labelled by both teachers, dense | re-indexing (label-free) | base dense, same run | `report` | −0.98 (+1.67 / −1.68 / −2.93) | p 0.18 | loss | `runs/gpl_train.json` (`2b1c279` / `ca21c9a`), data `runs/gpl_data.json` (`2b1c279` / `5602e9d`) |
| L2: GPL hybrid (secondary rule) | same | base hybrid | `report` | −0.81 (+0.55 / +0.81 / −3.80) | p 0.15 (FiQA 0.0002) | loss; rule failed | same |
| L2: GPL hybrid + fuse gte (primary rule: ≥ +0.5, p < 0.05) | same + teacher at query time | base hybrid + fuse gte | `report` | −0.86 (+0.15 / −0.87 / −1.86) | p 0.052 | loss; **rule failed**; candidate stays base + fuse gte | same |

### Final test (section 2)

| Idea | Against | Split | Δ macro (N / S / F) | CI, p (Holm) | Verdict | Source |
|---|---|---|---|---|---|---|
| **`fuse_gte`** (primary, **breaks premise**) | `hybrid` | test | **+4.10 (+1.26 / +4.93 / +6.11)** | **[3.30, 4.90], p 0.0001** | **gain; H1 passed** | `runs/final_test.json` (`1cafdd0` / `cf1947d`) |
| `fuse_ensemble` (breaks premise) | `hybrid` | test | +4.17 (+1.20 / +5.44 / +5.89) | [3.27, 5.08], 0.0006 | gain | same |
| `fuse_gte_memory` (breaks premise) | `hybrid` | test | +3.71 (+1.66 / +3.17 / +6.29) | [2.96, 4.45], 0.0006 | gain, below `fuse_gte` | same |
| `rerank_ensemble` (breaks premise) | `hybrid` | test | +3.57 (+0.57 / +5.26 / +4.87) | [2.53, 4.60], 0.0006 | gain | same |
| `rerank_gte` (breaks premise) | `hybrid` | test | +2.97 (−0.51 / +3.86 / +5.55) | [1.80, 4.14], 0.0006 | gain, loses on NFCorpus | same |
| `cascade_margin_fuse_gte_0.5` (breaks premise) | `hybrid` | test | +2.90 (+0.27 / +4.40 / +4.03) | [2.19, 3.61], 0.0006 | gain; 71% of `fuse_gte` with half the teacher calls | same |
| `hybrid_memory` (label-free, no teacher at query time) | `hybrid` | test | +0.25 (+0.29 / +0.34 / +0.11) | [−0.28, 0.78], 0.36 | no significant change | same |

## 4. Per block: what was tried and why it went that way

**Phase 1 baselines.** The harness had to reproduce published numbers before any comparison could
be trusted; it did, within 0.07. The convex dense + BM25 hybrid became the reference because it
beat RRF and the learned-sparse hybrid on test (seen only here, chosen on dev). The log notes that
this hybrid is already at or above the published single models of the same size, so every later
gain is measured against it, not against dense alone.

**Phase 2a teachers.** A teacher had to re-rank the hybrid top-50 clearly better than the hybrid,
otherwise there is nothing to distil. The 33M MiniLM was worse than the student; the 568M
bge-reranker was too slow on the local card. The two 150M teachers passed, and their ensemble was
the only teacher at least one point above the hybrid on all three datasets. The gap the teacher
opens (+1.38 / +2.99 / +6.41) is the gain every later block tried to capture.

**Phase 3, K=1 LoRA.** The idea was to move the teacher's ranking into the query tower so that
search stays a single dense lookup. It passed its gate (+0.46 / +0.49 macro on dev) but with no
significant difference except NFCorpus for gte. The log's diagnosis: the student underfits (loss
cut by 15-30% vs over 80% for free vectors) and the gate was measured on the dev it was selected
on (fresh seeds lost 0.37 and 0.84 points against the selected grid point). The drift extension was
inconclusive because the student itself had almost no effect.

**Phase 3b, student arms.** Selecting on `select` and measuring on `report` removed the selection
bias. The phase 3 adapter fell to +0.06 / −0.04. With gte, arms that change less (`wise` at half
the delta, `capacity` after one epoch) did better (with the ensemble, `capacity` lost 0.69), which the log reads as the student overshooting what
transfers from the 50 candidates to the full corpus. Trained arms flipped sign between teachers.
Only the training-free memory gained with both teachers.

**Phase 4, memory experts.** The plan's core claim was that experts per question cluster beat one
generalist. With the memory as the expert, four clusters tied one pooled memory (p 0.705), and a
dataset oracle router also tied. The log's reason: kNN over a pooled log already finds same-domain
neighbours. The MoE of LoRA experts did not beat base. The memory's gain grew with log size up to
the full 8,789 questions.

**Block A0.** Free vectors fitted to the teacher per question reach +5.52 on `report`, so the
frozen document index is not the ceiling; this is transductive and only an upper bound. Rocchio
and CSLS, the classic training-free query-side baselines, did not separate from noise. Shrinking
the twostage adapter did not turn it into a gain.

**Block A1 and alpha.** The memory's dense gain is real in LOO (+0.94) but disappears once BM25 is
fused in (+0.08 LOO). The log's reading: the memory helps on questions where BM25 already beats
dense, so both fix the same questions; fusion keeps about 20% of the memory's improvements. No
alpha chosen without looking at the reported questions recovers a hybrid gain. The gain is not a
cache of near-duplicates (65.4% < 70%).

**Memory variants and diagnostics.** 54 variants (temperature, PCA, gates) and four diagnostic
families did not change the hybrid result; each re-ran the D21 rule and failed it. The diagnostics
show the memory is in-domain (other datasets' log gives +0.01) and that FiQA, the largest log, gets
nothing from its own memory in LOO. The log's explanation for FiQA is that it has almost no close
neighbours (1.1% of its train questions have a log neighbour at cosine ≥ 0.90, against 10% on
NFCorpus and 36% on SciFact; `runs/memory_lab_ensemble.json` `strata`).

**Controls for the phase 3 negative.** Each control removes one suspected cause: label source
(A7, train qrels), encoder size (B1, 110M), frozen document tower (B3, both towers re-indexed),
in-weights adapter (output map), dataset imbalance (balanced sampling), backbone dropout. None
beat its base on `report`. The log's conclusion: the limit is generalising the teacher's
per-question correction to new questions, not any of those factors. B3 has one seed; A7 and B3 use
one recipe each.

**Teacher at query time.** After the premises were dropped (D22), the question became how to get
the teacher's own gain at lower cost. Fusing the teacher score with the first-stage score beat pure
re-ranking in LOO for every teacher (gte +3.32 vs +1.55): in LOO, re-ranking with gte loses on
NFCorpus and SciFact and re-ranking with granite loses on NFCorpus; fusion never loses on any
dataset. The memory adds nothing once the teacher is in the loop. `fuse
gte` passed `RR_RULE` and became the only test candidate.

**Block L.** L1 measured how good the teachers' labels are: only a little better than the first
stage they re-order, almost all of the edge on FiQA, and gte is worse than the first stage on
NFCorpus. That bounds what any distilled student can learn. L3 (supervised with real labels) and
L2 (GPL synthetic questions) trained both towers with re-indexing; neither beat the untrained base
on `report`, with or without the teacher at query time. The log's reading is that the 33M encoder
gains nothing reliable from any training signal tried here; GPL lost most on FiQA, where only 4,000
of 57,638 documents generated questions (a cut for the 3 h Kaggle budget).

**Final test.** One run, protected as in section 2. The primary held on every dataset.

## 5. Cost of each gain

Paid calls: 0 for the whole project (research log 10.0, cost ledger). Everything runs on open
models, the local GTX 1650 / i7-11800H, and the free Kaggle T4.

### Kaggle T4 hours (cost ledger, `kaggle quota`; not stored in the run files)

From `docs/estado-e-decisao.md` "Orçamento de computação" and research log 10.0. The run files
record command time (`seconds.total`), which is shorter than the Kaggle session; both are given
where the file has it.

| Run | Kaggle session (h) | Command time in the run file | Result file |
|---|---|---|---|
| granite labels on train | 3.93 | not recorded as a total | `runs/label_train_granite.json` |
| gte labels on train (FiQA) | 1.65 | not recorded as a total | `runs/label_train_gte.json` |
| Phase 3, gte | 0.54 | 1,841 s (0.51 h) | `runs/lora_k1_gte.json` |
| Phase 3, ensemble | 0.57 | 1,871 s (0.52 h) | `runs/lora_k1_ensemble.json` |
| Phase 3b, gte | 0.76 | 2,644 s (0.73 h) | `runs/lora_3b_gte.json` |
| Phase 3b, ensemble | 0.73 | 2,550 s (0.71 h) | `runs/lora_3b_ensemble.json` |
| Phase 4 | 0.16 | 476 s (0.13 h) | `runs/memory_moe_ensemble.json` |
| Environment test | 0.03 | — | none |
| B3 both towers | 1.68 | 6,052 s (1.68 h) | `runs/both_towers.json` |
| B1 bge-base LoRA | 0.69 | 2,469 s (0.69 h) | `runs/lora_k1_base.json` |
| Block L: GPL data, label curve, GPL train (three sessions) | 2.01 + 2.12 + 2.21 = 6.34 | 7,075 s (1.97 h), 7,441 s (2.07 h), 7,869 s (2.19 h) | `runs/gpl_data.json`, `runs/label_curve.json`, `runs/gpl_train.json` |
| B5 freeze-test (teacher scores on the test candidates) | 1.42 (session 5,115 s) | 5,013 s (1.39 h) | `runs/final_frozen.json` |
| **Total** | **18.95 of 30** (11.05 left) | | |

The ledger does not map the three block L session times to the three runs one by one. Before D22,
11.19 h were used; the listed runs sum to 10.74 h, so about 0.45 h were interrupted attempts with no
run file (derived from the ledger, not recorded anywhere).

Local CPU: about 9 h in total (ledger). Per CPU run, from the `seconds.total` of the files
(`lora_supervised`, `output_adapter`, `output_adapter_balanced`, `k1_dropout`, `memory_variants`,
`memory_diagnostics`, `memory_lab_ensemble`, `rerank_dev`, `label_quality`; together 15,783 s,
4.38 h): A7 1.09 h, output map 0.15 h, balanced 0.08 h,
dropout 1.79 h, memory variants 0.47 h, memory diagnostics 0.33 h, memory lab 0.22 h, rerank-dev
0.21 h, label quality 2.1 min. `runs/final_test.json` has no time field (the log says under 2 min).

### Cost at query time

The winning systems add a cross-encoder over 50 (question, document) pairs per question.

| System | Teacher calls per question | Time per question | Source |
|---|---|---|---|
| Hybrid (reference), hybrid + memory | 0 | not measured per question | — |
| `fuse_gte`, `rerank_gte`, `fuse_gte_memory` | 50 pairs (gte, 150M) | GTX 1650: 2.3-3.8 s; T4: 1.1 s (FiQA); local CPU: 16-24 s | `runs/rerank_dev.json` `latency` (GPU from labelling throughput, CPU measured with another job running; an earlier run without it measured 12.8-19.4 s) |
| `fuse_gte` on the test candidates, T4 | 50 pairs | 1.2-2.0 s (25.3 / 26.6 / 40.5 pairs/s) | `runs/final_frozen.json` `teacher_runs.gte.test` (time per question derived as 50 / rate) |
| `fuse_ensemble`, `rerank_ensemble` | 100 pairs (two teachers) | about twice the above (GTX 1650 4.6-7.6 s; T4 FiQA 2.5 s; CPU 30-47 s) | `runs/rerank_dev.json` `latency` |
| `cascade_margin_fuse_gte_0.5` | 50 pairs on half the questions | half of `fuse_gte` on average | `runs/final_frozen.json` `cascade_changed` (162 / 150 / 324 test questions fused) |

Per gain: on test, `fuse_gte` buys +4.10 for one 150M cross-encoder call per question;
`fuse_ensemble` buys +0.07 more for a second one; the cascade keeps +2.90 at half the calls.

Cost of the label-free memory (no teacher at query time): each question added to the log costs the
scores of two teachers on 50 pairs (2.5 s on FiQA to 4.0 s on NFCorpus on the T4, derived as
50 / rate from the test-scoring rates in `runs/final_frozen.json` `teacher_runs`; 4.6-7.6 s on the
GTX 1650, `runs/rerank_dev.json` `latency`) and a 60-step free vector (12.6 s for all 8,789 train questions on CPU,
`runs/cpu_timing.json` per dataset `fit_free_60`). At query time it adds a kNN over the log.

## 6. Caveats that affect reading the gains

- **Small dev halves.** `report` has 162 / 50 / 250 questions. SciFact's 50 questions make most
  SciFact differences on dev indistinguishable from noise (SciFact seed std up to 1.6 points in
  3b).
- **Winner's curse from select to report.** Every dev gain was picked on `select` and measured on
  `report`; the shrinkage is visible (memory +0.79 on `select` vs +0.60 on `report`; phase 3 lost
  0.37 and 0.84 points from the picked grid point to fresh seeds). Phase 3 itself selected on the
  whole dev. Several grids (memory k and λ, free-vector settings, capacity tau) were fixed after
  whole-dev diagnostics, which favours those arms on `report`.
- **`report` is not fully fresh for the teacher arms.** The teachers were chosen on the whole dev in
  phase 2a; only beta was picked on `select`. LOO (+3.32) is the cleaner dev estimate.
- **Alpha and beta re-picked on the whole dev for the test.** The frozen systems re-picked alpha and
  beta on the whole dev (twice the questions, same grids), so they can differ from the 5.16 picks
  (`checks` in `runs/final_frozen.json`). The in-sample dev score at those picks (`fuse_gte` 54.81 vs
  `hybrid` 50.19) is optimistic; the test is the only clean estimate.
- **The hybrid's test numbers were already known.** Phase 1 evaluated the dense + BM25 hybrid on test
  (36.46 / 72.92 / 41.50) to check the harness. The frozen hybrid uses the same alphas and
  reproduces them; nothing was chosen from those numbers, and no other arm had touched test.
- **Cached teacher pairs on dev.** Where a first stage differed from the one labelled earlier, pairs
  without a teacher score were dropped; this favours the hybrid reference by at most 0.08 (dev) and
  0.37 (LOO) and handicaps the memory arms. On test, all pairs were scored (0 missing).
- **Granite contamination.** The granite model card does not list all its training data; the three
  datasets are not among the named sources, but this is unconfirmed. If granite saw these labels,
  every ensemble result is weaker as a label-free claim. gte's training data has not been checked
  either. The primary arm uses gte only.
- **CUDA non-determinism.** CUDA training is not bitwise reproducible; grid points move by about 0.1
  between reruns, so seed std is a lower bound. CPU and T4 differ in the third decimal of the loss,
  enough to change picks on flat grids (memory k 20 → 50 on a 0.04 tie).
- **Single seed where noted.** B3 (both towers) has one seed; L3 at 1% and 10% has one seed; L3 at
  100% and GPL have two. Where `same_pick_both_ways` is false (B3, output map, GPL), the reverse
  direction is not a valid estimate and is not used.
- **Multiplicity on dev.** 3b reports 36 descriptive p-values with no correction. Only the test
  secondaries carry a Holm correction.
- **Premises.** The only significant gains on test use the teacher at query time, which the original
  setting excluded (D22). Under the original premises the project's result is negative (path E).
- **Scope.** Three small English datasets, one 33M base model, two 150M teachers. The joint
  three-corpus index of the plan was not implemented. A 4th dataset for external validation was
  not run; the test of these three datasets is spent.
