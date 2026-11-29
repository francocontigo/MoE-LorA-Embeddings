# Research log: query-side LoRA experts for label-free hybrid search

This log is the raw material for a paper. It records every design decision, the evidence behind
it, the alternatives that were considered, the results so far (positive and negative), and the
threats to validity. It was first written from the repository state at commit `2abdb00`
(2026-11-28 13:48 -0300) and last updated on 2026-11-29 at `5cb0c77`, with result files that the
next commit adds (`runs/output_adapter*.json`, `runs/memory_variants.json`, `runs/k1_dropout.json`,
`runs/lora_k1_base.json`).

Conventions:

- All nDCG@10 values are x100. "Dev" is the labelled dev split; "test" is the BEIR test split.
- Every number cites its source: a file in `runs/`, a commit (short hash), or the
  diagnostics list in section 6 (marked **[diag]**). Numbers that exist only in the README or in
  working notes are marked **[README]** or **[notes]** and listed again in section 9.4.
- "Macro" is the unweighted mean over NFCorpus, SciFact and FiQA.
- The approved project plan lives outside the repository; it is cited as "the plan".

---

## 0. Status at a glance

| Phase | What | Gate | Status | Source |
|---|---|---|---|---|
| 0 | Project, memory guard (2 GB VRAM / 8 GB RAM) | CUDA available, VRAM guard fires in a test | passed | `02e3d7b`, `tests/test_smoke.py` |
| 1 | Data, evaluation harness, baselines | reproduce published BM25 and bge-small within 0.5 on test | **passed** | `runs/baselines.json` (`f60b4d1`) |
| 2a | Teacher selection on dev | >= 1 point over the best base hybrid on >= 2 of 3 datasets | **passed** (gte, granite, ensemble) | `runs/teacher_dev.json` (`b804e9e`) |
| 2b | Teacher labels on the train questions | none | done (gte and granite) | `runs/label_train_*.json` (`2abdb00`) |
| 3 | One generalist query LoRA (K=1) | seed mean > base dense on >= 2 of 3, macro > base | **passed** by the rule with both teachers, no significant difference: gte +0.46 macro, ensemble +0.49 | `runs/lora_k1_gte.json` (`9989883`), `runs/lora_k1_ensemble.json` (`be19465`) |
| ext. 1 | Label-free judge | none (observational) | measured with gte run | `runs/lora_k1_gte.json` |
| ext. 2 | Corpus change (drift) | none | measured with gte; inconclusive | `runs/drift_gte.json` (`7d8cb07`) |
| 3b | A better student (arms on dev halves) | none | measured with both teachers: trained arms unstable; the memory replicates (+0.69 / +0.60 over base) | `runs/lora_3b_gte.json` (`9ec7d0e`), `runs/lora_3b_ensemble.json` (`60f45fe`) |
| 4 | Memory experts (redesigned after 3b) | clustered memory > pooled memory, macro p < 0.05, K > 1 | **failed**: a single pooled memory suffices; gain grows with log size | `runs/memory_moe_ensemble.json` (`ed66c6f`) |
| A0 | Diagnostics as commands | none | done | section 5.10 |
| A1 + A4 | Memory in the hybrid, LOO, strata, smoothness | D21 rule: hybrid ≥ +0.2 and LOO CI above 0 | **failed**: path E (empirical study) | `runs/memory_lab_ensemble.json` (`2d50bbc`), section 5.11 |
| — | Hybrid alpha sensitivity | none | done: no fair alpha choice gives a hybrid gain | `runs/memory_lab_ensemble.json` `hybrid_alpha` (`4d962d4`), section 5.12 |
| A7, B1, B3, ext. 3 | Controls for the phase 3 negative (supervised, 110M, both towers, output-space map, balancing, dropout) | none | done: none beats base on `report` | section 5.13 |
| — | Memory variants (temperature, PCA, gates) | D21-style rule in `settings.rule` | **failed**: path E kept | `runs/memory_variants.json`, section 5.14 |
| — | Memory diagnostics (LODO, neighbour space, teacher agreement, stability) | same rule | **failed**: path E kept; the memory is in-domain | `runs/memory_diagnostics.json` (`d5f111b`), section 5.15 |
| — | Premises dropped (D22) | rules fixed per run | see below | section 10.0 |
| — | Teacher at query time: re-rank, fusion, cascade | `RR_RULE`: report ≥ +0.5, p < 0.05, LOO CI > 0 | **passed**: `fuse_gte` +5.18 report, +3.32 LOO, candidate for the test | `runs/rerank_dev.json` (`d5f111b`), section 5.16 |
| L1 | Pseudo-label quality of the teachers vs train qrels | none (descriptive) | done: ensemble 54.5 vs first stage 52.0 train nDCG@10, oracle 75.6 | `runs/label_quality.json` (`2b1c279`), section 5.17 |
| L3 | Label-efficiency curve: supervised both towers with 1%, 10%, 100% of the train qrels (reference, breaks the label-free premise) | none (reference curve) | done: no fraction beats the untrained base on `report`; 100% gives dense −0.76, hybrid +1.14 (p 0.15), hybrid + fuse_gte −0.25 | `runs/label_curve.json` (`5602e9d`), section 5.18 |
| L2 | GPL: synthetic questions labelled by both teachers, both towers with MarginMSE | fixed before results (5.18): GPL + fuse_gte vs base + fuse_gte, report ≥ +0.5, p < 0.05 | **failed**: GPL + fuse_gte −0.86 (p 0.052), GPL hybrid −0.81, dense −0.98; candidate stays base + fuse_gte | `runs/gpl_data.json` (`5602e9d`), `runs/gpl_train.json` (`ca21c9a`), section 5.18 |
| 5, 6 | Reassignment, growth | see plan | dropped | the plan |
| B5 | Frozen final systems: alpha/beta on the whole dev, test candidates scored by both teachers (test qrels not read) | 0 missing teacher pairs, clean tree | done | `runs/final_frozen.json` (`3136d06`, run at `65d4fff`), section 5.19 |
| 7 | Single pre-registered test run | H1: `fuse_gte` > `hybrid`, macro nDCG@10, p < 0.05 (`docs/preregistration.md`, binding at `1cafdd0`) | **passed**: +4.10 [3.30, 4.90], p 0.0001; 5 of 6 secondaries significant after Holm (memory not) | `runs/final_test.json` (`cf1947d`), section 5.19 |
| A3 (e5) | The memory's dense-vs-hybrid result on a second encoder (`intfloat/e5-small-v2`) | `E5_RULE`: dense LOO CI above 0 and hybrid LOO gain below half of the dense one | **passed** (replicates): dense +1.40 [1.07, 1.74], hybrid +0.21 [0.01, 0.40] | `runs/memory_encoder_e5.json` (`7034523`, run at `36542b3`), section 5.20 |
| ext. 3 | Output-vector adapter for closed API embeddings | none | done (Q-REACT-style low-rank / MLP map): 0.00 vs base | `runs/output_adapter.json`, section 5.13 |

---

## 1. Problem, setting and claims

### 1.1 Problem

Enterprise search over a private corpus, with these practical conditions:

- the only adaptation signal is a **log of user questions with no relevance labels**;
- the document index is expensive to rebuild, so the **document embeddings must stay fixed**;
- the hardware budget is small (2 GB VRAM, 8 GB RAM);
- new kinds of questions keep appearing.

Proposed system (the plan, "Ideia central"): a frozen hybrid retriever (BM25 or learned sparse +
`BAAI/bge-small-en-v1.5`, 33M parameters, 384 dimensions), plus LoRA adapters on the **query
tower only**, trained by distilling a local cross-encoder's scores over the top-50 hybrid
candidates of each logged question. The adapters are organised as a mixture of experts that is
discovered by clustering the logged questions, routed by nearest centroid with fallback to the
base model, and grown incrementally when unmatched questions accumulate.

Language: English first. Evaluation: BEIR nDCG@10 on NFCorpus, SciFact and FiQA-2018.

### 1.2 Claims we hope to make, and their current support

| # | Claim | Current support |
|---|---|---|
| C1a | A query-only LoRA distilled from a cross-encoder on an unlabelled question log (this recipe) improves a 33M dense retriever without re-indexing. | **Not supported.** On the full dev it looked like +0.46 (gte) / +0.49 (ensemble) (`runs/lora_k1_*.json`), but on the `report` half it is +0.06 / −0.04 (`runs/lora_3b_*.json`, section 5.7). |
| C1b | The negative is specific to the label source, the encoder size, the frozen document tower or the loss shape. | **Not supported** (section 5.13). Supervised query LoRA (train qrels) −0.28 macro on `report` (`runs/lora_supervised.json`); the same label-free LoRA on bge-base (110M) −0.94 vs bge-base itself (`runs/lora_k1_base.json`); both towers fine-tuned with train qrels and re-indexing −1.71, one seed (`runs/both_towers.json`); an output-space map 0.00 (`runs/output_adapter.json`); GPL synthetic questions, both towers −0.98 dense (`runs/gpl_train.json`); both towers with 100% of the train qrels, two seeds, −0.76 dense / +1.14 hybrid (p 0.15) (`runs/label_curve.json`). No learner beats its base on `report` (section 5.18). |
| C2 | A mixture of query-side experts discovered from the questions beats a single generalist adapter. | **Not supported** (phase 4, section 5.8): neither memory experts nor LoRA experts beat a single pooled memory. |
| C3 | New experts can be added for new question types without hurting old ones. | **Not tested** (phase 6). |
| C4 | Tier 1: beat every published model of the same size and the best hybrid of the base model. Tier 2: beat models 4-10x larger. Tier 3 (NV-Embed-v2, supervised): recorded, not promised. | **Not tested** (test split reserved for phase 7). Note: on the phase 1 harness check, the base hybrid alone is already at or above the tier 1 single-model numbers (section 5.1), so tier 1 must be read as "beat the base hybrid". |
| C5 | A query adapter trained on a corpus snapshot still helps on documents indexed later, with no retraining. | **Inconclusive** (`runs/drift_gte.json`, section 5.6). |
| C6 | The teacher can replace dev labels for model selection (label-free judge). | **Partial.** Kendall tau 0.56-0.67 with real dev nDCG over 96 grid points; choosing by the judge costs 0.22-0.60 of a 0.83 macro gain (`runs/lora_k1_gte.json`). |
| C7 | The frozen document index is not what limits query-side adaptation; the student is. | **First half supported** by a command: free query vectors reach +5.52 macro on `report` (`runs/free_ceiling_ensemble.json`, section 5.10). Second half refined by 5.13: no student tried (LoRA, supervised LoRA, larger encoder, output map) turns the per-question corrections into a function of new questions. |
| C8 | The query-side memory improves the deployed hybrid (dense + BM25). | **Not supported.** Dense LOO +0.94 [0.65, 1.23] but hybrid LOO +0.08 [−0.12, 0.27] at the deployed alpha (section 5.11), +0.04 [−0.37, 0.45] on `report` with alpha picked on `select` and −0.09 [−0.26, 0.08] on LOO at those alphas (section 5.12); 54 variants do not change this (section 5.14). On e5-small-v2 the pattern repeats by a rule fixed before the run: dense LOO +1.40 [1.07, 1.74], hybrid +0.21 [0.01, 0.40] (section 5.20). |
| C9 | The memory transfers to other encoders (closed API embeddings). | **Partly tested** (5.20): the dense gain repeats on e5-small-v2, an open encoder of another family (LOO +1.40 [1.07, 1.74]); no closed API was tried. |
| C10 | A label-free output-space map (Q-REACT-style low-rank or MLP correction of the query vector) improves the dense retriever. | **Not supported**: 0.00 macro vs base, −0.70 vs the memory (p = 0.09) (`runs/output_adapter.json`, section 5.13). |

---

## 2. Constraints and why

### 2.1 Hardware caps (enforced in code)

- **VRAM 2 GB.** `cap_vram()` in `moe_lora/evaluate.py` sets the PyTorch allocator fraction so
  allocator + a fixed 0.25 GB allowance for the CUDA context stay within 2 GB; exceeding it raises
  out-of-memory. Every entry point in `run.py` calls it first. The cap is a fraction of the card,
  so it applies on any GPU (GTX 1650 4 GB locally, Kaggle T4 16 GB). The 0.25 GB context
  allowance was measured as ~0.1 GB on the GTX 1650 **[README]**; it has not been measured on the
  T4 in any committed run (runs after `4412c02` record `device_used_gb` and `reserved_now_gb` to
  allow that check).
- **RAM 8 GB.** `peak_memory()` reads the process peak (`peak_wset` on Windows, `ru_maxrss` on
  Linux since `4412c02`) at fixed points and raises if it exceeds 8 GB. It does not stop a run at
  the instant RAM crosses the limit.
- Single process on the GPU (`num_workers=0`), one GPU job at a time.
- Why: the owner's target deployment budget. The local card is a GTX 1650 4 GB; 2 GB is a
  deliberate, stricter cap so that results transfer to small inference boxes.

Consequences that shaped decisions: the 568M teacher `bge-reranker-v2-m3` only fits in fp16
(fp32 weights alone are 2.3 GB, `moe_lora/teacher.py`); the learned sparse encoder runs with
batch 4 because batch 8 hits the cap on 512-token SciFact batches (`moe_lora/index.py`).

### 2.2 Label-free scenario

The training signal is only the train **questions** of each dataset (their relevance labels are
never read). Labels are used on the dev split for model selection, which the plan justifies as
realistic ("a small labelled set is realistic in a company"). Test labels are used once at the
end (and once in phase 1 to check the harness).

### 2.3 Frozen document index

Document embeddings are computed once with the base model and cached; only the query tower is
adapted. Enterprise motivation: creating, replacing or removing an expert never requires
re-indexing the corpus; all experts live in the same vector space, so experts can be mixed and
the system can fall back to the base model. Cost: the student can only move queries, never
documents. Section 6 checks how much room that leaves.

---

## 3. Protocol

### 3.1 Datasets and splits

Only three small BEIR datasets have train questions separate from test (the plan). Hub
revisions are pinned in `moe_lora/data.py`.

| Dataset | Corpus | Train | Dev | Test | Notes |
|---|---|---|---|---|---|
| NFCorpus | 3,633 | 2,582 | 323 | 323 | 8 train and 1 dev questions dropped as text duplicates of later splits |
| SciFact | 5,183 | 707 | 100 | 300 | no official dev: 100 train questions moved to dev (`random.Random(0)`); 2 train questions dropped as duplicates |
| FiQA-2018 | 57,638 | 5,500 | 500 | 648 | none dropped |

Source: `runs/baselines.json` (`queries`, `corpus`, `dropped_duplicate_queries`).

Duplicate handling (`data.load`): the published splits repeat a few question texts across splits.
Test stays as published (comparability with the literature); the copy is dropped from the earlier
split of each pair (train vs test, dev vs test, then train vs dev).

Evaluation is per dataset over that dataset's corpus (comparable to published numbers). The
plan's joint index of the three corpora (~66k documents) as an enterprise simulation is **not
implemented** yet.

### 3.2 Metric and statistics

- nDCG@10 with `pytrec_eval` (trec_eval gains, as BEIR and MTEB use); a query missing from a run
  counts as 0 (`moe_lora/evaluate.py`).
- Dense retrieval: exact top-1000 by dot product over normalised embeddings.
- Paired test: two-sided sign-flip randomisation test on per-query differences, 10,000
  permutations, seed 0 (`paired_randomization`). The plan's phase 7 mentions a per-query
  bootstrap; the code uses sign-flip throughout. Decide before phase 7 and keep one.
- Seeds: std is the sample std over seeds (n-1).

### 3.3 What each split is used for

| Split | Used for | Not used for |
|---|---|---|
| train questions (no labels) | teacher candidates and labels, training, memory bank (3b) | relevance labels are never read |
| dev (labels) | fusion weight alpha, teacher choice, grid selection, phase gates, diagnostics; from phase 3b on, split into select and report halves | - |
| test (labels) | phase 1 harness check only; final evaluation once in phase 7 | any selection |

### 3.4 Leakage guards in code

- `data.check_leakage` raises if two of train/dev/test share a question id or a normalised
  question text; every command calls it after loading.
- `teacher.candidates` raises if any test question id is passed ("test queries cannot be
  candidates"), so no test question is ever labelled by a teacher or trained on.
- `lora-k1`, `drift` and `lora-3b` never retrieve or evaluate a test question.
- `label-train` and `prepare` check that the fusion weight used to build candidates equals the one
  recorded in `runs/teacher_dev.json` (`ValueError` otherwise).
- Strict teacher cache (since `b43225c`): only `label-train` and `teacher-dev` may score pairs;
  training commands read the cache and fail if more than 0.1% of pairs are missing
  (`teacher.MISSING_MAX`), else drop the missing pair and record `missing_pairs`.
- Adapters are tied to the run that produced them by sha256 (since `b43225c`); `drift` and
  `lora-3b` refuse a mismatching adapter.
- Tests: `tests/test_smoke.py` covers leakage, nDCG known answer, fusion, distillation loss and
  padding, negative masking, strict cache, judge, dev halves, memory shift, LoRA scaling.

### 3.5 Pre-registered gates

| Phase | Gate (fixed before running) | Where |
|---|---|---|
| 1 | BM25 and dense within 0.5 of published test nDCG@10 on all 3 datasets | `run.py` `TOLERANCE`, `GATED` |
| 2a | teacher reranking the fusion top-50 beats the best base hybrid on dev by >= 1 point on >= 2 of 3 datasets | `run.py` `GATE_POINTS`, `GATE_DATASETS` |
| 3 | seed-mean dense dev nDCG@10 above base dense on >= 2 of 3 datasets AND macro above base macro; p-values informative only | `run.py` `K1_GATE` |
| 3b | no gate: measures and picks the phase 4 student | README |
| 4 | MoE beats K=1 on dev with a paired test, else report that one LoRA suffices | the plan |
| 6 | a new expert is born on its own; FiQA does not drop; new domains rise | the plan |
| 7 | tables generated from `runs/*.json`; gains declared only with p < 0.05 against the tier baseline | the plan |

Note the tension between phase 3's gate (no significance needed) and the plan's phase 7 rule
(p < 0.05). Phase 3 passed on its own rule; under the phase 7 rule only NFCorpus would count.

### 3.6 Dev halves from phase 3b on

`data.dev_halves`: dev question ids sorted by sha1 of `"<dataset>:<id>"`, cut in the middle;
`select` gets the smaller half. Sizes: NFCorpus 161 / 162, SciFact 50 / 50, FiQA 250 / 250
(derived from the dev sizes above). Every phase 3b choice uses `select`; every reported number
and p-value uses `report`. Phase 3 (`lora-k1`) keeps using the whole dev split as registered.

### 3.7 Test use

The test split has been evaluated exactly once, in phase 1 (`runs/baselines.json`), to check that
the harness reproduces published numbers. That run also recorded test numbers for the hybrids,
so those values have been seen; nothing was tuned on them (alphas are chosen on dev). The next
test evaluation is phase 7.

---

## 4. Decision log

Each entry: date (from commit or approval), decision, alternatives, evidence, consequence.

### D1. Setting: label-free question log, English, hard hardware caps (2026-11-27)
- **Decision:** main scenario is "questions only, no relevance labels", English first; 2 GB VRAM
  and 8 GB RAM enforced in code.
- **Alternatives:** labelled fine-tuning (not the enterprise situation); multilingual first.
- **Evidence:** owner's choice; plan "Contexto".
- **Consequence:** pseudo-labels from a local cross-encoder; teachers limited to what fits 2 GB.
  Commits `7462bac`, `02e3d7b`, `b92b1c6`.

### D2. Base model and frozen document index (2026-11-27)
- **Decision:** `bge-small-en-v1.5` (33M) frozen; LoRA only on the query tower; document
  embeddings computed once.
- **Alternatives:** fine-tune both towers (requires re-indexing; Jain et al. 2601.04646 report a
  small loss for query-only, number not verified from the abstract); a larger base (does not leave
  room for teacher and training within 2 GB).
- **Evidence:** plan table (RouterRetriever 2409.02685; Jain et al. 2601.04646).
- **Consequence:** an untrained adapter (B = 0) reproduces the base model exactly; this is used
  as the "base" arm in every run (same code path).

### D3. Datasets, dev for SciFact, duplicate removal (2026-11-27)
- **Decision:** NFCorpus, SciFact, FiQA; SciFact dev = 100 train questions (seed 0); duplicate
  texts dropped from the earlier split.
- **Alternatives:** other BEIR sets (no separate train questions); keep duplicates (leakage).
- **Evidence:** `runs/baselines.json` split sizes; commit `cf10ab6`.
- **Consequence:** SciFact dev is drawn from the train distribution and is small (100; 50 per half).

### D4. Harness check on test (phase 1 gate) (2026-11-27)
- **Decision:** accept the harness: BM25 and dense within 0.5 of published on all 3 datasets.
- **Evidence:** `runs/baselines.json` (run at `b21eca6`, committed `f60b4d1`); table 5.1.
- **Consequence:** published tier numbers are comparable to ours; test is now closed until phase 7.

### D5. Convex fusion rather than RRF, alpha on dev (2026-11-27)
- **Decision:** min-max normalised convex combination, alpha in {0, 0.1, ..., 1} chosen on dev.
- **Alternatives:** RRF (k = 60).
- **Evidence:** literature before running (Bruch et al. 2210.11934: CC outperforms RRF in and out
  of domain, verified from abstract). After running, on test (seen in phase 1 only): convex beats
  RRF in 5 of 6 (pair, dataset) cells; RRF wins dense+sparse on SciFact (72.03 vs 71.27). RRF of
  dense+BM25 on FiQA (36.30) is below dense alone (40.35) (`runs/baselines.json`).
- **Consequence:** alpha = 0.5 / 0.7 / 0.8 for dense+BM25 and 0.4 / 1.0 / 0.7 for dense+sparse
  (`runs/baselines.json`).

### D6. Teacher candidate list: top-50 of dense+BM25 convex fusion (2026-11-28)
- **Decision:** teachers rerank the top-50 of the dense+BM25 fusion.
- **Alternatives:** dense+learned-sparse fusion; dense only; top-100 (teacher optimisation 2b,
  not tried).
- **Evidence (after the fact, `runs/fusion_dev.json`, `7c6db02`):** dense+BM25 has the highest
  macro oracle ceiling of the top-50 (75.82 vs 74.58 for dense+sparse, 73.90 dense, 64.34 BM25).
  The difference comes from SciFact, where the dev-picked alpha for dense+sparse is 1.0 (dense
  only) and its recall@50 is 95.73 vs 99.15. On NFCorpus and FiQA dense+sparse is within 0.5 of
  the ceiling.
- **Consequence:** the choice predates the measurement; the measurement supports it. It was
  promoted from a scratch script (`diag_fusion.py`) to a repo command (`run.py fusion-dev`).

### D7. Teacher selection (phase 2a) (2026-11-28)
- **Decision:** teacher = ensemble of `gte-reranker-modernbert-base` and
  `granite-embedding-reranker-english-r2` (mean of per-question z-scores).
- **Alternatives and outcomes:**
  - `ms-marco-MiniLM-L12-v2` (33M): **failed** - below the student itself on all 3 datasets
    (31.47 / 68.87 / 39.47 vs base dense dev 32.56 / 73.78 / 40.94). Negative result; matches the
    plan's declared risk.
  - `bge-reranker-v2-m3` (568M, fp16 only): **rejected** - 1.17 pairs/s on the GTX 1650, ~104 h
    estimated to label train, and not better than the 150M teachers on the two dev sets measured
    (33.12 / 75.55; FiQA not measured).
  - gte alone: passes the gate (+1.59 SciFact, +6.32 FiQA; -0.06 NFCorpus vs the best base hybrid).
  - granite alone: passes (+0.32 NFCorpus, +3.23 SciFact, +2.62 FiQA).
  - ensemble: the only non-mix row >= 1 point above the best base hybrid on all three
    (+1.38 / +2.99 / +6.41).
- **Evidence:** `runs/teacher_dev.json` (run `30dd330`, committed `b804e9e`); table 5.2.
- **Consequence:** the owner's teacher optimisation 1 (ensemble) adopted up front. Optimisation 2
  was partially explored (stronger teacher: bge-reranker-v2-m3, negative; top-100: not tried).
  Optimisation 3 (teacher + fusion score) was measured only as a dev-tuned, optimistic mix row
  (ensemble + fusion 36.32 / 79.03 / 49.21) and is not used as a training target. The plan's GPU
  time estimate for bge-reranker-v2-m3 (~4 h for ~445k pairs) was off by ~25x; MiniLM was
  estimated at 20 min and measured at ~1.6 h (`train_labelling_hours_est`).
- **Open caveat:** the granite model card does not itemise all its training data; the three
  datasets are not among the named sources, but this is not confirmed **[README]**.

### D8. Teacher precision (2026-11-28)
- **Decision:** fp32 for the 150M teachers; fp16 only for bge-reranker-v2-m3.
- **Evidence:** fp16 vs fp32 on 512 FiQA pairs: 0 NaN, Spearman 1.0 (rounded; >0.9999
  **[README]**), max abs diff 0.0095 / 0.0074 / 0.0014 (MiniLM / gte / granite)
  (`runs/teacher_dev.json` `fp16_check`).
- **Consequence:** the plan's worry about fp16 NaN on GTX 16xx did not materialise; fp32 kept
  anyway for the labels.

### D9. Train labels (phase 2b) (2026-11-28)
- **Decision:** score the fusion top-50 of every train question with both teachers; cache per
  (question text, document text) pair in sqlite; z-normalise per question; for the ensemble,
  average and z-normalise again so the target has the same sharpness as one teacher.
- **Evidence:** 439,450 candidate pairs (129,100 / 35,350 / 275,000); unique scored keys
  126,771 / 35,250 / 274,979 (duplicate texts collapse) (`runs/label_train_*.json`).
- **Consequence:** labels are reusable by any later phase and ensemble; no train label is read.
  Commits `3d65547`, `b1aca25`.

### D10. Move heavy GPU runs to Kaggle T4 (2026-11-28)
- **Decision:** run labelling and training on Kaggle's free T4 with the same code and the same
  2 GB cap (allocator fraction); runner `kaggle_run.py`; private dataset for `cache/`.
- **Alternatives:** keep everything on the GTX 1650 (~7 h per 150M teacher; ~100 h for the 568M
  one); a paid GPU (excluded: zero paid calls in the plan).
- **Evidence:** GTX 1650 dev rates 13.2-21.7 pairs/s for the 150M teachers
  (`runs/teacher_dev.json`); T4 rates gte FiQA 43.7, granite 23.7 / 24.6 / 38.2 pairs/s
  (`runs/label_train_*.json`).
- **Consequence:** labels come from two GPUs (gte NFCorpus and SciFact on the GTX 1650, gte FiQA
  and all granite on the T4). Same-pair scores differ by at most 1.4e-5 across the two cards
  (296k gte pairs) **[README]**. Commit `e60b681`, hardened in `17a8967`.

### D11. Phase 3 design: one generalist LoRA, listwise distillation (2026-11-28)
- **Decision:** LoRA r = 8, alpha 16 on `query` and `value`, no LoRA dropout, fp32; loss KL
  between softmax(teacher z, T = 1) and softmax(student dot products / tau) over the 50
  candidates, optional n_neg uniform random negatives with teacher probability 0; AdamW, batch 32
  (one dataset per batch), linear warmup over 10% of the first epoch, constant LR. Stage A grid
  at seed 0: lr {1e-4, 3e-4, 1e-3} x tau {0.02, 0.05} x n_neg {0, 256}, 8 epochs, dev after every
  epoch (96 points), pick by macro dense dev. Stage B: the pick with seeds 1, 2, 3 (none of them
  the selection seed).
- **Alternatives:** the plan's design is listwise KL over the teacher's whole top-50 ranking; no
  other loss was run in phase 3 (a regression loss to per-question vectors is the 3b `twostage`
  arm). DoRA / rsLoRA / PiSSA (plan: within 1-2% of vanilla LoRA when
  LR is tuned, Lee et al. 2602.04998, verified from abstract but measured on LLM tasks, not
  retrieval) kept as a phase 5 flag.
- **Evidence:** plan table; commits `67e3d36`, `e1e618e`.
- **Consequence:** stage B seeds give an unbiased estimate of the picked configuration on dev
  (except that dev was also used for the pick; see 7.1).

### D12. Extension 1: label-free judge (approved 2026-11-28)
- **Decision:** on every dev evaluation, also score the dense run against teacher pseudo-qrels
  (grade = max(0, round(z)) over the 50 candidates, others 0), for judges gte, granite and
  ensemble; report Kendall tau, Spearman rho and regret over the stage A points. Observational
  only; never used for selection or gates.
- **Evidence:** commit `67ef80d`; results 5.4.
- **Known limits:** circular when the judge trained the student (hence granite as an independent
  judge in the gte run); documents brought in from outside the 50 candidates are unjudged (grade
  0), which favours systems close to the base (`judged10` drops from 98-100% for the base to
  89-96% for the adapters); the candidate list depends on alpha, which was picked with dev labels.

### D13. Phase 3 run with gte as the only teacher first (2026-11-28)
- **Decision:** run `lora-k1 --teachers gte` (the registered ablation) before the main ensemble
  run.
- **Reason (inferred from commit order):** granite train labels were produced later
  (`runs/label_train_granite.json` committed at 13:48, after the phase 3 gte result at 12:11).
- **Evidence:** `runs/lora_k1_gte.json` (run at `bfcbefd`, committed `9989883`); table 5.3.
- **Consequence:** gate passed by rule (above base on all three, macro +0.46) but the gain is
  small and significant only on NFCorpus (p = 0.043). The gte teacher alone reranking the top-50
  is at -0.06 / +1.59 / +6.32 vs the best base hybrid; the student keeps a fraction of that. This
  motivated the diagnostics (section 6) and phase 3b.

### D14. Extension 2: corpus change (drift) (approved 2026-11-28)
- **Decision:** per seed 1-3, a random 70% snapshot of each corpus; train with the phase 3 pick
  on candidate lists filtered to the snapshot (re-z-normalised, masked padding, negatives only
  from the snapshot); evaluate dense over the full corpus against dev qrels restricted to old or
  new documents; compare base, snapshot adapter, and the phase 3 full-corpus adapter of the same
  seed. No gate.
- **Approximation:** the snapshot lists are the full-corpus fusion top-50 minus new documents
  (mean length 34.6-35.2 instead of 50), and BM25 statistics and alpha saw the whole corpus.
- **Evidence:** commits `209a90a`, `bfcbefd`; result `runs/drift_gte.json` (run `4d226f6`,
  committed `7d8cb07`); table 5.6.
- **Consequence:** inconclusive (see 5.6). The README has no result section for it yet.

### D15. Diagnosis: the student, not the frozen index, is the bottleneck (2026-11-28)
- **Decision:** treat phase 3's small gain as student underfitting, not as an index ceiling.
- **Alternatives considered:** (a) the frozen index caps query-side gains; (b) the teacher is the
  ceiling (owner's rule would then trigger teacher optimisations 2-3).
- **Evidence [diag]:** free query vectors fitted to the teacher reach +3.05 / +2.12 / +8.48 (read after 500 Adam steps) over
  base dense (rules out (a) at this scale); the phase 3 adapter cuts the distillation loss by only
  15-29% on train vs >90% for free vectors, with similar relative cuts on dev (underfit, and what
  is learned transfers). (b) is ruled out by phase 2a: the teacher is far above the student.
- **Consequence:** phase 3b (more capacity, interpolation, two-stage regression, memory).

### D16. Ideas borrowed from other fields: keep memory, Rocchio as baseline, drop CSLS (2026-11-28)
- **Decision:** keep a non-parametric memory of past questions (kNN-LM / kNN-MT style) as a 3b
  arm; keep vector Rocchio PRF only as a baseline; discard CSLS hubness correction.
- **Evidence [diag]:** memory (k = 50, lambda = 0.25, pooled log) +0.75 / +0.47 / +0.49 (macro
  +0.57) vs the phase 3 LoRA +0.96 / +0.03 / +0.40 (macro +0.46), without training the encoder.
  Rocchio: best +0.22 / -0.04 / +0.51 depending on settings, often negative. CSLS: +0.70 on
  NFCorpus at the mildest setting, down to -6.6 (SciFact) and -8.8 (FiQA).
- **Consequence:** `experts.memory` and the `memory` arm in `lora-3b`. The memory grid in 3b
  (k {20, 50} x lambda {0.25, 0.5}) was fixed after seeing these whole-dev diagnostics.

### D17. Code audit and fixes (2026-11-28, commits `4412c02`..`016ae71`)
Found and fixed:
- Peak RAM on Linux was the current RSS (psutil has no peak there), not the peak. RAM numbers of
  runs made on Kaggle before `4412c02` are end-of-run values (`label_train_*.json`,
  `lora_k1_gte.json`). Fix: `ru_maxrss` on Linux (`4412c02`).
- Training commands could silently score missing teacher pairs on the GPU. Fix: strict cache
  with a 0.1% tolerance and `missing_pairs` recorded (`b43225c`). `lora_k1_gte.json` (run at
  `bfcbefd`) predates this: whether it scored any pair is not recorded.
- Results were written only at the end. Fix: partial writes after each stage, atomic replace
  (`b43225c`).
- Adapters were not tied to run files. Fix: sha256 recorded and checked (`b43225c`).
  `lora_k1_gte.json` and `drift_gte.json` have no adapter hashes; `_k1_adapters` only warns in
  that case.
- Kaggle runner: SIGINT before SIGKILL, sqlite integrity check, nvidia-smi before and after
  (`17a8967`); numpy and scipy declared as direct dependencies (`5cff23d`).
- CUDA training is not bitwise reproducible from the seed (no deterministic mode); stage A points
  move by ~0.1 between reruns **[README, notes]** (`016ae71`).

### D18. Phase 3b: a better student before the experts (approved 2026-11-28)
- **Decision:** dev halves (select / report); arms, all dense-only, seeds 1-3 where trained:
  - `base` (reference); `k1` (phase 3 adapters from disk, sha256 checked);
  - `wise`: LoRA delta scaled by lambda in {0.5, 1.0, 1.5, 2.0} (WiSE-FT-style weight
    interpolation; lambda = 1 is k1, lambda = 0 is base, both checked numerically);
  - `capacity`: r = 16, alpha 32, on every encoder linear (query, key, value, attention output,
    intermediate, output; pooler excluded), backbone dropout off; grid lr {1e-4, 3e-4, 1e-3} x
    tau {0.05, 0.1} x n_neg {0, 256}, 8 epochs;
  - `twostage` (EmbedDistill-like): stage 1 a free vector per train question fitted to the teacher
    (Adam 3e-3, 60 steps, tau 0.05, 256 negatives, seed 0); stage 2 the phase 3 LoRA trained with
    mean(1 - cos) to those vectors; grid lr {1e-4, 3e-4, 1e-3};
  - `memory`: pooled train-question bank, keys = base embeddings, residual = free vector minus the
    train embedding under the system; softmax(sim / 0.05) over the top k; grid k {20, 50} x lambda
    {0.25, 0.5}; on `base` and on the best trained arm by `select`.
- **Alternatives:** go straight to phase 4 with the weak phase 3 student (rejected: a MoE of weak
  experts would mostly measure the student's underfit); LP-FT-style staged training (2202.10054)
  (not chosen; the two-stage arm is the closest analogue); larger tau beyond 0.1 (tau 0.05 was at
  the grid edge in phase 3).
- **Reporting:** report half only; p-values vs base and vs k1 (36, descriptive, no correction).
  k1 and everything built on it were selected on the full dev, which includes the report half, so
  they are favoured there; the cleanest comparison is against base.
- **Evidence:** commits `5cdb02f`, `fdfd0ce`, `8280011`, `fb3b978`.
- **Consequence:** run pending (section 5.7).

### D19. Phase 4 design additions from other fields (2026-11-28, plan)
- A **shared expert plus per-cluster residual experts** (PLE / MMoE from recommender systems,
  shared experts in MoE LLMs; STEM 2308.13537 discusses shared vs task-specific embeddings).
- **Cold start for a new cluster** as a weighting over existing experts before it gets its own
  (cluster adaptive training from speech; SAML 2406.19706 and HyperTTS 2404.04645 are related
  speech adaptation work).
- Status: design only.

### D20. Extension 3: output-vector adapter (approved 2026-11-28, last)
- **Decision:** a low-rank correction applied to the output query embedding (for closed,
  API-served embeddings where weights are not available), compared with the in-weights LoRA on the
  same bge-small. CPU. The internal product that motivates it and its data stay out of the paper,
  the repo and Kaggle.
- Status: not started.

### D21. Decision tree after phase 4 (approved 2026-11-28)
- **Decision:** before choosing the paper's framing, run block A of cheap CPU lemmas with decision
  rules fixed in advance; block B (Kaggle) only for nodes the rules activate; then a committed
  pre-registration and the single test run. Plan file outside the repo ("the plan", next stage).
- **Block A:** A0 diagnostics as commands (done, 5.10); A1 memory in the hybrid, leave-one-out on
  the 8,789 train questions (train qrels read for evaluation only, approved by the owner) and
  stratification by nearest-neighbour similarity; A2 document-space memory (LADER-style with the
  teacher instead of clicks), static document prior, fixed-scope residuals (TTT-Embed-style) and a
  per-query gate; A3 memory and a low-rank output adapter (Q-REACT-style) on 2-3 other encoders in
  the role of a closed API; A4 smoothness of the teacher corrections; A5 scaled twostage (done,
  closed); A6 cost-quality curve of teacher reranking and a cascade; A7 supervised query LoRA on
  bge-small as a flagged diagnostic that breaks the label-free premise.
- **Pre-fixed rules (summary):** the memory framing is dropped (honest empirical study instead) if
  its hybrid gain is < +0.2 macro or the LOO hybrid CI crosses 0, if a static prior or a fixed-scope
  residual matches it; it is reframed as a semantic cache if ≥ 70% of the LOO gain comes from
  questions with nearest-neighbour cosine ≥ 0.90 or the top quintile.
- **Resources:** local CPU; local GPU allowed up to 1 GB of VRAM by the owner (2026-11-28) for
  document encoding and training; local RAM budget 10 GB across parallel processes. The method's
  own caps (2 GB VRAM, 8 GB RAM per process) are unchanged.
- **Outcome:** A1 fired the rule (5.11); path E. A2, A3 and A6 were not run. A5 closed (5.10). A7,
  B1 and B3 ran as controls (5.13). The memory variants (5.14) and diagnostics (5.15) re-tested the
  rule with the same thresholds.

### D22. Premises dropped (2026-11-29, owner)
- **Decision:** after 5.11-5.14, the setting's premises are relaxed for the next blocks. Allowed
  from now on: the teacher at query time (re-ranking, cascades); train relevance labels; changing
  and re-indexing document embeddings; exceeding the 2 GB VRAM / 8 GB RAM caps. Kept: the test
  split is run once; every decision rule is fixed before its run; zero paid calls.
- **Why:** every query-side learner and every memory variant failed on `report` under the old
  premises (5.12-5.14), while the teacher reranking the top-50 is +1.38 / +2.99 / +6.41 over the
  best base hybrid (5.2). The useful question becomes how to get the teacher's gain at a lower
  cost, and how labels change the picture, not how to adapt the query tower alone.
- **Consequence:** the results under the old premises stay as they are (path E). The article
  becomes "first stage + teacher + label-free labelling": the method itself stays label-free;
  labels are used only for references and curves. Plan in 10.0. Kaggle budget for the new blocks:
  up to ~14 h of the 18.81 h left (`kaggle quota` on 2026-11-28: 11.19 h used of 30, renews
  2026-12-05 00:00 UTC).

### D23. Final test design (2026-11-29, owner approved)
- **Decision:** the primary metric is the hybrid (N1). B5 runs: teacher scores on the test
  candidates, used only for evaluation, through `run.py freeze-test` (separate function; test qrels
  values dropped right after `check_leakage`). Primary comparison `fuse_gte` vs `hybrid`; six
  secondaries with Holm. alpha and beta are re-picked on the whole dev (same grids, first wins
  ties). `docs/preregistration.md` holds the systems, the hypothesis, power and the sha256 of
  `runs/final_frozen.json`; `run.py final-test` refuses to run without that line, on a dirty tree,
  or twice.
- **Why:** `fuse_gte` was the only arm to pass a rule fixed before its run (5.16); block L (5.18)
  left it as the candidate. The hybrid is the deployed system and the step-1 line.
- **Order kept:** freeze-test committed (`3136d06`), preregistration made binding (`1cafdd0`),
  then the single read of the test qrels (`cf1947d`).

### D24. Code style and documentation (2026-11-29, owner request)
- **Decision:** all Python code follows PEP 8, checked by ruff (`[tool.ruff]` in `pyproject.toml`:
  line length 79, rules E, W, N, D with the pep257 docstring convention). Every module, class,
  function, method and closure has a docstring, and the code has no comments: the 504 comments
  that held reasons, caveats and deliberate shortcuts moved into the docstrings. The one PEP 8
  exception kept is imports inside functions (lazy loading of torch and the models). Commit
  `f409349`.
- **Behaviour unchanged:** the only non-docstring edits are 91 lambda assignments turned into
  `def`, uppercase locals and positional parameters renamed to lowercase, and
  `torch.nn.functional` imported as `functional`. Checked three ways: an AST comparison against the
  previous commit (docstrings stripped; equal once the renames and lambda conversions are undone,
  with no name collision); `pytest` (43 passed, the 2 GPU tests fail on CPU by design, as before);
  and CPU reruns of `label-quality`, `query-baselines`, `rerank-dev`, `freeze-test --smoke` and
  `final-test --smoke`, whose numeric outputs equal the committed ones (max abs diff 0.0, timing
  and provenance fields ignored). Every `runs/*.json` and its commit stay valid.
- **Documentation:** `docs/results.md` (each gain and loss with source and cost) and Portuguese
  versions `docs/results.pt.md` and `docs/research-log.pt.md` (this log stays the reference). A
  reviewer traced about 415 numbers of the results document to the run files and corrected four
  values in this log (`cebf092`): CPU times in 5.13 and 5.14, encoding speed in 5.10, the granite
  NFCorpus delta in 5.2, and the LOO re-ranking wording in 5.16 and 5.17.
- **Cost:** 6 agents (implementer and reviewer for the code; translator; writer and reviewer for
  the results document), about 1 h of local CPU for the reruns, 0 Kaggle hours, 0 paid calls.

### D25. Two runs before publishing (2026-11-29, owner approved)
- **Decision:** before the write-ups, use part of the Kaggle hours left in the cycle for (1) an
  external validation of `fuse_gte` against `hybrid` on four BEIR test sets never used in the
  project (SciDocs, ArguAna, TREC-COVID, Touché-2020), pre-registered in
  `docs/preregistration-external.md` (`73aaa30`) with alpha 0.7 and beta 0.6 fixed as the medians
  of the frozen picks, frozen on Kaggle and read once locally; and (2) the memory's
  dense-vs-hybrid result on a second encoder family, `intfloat/e5-small-v2`, with the rule
  `E5_RULE` fixed in the code (`36542b3`) before the run (section 5.20).
- **Why:** the main test's three datasets were used for every choice, and the dense-vs-hybrid
  claim rested on one encoder.
- **Left out:** GPL on the whole FiQA corpus and extra seeds for B3 and L3; they are limitations in
  the write-ups or work for the next quota.
- **Cost:** 0 paid calls; Kaggle estimate 2-3 h of the 11.05 h left; the e5 run took 865 s locally.

---

## 5. Results so far

### 5.1 Phase 1 baselines (test, harness check only)

Source: `runs/baselines.json` (run at `b21eca6`, committed `f60b4d1`). Published numbers are from
`run.py` `PUBLISHED` (bm25s paper arXiv 2407.03618 Table 3; model cards).

| System | NFCorpus | SciFact | FiQA | Published | Gate |
|---|---|---|---|---|---|
| BM25 (bm25s, Lucene k1 1.5 b 0.75) | 32.10 | 68.63 | 25.14 | 32.1 / 68.7 / 25.1 | pass |
| Dense bge-small-en-v1.5 | 34.30 | 71.27 | 40.35 | 34.3 / 71.3 / 40.3 | pass |
| Learned sparse doc-v3-distill | 34.46 | 70.80 | 35.71 | 34.5 / 70.8 / 35.6 | info |
| dense+BM25 RRF | 36.37 | 72.36 | 36.30 | - | - |
| dense+BM25 convex | 36.46 | 72.92 | 41.50 | - | - |
| dense+sparse RRF | 35.30 | 72.03 | 41.00 | - | - |
| dense+sparse convex | 36.16 | 71.27 | 42.20 | - | - |

Largest deviation from published on gated rows: 0.07 (BM25 SciFact). Peak VRAM 1.07 GB, peak
RAM 3.07 GB.

Tier context (published numbers from the plan, not re-verified here): tier 1 gte-small
34.8 / 72.7 / 39.4, opensearch doc-v3-distill 34.5 / 70.8 / 35.6; tier 2 arctic-embed-m-v2.0
35.9 / 71.8 / 44.0, opensearch doc-v3-gte 36.0 / 72.5 / 40.7; tier 3 NV-Embed-v2 45.2 / 80.1 /
65.7 (trained on these datasets' labels). The base dense+BM25 convex hybrid is already above
every tier 1 single model on all three test sets and above tier 2 on NFCorpus and SciFact, but
not on FiQA (41.50 vs 44.0). Hybrid-vs-single-model is not like for like; a paper must compare
the adapted hybrid against the base hybrid and against the larger models' own hybrids if
possible.

Caveat: these test values have been seen; nothing was tuned on them.

### 5.2 Phase 2a: teachers on dev

Source: `runs/teacher_dev.json` (run at `30dd330`, committed `b804e9e`). Reranking the dense+BM25
convex top-50, 512 tokens. Best base hybrid = max of the two convex hybrids on dev.

| System | NFCorpus | SciFact | FiQA | Gate |
|---|---|---|---|---|
| Best base hybrid (dev) | 34.31 | 74.33 | 42.78 | reference |
| Fusion top-50 (dense+BM25 convex) | 33.96 | 74.33 | 42.22 | fail |
| Oracle ceiling of the top-50 | 58.60 | 99.00 | 69.85 | reference |
| ms-marco-MiniLM-L12-v2 (33M) | 31.47 | 68.87 | 39.47 | fail |
| gte-reranker-modernbert-base (150M) | 34.25 | 75.93 | 49.10 | pass |
| granite-embedding-reranker-english-r2 (150M) | 34.62 | 77.56 | 45.40 | pass |
| bge-reranker-v2-m3 (568M, fp16) | 33.12 | 75.55 | not run | fail (2 datasets only) |
| Ensemble gte + granite | 35.69 | 77.32 | 49.19 | pass |
| Mix: ensemble + fusion (weight tuned on the same dev) | 36.32 | 79.03 | 49.21 | optimistic |
| Mix: gte + fusion (same) | 35.85 | 77.69 | 50.58 | optimistic |
| Mix: granite + fusion (same) | 35.51 | 78.28 | 46.43 | optimistic |
| Mix: MiniLM + fusion (same) | 34.20 | 74.95 | 43.59 | optimistic |

Throughput on the GTX 1650 (pairs/s, NFCorpus / SciFact / FiQA): MiniLM 55.0 / 56.2 / 94.7; gte
13.3 / 13.9 / 21.7; granite 13.2 / 13.8 / 21.5; bge-reranker-v2-m3 1.17 / 1.17. Estimated train
labelling hours at those rates: 1.63 / 6.92 / 6.98 / 104.2. The recorded peak VRAM (0.25 GB) is
not a measurement: the final run read scores from the cache.

### 5.3 Phase 3: one generalist LoRA, gte teacher only (dev)

Source: `runs/lora_k1_gte.json` (run at `bfcbefd`, committed `9989883`). Kaggle T4 **[README]**;
1,841 s total; peak VRAM 1.41 GB; recorded RAM 2.41 GB is end-of-run, not peak (pre-`4412c02`).

| System | NFCorpus | SciFact | FiQA | Macro |
|---|---|---|---|---|
| Base dense | 32.56 | 73.78 | 40.94 | 49.09 |
| K=1 dense, mean of seeds 1-3 | 33.51 | 73.80 | 41.34 | 49.55 |
| Std over seeds | 0.04 | 0.28 | 0.12 | |
| Delta vs base | +0.96 | +0.03 | +0.40 | +0.46 |
| Paired p (sign-flip, seed-mean per query) | 0.043 | 0.986 | 0.545 | |
| Base hybrid (dense+BM25, alpha re-picked on dev) | 33.96 | 74.33 | 42.22 | 50.17 |
| K=1 hybrid, mean of seeds | 34.39 | 74.98 | 42.39 | 50.59 |
| Hybrid delta vs base hybrid | +0.43 | +0.65 | +0.18 | +0.42 |

Stage A pick: lr 3e-4, tau 0.05, n_neg 0, 4 epochs; seed-0 macro 49.92 (33.62 / 74.45 / 41.68).
The stage B seed mean (49.55) is 0.37 below the stage A pick: a direct measure of selection
optimism on this grid.

Gate: pass (above base on all three; macro 49.55 > 49.09).

Grid observations (96 points, seed 0):
- Points below base dense: NFCorpus 32, SciFact 39, **FiQA 82**, macro 51. On FiQA the training
  loss keeps falling while dev nDCG does not follow.
- tau 0.02 is worse than tau 0.05 on every dataset (mean over points 32.10 / 73.57 / 39.81 vs
  33.15 / 74.11 / 40.65) and below base on all three; tau 0.05 is at the grid edge, so the optimum
  may lie outside the grid (phase 3b extends to 0.1).
- Random negatives (n_neg 256) raise the training loss scale and did not win the pick.

Stage B training loss (seed 1): 0.453 -> 0.416 over 4 epochs.

### 5.4 Label-free judge (observational; same run)

Source: `runs/lora_k1_gte.json` `label_free`. 96 (config, epoch) points; best grid point gains
0.83 macro over base (49.92 - 49.09).

| Judge | Trained the student? | Kendall tau | Spearman rho | tau NFCorpus / SciFact / FiQA | Regret (macro points) |
|---|---|---|---|---|---|
| gte | yes (circular) | 0.62 | 0.80 | 0.56 / 0.30 / 0.51 | 0.22 |
| granite | no (independent) | 0.56 | 0.75 | 0.47 / 0.38 / 0.58 | 0.60 |
| ensemble | partly | 0.67 | 0.85 | 0.53 / 0.37 / 0.56 | 0.22 |

The independent judge's choice keeps 0.23 of the 0.83 available gain on dev. Judged share of the
top-10: base 98.0 / 100 / 100; trained adapters 88.6-90.5 / 94.2-95.4 / 95.7-96.1.

### 5.5 Candidate-list evidence (dev)

Source: `runs/fusion_dev.json` (run at `fb3b978`, committed `7c6db02`).

| List | nDCG@10 (N / S / F) | Recall@50 (N / S / F) | Oracle nDCG@10 of top-50 (N / S / F) | Oracle macro |
|---|---|---|---|---|
| dense | 32.56 / 73.78 / 40.94 | 16.65 / 95.73 / 62.52 | 58.05 / 95.00 / 68.66 | 73.90 |
| BM25 | 28.57 / 70.01 / 25.92 | 13.80 / 93.16 / 43.30 | 48.46 / 92.83 / 51.72 | 64.34 |
| dense+BM25 convex (used) | 33.96 / 74.33 / 42.22 | 17.10 / 99.15 / 63.41 | 58.60 / 99.00 / 69.85 | 75.82 |
| dense+sparse convex | 34.31 / 73.78 / 42.78 | 17.26 / 95.73 / 64.62 | 58.43 / 95.00 / 70.31 | 74.58 |

Recall is micro (relevant judgments, grade > 0, in the top-50 over all relevant judgments).
NFCorpus recall@50 is low for every list (13.8-17.3%): its judgments are deep, so the 50-candidate
teacher target sees a small share of the relevant documents there.

### 5.6 Corpus change (drift), gte teacher (dev)

Source: `runs/drift_gte.json` (run at `4d226f6`, committed `7d8cb07`). Dense over the full
corpus; mean of seeds 1-3 (each seed has its own snapshot and its own adapter); std in
parentheses. "snapshot" = adapter trained on the 70% snapshot; "full" = phase 3 adapter of the
same seed.

| Dataset | Group | Queries (s1/s2/s3) | Base | Snapshot | Full | Snapshot - base |
|---|---|---|---|---|---|---|
| NFCorpus | old | 316 / 315 / 319 | 24.97 (1.09) | 25.44 (1.38) | 25.78 (1.38) | +0.47 |
| NFCorpus | new | 295 / 297 / 284 | 14.75 (1.08) | 15.32 (1.05) | 15.38 (1.47) | +0.57 |
| SciFact | old | 65 / 73 / 71 | 71.43 (2.58) | 71.13 (3.69) | 71.20 (3.58) | -0.30 |
| SciFact | new | 40 / 34 / 35 | 73.42 (3.96) | 75.11 (6.31) | 75.58 (7.05) | +1.69 |
| FiQA | old | 407 / 423 / 423 | 37.57 (1.43) | 37.37 (1.02) | 37.72 (0.95) | -0.20 |
| FiQA | new | 267 / 258 / 255 | 33.88 (1.85) | 33.51 (1.18) | 33.91 (1.17) | -0.36 |

Paired p, snapshot vs base on `new`, per seed: NFCorpus 0.122 / 0.352 / 0.358; SciFact 0.666 /
0.387 / 0.280; FiQA 0.852 / 0.946 / 0.208. No question was dropped; filtered list length 34.6-35.2.

Reading: on new documents the snapshot adapter tracks the full-corpus adapter closely (within
0.06 on NFCorpus, 0.47 on SciFact, 0.40 on FiQA), so not seeing the new documents costs little;
but neither adapter is reliably better than the base (no p < 0.1; SciFact std 4-7 points on 34-40
questions). Inconclusive, and limited by the weak phase 3 student. Old and new groups are not
comparable in absolute value (different questions and judgments). Peak VRAM 1.27 GB; device not
recorded in the JSON.

### 5.7 Pending results

#### Phase 3 with the registered main teacher (gte + granite ensemble)

Source: `runs/lora_k1_ensemble.json` (run at `7c6db02` on a Kaggle T4, committed in `be19465`;
31 min; peak VRAM 1.28 GB as allocator-reserved + 0.25 GB allowance, device used at the end of the
run 1.16 GB; peak RAM 3.55 GB measured as a true peak after the Linux fix; `missing_pairs` 0
everywhere).

| System (dev nDCG@10) | NFCorpus | SciFact | FiQA | Macro |
|---|---|---|---|---|
| Base dense | 32.56 | 73.78 | 40.94 | 49.09 |
| K=1 dense, mean of seeds 1-3 | 32.99 | 75.27 | 40.49 | 49.58 |
| Sample std over seeds | 0.15 | 0.99 | 0.33 | |
| Difference to base | +0.43 | +1.50 | -0.45 | +0.49 |
| Paired sign-flip p (dense) | 0.243 | 0.261 | 0.497 | |
| Base hybrid (dense + BM25) | 33.96 | 74.33 | 42.22 | 50.17 |
| K=1 hybrid, mean of seeds | 33.98 | 76.19 | 41.74 | 50.64 |

- Stage A pick: lr 1e-3, tau 0.02, n_neg 256, 5 epochs. Its stage A macro was 50.42; with fresh
  seeds it is 49.58, so 0.84 points of the selected point were selection luck (winner's curse).
- Gate: passed by the rule (above base on NFCorpus and SciFact and on the macro), with no
  significant difference on any dataset. On FiQA the student is below base, and 66 of the 96
  stage A points are below base too.
- A better teacher did not give a better student: macro +0.49 with the ensemble vs +0.46 with gte
  alone, although the ensemble reranks the top-50 better than gte on all three datasets
  (35.69 / 77.32 / 49.19 vs 34.25 / 75.93 / 49.10, `runs/teacher_dev.json`). This supports C7
  (the student, not the teacher, is the bottleneck).
- Label-free judge over the 96 points: Kendall tau 0.60 (gte), 0.53 (granite), 0.60 (ensemble);
  regret 0.40 / 0.41 / 0.41 of the 1.33 gain of the best grid point over base. No judge is
  independent here, since both teachers trained the student.

#### Phase 3b with the gte teacher

Source: `runs/lora_3b_gte.json` (run at `de17234` on a Kaggle T4, committed in `9ec7d0e`; 44 min;
peak VRAM 1.61 GB as allocator-reserved + 0.25 GB allowance; peak RAM 3.55 GB; `missing_pairs` 0).
Dense nDCG@10 on the `report` half of dev (162 / 50 / 250 questions); seed mean ± sample std over
seeds 1-3 where an arm trains; select-half macro is what drove each pick.

| Arm | NFCorpus | SciFact | FiQA | Macro | Macro - base | Select macro | p vs base (NF / SF / FQ) |
|---|---|---|---|---|---|---|---|
| base | 33.48 | 78.12 | 41.27 | 50.96 |  | 47.22 |  |
| k1 | 35.01 ± 0.17 | 76.44 ± 0.60 | 41.61 ± 0.23 | 51.02 | +0.06 | 48.08 | 0.018 / 0.439 / 0.670 |
| wise | 34.96 ± 0.17 | 78.45 ± 0.38 | 42.00 ± 0.12 | 51.80 | +0.85 | 48.56 | 0.001 / 0.818 / 0.244 |
| capacity | 35.13 ± 0.09 | 77.46 ± 0.12 | 42.12 ± 0.24 | 51.57 | +0.61 | 48.25 | 0.002 / 0.702 / 0.272 |
| twostage | 32.33 ± 0.09 | 78.32 ± 0.56 | 39.62 ± 0.18 | 50.09 | -0.87 | 46.61 | 0.063 / 0.935 / 0.044 |
| memory_base | 34.30 | 78.77 | 41.87 | 51.65 | +0.69 | 47.70 | 0.013 / 0.603 / 0.033 |
| memory_trained | 35.75 ± 0.32 | 78.63 ± 0.91 | 41.98 ± 0.68 | 52.12 | +1.16 | 48.59 | <0.001 / 0.755 / 0.351 |

Picks (on `select`): wise lambda 0.5; capacity lr 3e-4, tau 0.05, n_neg 0, **1 epoch**; twostage
lr 1e-4, 4 epochs; memory_base k 50, lambda 0.25; memory_trained on `capacity` (best trained arm on
`select`), k 20, lambda 0.25. Checks recorded in the run: wise lambda 1 = k1 and lambda 0 = base
(max abs diff 0.0 for all seeds); capacity LoRA on 72 modules (no pooler); the k1 adapter sha256s
match the local files.

Findings:
- Less adaptation works better: wise picks half of the phase 3 delta (+0.85 macro vs +0.06 for the
  full k1 adapter), and the larger LoRA is best after a single epoch. Both say the phase 3 student
  overshoots: what it learns on the 50 candidates transfers to full-corpus retrieval only in a
  small dose. This refines C7: the student is limited, but more fitting of the current target is
  not the fix.
- twostage (regression to per-question free vectors) is worse than base (-0.87 macro): the free
  vectors are per-question solutions and do not work as targets for a function of the text.
  Negative result.
- The non-parametric memory helps without training the encoder (+0.69 over base) and adds on top of
  the best trained arm: memory over capacity is the best system so far (+1.16 macro).
- Gains are significant only on NFCorpus (and memory_base on FiQA); the SciFact report half has 50
  questions. p-values are descriptive (no multiplicity correction).
- Bias still present on `report` (section 7.1): k1 and wise derive from a full-dev selection; the
  memory grid, the free-vector settings and the capacity tau grid were fixed after full-dev
  diagnostics.
- By the phase rule (best `select` macro), the phase 4 student would be memory over capacity
  (48.59 vs 48.56 for wise, effectively tied); the decision waits for the ensemble run.

#### Phase 3b with the registered teacher (gte + granite ensemble)

Source: `runs/lora_3b_ensemble.json` (run at `de17234` on a Kaggle T4, committed in `60f45fe`;
43 min; peak VRAM 1.61 GB; peak RAM 3.55 GB; `missing_pairs` 0). Same `report` half.

| Arm | NFCorpus | SciFact | FiQA | Macro | Macro - base | Select macro | p vs base (NF / SF / FQ) |
|---|---|---|---|---|---|---|---|
| base | 33.48 | 78.12 | 41.27 | 50.96 |  | 47.22 |  |
| k1 | 33.43 ± 0.37 | 78.52 ± 0.54 | 40.79 ± 0.21 | 50.91 | -0.04 | 48.25 | 0.923 / 0.828 / 0.581 |
| wise | 33.97 ± 0.04 | 77.84 ± 1.28 | 42.08 ± 0.31 | 51.29 | +0.34 | 48.32 | 0.195 / 0.835 / 0.209 |
| capacity | 34.81 ± 0.52 | 76.01 ± 0.30 | 39.99 ± 0.81 | 50.27 | -0.69 | 47.36 | 0.040 / 0.330 / 0.139 |
| twostage | 32.43 ± 0.06 | 79.04 ± 0.02 | 39.99 ± 0.08 | 50.49 | -0.47 | 46.64 | 0.089 / 0.707 / 0.106 |
| memory_base | 34.40 | 78.75 | 41.53 | 51.56 | +0.60 | 48.02 | 0.005 / 0.624 / 0.448 |
| memory_trained | 34.25 ± 0.18 | 79.50 ± 1.63 | 41.29 ± 0.40 | 51.68 | +0.72 | 48.43 | 0.137 / 0.484 / 0.974 |

Picks (on `select`): wise lambda 0.5; capacity lr 1e-3, tau 0.05, n_neg 0, 1 epoch; twostage lr
3e-4, 2 epochs; memory_base k 20, lambda 0.25; memory_trained on `k1` (best trained arm on
`select`), k 50, lambda 0.25. wise lambda 0/1 checks: max abs diff 0.0 for all seeds.

#### Reading both phase 3b runs together

- The phase 3 adapter does not beat base on the `report` half (+0.06 with gte, -0.04 with the
  ensemble). The +0.46 / +0.49 measured in phase 3 on the full dev came from selecting on that same
  dev (section 7.1). C1 is not supported as it stands.
- Trained arms are unstable across teachers: capacity +0.61 (gte) vs -0.69 (ensemble); wise +0.85 vs
  +0.34; twostage negative in both (-0.87, -0.47).
- The non-parametric memory is the only gain that replicates: +0.69 and +0.60 over base, and the
  best system in both runs is memory added to an adapter (+1.16 over capacity with gte, +0.72 over
  k1 with the ensemble). Only the NFCorpus gains are significant.
- By the phase rule, the phase 4 student with the registered teacher is memory over k1 (select
  macro 48.43). Given that the LoRA alone does not hold up on `report`, the scope of phase 4 is
  under discussion (section 10).

---

### 5.8 Phase 4: memory experts (registered teacher)

Source: `runs/memory_moe_ensemble.json` (run at `dd22b01` on a Kaggle T4, committed in `ed66c6f`;
8 min; peak VRAM 1.28 GB; peak RAM 3.57 GB; `missing_pairs` 0). Design decided by the owner after
phase 3b (memory at the centre, MoE of LoRAs as a control); gate fixed before the run (`MOE_GATE`):
clustered memory beats the pooled memory on the report macro with a macro-weighted two-sided
sign-flip p < 0.05, counting only if the picked K > 1. Dense nDCG@10 on `report`.

| Arm | NFCorpus | SciFact | FiQA | Macro | Macro - base | p macro vs base / vs memory_pooled |
|---|---|---|---|---|---|---|
| base | 33.48 | 78.12 | 41.27 | 50.96 |  |  |
| memory_pooled | 34.40 | 78.75 | 41.53 | 51.56 | +0.60 | 0.212 / - |
| memory_clusters | 34.25 | 78.84 | 41.70 | 51.60 | +0.64 | 0.183 / 0.705 |
| memory_pooled_fallback | 34.11 | 78.75 | 41.52 | 51.46 | +0.50 | 0.302 / 0.023 |
| memory_random_clusters | 33.86 | 77.95 | 41.83 | 51.21 | +0.25 | 0.539 / 0.249 |
| memory_oracle_dataset | 34.39 | 78.75 | 41.51 | 51.55 | +0.60 | 0.232 / 0.664 |
| memory_clusters_lambda_per_cluster | 34.25 | 78.84 | 41.42 | 51.50 | +0.55 | 0.268 / 0.658 |
| memory_on_k1 | 34.29 ± 0.08 | 79.51 ± 1.31 | 40.83 ± 0.40 | 51.55 | +0.59 | 0.410 / 0.973 |
| moe_lora | 33.68 ± 0.32 | 77.99 ± 1.44 | 40.91 ± 0.30 | 50.86 | -0.10 | 0.905 / 0.400 |
| moe_lora_wise | 33.68 ± 0.32 | 77.99 ± 1.44 | 40.91 ± 0.30 | 50.86 | -0.10 | 0.905 / 0.400 |
| moe_lora_memory | 34.22 ± 0.30 | 79.79 ± 0.44 | 40.91 ± 0.18 | 51.64 | +0.68 | 0.307 / 0.884 |

Picks on `select`: pooled memory k 20, lambda 0.25; clustered memory K 4, k 20, lambda 0.25,
threshold at the 10th percentile (8.9% of report questions fall back to base); moe_lora wise
lambda 1.0.

- **Gate failed**: K = 4 clusters 51.60 vs pooled 51.56, p = 0.705. A single pooled memory
  suffices (C2 is not supported, neither for memory experts nor for LoRA experts).
- Clusters are nearly dataset-pure (purity 0.56-1.0 at K = 4), yet routing does not help: kNN over
  the pooled log already finds same-domain neighbours; the oracle dataset router also ties (51.55).
- Random clusters are worse (+0.25 vs +0.60): the memory needs genuinely similar neighbours.
- MoE of LoRA experts (the original design) does not beat base (-0.10); with the memory on top
  it reaches +0.68, the same as the memory alone.
- Log-size curve (report macro, 3 subsets per fraction): 10% 50.66 ± 0.23 (below base 50.96), 25%
  51.19 ± 0.23, 50% 51.26 ± 0.12, 100% 51.56. The gain grows with the log and has not flattened at
  8,789 questions.
- Even the best system is not significant on the macro: pooled memory vs base p = 0.212; per
  dataset only NFCorpus (p = 0.005). The report half of SciFact has 50 questions.

### 5.9 Per-query view of phase 4

Computed from `per_query_dense_seed_mean` of `runs/memory_moe_ensemble.json` over the whole dev
(which includes the `select` half), against base. Share of dev questions whose nDCG@10 goes up /
down, and the std of the per-query difference (x100):

| Arm | NFCorpus up / down | SciFact | FiQA | Std of difference (N / S / F) |
|---|---|---|---|---|
| memory_pooled | 28.2 / 19.8% | 11.0 / 8.0% | 15.2 / 11.2% | 4.42 / 8.30 / 6.36 |
| memory_on_k1 | 34.7 / 31.0% | 22.0 / 13.0% | 25.6 / 26.2% | 6.67 / 12.82 / 14.69 |
| moe_lora | 31.0 / 28.5% | 18.0 / 13.0% | 24.8 / 23.8% | 6.55 / 13.43 / 13.31 |

Trained arms reorder about half of the questions with no net gain; the memory changes 19-48% and
hurts 8-20%. The memory's select-half gain is +0.63 / +1.28 / +0.47 (macro +0.79) against +0.92 /
+0.63 / +0.26 (macro +0.60) on report: selection shrinkage is already visible.

### 5.10 Block A0: diagnostics as commands (CPU, 2026-11-28)

Code `a5449a9`, results `735c6fe`; every JSON has `git_commit` a5449a9 and `git_dirty` false. All
runs on the local CPU (i7-11800H). New helper `two_way`: pick on `select` and report on `report`,
and the reverse; macro-weighted sign-flip p as `MOE_GATE`.

- **Free query vector ceiling** (`runs/free_ceiling_{ensemble,gte}.json`; replaces diagnostic 6.1).
  Ensemble teacher: the step picked on `select` (20) gives +5.18 / +5.69 / +5.70 on `report`, macro
  +5.52 (p = 0.0001); reverse direction macro +6.29. gte teacher: report macro +5.06 (step 100),
  reverse +4.11 (step 60); full-dev deltas at step 500 +3.08 / +2.05 / +8.62, which reproduce 6.1.
  Top-10 inside the 50 candidates drops from 98-100% (base) to 89-94% at step 20. Transductive
  (teacher scores on the evaluated questions): an upper bound, not a method. C7's first half ("the
  frozen index is not the ceiling") now has a repo command.
- **Fit diagnostic** (`runs/fit_diag_{gte,ensemble}.json`; replaces 6.2). gte adapters at their
  training tau 0.05: loss reduction train 17.7 / 29.7 / 15.4%, dev 14.1 / 20.8 / 12.3% (reproduces
  6.2, now over 3 seeds). Ensemble adapters at their training tau 0.02: train 46.9 / 52.7 / 40.8%,
  dev 38.3 / 41.4 / 25.8%; at tau 0.05 the same adapters barely move the loss, so the loss must be
  read at the training temperature. Free vectors cut the loss by 80-91% (fit loss in
  `free_ceiling_*.json`).
- **Candidate depth** (`runs/fusion_dev.json`, `fusion-dev` extended): top-50 values bit-identical
  to the previous file; dense+BM25 oracle nDCG@10 65.11 / 99.00 / 76.18 at 100 and 70.83 / 99.00 /
  82.10 at 200 (as 7.14, now from the command); recall 22.69 / 99.15 / 71.57 at 100.
- **Rocchio and CSLS** (`runs/query_baselines.json`; replaces 6.3's scratch grids). Rocchio:
  report macro +0.19 (p = 0.12), reverse −0.32. CSLS: report macro −0.22 (p = 0.69), reverse +0.75
  (p = 0.093). Neither separates from noise; kept as baselines.
- **Twostage scaled** (`runs/twostage_scaled_{ensemble,gte}.json`, node A5). λ = 0.25 picked in both
  directions for both teachers; report macro −0.04 (ensemble, p = 0.90) and −0.10 (gte). λ = 1
  reproduces the 3b twostage report macro exactly. Shrinking the twostage adapter does not turn it
  into a gain: the twostage negative is closed; no retraining with a shrunk target.
- **CPU timing** (`runs/cpu_timing.json`): prepare 26 / 13 / 76 s; fit_free on the 8,789 train
  questions 12.6 s; one phase 3 training epoch 168 s; encoding documents 25.0 docs/s (bge-small),
  8.15 docs/s (bge-base), i.e. 0.74 h and 2.26 h for the 66,454 documents.

### 5.11 Block A1 + A4: the memory in the hybrid, leave-one-out, strata, smoothness (CPU)

Code `e493799`, result `runs/memory_lab_ensemble.json` (`2d50bbc`, `git_dirty` false). Ensemble
teacher; pooled log of the 8,789 train questions exactly as phase 4. LOO: every train question is a
query with its own log row masked; train qrels are read **only to score LOO** (owner approval,
2026-11-28); (k, λ) come from the dev `select` half. Hybrid: convex fusion with BM25 at the alpha of
`runs/teacher_dev.json` (the deployed weight), same alpha for base and memory.

| | Dense | Hybrid |
|---|---|---|
| Dev report half, select→report pick (k 50, λ 0.25) | +0.98 / +0.72 / +0.40, macro +0.70 (p = 0.137) | −0.18 / −0.11 / +0.24, macro −0.01 (p = 0.98) |
| Dev, reverse direction | macro +0.40 (p = 0.51) | macro −0.05 (p = 0.89) |
| LOO, 8,789 train questions | +0.78 / +2.10 / −0.07, **macro +0.94 [0.65, 1.23]**, p = 0.0001 | +0.16 / +0.41 / −0.34, macro +0.08 [−0.12, 0.27], p = 0.45 |

- Reproduction: at memory_moe's configuration (k 20, λ 0.25) the report macro is 51.605 vs 51.561
  on the T4 (diff 0.044). The CPU pick moved to k 50 on a 0.04 select-half near-tie (CPU and T4 free
  vectors differ in the third decimal of the fit loss).
- **Not a cache** (pre-registered `CACHE_RULE`): 65.4% of the LOO dense macro gain comes from
  questions with nearest-neighbour cosine ≥ 0.90 and 44.0% from the top quintile, both under 70%.
  The gain does concentrate on close neighbours: SciFact LOO gain by quintile of nearest-neighbour
  cosine 0.09 / 0.28 / 1.39 / 4.13 / 4.66. Share of questions with a neighbour at cos ≥ 0.90: 10% /
  36% / 1% (NF / SF / FiQA). Dev questions with a token-Jaccard ≥ 0.8 train near-duplicate: 0.3% /
  19% / 0%.
- **Smoothness (A4):** the residual cosine of 20-NN train pairs rises with question cosine in every
  dataset (NF 0.32 → 0.55 → 0.89 at question cosine 0.60-0.65 / 0.80-0.85 / ≥ 0.95; SF 0.31 → 0.65 →
  0.92; FiQA 0.28 → 0.44 → 0.90; random pairs 0.25-0.26). FiQA is slightly less smooth at equal
  similarity, but mainly has almost no close neighbours, which accounts for its flat memory gain.
- **Alpha sensitivity and redundancy [diag]** (sub-agent analysis, scratch `alpha_sweep.py` /
  `analyze.py`, same code path, per-query values matching the JSON exactly; to become a
  `memory-lab` section before any of it is cited): alpha re-picked on `select` for each arm gives
  report +0.04 [−0.37, 0.45]; dev-picked alpha on LOO −0.09 [−0.26, 0.08]; the optimistic LOO oracle
  alpha +0.15 [−0.05, 0.36]. The dense gain correlates with what BM25 fusion adds over dense (r = 0.33
  / 0.56 / 0.29) and sits on questions where BM25 beats dense; fusion keeps ~20% of the memory's
  improvements and 19-43% of its harms. The FiQA hybrid loss is diffuse over questions with no close
  neighbour (nearest cosine < 0.80) and present at every alpha from 0.1 to 0.8.
- **Decision (rule D21, fixed before the run):** the hybrid gain is < +0.2 and the LOO hybrid CI
  crosses 0, so the memory-centred framing (paths M and M-cache) is dropped. The paper is the honest
  empirical study (path E); A2 and A3 are not run. The memory enters as "a training-free query-side
  memory gives a real dense gain (+0.94 LOO) that BM25 fusion already covers". Open for the owner:
  this does support the memory for dense-only deployments (e.g. a closed embedding API with no
  lexical index), which the hybrid rule did not cover.
- The alpha bullet above is now the `hybrid_alpha` section of the same file; see 5.12.

### 5.12 Hybrid alpha sensitivity of the memory

Code `693f52e`, result in `runs/memory_lab_ensemble.json` `hybrid_alpha` (committed in `4d962d4`,
CPU). The dense memory pick (k 50, λ 0.25) at every alpha in {0, 0.1, ..., 1}; memory minus base,
x100, 95% normal CI, sign-flip p, macro weighted 1 / (3 x n). The LOO hybrid sweep matches the
LOO hybrid of 5.11 exactly where they overlap (`check_loo_hybrid_max_abs_diff` 0.0).

| Row | How alpha is chosen | Report half | LOO (8,789 train questions) | Fair? |
|---|---|---|---|---|
| (a) | per dataset and per arm on `select` (base 0.7 / 0.6 / 0.8; memory 0.7 / 0.6 / 0.7) | +0.47 / −0.25 / −0.09, **macro +0.04 [−0.37, 0.45]**, p = 0.84 | — | yes |
| (b) | the alphas of (a), applied to LOO | — | +0.29 / +0.25 / −0.82, **macro −0.09 [−0.26, 0.08]**, p = 0.29 | yes |
| oracle | per arm on the reported questions themselves | macro +0.47 [−0.63, 1.57], p = 0.41 | macro +0.15 [−0.05, 0.36], p = 0.14 | no, upper bound |
| shared | one alpha for both arms, 11 values | macro −0.17 to +1.44 (+0.70 at alpha 1, dense only) | macro −0.02 to +0.94 | no, best-of-11 |

- The fair rows give no hybrid gain. FiQA is negative on LOO in every row with fixed alphas
  (−0.82 at the alphas of (a)).
- The shared-alpha row peaks at alpha 0.9 (report +1.44 [0.34, 2.53], p = 0.006; LOO +0.77
  [0.50, 1.04]). It is the best of 11 values chosen after seeing `report`, so it is not a result.
  It mostly measures the base running off its own best alpha: at 0.9 the base is 1.17 below its
  report-oracle macro (50.61 vs 51.78) while the memory is 0.21 below its own (52.05 vs 52.26).
  With each arm at its own best alpha (oracle row) the gap is +0.47.
- Reading: the memory's dense gain and the BM25 contribution overlap; no alpha chosen without
  looking at the reported questions recovers it. Rule D21 stands.

### 5.13 Controls for the phase 3 negative

Question: is the negative of 5.7 a property of the label-free signal, of the 33M encoder, of the
frozen document tower, of the in-weights LoRA, or of the training recipe? All rows: dense nDCG@10,
pick on `select` by `two_way` over (config, epoch) at seed 0, then seeds at that pick; numbers are
the seed mean on the `report` half vs the untrained base of the same encoder; macro-weighted
sign-flip p. Rows marked "breaks premise" read train qrels (and B3 re-indexes); they are
references, not candidate methods.

| Control | Breaks premise | Where, time | Seeds | Report Δ N / S / F | **Report macro Δ (p)** | Reverse | Same pick both ways | Source |
|---|---|---|---|---|---|---|---|---|
| A7 supervised query LoRA, bge-small (oracle targets from train qrels) | yes, train qrels | CPU, 1.09 h | 3 | −0.42 / −0.51 / +0.08 | **−0.28 (0.73)** | −0.17 (0.83) | yes | `runs/lora_supervised.json` (`693f52e`, results `4d962d4`) |
| B1 label-free LoRA on bge-base-en-v1.5 (110M) vs bge-base | no | Kaggle T4, 0.69 h | 3 | +0.09 / −2.93 / +0.02 | **−0.94 (0.14)** | −0.42 (0.55) | yes | `runs/lora_k1_base.json` (`6ca27cb`) |
| B3 both towers, full fine-tune, supervised, re-indexed | yes, train qrels and re-indexing | Kaggle T4, 1.68 h | **1** | +1.76 / −3.98 / −2.93 | **−1.71 (0.12)** | not valid (picks differ) | no | `runs/both_towers.json` (`693f52e`, results `4d962d4`) |
| Output-space map q' = norm(q + f(q)), low-rank r 16 / 64 or MLP (Q-REACT-style) | no | CPU, 0.15 h | 3 | +0.23 / −0.04 / −0.19 | **0.00 (1.00)** | not valid (picks differ) | no | `runs/output_adapter.json` |
| Output map with balanced dataset sampling, vs proportional | no | CPU, 0.08 h | 3 | −0.28 / +0.35 / −0.25 | **−0.06 (0.80)** | — | — (no grid) | `runs/output_adapter_balanced.json` |
| Phase 3 LoRA, backbone dropout off vs on | no | CPU, 1.79 h | 3 | −1.16 / −0.12 / +0.39 | **−0.30 (0.47)** | — | — (no grid) | `runs/k1_dropout.json` |

Details per row:

- **A7.** Target per train question: p = grade / sum of grades over its relevant documents, with
  relevant documents missing from the 50 candidates appended (93,871 / 37 / 5,365 appended).
  Pick lr 1e-4, tau 0.05, 256 negatives, 3 epochs. Seed std of the report macro 0.20. All 12 grid
  points are below base on `select` (best 46.90 vs base 47.22). With train labels the same LoRA
  recipe still does not beat base: the label source is not what limits it.
- **B1.** bge-base with its own document embeddings, teacher z-scores over the bge-small hybrid
  top-50 (cached, no new pair scored), LoRA r 8 on query and value, gradient checkpointing, tau and
  negatives of the phase 3 pick. Pick lr 1e-4, tau 0.02, 4 epochs. The larger encoder alone is
  better (bge-base report macro 51.92 vs bge-small 50.96), but its LoRA loses 0.94 against it,
  mostly on SciFact (−2.93, p = 0.07). Earlier attempts stopped at the VRAM cap; fixed by encoding
  documents at batch 8 (`5cb0c77`) and gradient checkpointing. Commit `6ca27cb` is on
  `origin/main`.
- **B3.** bge-small, both towers with shared weights, InfoNCE at tau 0.05 with one relevant
  document and one non-relevant hybrid-top-50 document per question, corpus re-encoded at every
  evaluation. Grid lr {2e-5, 5e-5} x 3 epochs. One seed only, cut to fit the 3 h Kaggle budget.
  Select→report pick lr 5e-5, 2 epochs: seed-0 grid −2.74 (p = 0.03), seed mean (one seed) −1.71
  (p = 0.12). The reverse direction picks lr 2e-5, 1 epoch, so its +1.91 / +2.22 are measured on
  the half that chose the seed configuration and are not valid. NFCorpus goes up (+1.76), SciFact
  and FiQA go down. No seed std exists; A7's macro std (0.20) is the nearest reference.
- **Output map.** One adapter shared by the three datasets, trained on the base train embeddings
  (the encoder never runs in training), distillation loss as phase 3 at tau 0.02 with 256
  negatives. Grid low-rank r {16, 64} and MLP (hidden = 384) x lr {1e-3, 3e-3} x 20 epochs, read
  every 5. Pick MLP, lr 1e-3, 10 epochs. Against the memory on the same report questions: −0.70
  [−1.50, 0.10], p = 0.09. In the hybrid at `select` alphas: −0.24 [−1.37, 0.89]. Loss reduction at
  the training tau 0.02: train 53 / 60 / 42%, dev 42 / 46 / 28% (N / S / F); the phase 3 LoRA cuts
  47 / 53 / 41% and 38 / 41 / 26% (`runs/fit_diag_ensemble.json`); free vectors cut 81 / 91 / 92%
  of the dev loss (`runs/free_ceiling_ensemble.json` `fit_loss`, tau 0.05, so the comparison is
  approximate). The map fits the training objective about as well as the LoRA and transfers the
  same way.
- **Balanced sampling.** Equal batches per dataset at the output-map pick: −0.06 vs proportional
  (p = 0.80) and −0.06 vs base (p = 0.93). FiQA's 63% share of the train questions is not why the
  learners fail.
- **Dropout.** The phase 3 ensemble pick (no grid), trained on CPU with the backbone in train mode
  (as phase 3) or in eval mode. Dropout on: −0.26 vs base (p = 0.77; seed std 0.53); dropout off:
  −0.55 (p = 0.52; std 0.21). Off vs on −0.30 (p = 0.47), with NFCorpus −1.16 (p = 0.001).
  Turning dropout off does not help. The pick comes from the phase 3 full-dev selection, which
  includes `report`.

Reading: no learner beats its base on `report`, label-free or supervised, 33M or 110M, query
tower or both towers, in the weights or in the output space. Each fits its training objective
partly and moves many questions both ways (5.9). The limit is generalising the teacher's
per-question correction to new questions, not the label source, the scale, the frozen tower or the
loss shape. Caveats: B3 has one seed; A7 and B3 use one recipe each; B1 is one larger encoder of
the same family.

### 5.14 Memory variants

First run at `5cb0c77` with uncommitted changes; rerun clean at `3516983` with the same numbers,
result `runs/memory_variants.json` (commit `d5f111b`, CPU, 0.47 h). Rule written in `settings.rule` before any result: one variant is picked on
`select` by hybrid macro at `select` alphas; path M reopens only if its `report` hybrid gain is
≥ +0.2 macro AND its LOO hybrid CI is above 0.

Grid (54 configurations): k {20, 50} x λ {0.25, 0.5} x weights softmax(sim / T) with T {0.01,
0.025, 0.05, 0.1, 0.2} or uniform (24); and at k 50, T 0.05, λ {0.25, 0.5}: PCA of the residuals to
{8, 32, 128, full} components, hard or soft gates on the nearest-neighbour cosine at θ {0.6, 0.7,
0.8, 0.9}, and an agreement gate (mean pairwise cosine of the top-k residuals) at the `select`
quartiles (30). Checks: λ 0 equals base exactly; the k 50, λ 0.25, T 0.05 row equals `memory_lab`
exactly; full PCA equals no PCA.

| | Report macro Δ vs base | LOO macro Δ |
|---|---|---|
| Pick: k 50, λ 0.25, T 0.05, hard gate θ 0.7 (hybrid) | +0.01 [−0.39, 0.42], p = 0.96 (+0.43 / −0.30 / −0.09) | hybrid −0.10 [−0.26, 0.06], p = 0.21 |
| Same pick, dense | +0.50 [−0.36, 1.36], p = 0.27 | dense +0.94 [0.65, 1.23] |
| Best dense variant on `select` (k 20, λ 0.25, T 0.025) | dense +0.66, p = 0.19 | — |

Decision (`decision` in the file): report gain < +0.2 and LOO CI not above 0, so **path E stays**.
The variants go to the paper as a robustness table. The top of the `select` ranking is flat (the
six best are within 0.10 macro), so the pick is close to arbitrary.

### 5.15 Memory diagnostics

Code and result at `3516983` (clean rerun, `git_dirty` false; same numbers as the earlier dirty
run), result `runs/memory_diagnostics.json` (commit `d5f111b`, CPU, 0.33 h, peak RAM 3.1 GB). Answers
the external reviewers' questions on where the memory's neighbours come from and how stable its
residuals are. Checks: the full-log arm equals `memory_lab` to 5e-7 on dev and LOO.

Arms: leave-one-dataset-out logs (log = one dataset, the two others, or all), neighbour space
(dense, TF-IDF, reciprocal-rank fusion `fused`), teacher-agreement filters (drop log rows below the
10% / 25% quantile of Kendall tau between gte and granite, or weight by max(tau, 0)), and the mean of
three residuals refitted on random 40-of-50 candidate subsets (`avg_subsets`).

| Arm | Dense report macro Δ | Dense LOO macro Δ | Hybrid report macro Δ | Hybrid LOO macro Δ |
|---|---|---|---|---|
| Own dataset only (`lodo_own`) | +0.66 (p 0.17) | +0.94 [0.64, 1.24] | +0.03 | −0.05 [−0.23, 0.13] |
| Other two datasets only (`lodo_others`) | −0.44 (p 0.29) | +0.01 [−0.14, 0.16] | +0.08 | −0.66 [−0.94, −0.39] |
| Full log, dense neighbours (`lodo_all`) | +0.70 (p 0.14) | +0.94 [0.65, 1.23] | +0.04 | −0.09 [−0.26, 0.08] |
| TF-IDF neighbours | +0.65 (p 0.18) | +1.15 [0.82, 1.47] | +0.23 | −0.08 [−0.32, 0.15] |
| **RRF of dense and TF-IDF (`fused`, rule pick)** | +0.76 (p 0.10) | +1.01 [0.71, 1.32] | **+0.15 (p 0.47)** | **+0.10 [−0.07, 0.26]** |
| Agreement filter 10% / 25% | +0.63 / +0.51 | +0.89 / +0.77 | +0.02 / −0.01 | −0.12 / −0.15 |
| Agreement weight | +0.61 | +0.96 | +0.06 | −0.09 |
| Mean of subset residuals | +0.44 | +0.73 | −0.02 | −0.16 |

Descriptive findings:

- **The memory is in-domain.** Own-dataset share of the 50 neighbours on dev: NFCorpus 94%,
  SciFact 61%, FiQA 99% (weight share 96 / 79 / 99%). Dense LOO from the other datasets' log is
  +0.01 against +0.94 from the own log. Per dataset (dense LOO, own log): NFCorpus +0.80, SciFact
  +2.08, FiQA −0.06. FiQA, the largest log, gets nothing from its own memory in LOO.
- **The teachers disagree a lot inside the top-50.** Median Kendall tau gte–granite 0.43 / 0.47 /
  0.48 (N / S / F); the residuals they induce still point the same way (median cosine 0.84 on
  NFCorpus). Filtering or weighting by agreement does not help.
- **Residuals are stable to the candidate sample.** Cosine between residuals refitted on different
  40-of-50 subsets: 0.87–0.89 mean; to the full-50 residual 0.92–0.94. Averaging them does not help.
- **Neighbour space matters a little in dense** (TF-IDF LOO +1.15 vs dense +0.94) and not in the
  hybrid, where BM25 already carries the lexical signal.

Decision (`decision`): pick `fused`, report hybrid +0.15 < +0.2 and LOO CI crosses 0, so **path E
stays**. The `report→select` rows in the file pick α on the half they report on and are
descriptive only (`settings.note_selection_bias`).

### 5.16 Teacher at query time: re-rank, score fusion, cascade (`rerank-dev`)

First run after D22 (teacher allowed at query time). Code and result at `3516983` (clean rerun),
`runs/rerank_dev.json` (commit `d5f111b`, CPU, 0.21 h without the latency probe). Rule `RR_RULE`
fixed in code before the run: the arm picked on `select` becomes the candidate for the
pre-registered test only if its `report` gain over the hybrid is ≥ +0.5 macro with p < 0.05 and its
LOO CI is above 0.

Arms over the hybrid top-50 (α per dataset from `select`): re-rank by gte, granite or their
z-score mean; score fusion (1 − β)·z(first stage) + β·z(teacher), β ∈ {0, 0.1, …, 1} picked per
dataset on `select`; the same with the hybrid+memory first stage. Teacher scores come from the
cache (strict reads); pairs not in the cache are dropped from the ranking (`dropped`).

| Arm | Report Δ N / S / F | **Report macro Δ (p)** | Reverse | LOO macro Δ [95% CI] | LOO N / S / F |
|---|---|---|---|---|---|
| hybrid + memory | +0.47 / −0.25 / −0.09 | +0.04 (0.84) | +0.32 | −0.09 [−0.26, 0.08] | +0.29 / +0.25 / −0.82 |
| re-rank gte | +1.07 / +7.22 / +5.21 | +4.50 (0.0008) | +1.51 | +1.55 [0.94, 2.16] | −0.86 / −0.38 / +5.89 |
| re-rank granite | +1.40 / +5.76 / +1.83 | +2.99 (0.002) | +1.81 | +0.80 [0.29, 1.30] | −0.32 / +1.00 / +1.71 |
| re-rank ensemble | +2.14 / +8.39 / +5.39 | +5.31 (0.0001) | +2.84 | +2.61 [2.08, 3.14] | +0.26 / +1.67 / +5.90 |
| **fuse gte (rule pick; β 0.7 / 0.6 / 0.8)** | +2.70 / +6.21 / +6.64 | **+5.18 (0.0001)** | +2.61 | **+3.32 [2.90, 3.75]** | +1.00 / +1.94 / +7.03 |
| fuse granite | +2.16 / +3.96 / +3.21 | +3.11 (0.0001) | +2.34 | +2.13 [1.74, 2.52] | +1.04 / +2.19 / +3.15 |
| fuse ensemble | +2.49 / +4.91 / +5.39 | +4.26 (0.0001) | +3.11 | +3.14 [2.77, 3.52] | +1.11 / +2.43 / +5.90 |
| fuse gte + memory | +2.83 / +3.72 / +5.81 | +4.12 (0.0001) | +2.41 | +3.04 [2.70, 3.39] | +1.12 / +1.73 / +6.29 |
| fuse ensemble + memory | +2.48 / +8.15 / +5.64 | +5.42 (0.0001) | +3.55 | +3.16 [2.71, 3.61] | +1.42 / +2.29 / +5.76 |

Decision (`decision`): `fuse_gte` passes all three conditions; **`candidate_for_test` true**.
Readings:

- Fusing the teacher with the first stage beats pure re-ranking in LOO for every teacher (gte +3.32
  vs +1.55): in LOO, re-ranking with gte loses on NFCorpus and SciFact and with granite on
  NFCorpus (gte −0.86 / −0.38 / +5.89, granite −0.32 / +1.00 / +1.71, ensemble +0.26 / +1.67 /
  +5.90); fusion never loses.
- The memory adds nothing once the teacher is in the loop (fuse gte + memory +3.04 vs +3.32 LOO).
- Cascade (teacher only on the least certain share f of the questions, label-free signals): with
  the first-stage margin (top-1 minus top-10 score), `fuse_gte` reaches 43 / 64 / 82% of its full gain at f 0.2 /
  0.3 / 0.5 on `report` and 36 / 44 / 69% in LOO; 85% at f 0.7 in LOO. Entropy is similar. The
  memory's nearest-neighbour cosine is the weakest signal (58% at f 0.5, LOO).
- Latency per question for gte on the top-50: 2.3–3.8 s on the GTX 1650 (from the dev labelling
  throughput), 1.1 s on the T4 (FiQA), 16–24 s on the local CPU (measured in this run while another
  CPU job ran; the earlier run without it measured 12.8–19.4 s). The ensemble doubles these.

Caveats (from the review of this run):

- **Cached pairs.** Teacher scores exist only for the pairs labelled earlier (hybrid top-50 at the
  teacher-dev α). Where the current first stage differs, the missing pairs are dropped:
  `beta0_vs_first_stage_max_abs_diff` is 0.08 on dev and 0.37 in LOO, so the reference arm is
  slightly favoured (by at most that much); the memory arms lose more pairs (`dropped`) and are
  handicapped.
- **`report` is not fully fresh.** The two teachers were chosen on the whole dev in phase 2a; only
  β is chosen on `select` here. LOO is the cleaner estimate (+3.32).
- This breaks the original premise "no teacher at query time" (D22); it is the method under the new
  premises, not under the old ones.

### 5.17 L1: quality of the teachers' pseudo-labels

`run.py label-quality`, code and result at `0819f4f` (clean), `runs/label_quality.json` (commit
`2b1c279`, CPU, 2.1 min). The teachers' orderings of the cached hybrid top-50 measured against the
qrels; train qrels are read for evaluation only (the method never reads them). nDCG@10 with graded
qrels over all relevant documents; the oracle is the best ordering of the same 50 candidates.

| nDCG@10 | First stage | gte | granite | Ensemble | Oracle of the top-50 | Recall of the top-50 |
|---|---|---|---|---|---|---|
| Train NFCorpus | 36.0 | 35.1 | 35.6 | 36.3 | 60.4 | 27.2 |
| Train SciFact | 77.9 | 77.3 | 78.6 | 79.3 | 95.5 | 95.5 |
| Train FiQA | 42.1 | 47.9 | 43.8 | 48.0 | 71.0 | 66.9 |
| **Train macro** | 52.0 | 53.4 | 52.6 | **54.5** | 75.6 | |
| Dev macro | 50.2 | 53.1 | 52.5 | 54.1 | 75.8 | |

Share of questions whose top-1 is relevant (train macro): first stage 51.9%, gte 53.9%, granite
52.6%, ensemble 55.1%, oracle 87.7%. Kendall tau gte–granite median 0.43 / 0.47 / 0.48. Two FiQA
train pairs are missing from the cache (of 275,000). The dev rows reproduce `runs/teacher_dev.json`
exactly on SciFact and FiQA and within 0.02–0.05 on NFCorpus (ties between duplicate documents,
`settings.teacher_dev_match`).

Reading: as pseudo-labellers the teachers are only a little better than the first stage they
re-order, and on NFCorpus gte is worse. Almost all of their edge is on FiQA. This fits two earlier
results: in LOO, gte re-ranking loses on NFCorpus and SciFact (granite on NFCorpus) while fusion
with the first stage does not (5.16), and students distilled from these teachers do not beat the base (5.13): the label
signal they distil is weak outside FiQA. It also bounds what GPL-style training (L2) can learn from
the same teachers.

### 5.18 Block L on Kaggle

Launched 2026-11-29 at commit `2b1c279` (code reviewed, `d24a655`): `gpl-data` (L2, synthetic
questions labelled by both teachers) and `label-curve` (L3, supervised both-towers reference at 1%,
10% and 100% of the train qrels), in parallel on two T4 sessions; `gpl-train` after `gpl-data`'s
files were merged into the cache dataset. Each command records its cuts against the full design in
`settings.cuts` (3 h Kaggle run budget): GPL with 4,000 FiQA documents of 57,638, one epoch, two
seeds, ensemble labels only; label-curve with at most 2 epochs, seeds 2/1/1, and the smaller
fractions reusing the lr picked at p = 1. The full designs return by changing constants only, after
the quota renews on 2026-12-05.

**L2 data** (`runs/gpl_data.json`, run at `2b1c279`, clean; committed in `5602e9d`; 1.97 h T4).
`BeIR/query-gen-msmarco-t5-base-v1`, 3 questions per document: 10,722 / 15,383 / 11,846 kept
(NFCorpus / SciFact / FiQA) after dropping 495 duplicates and 2 SciFact questions equal to a dev or
test question. 113,845 (question, document) pairs scored by each teacher, none missing; T4 rates 28.5
/ 31.8 / 55.7 pairs/s (gte) and 27.6 / 30.7 / 53.9 (granite). The scores were merged into the cache
with `INSERT OR IGNORE`; every key shared with the local cache had the same value (max difference 0).

**L3 label curve** (`runs/label_curve.json`, run at `2b1c279`, clean; committed in `5602e9d`; 2.07 h
T4). bge-small, both towers, InfoNCE with 7 hard negatives, trained on nested subsets of the train
qrels; reference = the untrained model through the same pipeline in the same run. Delta of the seed
mean on `report` (picked on `select`), macro nDCG@10, paired sign-flip p in brackets:

| Train labels (questions N / S / F) | Seeds | Dense | Hybrid | Hybrid + fuse_gte |
|---|---|---|---|---|
| base on `report` | — | 50.97 | 50.63 | 55.84 |
| 1% (26 / 7 / 55) | 1 | −3.80 (0.0001) | −1.01 (0.19) | −0.90 (0.18) |
| 10% (258 / 71 / 550) | 1 | −0.86 (0.36) | +0.51 (0.48) | −1.77 (0.04) |
| 100% (2,582 / 707 / 5,500) | 2 | −0.76 (0.52) | +1.14 (0.15) | −0.25 (0.75) |

Pick at 100%: lr 3e-5, 2 epochs; seed std of the `report` macro 0.15 / 0.68 / 0.53. The other
direction (`report`→`select`) gives +2.08 / +3.08 (p 0.0008) / +3.31 (p 0.0002) at 100%, but there
the (lr, epoch) pick differs between the halves (`same_pick_both_ways` false) and that direction
reuses the seeds trained for the `select` pick, so it is not clean for the hybrid and fusion rows.
Most of the gap between directions is SciFact (50 questions per half): dense −3.32 one way, +5.64
the other.

Reading: training with every train label (8,789 questions) does not beat the untrained bge-small on
`report` in any arm, and 1% of the labels hurts the dense retriever. It does not add to the teacher
at query time either: fusion with gte over the fine-tuned first stage is within 0.25 of fusion over
the base. So the label-free students' failure (5.13) is not explained by the missing labels: with
this recipe, this encoder and these dev sizes, labels give at most about +1 on the hybrid, not
significant. This agrees with the earlier one-seed supervised runs (`runs/both_towers.json` −1.71,
`runs/lora_supervised.json` −0.28) under a second recipe. Limits: 2 epochs, 2 lr values, one seed
below 100%.

**L2 rule, fixed before `gpl-train` reports** (written while it runs, 2026-11-29):
- Primary: GPL hybrid + fuse_gte against the base hybrid + fuse_gte of the same run, seed mean,
  `select`→`report`. If macro ≥ +0.5 and p < 0.05, the GPL first stage replaces the base in the
  candidate pipeline for the pre-registration (it needs re-indexing, allowed by D22). Otherwise the
  candidate stays base hybrid + fuse_gte (5.16).
- Secondary: GPL hybrid against base hybrid, same thresholds: reported as a first-stage result
  without the teacher at query time; it does not change the candidate by itself.
- `report`→`select` counts only if `same_pick_both_ways` is true.

**L2 training** (`runs/gpl_train.json`, run at `2b1c279`, clean; committed in `ca21c9a`; 2.21 h T4
session). bge-small both towers, MarginMSE on the ensemble margins of the 37,951 GPL questions (no
pair dropped; gte–granite margin Pearson 0.80), grid lr {1e-5, 2e-5} × {0.5, 1} epoch at seed 0, then
seeds 1 and 2 at the pick (lr 1e-5, 1 epoch). The dev pairs of the GPL top-50 missing from the cache
(11,855) were scored by gte in the run and merged into the cache. Seed mean, `select`→`report`, macro
nDCG@10 delta (paired sign-flip p):

| Arm | Delta vs the same arm on the base | N / S / F |
|---|---|---|
| Dense | −0.98 (0.18) | +1.67 / −1.68 / −2.93 |
| Hybrid (secondary rule) | −0.81 (0.15) | +0.55 / +0.81 / −3.80 (p 0.0002) |
| **Hybrid + fuse_gte (primary rule)** | **−0.86 (0.052)** | +0.15 / −0.87 / −1.86 (p 0.0014) |

Seed std of the dense `report` macro 0.09. `same_pick_both_ways` is false, so `report`→`select`
does not count (dense −0.45, hybrid −0.75, fuse +1.23 p 0.12). Against the base hybrid without the
teacher, GPL + fuse_gte is +4.35 (p 0.0001), all of it from the fusion.

Rule outcome: both the primary and the secondary rule fail. The candidate for the pre-registration
stays base hybrid + fuse_gte (5.16). GPL hurts FiQA most, the dataset where only 4,000 of 57,638
documents generated questions (a cut, `settings.cuts`), and helps NFCorpus dense only. With L1
(teachers barely better than the first stage outside FiQA) and L3 (labels do not help either), the
reading is that the 33M encoder gains nothing reliable from any training signal tried here, label-free
or labelled; the gain available is the teacher at query time.

### 5.19 Final test (single pre-registered run, 2026-11-29)

**Freeze (B5).** `run.py freeze-test` on Kaggle (T4, commit `65d4fff`, clean tree, 83.5 min, peak
VRAM 1.39 GB, RAM 3.63 GB) fixed every arm from train and dev and wrote the top-50 ranked list of
every arm for every test question to `runs/final_frozen.json` (commit `3136d06`, sha256
`43d6596442fd96b6cea9f5c2190be91889d82e47c40a7b32776c3f151bcc2b0d`). Test candidates: 18,399 / 17,122 / 34,895 pairs, all scored by both teachers
(0 missing). Frozen alpha (hybrid) 0.5 / 0.7 / 0.8, equal to phase 1; beta (`fuse_gte`) 0.6 / 0.6 /
0.8. alpha and beta re-picked on the whole dev differ from the 5.16 `select` picks in some cells
(`checks`): the in-sample dev nDCG@10 moves by at most 0.25 for `fuse_gte` and by 1.2-1.3 on SciFact
for `hybrid_memory` and `fuse_ensemble`. Sanity checks: beta 0 reproduces the first stage exactly;
the top-50 lists reproduce the alpha sweep within 0.08 (NFCorpus) and exactly elsewhere.

**Test.** `run.py final-test` on CPU at `1cafdd0` (preregistration binding), clean tree, one read
of the test qrels; `runs/final_test.json` (commit `cf1947d`). nDCG@10 on the BEIR test splits:

| Arm | NFCorpus | SciFact | FiQA | Macro | Δ macro vs hybrid [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| `hybrid` (reference) | 36.51 | 72.92 | 41.50 | 50.31 | | |
| **`fuse_gte` (primary)** | **37.77** | **77.85** | **47.61** | **54.41** | **+4.10 [3.30, 4.90]** | **0.0001** |
| `fuse_ensemble` | 37.70 | 78.36 | 47.39 | 54.48 | +4.17 [3.27, 5.08] | 0.0006 |
| `fuse_gte_memory` | 38.17 | 76.09 | 47.79 | 54.01 | +3.71 [2.96, 4.45] | 0.0006 |
| `rerank_ensemble` | 37.08 | 78.18 | 46.37 | 53.88 | +3.57 [2.53, 4.60] | 0.0006 |
| `rerank_gte` | 36.00 | 76.78 | 47.05 | 53.28 | +2.97 [1.80, 4.14] | 0.0006 |
| `cascade_margin_fuse_gte_0.5` | 36.78 | 77.32 | 45.52 | 53.21 | +2.90 [2.19, 3.61] | 0.0006 |
| `hybrid_memory` | 36.80 | 73.26 | 41.61 | 50.56 | +0.25 [−0.28, 0.78] | 0.36 |

Primary per dataset: NFCorpus +1.26 [0.49, 2.03] (p 0.0009), SciFact +4.93 [3.17, 6.69], FiQA
+6.11 [4.67, 7.55] (both p 0.0001). The reference `hybrid` reproduces phase 1 (`runs/baselines.json`)
exactly on SciFact and FiQA and within 0.05 on NFCorpus (top-50 edge).

**Reading.**
- H1 holds: score fusion of the base hybrid and gte over the top-50 gains +4.10 macro, between
  the LOO estimate (+3.32) and the in-sample `report` one (+5.18), and positive on every dataset.
- Fusion beats pure re-ranking with the same teacher (+4.10 vs +2.97), most of all on NFCorpus,
  where gte alone is below the hybrid (−0.51). The second teacher adds almost nothing on top of
  fusion (+4.17 vs +4.10); `fuse_gte` needs one cross-encoder, half the cost.
- The cascade that fuses only the 50% least certain questions keeps 71% of the gain (+2.90 of
  +4.10) at half the teacher calls.
- The query memory, the label-free first stage of path E, stays non-significant on test (+0.25,
  p 0.36), as on dev; with fusion on top it is below `fuse_gte` (+3.71 vs +4.10).
- The secondaries are descriptive (preregistration); none changes the primary conclusion.

Cost: Kaggle 1.42 h (session 5,115 s), local CPU under 2 min, 0 paid calls, 2 agents (B5
implementer and reviewer).

### 5.20 The memory on a second encoder (`memory-encoder`, e5-small-v2)

Rule `E5_RULE`, in the code at `36542b3` before the run: the result replicates if the dense LOO
macro gain has its 95% CI above 0 and the hybrid LOO macro gain is below half of the dense one.
The memory is fixed at k 50, λ 0.25, T 0.05 (no grid). Candidates and teacher targets are those of
`prepare()` (ensemble over the bge-small hybrid top-50, all from the cache; 1 FiQA train pair
missing); documents and questions are re-embedded by `intfloat/e5-small-v2` (`passage: ` /
`query: ` prefixes). Hybrid alpha per dataset is the best whole-dev alpha of the base e5 hybrid:
0.7 / 0.5 / 0.7. Base e5 dev macro: dense 47.00, hybrid 50.00. Each row is against the e5 base of
the same arm.

| Arm | Split | Δ macro (N / S / F) | 95% CI | p |
|---|---|---|---|---|
| Memory, dense | `report` | +2.49 (+0.58 / +4.56 / +2.32) | [0.68, 4.29] | 0.0012 |
| Memory, dense | LOO | **+1.40** (+0.94 / +2.44 / +0.83) | [1.07, 1.74] | 0.0001 |
| Memory, hybrid | `report` | +0.09 (+0.18 / −0.17 / +0.25) | [−0.38, 0.55] | 0.71 |
| Memory, hybrid | LOO | +0.21 (+0.64 / +0.10 / −0.12) | [0.01, 0.40] | 0.04 |
| bge-small, for reference (5.11) | LOO | dense +0.94, hybrid +0.08 | [0.65, 1.23] / [−0.12, 0.27] | |

**Reading.**
- `E5_RULE` passes: the memory gains in dense on a second encoder family, and the hybrid keeps
  about 15% of that gain (+0.21 of +1.40; bge-small 9%).
- Unlike bge-small, the hybrid LOO CI just clears 0, carried by NFCorpus (+0.64); SciFact and FiQA
  are flat. "Shrinks by about 85%" is the accurate wording, not "vanishes". The `report` half
  (descriptive, alpha saw it) gives +0.09, p 0.71.
- Against the D21 thresholds (not this run's rule), the e5 hybrid LOO would meet them narrowly
  (+0.21 ≥ +0.2, CI lower bound 0.01) and the `report` half would not.
- λ 0 reproduces the base exactly (max difference 0.0).

Cost: 865 s locally (GTX 1650 for encoding, CPU), peak VRAM 1.04 GB, RAM 4.78 GB; 0 Kaggle hours,
0 paid calls. Result commit `7034523`.

---

## 6. Diagnostics (dev only, scratch scripts, not yet reproducible commands)

> Superseded on 2026-11-28 by repo commands (section 5.10): 6.1 by `free-ceiling`, 6.2 by
> `fit-diag`, 6.3 Rocchio/CSLS by `query-baselines`, 7.14's depth figures by `fusion-dev`. Cite
> section 5.10 and its JSON files; this section is kept as the historical record.

These were run on CPU after phase 3, on the dev split, with selection on the same dev data. They
are **optimistic** and are **not results of the method**. The scripts live outside the repo
(`diag_free_query.py`, `diag_fit.py`, `diag_crossdomain.py`, `diag_fusion.py`); their outputs
were not saved to files. Numbers below come from the working-session record **[diag]**.

### 6.1 Free query vector per dev question (`diag_free_query.py`)
- **What it does:** base model (untrained adapter, seed 0). For each dataset, builds the dev
  questions' candidate lists and gte scores (from the teacher-dev cache) via `experts.prepare`,
  then fits one free vector per dev question, initialised at its base embedding, with Adam (lr
  3e-3, 500 steps) on the phase 3 KL loss over its 50 candidates. Settings tried (tau, T, n_neg):
  (0.05, 1, 0), (0.05, 1, 256), (0.05, 0.3, 0), (0.1, 1, 0), (0.02, 1, 0). At steps 20, 100 and
  500 it scores the normalised vectors with the real dev labels over the full corpus, and prints
  the share of the top-10 inside the candidate pool and the mean cosine to the base embedding.
  Random negatives are uniform over the corpus, masked if they are a question's own candidate.
- **Result [diag]:** with tau 0.05, T 1, 256 random negatives: +3.05 / +2.12 / +8.48 (read after 500 Adam steps) over base
  dense (FiQA reaches ~49.4, the gte rerank level of 49.10). Without random negatives, the vectors
  drift out of the judged pool and the gain decays with more steps (NFCorpus +1.81 at step 20 to
  -0.08 at step 500).
- **Caveats:** transductive (uses the teacher on the dev questions themselves); which of the three
  steps the reported numbers were read at is not recorded here, so pick-the-best-step optimism
  may apply. It is an upper-bound probe for query-only adaptation with this teacher, not a method.
- **Conclusion:** the frozen document index is not the ceiling at this scale.

### 6.2 Under- or overfitting of the phase 3 student (`diag_fit.py`)
- **What it does:** distillation loss (model in eval mode, no dropout, tau 0.05, T 1, no random
  negatives, gte targets over the 50 candidates) of the base model and of the phase 3 seed-1
  adapter (`cache/adapters/k1_gte_seed1`), on the train questions and on the dev questions. Uses
  only cached teacher pairs (CPU candidate lists can differ at the rank-50 boundary).
- **Result [diag]:** loss reduction adapter vs base, NFCorpus / SciFact / FiQA: train -17.7% /
  -29.4% / -15.4%; dev -14.4% / -20.2% / -12.0%. Free vectors (6.1) cut the loss by more than 90%.
- **Conclusion:** the student underfits its own training objective, and what it does learn
  transfers to dev (dev reduction is 69-81% of the train reduction). Absolute loss values are not
  recorded here.

### 6.3 Cross-domain ideas (`diag_crossdomain.py`)
- **Setup:** base model, gte teacher, dev split; deltas vs base dense nDCG@10. Train questions
  whose 50 CPU-built candidates are not all in the cache are skipped. A free vector per train
  question is fitted (Adam 3e-3, 60 steps, tau 0.05, 256 random negatives, chunks of 512 sharing
  one draw of negatives); residual = free vector minus base embedding.
- **kNN memory (from kNN-LM / kNN-MT):** a dev question takes its k nearest train questions by
  base cosine, weights them by softmax(sim / 0.05), and moves its embedding by lambda times the
  weighted residual sum, then renormalises. Grid k {5, 20, 50} x lambda {0.25, 0.5, 1.0}, for a
  pooled log (three datasets) and a same-dataset log.
  - **Result [diag]:** pooled, k = 50, lambda = 0.25: +0.75 / +0.47 / +0.49 (macro +0.57), vs the
    trained phase 3 LoRA +0.96 / +0.03 / +0.40 (macro +0.46, `runs/lora_k1_gte.json`).
    Same-dataset log: similar on NFCorpus and FiQA, better on SciFact (+0.71 vs +0.47 at this
    setting; best SciFact +0.93); in the pooled log SciFact inherits NFCorpus neighbours.
  - **Caveat:** k = 50, lambda = 0.25 was picked after seeing the whole grid on the full dev
    (k in {5, 20, 50} x lambda in {0.25, 0.5, 1.0}), so it is selected on dev. It is the setting
    that is positive on all three datasets, not the best per dataset.
- **Vector Rocchio PRF (Li et al. 2108.11044):** new query = a * q + (1 - a) * mean of the base
  top-k document embeddings, k {3, 5, 10} x a {0.9, 0.7, 0.5}.
  - **Result [diag]:** best +0.22 / -0.04 / +0.51 depending on settings, often negative. Kept only
    as a baseline.
- **CSLS-style hubness correction (Balance Act 2310.11612 and querybank normalisation):** score(q,
  d) - g * mean of d's top-10 similarities to the same-dataset train-question bank, g {0.25, 0.5,
  1.0}.
  - **Result [diag]:** +0.70 on NFCorpus at g = 0.25, down to -6.6 (SciFact) and -8.8 (FiQA).
    Discarded.

### 6.4 Fusion check (`diag_fusion.py`)
Same computation as `run.py fusion-dev`; now a repo command. Cite `runs/fusion_dev.json`
(section 5.5), not the scratch script.

### 6.5 Recommendation before citing any diagnostic in a paper

| Diagnostic | Make it a repo command? | Why |
|---|---|---|
| 6.1 free query vectors | **yes**, e.g. `run.py free-ceiling`, report half only, fixed step and setting chosen on select | it is the key argument that the frozen index is not the ceiling (C7) |
| 6.2 loss reduction train vs dev | **yes**, small; record absolute losses too | supports "underfit, not overfit" |
| 6.3 memory | already covered by the `memory` arm of `lora-3b` (report half) | cite the 3b result instead |
| 6.3 Rocchio, CSLS | optional, as a negative-results table with fixed small grids on the select half | reviewers will ask why simple query-side baselines were not used |
| 6.4 fusion | done (`fusion-dev`) | - |

---

## 7. Threats to validity

### 7.1 Selection on dev and winner's curse
- Dev has been used for alpha, teacher choice, phase 3 grid and gate, the label-free judge, and
  all diagnostics. Phase 3's stage B (fresh seeds) already shows 0.37 macro of optimism relative
  to the stage A pick.
- From phase 3b on, select and report halves reduce this, but `k1` (and `wise`, `memory_trained`
  built on it) were selected on the whole dev, which contains the report half. The memory grid,
  the free-vector fit settings and tau {0.05, 0.1} were set after whole-dev diagnostics.
- The test split will be used once in phase 7; only that number should carry claims.

### 7.2 Small samples
- SciFact dev has 100 questions (50 per half); the drift `new` group has 34-40 SciFact questions.
  Seed std on SciFact (0.28 in phase 3, 4-7 in drift) is of the same order as the effects.
- 36 descriptive p-values in 3b with no multiplicity correction.

### 7.3 SciFact dev is carved from train
It is a random sample of the original train questions, not an independent split. It may be
easier or closer to the training distribution than the official test.

### 7.4 Teacher contamination
The granite card does not itemise all training data; the three datasets are not among the named
sources, but this is unconfirmed **[README]**. If granite saw these datasets' labels, the
"label-free" claim weakens for any ensemble result. gte's training data should be checked the same
way before the paper (not recorded in the repo). MiniLM is MS MARCO-trained.

### 7.5 Non-determinism and hardware differences
- CUDA training is not bitwise reproducible; stage A points move by ~0.1 between reruns
  **[README]**. Seed std is therefore a lower bound on run-to-run variation.
- Candidate lists rebuilt on CPU vs GPU, or on different GPUs, can differ at the rank-50
  boundary (2 of 275,000 FiQA train pairs on CPU; 1 of 88,000 checked on the T4) **[README]**.
  CPU diagnostics skip or drop such pairs.
- Labels come from two GPUs (GTX 1650 and T4): same-pair score differences up to 1.4e-5
  **[README]**; negligible for z-scores but worth one sentence in the paper.
- Phase 3 and labels ran on the T4, phase 2a on the GTX 1650; the run JSONs do not record the GPU
  name, so device provenance relies on the README.

### 7.6 Memory measurements
- Peak RAM in `label_train_*.json` and `lora_k1_gte.json` (Kaggle, before `4412c02`) is end-of-run
  RSS, not peak. The 8 GB check could have missed a transient peak in those runs.
- The VRAM cap includes a fixed 0.25 GB allowance for the CUDA context measured on the GTX 1650;
  on the T4 the true context may differ, so the effective cap there is approximately, not exactly,
  2 GB until `device_used_gb - reserved_now_gb` is checked in a post-fix run.
- `teacher_dev.json` peak VRAM (0.25 GB) is not a measurement (scores read from cache).

### 7.7 Pre-audit runs
`lora_k1_gte.json` (run at `bfcbefd`) predates the strict cache: missing teacher pairs, if any,
were silently scored on the T4 and the count is not recorded. It also has no adapter sha256; the
3b run will record the hash it sees, but cannot prove it is the adapter that produced the phase 3
numbers. Rerunning `lora-k1 --teachers gte` at a post-audit commit would close this.

### 7.8 Throughput bookkeeping
At `67ef80d` throughput rows carried no GPU name. In `runs/label_train_gte.json` the NFCorpus and
SciFact rates (13.3, 13.9 pairs/s) are the earlier GTX 1650 rows, and the FiQA rate (43.7) mixes
6,144 pairs scored before the T4 run (268,835 new of 274,979). In `label_train_granite.json`,
SciFact shows 35,050 new of 35,250 scored: 200 pairs were already in the cache, origin not
recorded. Only matters for compute-cost statements.

### 7.9 Label-free judge limits
Pseudo-qrels cover only the 50 candidates (unjudged documents count as 0, favouring systems near
the base); grades come from a fixed z-to-grade rounding; the candidate list depends on alpha
picked with dev labels; the gte judge is circular in the gte run.

### 7.10 Drift approximation
Snapshot lists are filtered full-corpus lists (BM25 statistics and alpha saw the whole corpus),
so the drift experiment is milder than a true snapshot index. Each seed draws a different
snapshot, so std mixes training and sampling variance.

### 7.11 Comparability with published numbers
Published tier numbers come from papers and model cards (the plan) and were not re-run here,
except BM25, bge-small and doc-v3-distill (phase 1). The hybrids are compared with single models
in the tier table; that is not like for like.

### 7.12 Literature numbers used for design
Several design numbers in the plan's evidence table are not confirmed from abstracts (section 8),
and two of the cited works (Molavi et al. 2606.31413; Lee et al. 2602.04998) are about LLM
fine-tuning or reasoning, not retrieval. They justify design choices, not claims. The phrase
"unlike works with 566M models and up" was dropped from the state document (2026-11-29): the
number is not in the abstract of Jain et al., and it mixed scale with labels; A7 and B1 (5.13) now
test labels and scale directly.

### 7.13 Scope
Three small English datasets, one 33M base model, two 150M teachers. The plan's joint-corpus
evaluation, which is the closest to the enterprise setting, is not implemented.

---

### 7.14 External critique (2026-11-28) and where each point stands

An outside reading of the repository raised four points. Recorded here with the evidence, because a
reviewer will raise the same ones.

1. **Student capacity bottleneck.** Agreed; it is our own diagnosis (C7). Two corrections: the
   "+3 to +8" figure is the free-vector ceiling (section 6.1), not the teacher's rerank gain; and a
   free vector per question is a transductive upper bound, not a function of the question text, so
   it shows the student underfits but does not by itself prove that rank 8 lacks capacity (the
   optimisation, the backbone dropout or the target could be at fault). Phase 3b separates these:
   `capacity` (r=16 on all linears, dropout off), `twostage` (easier target), `wise` (step size).
2. **Recall@50 ceiling.** Partly a misreading. (a) The top-50 limits only the training signal
   (which documents the teacher scores); the student is a dense retriever over the full corpus at
   query time. (b) The depth was chosen for labelling cost (pairs per question), not VRAM.
   (c) NFCorpus has many relevant judgments per dev question (median 19, mean 35.2), so its 17.1%
   recall@50 is mostly a property of the qrels; recall capped at k is 29.0%. (d) The binding limit
   is not the list: the oracle nDCG@10 of the top-50 is 58.60 / 99.00 / 69.85, far above the
   teacher (35.69 / 77.32 / 49.19) and above the supervised tier-3 numbers. Deeper lists raise the
   oracle ceiling to 65.11 / 99.00 / 76.18 at top-100 and 70.83 / 99.00 / 82.10 at top-200
   **[diag]** (dev, dense+BM25 fusion, `scratchpad/diag_depth.py`; should be folded into
   `fusion-dev`). Decision: keep 50; revisit (teacher optimisation 2 in the plan, top-100) only if a
   student gets close to the teacher's rerank level, since it doubles the labelling cost.
3. **Frozen document tower.** A deliberate trade-off (no re-indexing per expert). The free-vector
   diagnostic shows the frozen space still allows +3.05 / +2.12 / +8.48 on dev, so the asymmetry is
   not what limits the current student. The cost of freezing should still be measured once as a
   labelled reference that breaks the requirement (train or adapt both towers and re-index), since
   the literature figure we planned to cite for it is not confirmed (section 7.12).
4. **Hyper-parameter sensitivity.** Agreed. Phase 3 selected on the full dev (not a half), and the
   ensemble run lost 0.84 macro points from stage A to fresh seeds; on FiQA 82/96 (gte) and 66/96
   (ensemble) grid points are below base. Phase 3b selects on the `select` half and reports on
   `report`; `wise` with lambda < 1 and the memory arms target the over-shooting directly.

### 7.15 Power of the final test

With the per-query std of the memory-vs-base difference on dev (5.9) and the test sizes (323 /
300 / 648), the minimum detectable effect at 80% power, alpha 0.05, is 0.69 / 1.34 / 0.70 per
dataset and 0.55 on the macro. Power on the macro is 33% / 52% / 71% / 86% for a true effect of
0.3 / 0.4 / 0.5 / 0.6. The dev report-half effect was +0.60 after a 0.79 → 0.60 select-to-report
shrinkage. Recompute with the LOO std (block A1) before pre-registering the test.

### 7.16 Second external review (2026-11-29) and where each point stands

An outside reviewer read the repository after 5.12 and suggested the checks below (the table also
lists the baselines the review asked about that were already in place). Where each one stands:

| Suggestion | Status | Evidence |
|---|---|---|
| Deeper candidate lists | answered by existing runs | the top-50 oracle is already 58.60 / 99.00 / 69.85, far above the teacher (`runs/fusion_dev.json`); free query vectors fitted on the same top-50 reach +5.52 macro on `report` (`runs/free_ceiling_ensemble.json`). The top-50 signal is not the bottleneck; the students are (5.13) |
| Hard negatives | answered by design | distillation is already over the teacher-scored hybrid top-50, i.e. hard negatives, plus 256 random ones; B3 adds one non-relevant top-50 document per question as an explicit hard negative |
| Rocchio / CSLS baselines | answered | `runs/query_baselines.json` (5.10) |
| Supervised upper bound | answered | A7 and B3 (5.13) |
| Backbone dropout | run | `runs/k1_dropout.json`: off vs on −0.30 (5.13) |
| Dataset balancing | run | `runs/output_adapter_balanced.json`: −0.06 vs proportional (5.13) |
| Memory variants (temperature, uniform, PCA, gates) | run | `runs/memory_variants.json`: path E kept (5.14) |
| Leave-one-dataset-out memory | running | `runs/memory_diagnostics.json` (5.15) |
| Neighbour space (lexical, fused) | running | same |
| Teacher agreement (filter or weight) | running | same |
| Residual stability | running | same |
| Pairwise / LambdaRank loss | open | not run; all students use listwise KL or InfoNCE |
| Learned gate | open | only fixed gates were tested (5.14) |
| A 4th dataset for external validation at test time | open | owner decision (10.0) |

### 7.17 Threats specific to the control and alpha runs (5.12-5.14)

- **B3 has one seed.** Its seed mean is one seed; the only noise estimate is borrowed from A7
  (macro std 0.20). The −1.71 must be read as one draw.
- **Reverse direction when picks differ.** `two_way` reports select→report and report→select. When
  the two directions pick different configurations (`same_pick_both_ways` false: B3, output map),
  the seeds run only at the select→report pick, so the seed-mean report→select number is measured
  on the half that chose the configuration. It is not a valid estimate and is not cited.
- **The alpha 0.9 row.** The shared-alpha row at 0.9 (+1.44) is the best of 11 values chosen after
  seeing `report`; it mostly reflects the base off its own best alpha (5.12). Not a result.
- **CPU vs T4 near-ties.** Free vectors and training on CPU differ from the T4 in the third decimal
  of the loss; on flat `select` grids this can change the pick (5.11: k 20 → k 50 on a 0.04 tie;
  5.14: six configurations within 0.10). k1_dropout's "dropout on" arm (CPU) gives −0.26 vs base
  where the T4 phase 3 adapters gave −0.04 (5.7); the difference is within its seed std (0.53).
- **Uncommitted code.** `runs/output_adapter*.json`, `runs/memory_variants.json` and
  `runs/k1_dropout.json` record `git_dirty` true at `5cb0c77`: the code that produced them was not
  committed when they ran and must go into the same commit as the results.
- **Kaggle runs record no GPU name.** B1 and B3 ran on a T4 by the Kaggle runner; the JSONs record
  peak VRAM (1.67 and 1.75 GB) but not the device.

## 8. Related work map

Titles, first authors and years were checked against the arXiv abstract pages (arXiv API, ids
only). "Claim used" is what this project relies on; "Status" says whether that claim is visible in
the abstract.

### 8.1 Query-side, index-preserving adaptation
| Work | Claim used | Status |
|---|---|---|
| Succeeding at Scale: Enterprise Retrieval Benchmark Construction and Index-Preserving Query Adaptation for Multi-Tenant Search (Jain et al., 2026, 2601.04646) | query-only PEFT with fixed document indices is a good quality/efficiency trade-off on SciFact and FiQA; motivated by unlabelled query logs in multi-tenant search | setting and qualitative claim verified; the plan's "0.02-0.045 loss vs tuning both towers" and "566M and up" not in the abstract |
| RouterRetriever: Routing over a Mixture of Expert Embedding Models (Lee et al., 2024, 2409.02685) | routing over domain experts beats MSMARCO-trained (+2.1 nDCG@10) and multi-task models (+3.2) on BEIR; experts added or removed without training | +2.1 / +3.2 verified; "7 datasets", query-side LoRA experts and the centroid-vs-learned-router and oracle gaps not verified from the abstract |
| Align Then Adapt: Label-Efficient Adapter Learning for Asymmetric Dense Retrieval (Maekawa et al., 2026, 2604.03403) | query-side adapter, re-index-free, with few labels; closest prior for the output-vector adapter extension | verified (up to +8.2 / +12 nDCG@10 on MAIR) |
| Query Drift Compensation (Goswami et al., 2025, 2506.00037) | updated query embeddings can be projected back to an old index to avoid re-indexing in continual learning | verified; related to the drift extension |
| ANCE-PRF (Yu et al., 2021, 2108.13454) | a query encoder that reads PRF documents, keeping the document index unchanged; trained with labels | verified |

### 8.2 Pseudo-labelling and distillation
| Work | Claim used | Status |
|---|---|---|
| GPL (Wang et al., 2021, 2112.07577) | cross-encoder pseudo-labels adapt dense retrievers without labels, up to +9.3 nDCG@10 | verified |
| EmbedDistill (Kim et al., 2023, 2301.12005) | embedding matching to teacher geometry is a stronger signal than score distillation; basis of the `twostage` arm | verified (qualitative) |
| NV-Retriever (Moreira et al., 2024, 2407.15831) | strong teacher and false-negative removal in mining matter | qualitative claim verified; the plan's "+4.5 nDCG@10" not in the abstract |

### 8.3 PEFT choices and robust fine-tuning
| Work | Claim used | Status |
|---|---|---|
| Back to Basics (Lee et al., 2023, 2311.09765) | LoRA-style PEFT improves out-of-domain BEIR generalisation of dense encoders | qualitative claim verified; the plan's "+1.6 to +2.7 vs full fine-tuning" not in the abstract |
| Learning Rate Matters: Vanilla LoRA May Suffice (Lee et al., 2026, 2602.04998) | LoRA variants within 1-2% of vanilla once LR is tuned | verified, but on LLM tasks, not retrieval |
| WiSE-FT, Robust fine-tuning of zero-shot models (Wortsman et al., 2021, 2109.01903) | interpolating zero-shot and fine-tuned weights improves robustness; basis of the `wise` arm | verified (vision) |
| LP-FT, Fine-Tuning can Distort Pretrained Features (Kumar et al., 2022, 2202.10054) | full fine-tuning distorts features and hurts OOD; staged training helps | verified (vision); used as motivation for staged/two-stage training |

### 8.4 Mixtures, routing and expert libraries
| Work | Claim used | Status |
|---|---|---|
| DESIRE-ME (Kasela et al., 2024, 2403.13468) | MoE over domain-specialised retrievers with a gating network helps open-domain QA (up to +12% nDCG@10) | verified; the plan's use ("fallback to base preserves out-of-domain queries") is an interpretation, not in the abstract |
| Towards Modular LLMs by Building and Reusing a Library of LoRAs (Ostapenko et al., 2024, 2405.11157) | clustering by adapter similarity (MBC) beats clustering by data; Arrow routing | verified qualitatively; the plan's "1 point" figure not in the abstract; LLM setting |
| Learning to Select, Not Relearn: Hard-Routed Mixtures of Reasoning LoRAs (Molavi et al., 2026, 2606.31413) | hard top-1 routing over frozen LoRA experts | verified as hard routing in LLM reasoning (per token); the plan's "centroid beats learned router by ~3 points, oracle 8 points above" is not in the abstract and should be re-sourced |
| SAML (Zhao et al., 2024, 2406.19706) | mixture of LoRA experts for speaker adaptation of compressed ASR | verified; cross-field analogue for per-cluster experts |
| HyperTTS (Li et al., 2024, 2404.04645) | hypernetwork-generated adapters conditioned on speaker representations | verified; analogue for conditioning experts (the plan keeps hypernetworks out of scope) |
| STEM (Su et al., 2023, 2308.13537) | shared plus task-specific embeddings against negative transfer in multi-task recommendation; context for MMoE / PLE | verified; MMoE, PLE, DeepSeekMoE shared experts and cluster adaptive training (speech) need their own citations (not yet sourced) |

### 8.5 Fusion
| Work | Claim used | Status |
|---|---|---|
| An Analysis of Fusion Functions for Hybrid Retrieval (Bruch et al., 2022, 2210.11934) | convex combination beats RRF in and out of domain; sample-efficient tuning of its one parameter | verified; "on every dataset" and the oracle +0.04-0.09 for per-cluster weights not in the abstract |
| The Fusion Tax (Chauhan and Agarwal, 2026, 2610.30612) | fusion hurts a sizeable share of queries; dense-weighted interpolation is the best method; RRF taxes more when dense is clearly stronger | verified; the plan's "FiQA MiniLM 0.369 to 0.400" not in the abstract. Our phase 1 RRF-on-FiQA drop (36.30 vs dense 40.35) is consistent with it |
| BM25S (Lu, 2024, 2407.03618) | BM25 reference numbers (Table 3) | title verified; table values used as published in `run.py` |

### 8.6 Non-parametric memory and pseudo-relevance feedback
| Work | Claim used | Status |
|---|---|---|
| Nearest Neighbor Machine Translation (Khandelwal et al., 2020, 2010.00710) | a datastore of cached examples queried by kNN adapts a frozen model to domains without training | verified; basis of the `memory` arm |
| Adaptation Approaches for Nearest Neighbor Language Models (Bhardwaj et al., 2022, 2211.07828) | adapting kNN-LMs with an adaptation datastore and rescoring beats parametric-only adaptation | verified |
| Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers (Li et al., 2021, 2108.11044) | vector PRF helps dense retrievers when the query keeps most weight and feedback is shallow | verified; our Rocchio diagnostic was weak and often negative |

### 8.7 Hubness
| Work | Claim used | Status |
|---|---|---|
| Balance Act (Wang et al., 2023, 2310.11612) | query and gallery banks reduce hubness in cross-modal retrieval | verified; our CSLS-style variant hurt SciFact and FiQA badly |

### 8.8 Label-free selection and gating
| Work | Claim used | Status |
|---|---|---|
| Selecting which Dense Retriever to use for Zero-Shot Search (Khramtsova et al., 2023, 2309.09403) | choosing a retriever without labels is hard; standard unsupervised performance estimation transfers poorly | verified; context for extension 1 |
| LARMOR (Khramtsova et al., 2024, 2402.04853) | LLM-generated pseudo queries and labels rank dense retrievers without labels | verified |
| DenseQuest (Khramtsova et al., 2024, 2407.06685) | system for label-free retriever selection | verified |
| Per-Query Gating of LLM Rerankers for Multi-Hop Retrieval (Bacellar, 2026, 2609.22880) | a learned per-query gate with a fallback, selection inside the training fold, pre-registered rule, harmful skips reported | verified; methodological model for per-query expert-vs-base gating and for reporting harmful cases |
| BalanceRAG (Jia et al., 2026, 2605.20084) | joint risk-calibrated thresholds for cascades | verified; possible tool for calibrating the "fall back to base" threshold; relevance is indirect |

### 8.10 Reranker feedback, query logs and residual adapters (checked 2026-11-28)
Checked by a sub-agent on arXiv abstract and HTML pages; PDFs not opened. The two 2026 entries
marked † must be re-read in the PDF before they are cited.

| Work | What it does | Relation to the memory | Status |
|---|---|---|---|
| ReFIT (Reddy et al., 2305.11744) | at inference, distils the reranker's distribution over the top-K into the query vector (KL, ~100 steps) and retrieves again; ~17.5% overhead on GPU and 4.4% on CPU over reranking | the free vector (5.10) at query time; the memory is a ReFIT amortised over the log | full text, §4.2, Table 2 |
| LADER (Jin, Shin, Lu, SIGIR 2023, 2304.04590) | adds λ·Σ softmaxed similarity of similar logged queries × 1(document clicked by them) to the dense score; TripClick; no training | the memory in document space, with clicks instead of a teacher (node A2) | full text, §2.2, Table 1 |
| LADER, which queries gain (§3.3, Fig. 4) | larger gain for frequent queries (most important feature), for low entropy of neighbour-query similarities, for high entropy of document similarities; the abstract states the two entropy directions the other way round: cite §3.3 | predictions for A1's stratification and features for A2's gate | full text, §3.3 |
| PEFA (Chang et al., WSDM 2024, 2312.02429) | kNN combined convexly with the embedding model; needs labelled query-passage pairs; the XS variant changes document vectors | related, uses labels | full text, Eq. 2, §2.2 |
| CoRocchio (Zhuang, Li, Zuccon, SIGIR 2022, 2204.00718) | counterfactual Rocchio over click logs for dense query representations | memory with clicks | abstract |
| DIFF (Tu et al., 2026, 2610.29464) | per-query vector feedback as directional evidence, posterior fusion, no retraining | low overlap | abstract |
| TTT-Embed† (Chen and Wu, 2026, 2608.12569) | distils reranker rewards into an additive residual on a frozen embedder and index, no labels; global, task or per-query scope; unseen queries use the global or task residual | closest work: the memory is a TTT-Embed whose scope is a weighted log neighbourhood; A2 adds global and per-dataset residual controls | full text §2-3 (sub-agent) |
| Q-REACT† (Li et al., 2026, 2609.27688) | amortises reranker feedback from a query collection into a shared low-rank map that produces query-dependent residuals; no labels; fixed index (visual document retrieval) | the parametric alternative; A3 includes it as a low-rank output adapter | full text §3 (sub-agent) |
| TripClick (Rekabsaz et al., SIGIR 2021) | 1,523,878 documents; 692,699 queries (head > 44 occurrences, torso 6-44, tail < 6); terms: non-commercial research, no redistribution, no public sharing of models built from it without permission | the only real log with frequency strata found; its terms conflict with a public repository | full text, HF page |

Consequence: distilling a reranker into label-free query residuals over a frozen index is not new
(TTT-Embed, Q-REACT). What the memory can add is neighbourhood transfer from the log, compared
directly with fixed-scope residuals and a parametric map in one harness at 33M within 2 GB.

### 8.9 Benchmarks and models (citations to add)
BEIR, MTEB, bge-small-en-v1.5, gte-reranker-modernbert-base, granite-embedding-reranker-english-r2,
opensearch neural sparse doc-v3-distill, NV-Embed-v2: cited via model cards or papers in the plan;
ids not yet recorded in the repo.

---

## 9. Reproducibility

### 9.1 Commands

```
uv sync
uv run pytest                                  # CPU: CUDA_VISIBLE_DEVICES=-1, two GPU tests then fail by design
uv run python run.py baselines                 # phase 1 -> runs/baselines.json (evaluates TEST)
uv run python run.py teacher-dev               # phase 2a -> runs/teacher_dev.json
uv run python run.py label-train               # phase 2b -> runs/label_train.json (renamed per teacher in the repo)
uv run python run.py lora-k1 [--teachers gte]  # phase 3 -> runs/lora_k1_<teachers>.json, cache/adapters/k1_*
uv run python run.py drift [--teachers gte]    # ext. 2 -> runs/drift_<teachers>.json (needs phase 3 outputs)
uv run python run.py fusion-dev                # -> runs/fusion_dev.json
uv run python run.py lora-3b [--teachers gte]  # phase 3b -> runs/lora_3b_<teachers>.json (needs phase 3 outputs)
uv run python run.py memory-moe [--teachers gte]       # phase 4 -> runs/memory_moe_<teachers>.json
uv run python run.py free-ceiling [--teachers gte]     # A0 -> runs/free_ceiling_<teachers>.json
uv run python run.py fit-diag [--teachers gte]         # A0 -> runs/fit_diag_<teachers>.json
uv run python run.py query-baselines                   # A0 -> runs/query_baselines.json
uv run python run.py twostage-scaled [--teachers gte]  # A5 -> runs/twostage_scaled_<teachers>.json
uv run python run.py cpu-timing                        # A0 -> runs/cpu_timing.json
uv run python run.py memory-lab [--teachers gte]       # A1 + A4 + alpha -> runs/memory_lab_<teachers>.json
uv run python run.py lora-supervised                   # A7 -> runs/lora_supervised.json (reads train qrels)
uv run python run.py lora-k1-base [--smoke]            # B1 -> runs/lora_k1_base.json (smoke: cache/)
uv run python run.py both-towers [--smoke]             # B3 -> runs/both_towers.json (train qrels, re-indexing)
uv run python run.py k1-dropout                        # -> runs/k1_dropout.json
uv run python run.py output-adapter [--balanced]       # ext. 3 -> runs/output_adapter[_balanced].json
uv run python run.py memory-variants                   # -> runs/memory_variants.json
uv run python run.py memory-diagnostics                # -> runs/memory_diagnostics.json
uv run python run.py rerank-dev                        # 10.0 -> runs/rerank_dev.json (teacher at query time)
```

`run.py report` (plan, phase 7: regenerate README tables from `runs/*.json`) does not exist yet.

### 9.2 Environment

- Python 3.12, uv; torch 2.15.0+cu132, sentence-transformers 6.3.0, transformers 5.24.1, peft
  0.22.0, bm25s 0.3.17, PyStemmer 3.1.0, datasets 5.2.0, pytrec-eval-terrier 0.5.11, numpy 2.5.5,
  scipy 1.18.1 (`versions` in the run JSONs; `uv.lock`).
- Pinned hub revisions: datasets in `moe_lora/data.py`; dense and sparse models in
  `moe_lora/index.py`; teachers in `moe_lora/teacher.py`. Also recorded in
  `runs/baselines.json` `revisions`.
- Hardware: local GTX 1650 4 GB, i7-11800H, 31.8 GB RAM (the plan); Kaggle T4 for labelling and
  phase 3. Caps as in section 2.1 on both.
- Code style: PEP 8 checked with `uvx ruff check .` and `uvx ruff format --check .` (config in
  `pyproject.toml`); docstrings everywhere, no comments (D24).

### 9.3 Kaggle procedure (`kaggle_run.py`)

1. Script notebook with GPU and internet on; attach the private dataset holding `cache/` (teacher
   sqlite files, embeddings, adapters). The dataset is private and not part of the release.
2. Set `COMMIT` (the repo commit the numbers will point to) and `COMMAND`.
3. The script clones the repo at `COMMIT`, copies the cache, runs `uv sync --frozen`, prints
   `nvidia-smi`, runs the command under a 3 h budget (SIGINT, then SIGKILL after 120 s), prints a
   sqlite `PRAGMA integrity_check` for every changed sqlite file, and copies changed cache files
   (with any journal), adapters and `runs/` to the output, also when the command fails.
4. After each run: download the output, check sqlite integrity and pair counts against the local
   cache, merge into the local `cache/`, upload a new dataset version, commit `runs/*.json`.
   Teacher scores are committed every 2,048 pairs, so an interrupted labelling run resumes.

### 9.4 Where things live and how numbers trace

- `cache/` (git-ignored): `teacher__<model>__<rev12>__512__<precision>.sqlite` (scores keyed by
  sha1 of question text + NUL + document text, plus a throughput table), dense document
  embeddings `*.npy` and sparse `*.npz` keyed by model revision, max length and document texts,
  adapters under `cache/adapters/`.
- Run provenance:

| File | `git_commit` in file | Committed in | Device |
|---|---|---|---|
| `runs/baselines.json` | `b21eca6` | `f60b4d1` | local (chronology; not recorded) |
| `runs/teacher_dev.json` | `30dd330` | `b804e9e` | GTX 1650 **[README]** |
| `runs/label_train_gte.json` | `67ef80d` | `2abdb00` | T4 for FiQA; NFCorpus and SciFact earlier on the GTX 1650 (no run file) |
| `runs/label_train_granite.json` | `67ef80d` | `2abdb00` | T4 **[README]** |
| `runs/lora_k1_gte.json` | `bfcbefd` | `9989883` | T4 **[README]** |
| `runs/drift_gte.json` | `4d226f6` | `7d8cb07` | not recorded |
| `runs/fusion_dev.json` | `a5449a9` (first `fb3b978`) | `735c6fe` (first `7c6db02`) | CPU |
| `runs/memory_lab_ensemble.json` | `693f52e` | `2d50bbc`, `hybrid_alpha` in `4d962d4` | CPU |
| `runs/lora_supervised.json` | `693f52e` | `4d962d4` | CPU |
| `runs/both_towers.json` | `693f52e` | `4d962d4` | Kaggle T4 (not recorded in the file) |
| `runs/lora_k1_base.json` | `6ca27cb` | next commit | Kaggle T4 (not recorded in the file) |
| `runs/output_adapter.json`, `runs/output_adapter_balanced.json`, `runs/memory_variants.json`, `runs/k1_dropout.json` | `5cb0c77`, `git_dirty` true | next commit | CPU |

Recorded `git_dirty` is true in `runs/drift_ensemble.json` (only the README was modified, see the
README) and in the four files at `5cb0c77` (7.17); false elsewhere. Recommendation: record the GPU name in every run JSON.

- Numbers in this log that are **not** in `runs/*.json` (source in brackets): the six diagnostic
  groups of section 6 [diag]; CUDA rerun variation ~0.1 [README]; cross-GPU score difference
  1.4e-5 over 296k pairs [README]; rank-50 boundary differences (2 of 275k on CPU, 1 of 88k on
  T4) [README]; CUDA context ~0.1 GB on the GTX 1650 [README]; fp16 Spearman > 0.9999 (JSON shows
  1.0 rounded) [README]; ~14 h to label train on the GTX 1650 [README]; published tier numbers
  [the plan]; device of each run [README].

---

## 10. Open questions and next steps

**Decision point (2026-11-28), after phase 4.** Work paused at the owner's request to choose the
paper's direction. Summary of the state, the claims, the three candidate framings (honest empirical
study; memory-centred paper with synthetic questions to extend the log-size curve; changed setting),
the compute budget (Kaggle GPU 8.37 h used, 21.63 h left of 30 h, reset 2026-12-05 00:00 UTC) and the
open decisions: `docs/estado-e-decisao.md` (Portuguese). Phases 5-7 below are on hold until then; the
test split is still untouched.

**Update (2026-11-29).** The D21 tree ran (5.10-5.14) and ended in path E under the old premises.
The owner then dropped the premises (D22). Sections 10.1-10.4 are kept as the historical record;
the current plan is 10.0.

### 10.0 Plan after D22 (plan, not results)

1. **`rerank-dev` (done, section 5.16: `fuse_gte` passes the rule).** Teacher re-ranking, score fusion of teacher and first stage
   (β in {0, 0.1, ..., 1}), and cascades (teacher only on the least certain share of the
   questions, by label-free margin or entropy of the first-stage scores) over the hybrid first
   stage, with and without the memory, on dev and LOO, with CPU latency. Rule fixed before the
   results (`RR_RULE` in `run.py`): the best arm on `select` becomes the candidate method for the
   pre-registered test only if its `report` gain over the hybrid is ≥ +0.5 macro with p < 0.05 and
   its LOO CI is above 0.
2. **Block L, labelling.** The method stays label-free; labels give references and curves.
   - L1 (CPU): quality of the teachers' pseudo-labels against the train qrels; soft vs hard
     pseudo-labels.
   - L2 (Kaggle, ~7 h): GPL-style synthetic questions (doc2query) labelled by the two teachers;
     both towers trained on them and the corpus re-indexed; the same questions also grow the
     memory log.
   - L3: label-efficiency curve: supervised training with 1%, 10% and 100% of the train qrels
     against the label-free method.
3. **Kaggle, also:** teacher scores for the test candidates and the top-100 on dev and test
   (~3.5 h); both towers with a better recipe and 3 seeds (~2-3 h).
4. **Done (5.19):** `docs/preregistration.md` and the single test run: `fuse_gte` +4.10 macro
   over the hybrid, p 0.0001. Possible external validation on a 4th BEIR dataset (not run; the
   test of the three datasets is spent).

Open owner decisions: positioning against TTT-Embed and Q-REACT (N7); deadline; whether a 4th
dataset is used. N1 was decided (hybrid, D23).

**Cost ledger update (2026-11-29, after the final test):** paid calls 0. Kaggle T4 18.95 h used of
30 (`kaggle quota`), 11.05 h left; of the ~14 h approved for D22, block L used 6.34 h and B5 1.42 h
(7.76 h). Agents for D22 blocks: block L 4, B5 2.

**Cost ledger to 2026-11-29:** paid calls 0. Kaggle T4 11.19 h used of 30 (`kaggle quota`), 18.81 h
left, up to ~14 h planned for the blocks above. Local CPU about 9 h in total (the `seconds.total`
recorded in the CPU run files of sections 5.10-5.17 sum to 4.85 h, 17,469 s; an earlier
version of this line said 3.78 h, computed from wrong per-run times; the rest is reruns and earlier sections whose time
each file no longer holds). About 20 agent sessions.


### 10.1 Immediate
1. Fill 5.7 from `runs/lora_k1_ensemble.json` (main teacher) and `runs/lora_3b_gte.json`.
2. Pick the phase 4 student from 3b on the `select` half only; state the choice before looking at
   `report` comparisons for phase 4.
3. Turn diagnostics 6.1 and 6.2 into repo commands (section 6.5).
4. Consider rerunning `lora-k1 --teachers gte` at a post-audit commit (strict cache, hashes, true
   RAM peak, device recorded).
5. Decide sign-flip vs bootstrap for phase 7 and fix the significance rule across phases.

### 10.2 Plan phases 4-7
- **Phase 4 (MoE):** k-means of the logged questions in base space (K chosen on dev), one expert
  per cluster, hard nearest-centroid routing with fallback to base. Controls: random clusters with
  the same K, oracle router, soft mixture of the top-2 experts, merged weights (linear, TIES).
  Design additions: shared expert + per-cluster residual experts; cold start of a new cluster as
  weights over existing experts. Gate: MoE beats K=1 on dev with a paired test.
- **Phase 5:** reassign questions to the expert the teacher prefers and retrain (1-2 rounds;
  motivated by Ostapenko et al.); per-cluster fusion weight; DoRA flag. Measure only.
- **Phase 6 (growth):** start from FiQA questions only, then SciFact and NFCorpus arrive. Gate: a
  new expert is born on its own, FiQA does not drop, new domains rise.
- **Phase 7:** one test run, ablation table, paired tests, README tables generated from
  `runs/*.json` (`run.py report`, to be written), every number traceable.

### 10.3 Approved extensions
- Label-free judge: repeat with the ensemble run; consider a judge that also grades documents
  outside the candidates.
- Corpus change: repeat with the best 3b student; consider a true snapshot index (rebuilt BM25 and
  fusion) to remove the approximation.
- Output-vector adapter (last): low-rank correction on the output embedding vs in-weights LoRA on
  the same bge-small, CPU; internal product data stays out of the paper, repo and Kaggle.

### 10.4 Open research questions
- Is the remaining gap to the free-vector ceiling (6.1) a capacity, optimisation or objective
  problem? 3b's `capacity` vs `twostage` arms are designed to separate these.
- Does a non-parametric memory of past questions match or complement a trained adapter (3b
  `memory_base` vs `memory_trained`)? If the memory alone is competitive, the MoE story changes:
  growth could be adding to a memory rather than training experts.
- Why does FiQA resist (82 of 96 grid points below base) while the free-vector ceiling is largest
  there (+8.48)?
- Teacher optimisations 2 (top-100) and 3 (teacher + fusion as target) remain untried as training
  targets; the owner's rule only triggers them if the teacher becomes the ceiling, which the
  current evidence does not show.
- The joint three-corpus index (the plan's enterprise simulation) is not implemented; routing and
  growth are more realistic there.
