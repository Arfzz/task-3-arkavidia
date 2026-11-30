# GOALS.md: Task-3 Arkavidia (Datavidia 11.0) - Stateful Cipher Machines

## 1. Mission Objective

- **Competition**: Task-3 Datavidia 11.0 (Arkavidia 11.0, IF ITB): Few-Shot Stateful Cipher Machine Transduction.
- **Primary Metric**: **Accuracy@2** across **4,700 test queries** (`850` unseen `T` machines x `5` queries = `4,250` queries = **90.43% of LB**; `150` seen `TR` machines x `3` queries = `450` queries = **9.57% of LB**).
- **Target Progression Ladder (Verified Local LB-Proxy `Acc@2`)**:
  - **Milestone 0 (Verified Pipeline Anchor)**: End-to-end deterministic split, symbolic invariant profiler, fast CPU baseline, and verified submission CSV passing `verify_submission.py`.
  - **Milestone 1 (Strong Single Meta-Learner)**: `>= 0.65 Acc@2` with a clean character-level Encoder-Decoder Transformer (`encdec_last`, `K=6..12` dynamic support sampling, `beam=8`).
  - **Milestone 2 (State-Tracking CoT + Architecture Diversity)**: `>= 0.78 Acc@2` adding Full-Sentence Chain-of-Thought Decoder (`encdec_cot_full`) and Packed Causal Decoder-Only RoPE/SwiGLU (`decoder_only_rope`).
  - **Milestone 3 (Compositional OOD & Adaptation)**: `>= 0.85+ Acc@2` adding pretrained `ByT5` meta-learner, Support-Order Permutation TTA (`4x-8x`), and Leave-One-Out Test-Time Training (TTT) on each test machine's support sentences.
  - **Milestone 4 (Final Grandmaster Ensemble)**: Maximize `Accuracy@2` via Cross-Model Exact Teacher-Forced Candidate Rescoring + Symbolic Invariant Reranking + Temperature-Calibrated Distinct Top-2 Selection.

---

## 2. Verified Problem Facts (Measured Directly from `Data/`)

Every modeling choice in this repository is grounded in verified dataset measurements:

1. **Dataset Dimensions**:
   - `Data/train.csv`: `397,800` rows across `30,600` unique machines (`TR00000`..`TR30599`), exactly `13` labeled sentences per machine, zero nulls.
   - `Data/test.csv`: `9,800` rows across `1,000` unique machines:
     - `850` unseen `T` machines: `6` labeled `support` sentences (`5,100` rows) + `5` `query` sentences (`4,250` rows).
     - `150` seen `TR` machines (drawn from `TR00021`..`TR30496` in `train.csv`): `0` support rows in `test.csv` (all `13` labeled rows live in `train.csv`) + `3` `query` sentences (`450` rows).
   - `Data/sample_submission.csv`: `4,700` rows matching `test.csv` query `row_id`s in exact order; baseline fills both `pred_1` and `pred_2` with the unencrypted last input word.
2. **Exact Structural Mirroring Between Train and Test**:
   - In `train.csv`, rows `_00.._07` have `5..8` words (`mean 7.45`), matching `test.csv` `T` supports (`5..8` words, `median 8`).
   - In `train.csv`, rows `_08.._12` have `1..7` words (`mean 3.71`), matching `test.csv` queries (`1..7` words, `median 3`, with `1,045/4,700 = 22.23%` being 1-word initial-state queries).
   - **100.00% Unseen Target Last Word**: In BOTH `test.csv` (`4,700/4,700`) and `train.csv` rows `_08.._12` relative to `_00.._07` (`10,000/10,000` checked), the target last word **never appears anywhere in that machine's support sentences**. Word lookup alone scores `0.0000`.
   - Meanwhile, **45.83%** of non-last context words in `test.csv` `T` queries (and **49.63%** in `train.csv` `_08.._12`) DO appear in the support sentences, providing state-tracking anchors.
3. **Machine Physics & Determinism**:
   - **100% Deterministic**: `0` conflicts across `1,296` exact-prefix matches. Every machine maps an input string deterministically from left to right (including spaces), preserving exact word count (`100%` equal word counts).
   - **Small Alphabets & Shared Vocabulary**: Input uses 19 lowercase letters (`a e i o u p t k b d g m n s l r w y h`) + space across exactly `300` unique artificial words (100% overlap between train and test). Output uses all 26 lowercase letters (`a..z`) + space.
   - **Compact Context Lengths**: Packing all `6` `T` support pairs takes `545..936` chars (`median 692`, `p99 873`); packing all `13` `TR` support pairs takes `826..1,683` chars (`median 1,164`, `p99 1,483`). Input words are `3..9` chars; output words are `1..20` chars (`p99 13`). Every full machine fits cleanly inside a `1,024`-token (`T`) or `2,048`-token (`TR`) character-level Transformer context with zero truncation.
4. **Compositional Distribution Shift Alert**:
   - Machines compose hidden state transitions (word position, prefix counts, DFA character triggers) with word-level transforms (consonant/vowel ciphers, syllable rotation, suffixing like `<last_vowel>n`, reduplication, reversal, insertion/deletion, palindrome mirroring `w + rev(w[:-1])`).
   - Across all `30,600` train machines, `0` machines are 100% palindrome (`123` have `>= 3` palindrome words conditionally), whereas `test_T` has `3` 100%-palindrome machines (`T10081`, `T35135`, `T35416`) and a slightly higher `p95` length ratio (`1.593` vs `1.499`). This makes **Leave-One-Out TTT**, **pretrained `ByT5`**, and **Symbolic Invariant Reranking** high-leverage components for compositional generalization.

---

## 3. Phased 48-Hour Execution Roadmap

### Phase 0: Workspace Setup, Forensic Audit & Split Lock (Hours 0 to 2)
- [x] Run initial forensic EDA verifying determinism, unseen-last-word invariant, sequence lengths, and compositional shift.
- [ ] Run full `src/00_eda_audit.py` to generate canonical 5-fold `task_id` splits (`cache/splits/task_folds.parquet`), `T_val` + `TR_val` evaluation manifests, and full structural taxonomy report.
- [ ] Run `src/02_symbolic_invariants.py` to extract per-machine support invariants for all `30,600` train + `1,000` test tasks and produce **Submission #0** (fast CPU symbolic/statistical baseline) passing `verify_submission.py`.

### Phase 1: Fast Core Meta-Learner Baseline on Cloud GPU (Hours 2 to 10)
- [ ] Train **Family 1 (`encdec_last`)**: Character-level Encoder-Decoder Transformer with dynamic combinatorial sampling (`K in [5, 12]`, shuffled supports, unseen-last-word prefix truncation) predicting target last word directly with `beam=8`.
- [ ] Validate on canonical Fold 0 (`T_val` + `TR_val`), log exact `Acc@1 / Acc@2 / Acc@5` by query length and structural family.
- [ ] Ship **Submission #1** (`encdec_last` + 4x Support-Permutation TTA) and verify CV-to-LB calibration.

### Phase 2: Orthogonal State-Tracking & Causal Model Families (Hours 10 to 24)
- [ ] Train **Family 2 (`encdec_cot_full`)**: Character-level Encoder-Decoder generating the **full encrypted query sentence** left-to-right (explicit state-tracking Chain-of-Thought through `w_1..w_{k-1}`), extracting the last word with beam search.
- [ ] Train **Family 3 (`decoder_only_rope`)**: Packed Causal Decoder-Only Transformer (RMSNorm, RoPE, SwiGLU, GQA, FlashAttention SDPA) computing dense cross-entropy loss across all output words in packed support+query episodes.
- [ ] Train **Family 4 (`byt5_meta`)**: Fine-tune pretrained `google/byt5-small` (or `byt5-base` if L4/A100) for strong compositional OOD string manipulation (`T10081`-style rules).
- [ ] Scale winning architectures to multi-fold / multi-seed runs (`>= 3` folds or full 5 folds on best families).

### Phase 3: Test-Time Adaptation (TTT) & Support-Permutation TTA (Hours 24 to 36)
- [ ] Implement and validate **Leave-One-Out Test-Time Training (TTT)** (`src/06_ttt_adapt.py`) on Fold-0 `T_val` tasks (6 support sentences -> 6 leave-one-out episodes, 5-15 low-LR / LoRA steps per machine) and `TR_val` tasks (13 support sentences).
- [ ] Measure exact `Acc@2` lift on both general `T_val` tasks and hard/OOD high-ratio or palindrome slices before deploying TTT on all 1,000 test machines.
- [ ] Run `4x-8x` Support-Order Permutation TTA across top models.

### Phase 4: Cross-Model Candidate Rescoring & Bayes-Optimal `Accuracy@2` Ensembling (Hours 36 to 44)
- [ ] Merge top-8 beam candidates from all families (`encdec_last`, `encdec_cot_full`, `decoder_only_rope`, `byt5_meta`, TTT models) into per-query union pools `C_i`.
- [ ] Run exact teacher-forced cross-model rescoring so every model assigns an exact log-probability to every candidate `y in C_i`.
- [ ] Fit temperature calibration `T_m`, log-linear/linear posterior blend weights `w_m`, and Symbolic-Invariant Reranker (`LightGBM` / logistic meta-scorer) strictly on OOF CV to maximize exact `Accuracy@2`.
- [ ] Select distinct `(pred_1, pred_2)` maximizing `P(y in {pred_1, pred_2})`.

### Phase 5: Final Audit & Submission Lock (Hours 44 to 48)
- [ ] Run `qa-submission-auditor` leakage & consistency checks + `verify_submission.py`.
- [ ] Verify distinctness rate (`pred_1 != pred_2`), length distribution parity with support invariants, and `T` vs `TR` quality.
- [ ] Lock final best submissions on Kaggle and update [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md).

---

## 4. Non-Negotiable Kill Criteria & Guardrails

1. **Zero Seen-Word Shortcut**: Never evaluate local CV on queries whose target last word appears in the support set. It inflates CV artificially and disconnects CV from LB.
2. **Never Waste Slot 2**: On `Accuracy@2`, setting `pred_2 = pred_1` throws away free accuracy whenever the model has non-zero uncertainty. Always emit calibrated distinct top-2 candidates unless posterior confidence exceeds `0.999`.
3. **Never Overfit TTT**: Validate TTT learning rate, step count, and regularization strictly on held-out `T_val` tasks before running on `test.csv`. If TTT regresses on standard tasks, gate TTT selectively by model entropy or leave-one-out support NLL.
4. **Separate `T` vs `TR` Tuning**: `T` tasks have `6` supports (~700 chars); `TR` tasks have `13` supports (~1,200 chars). Verify every model handles `2,048`-char contexts cleanly so `TR` supports are never truncated.

---

## 5. Key Files & Navigation

- Operating rules & contracts: [AGENTS.md](./AGENTS.md)
- Competition specification & data schema: [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md)
- Technical modeling strategy playbook: [docs/STRATEGY_PLAYBOOK.md](./docs/STRATEGY_PLAYBOOK.md)
- Validation & error analysis protocol: [docs/VALIDATION_AND_ERROR_ANALYSIS.md](./docs/VALIDATION_AND_ERROR_ANALYSIS.md)
- Compute, model registry & pipeline architecture: [docs/COMPUTE_AND_PIPELINE.md](./docs/COMPUTE_AND_PIPELINE.md)
- Experiment ledger & provenance log: [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md)
- Specialist agent blueprints: [.agents/agents/](./.agents/agents/)
- Workspace skills: [.agents/skills/](./.agents/skills/)
