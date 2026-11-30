---
name: acc2-ensembler
description: >-
  Cross-model candidate pooling, exact teacher-forced rescoring, symbolic
  invariant reranking, temperature calibration, and Bayes-optimal distinct
  top-2 selection for Task-3 Datavidia 11.0 (Accuracy@2).
---

# Accuracy@2 Ensembling & Symbolic Reranking (`src/07_ensemble_acc2.py`)

## 1. Exact Union Candidate Pooling & Calibration

1. Load `oof_candidates.parquet` and `test_candidates.parquet` from all diverse model families (`encdec_last`, `encdec_cot`, `decoder_rope`, `byt5_small`, TTT variants).
2. Build the per-query union candidate pool `C_i = union_m TopK_m(i)`.
3. **Preferred (highest accuracy)**: Run batched teacher-forced rescoring so every model supplies exact `log_prob_m(y)` for every `y in C_i` (zero missing values). **Fallback** when rescoring is not yet run: impute missing candidate log-probs with `min_log_prob_m(i) - delta_m` where `delta_m` is tuned on OOF CV.
4. Fit per-model temperature `T_m` and blend weights `w_m` (with optional separate calibration for `T` vs `TR`) via nested task-grouped OOF CV maximizing exact `Accuracy@2`.

## 2. Symbolic Invariant Reranking Features

Join each candidate `y in C_i` with its machine's support-verified invariants (`cache/features/{train,test}_invariants.parquet`) and compute compliance features:
- `violates_same_len`, `violates_const_diff`, `violates_palindrome`, `violates_pal_2l_m1`
- `violates_vowels_fixed`, `violates_cons_fixed`, `violates_const_last_char`, `violates_vowel_const_suffix`
- `out_of_len_ratio_bounds`, `unseen_output_char_count`

Apply either calibrated log-odds penalties or a shallow regularized Optuna LightGBM candidate reranker validated strictly on nested task-grouped OOF CV.

## 3. Bayes-Optimal Distinct Top-2 Selection

For every query `i`, sort candidates `y in C_i` by final calibrated posterior `P_ens(y)` descending:
- `pred_1 = y_(1)`
- `pred_2 = y_(2)` (strictly distinct from `pred_1` whenever `|C_i| >= 2`; never empty, strictly lowercase `[a-z]+`).
- Log `Acc@1`, `Acc@2`, `Acc@Union` (oracle ceiling), pairwise disagreement across families, and invariant compliance rate.
