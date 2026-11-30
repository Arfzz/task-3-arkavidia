# Validation & Error Analysis Protocol: Task-3 Datavidia 11.0

Because `Data/train.csv` mirrors the exact support/query construction of `Data/test.csv`, we can build a **zero-leakage, high-fidelity local validation harness** that closely tracks the true Kaggle Leaderboard **Accuracy@2**.

---

## 1. Canonical 5-Fold `task_id` Split & Dual-Regime Evaluation

Generated once deterministically (`SEED = 42`) by `src/00_eda_audit.py` and saved to `cache/splits/`:

1. **`cache/splits/task_folds.parquet`**:
   - Stratified 5-Fold `GroupKFold` over all `30,600` unique `task_id`s in `Data/train.csv` (stratified by coarse structural family: `var_len_expand_only`, `same_len`, `const_diff`, `var_len_shrink_or_mixed`, `has_palindrome_words`).
   - Each fold holds out `6,120` unseen machines completely from training.
2. **Primary `T_val` Evaluation Manifest (`cache/splits/val_t_fold0.parquet` + full 5-fold OOF)**:
   - Mirrors the **850 unseen `T` test machines (90.43% of LB)** exactly:
     - Uses rows `_00.._05` (`6` long sentences, `5..8` words) as `support`.
     - Uses rows `_08.._12` (`5` sentences, `1..7` words, verified **100.00% unseen target last word** relative to `_00.._05`) as `query`.
   - Fast dev slice (`1,000` unseen Fold-0 tasks = `5,000` queries) for quick epoch checks; full Fold-0 (`6,120` tasks = `30,600` queries) and 5-fold OOF for final selection and ensembling.
3. **Secondary `TR_val` Evaluation Manifest (`cache/splits/val_tr_eval.parquet`)**:
   - Mirrors the **150 seen `TR` test machines (9.57% of LB)**:
     - Evaluates machines whose rows `_00.._09` (`10` sentences) are included in training (and in support context at inference), predicting unseen-last-word queries from `_10.._12` (strictly filtering out the `~4.6%` of rows whose last word happens to appear in `_08.._09` so 100.00% of `TR_val` queries maintain the unseen-last-word invariant!).
4. **Official LB-Proxy Metric**:
   $$\text{LB-Proxy Acc@2} = 0.9043 \times \text{Acc@2}(T_{\text{val}}) + 0.0957 \times \text{Acc@2}(TR_{\text{val}})$$

---

## 2. Diagnostic Metric Suite (Logged Every Experiment)

Never inspect only a single scalar. Log all of the following for every run:

1. **Top-K Exact Match Curve**:
   - `Acc@1` (top-1 exact match)
   - **`Acc@2` (Primary Competition Metric)**
   - `Acc@5` and `Acc@8` (beam recall ceiling: tells us immediately whether errors come from **search/generation failure** vs **ranking/calibration failure**!).
   - **`Gap(Acc@2 - Acc@1)`**: Healthy uncertainty calibration produces a strong `+0.05` to `+0.15` lift from slot 1 to slot 2; tiny gaps signal overconfident collapsed beam search.
2. **Character-Level Error Metrics**:
   - Exact length accuracy (`len(pred_1) == len(target)`), mean normalized edit distance (Levenshtein), and first-char / last-char exact match.
3. **Stratified Error Breakdown (Mandatory for Diagnostics)**:
   - **By Query Word Count**:
     - `n_words == 1` (initial state `s_0`, 22.23% of test: isolates pure rule induction without state tracking!)
     - `n_words in [2, 3]` (short state horizon, 27.96% of test)
     - `n_words in [4, 7]` (long state horizon, 49.81% of test: isolates state-tracking drift!)
   - **By Structural Machine Family**:
     - `same_len`, `const_diff_+2`, `var_len_expand_only`, `var_len_shrink_only`, `var_len_mixed`, and **Hard OOD Stress Slice** (`mean_len_ratio > 1.55` and `has_palindrome_words`).
4. **Ensemble Health Checks**:
   - Pairwise `pred_1` disagreement matrix across model families (confirm genuine diversity between `encdec_last`, `encdec_cot_full`, `decoder_only_rope`, and `byt5_meta`).
   - Union candidate pool oracle recall (`Acc@Union`: fraction of queries where ground truth exists somewhere in `C_i` across all models!).

---

## 3. Forensic Error Analysis Playbook

When diagnosing why an experiment plateaus, follow this decision tree:

| Observed Diagnostic Pattern | Root Cause | Targeted Fix |
| :--- | :--- | :--- |
| High `Acc@5` / `Acc@8` but lower `Acc@2` | Generation finds the answer, ranking/calibration misses it | Add temperature calibration, Support-Permutation TTA, cross-model exact teacher-forced rescoring, and Symbolic Invariant Reranking. |
| High `n_words == 1` accuracy, sharp drop on `n_words >= 4` | Model fails to track hidden left-to-right state across prefix words | Prioritize `encdec_cot_full` (explicit left-to-right state simulation) and `decoder_only_rope` (dense causal word-by-word loss). |
| Low `n_words == 1` accuracy | Weak rule induction from 6 supports | Increase encoder depth/width, extend training epochs with dynamic combinatorial sampling, add `ByT5`, and run Leave-One-Out TTT. |
| High error rate on `length_invariant` violations | Model drops/adds characters on fixed-length or `+2`-suffix machines | Verify beam length penalty (`alpha = 0.0` or calibrated), add symbolic invariant score features in `07_ensemble_acc2.py`. |
| Strong CV on `T_val` but poor `TR_val` | `max_src_len = 1,024` truncates `TR`'s 13 supports (`up to 1,683` chars!) | Expand context window to `2,048` (RoPE) and include `K = 10..12` supports during dynamic training sampling. |
| Errors concentrated on high-ratio / palindrome slice | Compositional OOD rule shift | Activate Leave-One-Out TTT (`src/06_ttt_adapt.py`) + pretrained `ByT5` + symbolic palindrome verification. |

---

## 4. Zero-Leakage Checklist

Before trusting any CV number or ensembling weight:
- [ ] Zero `task_id` overlap between train and `T_val` fold.
- [ ] `100.00%` of evaluated `T_val` and `TR_val` target last words are unseen in their support context.
- [ ] All temperature scales `T_m`, ensemble weights `w_m`, and reranker models are fit strictly via nested out-of-fold CV on validation tasks (never fit on test supports or leaked across folds).
- [ ] TTT hyperparameters (LR, steps, weight decay) are tuned exclusively on Fold-0 `T_val` support sentences without inspecting Fold-0 query ground truths during adaptation.
