---
name: submission-verifier
description: >-
  Strict pre-upload submission gatekeeper for Task-3 Datavidia 11.0
  (Accuracy@2). Validates exact row_id alignment, lowercase [a-z]+ format,
  zero nulls/duplicates, distinct top-2 rate, and symbolic invariant compliance.
---

# Submission Verification Gatekeeper: Task-3 Datavidia 11.0

Run `.agents/skills/submission-verifier/scripts/verify_submission.py` before EVERY Kaggle upload:

```bash
python .agents/skills/submission-verifier/scripts/verify_submission.py \
  --sub submissions/sub_<exp_id>.csv \
  --sample Data/sample_submission.csv \
  --invariants cache/features/test_invariants.parquet \
  --test Data/test.csv \
  --prev submissions/sub_<prev_best>.csv
```

## Hard Blocking Checks (Non-Zero Exit Code = NO-GO)

1. Exact CSV header: `row_id,pred_1,pred_2`.
2. Exact row count: `4,700` rows matching `Data/sample_submission.csv` `row_id` set with zero missing, extra, or duplicate `row_id`s.
3. Zero empty strings, zero NaNs, zero internal whitespace, strictly lowercase ASCII `[a-z]+` in both `pred_1` and `pred_2`.

## Diagnostic Sanity Warnings (Inspect Before Uploading)

- Distinct top-2 rate (`pred_1 != pred_2`): flag if `< 80%` (duplicating `pred_1` wastes Accuracy@2 slot 2).
- Identity-copy collapse (`pred_1 == last_input_word`): flag if unexpectedly high.
- Symbolic invariant compliance (when `--invariants` and `--test` are supplied): check violation rate on `same_len`, `const_diff_+2`, `all_palindrome` (`T10081`, `T35135`, `T35416`), and `const_last_char` tasks.
- Diff report vs `--prev` best submission (`pred_1` and `{pred_1, pred_2}` set change rates split by `T` vs `TR`).
