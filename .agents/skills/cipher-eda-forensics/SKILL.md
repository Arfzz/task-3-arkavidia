---
name: cipher-eda-forensics
description: >-
  Forensic audit, canonical 5-fold task_id split generation, hidden-state
  probing, and per-machine symbolic invariant extraction for Task-3 Datavidia
  11.0. Use when auditing train/test data, building splits, or profiling rules.
---

# Cipher EDA Forensics & Symbolic Invariant Profiling

## 1. Canonical Audit & Split Lock (`src/00_eda_audit.py`)

Run `python src/00_eda_audit.py --data-dir Data` first in every fresh workspace to produce:
- `cache/splits/task_folds.parquet`: 5-fold stratified split across all `30,600` unique `task_id`s (`SEED = 42`), stratified by structural family (`var_len_expand_only`, `same_len`, `const_diff`, `var_len_shrink_or_mixed`, `has_palindrome_words`).
- `cache/splits/val_t_fold0.parquet`: Exact `T`-regime validation queries (`Fold 0` unseen tasks: supports `_00.._05`, queries `_08.._12`, verified `100%` unseen target last word).
- `cache/splits/val_tr_eval.parquet`: Exact `TR`-regime validation queries (seen machines conditioned on rows `_00.._09`, evaluating strictly unseen-last-word queries from `_10.._12`).

## 2. Support-Verified Symbolic Invariants (`src/02_symbolic_invariants.py`)

For every machine (`30,600` train + `1,000` test), inspect ALL support `(input_word, output_word)` pairs (`~45` for `T`, `~95` for `TR`) and record deterministic invariants:
- `same_len` (`all(len(o) == len(w))`)
- `const_len_diff` (`d` if `len(o) - len(w) == d` for every support word, else `-999`)
- `all_palindrome` (`all(o == o[::-1])`) and `all_pal_2l_m1` (`all(len(o) == 2*len(w) - 1)`)
- `all_vowels_fixed` / `all_cons_fixed` (for `same_len` tasks)
- `const_last_char` (constant trailing character across all support outputs, e.g., `'n'`)
- `last_vowel_plus_const_suffix` (every output ends with `<last_vowel_of_w> + c`, as in `T10164` and `TR00006`)
- `min_len_ratio`, `max_len_ratio`, `mean_len_ratio`, `out_charset`

Use these features downstream BOTH in `src/07_ensemble_acc2.py` (candidate reranking) AND in `verify_submission.py` (sanity checks on hard invariants).
