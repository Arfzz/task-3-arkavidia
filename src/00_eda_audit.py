#!/usr/bin/env python3
"""Forensic EDA audit and canonical zero-leakage 5-fold task_id split builder."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import CACHE_DIR, DEFAULT_DATA_DIR, N_FOLDS, SEED, SPLITS_DIR, ensure_dirs, seed_everything


def classify_task_family(inputs: list[str], outputs: list[str]) -> tuple[str, int, float]:
    """Assign a coarse structural family tag from 6 support sentences for fold stratification."""
    diffs: set[int] = set()
    ratios: list[float] = []
    pal_count = 0
    all_pal = True
    has_gt = False
    has_lt = False
    for s_in, s_out in zip(inputs, outputs):
        for w, o in zip(s_in.split(), s_out.split()):
            d = len(o) - len(w)
            diffs.add(d)
            ratios.append(len(o) / max(len(w), 1))
            if d > 0:
                has_gt = True
            elif d < 0:
                has_lt = True
            if o != o[::-1]:
                all_pal = False
            if len(o) >= 5 and o == o[::-1]:
                pal_count += 1

    mean_ratio = float(np.mean(ratios)) if ratios else 1.0
    if all_pal:
        fam = "all_palindrome"
    elif pal_count >= 3:
        fam = "partial_palindrome"
    elif diffs == {0}:
        fam = "same_len"
    elif len(diffs) == 1:
        fam = f"const_diff_{next(iter(diffs)):+d}"
    elif has_gt and not has_lt:
        fam = "var_len_expand"
    elif has_lt and not has_gt:
        fam = "var_len_shrink"
    else:
        fam = "var_len_mixed"
    return fam, pal_count, mean_ratio


def main() -> None:
    parser = argparse.ArgumentParser(description="Run forensic audit and build canonical Task-3 CV splits.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dev-tasks", type=int, default=1000, help="Fast dev validation task count in Fold 0.")
    parser.add_argument("--tr-eval-tasks", type=int, default=600, help="Number of TR-regime validation tasks.")
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()

    tr = pd.read_csv(args.data_dir / "train.csv")
    te = pd.read_csv(args.data_dir / "test.csv")
    sub = pd.read_csv(args.data_dir / "sample_submission.csv")

    tr["row_num"] = tr["row_id"].str.split("_").str[-1].astype(int)
    tr = tr.sort_values(["task_id", "row_num"]).reset_index(drop=True)
    te_s = te[te["role"] == "support"].copy().reset_index(drop=True)
    te_q = te[te["role"] == "query"].copy().reset_index(drop=True)

    assert len(tr) == 397800 and tr["task_id"].nunique() == 30600, "Unexpected train.csv shape."
    assert len(te_q) == len(sub) == 4700, "Unexpected test query / sample_submission row count."
    assert (te_q["row_id"].to_numpy() == sub["row_id"].to_numpy()).all(), "test query and sample_sub order mismatch."

    # Classify every training task using only rows 0..5 so train and test_T families are directly comparable.
    task_records = []
    tr_s6 = tr[tr["row_num"] < 6]
    for tid, g in tr_s6.groupby("task_id", sort=True):
        fam, pal_cnt, mean_r = classify_task_family(g["input"].tolist(), g["output"].tolist())
        task_records.append(
            {
                "task_id": str(tid),
                "family": fam,
                "pal_words_s6": int(pal_cnt),
                "mean_len_ratio_s6": mean_r,
            }
        )
    task_df = pd.DataFrame(task_records)

    # Collapse rare family tags (< N_FOLDS) into the modal family for warning-free stratification.
    fam_counts = task_df["family"].value_counts()
    modal_fam = str(fam_counts.index[0])
    strat_labels = task_df["family"].where(task_df["family"].map(fam_counts) >= N_FOLDS, modal_fam)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    task_df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(task_df, strat_labels)):
        task_df.loc[val_idx, "fold"] = fold_idx

    # Mark a stratified dev subset inside Fold 0 for rapid GPU checkpoint validation.
    f0_df = task_df[task_df["fold"] == 0].copy()
    rng = np.random.default_rng(SEED)
    dev_tids = set(rng.choice(f0_df["task_id"].to_numpy(), size=min(args.dev_tasks, len(f0_df)), replace=False))
    task_df["is_dev_1000"] = task_df["task_id"].isin(dev_tids)
    task_df.to_parquet(SPLITS_DIR / "task_folds.parquet", index=False)

    # Build canonical Fold-0 T_val manifest (6 supports _00.._05 -> 5 queries _08.._12, 100% unseen last word).
    f0_set = set(f0_df["task_id"])
    f0_rows = tr[tr["task_id"].isin(f0_set)]
    t_val_records = []
    t_seen_violations = 0
    for tid, g in f0_rows.groupby("task_id", sort=True):
        sup_g = g[g["row_num"] < 6]
        qry_g = g[g["row_num"] >= 8]
        sup_words = {w for s in sup_g["input"] for w in s.split()}
        is_dev = tid in dev_tids
        for _, r in qry_g.iterrows():
            in_words = r["input"].split()
            out_words = r["output"].split()
            if in_words[-1] in sup_words:
                t_seen_violations += 1
            t_val_records.append(
                {
                    "row_id": str(r["row_id"]),
                    "task_id": str(tid),
                    "split_type": "T",
                    "is_dev": bool(is_dev),
                    "input": str(r["input"]),
                    "n_words": int(len(in_words)),
                    "raw_last_word": str(in_words[-1]),
                    "target_word": str(out_words[-1]),
                    "full_output": str(r["output"]),
                }
            )
    val_t_df = pd.DataFrame(t_val_records)
    assert t_seen_violations == 0, f"Found {t_seen_violations} seen-last-word violations in T_val."
    val_t_df.to_parquet(SPLITS_DIR / "val_t_fold0.parquet", index=False)

    # Build TR_val manifest from non-Fold-0 training tasks (supports _00.._09 -> unseen-last-word queries _10.._12).
    train_non_f0 = task_df[task_df["fold"] != 0]["task_id"].to_numpy()
    tr_eval_tids = set(rng.choice(train_non_f0, size=min(args.tr_eval_tasks, len(train_non_f0)), replace=False))
    tr_eval_rows = tr[tr["task_id"].isin(tr_eval_tids)]
    tr_val_records = []
    for tid, g in tr_eval_rows.groupby("task_id", sort=True):
        sup_g = g[g["row_num"] < 10]
        qry_g = g[g["row_num"] >= 10]
        sup_words = {w for s in sup_g["input"] for w in s.split()}
        for _, r in qry_g.iterrows():
            in_words = r["input"].split()
            out_words = r["output"].split()
            # Filter out the ~4.6% cases where row 10..12 shares a last word with rows 08..09.
            if in_words[-1] in sup_words:
                continue
            tr_val_records.append(
                {
                    "row_id": str(r["row_id"]),
                    "task_id": str(tid),
                    "split_type": "TR",
                    "is_dev": True,
                    "input": str(r["input"]),
                    "n_words": int(len(in_words)),
                    "raw_last_word": str(in_words[-1]),
                    "target_word": str(out_words[-1]),
                    "full_output": str(r["output"]),
                }
            )
    val_tr_df = pd.DataFrame(tr_val_records)
    val_tr_df.to_parquet(SPLITS_DIR / "val_tr_eval.parquet", index=False)

    # Compare train vs test_T structural family distribution.
    test_fams = Counter()
    for tid, g in te_s.groupby("task_id"):
        fam, _, _ = classify_task_family(g["input"].tolist(), g["output"].tolist())
        test_fams[fam] += 1
    train_fams = Counter(task_df["family"].tolist())

    summary = {
        "train_rows": int(len(tr)),
        "train_tasks": int(task_df.shape[0]),
        "test_support_rows": int(len(te_s)),
        "test_query_rows": int(len(te_q)),
        "test_t_queries": int((~te_q["task_id"].str.startswith("TR")).sum()),
        "test_tr_queries": int(te_q["task_id"].str.startswith("TR").sum()),
        "val_t_fold0_queries": int(len(val_t_df)),
        "val_t_dev_queries": int(val_t_df["is_dev"].sum()),
        "val_tr_eval_queries": int(len(val_tr_df)),
        "t_val_seen_last_word_violations": int(t_seen_violations),
        "train_family_counts": dict(train_fams),
        "test_t_family_counts": dict(test_fams),
    }
    with (CACHE_DIR / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Task-3 Forensic Audit & Split Lock Complete ===")
    print(f"Saved {SPLITS_DIR / 'task_folds.parquet'} ({len(task_df)} tasks, {N_FOLDS} folds)")
    print(f"Saved {SPLITS_DIR / 'val_t_fold0.parquet'} ({len(val_t_df)} queries, dev={int(val_t_df['is_dev'].sum())})")
    print(f"Saved {SPLITS_DIR / 'val_tr_eval.parquet'} ({len(val_tr_df)} strictly unseen-last-word TR queries)")
    print("\nStructural Family Comparison (Train 30,600 vs Test T 850):")
    for fam in sorted(set(train_fams) | set(test_fams), key=lambda k: -train_fams[k]):
        tr_c, te_c = train_fams[fam], test_fams[fam]
        print(f"  {fam:<22s}: train={tr_c:5d} ({100*tr_c/30600:5.2f}%) | test_T={te_c:4d} ({100*te_c/850:5.2f}%)")


if __name__ == "__main__":
    main()
