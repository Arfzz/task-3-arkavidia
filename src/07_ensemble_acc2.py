#!/usr/bin/env python3
"""Cross-model candidate pooling, calibration, symbolic reranking, and Bayes-optimal Accuracy@2 ensembling."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from src.config import (
    DEFAULT_DATA_DIR,
    FEATURES_DIR,
    PREDS_DIR,
    SEED,
    SPLITS_DIR,
    VOWELS,
    ensure_dirs,
    seed_everything,
)
from src.data_utils import (
    clean_candidate_word,
    evaluate_candidates,
    save_experiment_outputs,
)


def compute_symbolic_flags(
    cand: str,
    raw_last_word: str,
    inv: dict[str, Any] | None,
) -> dict[str, float]:
    """Compute candidate compliance against support-verified per-machine symbolic invariants."""
    if inv is None or not cand:
        return {
            "viol_same_len": 0.0,
            "viol_const_diff": 0.0,
            "viol_palindrome": 0.0,
            "viol_pal_2l_m1": 0.0,
            "viol_vowels_fixed": 0.0,
            "viol_cons_fixed": 0.0,
            "viol_last_char": 0.0,
            "viol_vowel_suffix": 0.0,
            "viol_ratio_bounds": 0.0,
            "unseen_char_frac": 0.0,
        }

    lw = len(raw_last_word)
    lc = len(cand)
    viol_same_len = float(bool(inv["exact_same_len"]) and lc != lw)
    cd = int(inv["exact_const_diff"])
    viol_const_diff = float(cd != -999 and cd != 0 and (lc - lw) != cd)
    viol_palindrome = float(bool(inv["exact_palindrome"]) and cand != cand[::-1])
    viol_pal_2l_m1 = float(bool(inv["exact_pal_2l_m1"]) and (cand != cand[::-1] or lc != 2 * lw - 1))

    viol_vowels_fixed = 0.0
    if bool(inv["exact_vowels_fixed"]):
        viol_vowels_fixed = float(
            lc != lw or any(c != oc for c, oc in zip(raw_last_word, cand) if c in VOWELS)
        )
    viol_cons_fixed = 0.0
    if bool(inv["exact_cons_fixed"]):
        viol_cons_fixed = float(
            lc != lw or any(c != oc for c, oc in zip(raw_last_word, cand) if c not in VOWELS)
        )

    last_c = str(inv.get("exact_last_char", ""))
    viol_last_char = float(bool(last_c) and cand[-1] != last_c)

    viol_vowel_suffix = 0.0
    if bool(inv["exact_vowel_const_suffix"]):
        wv = [c for c in raw_last_word if c in VOWELS]
        expected_v = wv[-1] if wv else ""
        viol_vowel_suffix = float(lc < 2 or cand[-1] != last_c or (expected_v and cand[-2] != expected_v))

    ratio = lc / max(lw, 1)
    min_r = float(inv["min_len_ratio"])
    max_r = float(inv["max_len_ratio"])
    viol_ratio_bounds = float(ratio < min_r - 0.35 or ratio > max_r + 0.35)

    charset = set(str(inv.get("out_charset", "")))
    unseen_char_frac = sum(1 for ch in cand if charset and ch not in charset) / max(lc, 1)

    return {
        "viol_same_len": viol_same_len,
        "viol_const_diff": viol_const_diff,
        "viol_palindrome": viol_palindrome,
        "viol_pal_2l_m1": viol_pal_2l_m1,
        "viol_vowels_fixed": viol_vowels_fixed,
        "viol_cons_fixed": viol_cons_fixed,
        "viol_last_char": viol_last_char,
        "viol_vowel_suffix": viol_vowel_suffix,
        "viol_ratio_bounds": viol_ratio_bounds,
        "unseen_char_frac": float(unseen_char_frac),
    }


def build_union_pool(
    exp_dfs: dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
    inv_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Merge top-K candidate tables across experiments into one wide candidate-level DataFrame."""
    exp_names = list(exp_dfs.keys())
    # Map (row_id, candidate) -> per-experiment log_prob and per-query min log_prob.
    score_maps: dict[str, dict[tuple[str, str], float]] = {}
    min_lp_maps: dict[str, dict[str, float]] = {}
    pool: dict[str, set[str]] = {str(rid): set() for rid in meta_df["row_id"].tolist()}

    for name, df in exp_dfs.items():
        sm: dict[tuple[str, str], float] = {}
        mm: dict[str, float] = {}
        for r in df.itertuples(index=False):
            rid = str(r.row_id)
            cand = clean_candidate_word(str(r.candidate))
            if not cand or rid not in pool:
                continue
            lp = min(float(r.log_prob), 0.0)
            key = (rid, cand)
            if key not in sm or lp > sm[key]:
                sm[key] = lp
            if rid not in mm or lp < mm[rid]:
                mm[rid] = lp
            pool[rid].add(cand)
        score_maps[name] = sm
        min_lp_maps[name] = mm

    rows = []
    for r in meta_df.itertuples(index=False):
        rid = str(r.row_id)
        tid = str(r.task_id)
        raw_last = str(r.raw_last_word)
        cands = sorted(pool.get(rid, set()))
        if not cands:
            cands = [clean_candidate_word(raw_last) or "a"]
        inv = inv_map.get(tid)
        for cand in cands:
            rec: dict[str, Any] = {
                "row_id": rid,
                "task_id": tid,
                "split_type": str(r.split_type),
                "candidate": cand,
            }
            if hasattr(r, "target_word"):
                rec["is_target"] = int(cand == str(r.target_word))
            for name in exp_names:
                lp = score_maps[name].get((rid, cand), np.nan)
                rec[f"lp_{name}"] = lp
                rec[f"present_{name}"] = 0.0 if np.isnan(lp) else 1.0
                rec[f"floor_{name}"] = min_lp_maps[name].get(rid, -20.0)
            rec.update(compute_symbolic_flags(cand, raw_last, inv))
            rows.append(rec)
    return pd.DataFrame(rows)


def score_pool(
    pool_df: pd.DataFrame,
    exp_names: list[str],
    weights: np.ndarray,
    temps: np.ndarray,
    missing_penalty: float,
    sym_penalty: float,
) -> np.ndarray:
    """Compute calibrated linear-probability mixture minus symbolic violation penalty per candidate row."""
    n = len(pool_df)
    probs_mix = np.zeros(n, dtype=np.float64)
    row_codes, _ = pd.factorize(pool_df["row_id"], sort=False)
    n_groups = int(row_codes.max()) + 1

    norm_w = np.maximum(weights, 0.0)
    norm_w = norm_w / max(norm_w.sum(), 1e-12)

    for m_idx, name in enumerate(exp_names):
        lp = pool_df[f"lp_{name}"].to_numpy(dtype=np.float64)
        fl = pool_df[f"floor_{name}"].to_numpy(dtype=np.float64)
        filled = np.where(np.isnan(lp), fl - abs(missing_penalty), lp)
        scaled = filled / max(float(temps[m_idx]), 0.1)

        # Group-wise stable softmax over the query's candidate pool.
        g_max = np.full(n_groups, -1e18, dtype=np.float64)
        np.maximum.at(g_max, row_codes, scaled)
        ex = np.exp(np.clip(scaled - g_max[row_codes], -60.0, 0.0))
        g_sum = np.zeros(n_groups, dtype=np.float64)
        np.add.at(g_sum, row_codes, ex)
        probs_mix += norm_w[m_idx] * (ex / np.maximum(g_sum[row_codes], 1e-12))

    hard_viols = (
        pool_df["viol_same_len"].to_numpy()
        + pool_df["viol_const_diff"].to_numpy()
        + pool_df["viol_palindrome"].to_numpy()
        + pool_df["viol_pal_2l_m1"].to_numpy()
        + pool_df["viol_vowels_fixed"].to_numpy()
        + pool_df["viol_cons_fixed"].to_numpy()
        + pool_df["viol_last_char"].to_numpy()
        + pool_df["viol_vowel_suffix"].to_numpy()
    )
    log_mix = np.log(np.clip(probs_mix, 1e-12, 1.0))
    return log_mix - abs(sym_penalty) * hard_viols


def fit_ensemble_params(
    oof_pool: pd.DataFrame,
    exp_names: list[str],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit blend weights, temperatures, missing-candidate floor, and symbolic penalty on OOF NLL."""
    m = len(exp_names)
    row_codes, _ = pd.factorize(oof_pool["row_id"], sort=False)
    n_groups = int(row_codes.max()) + 1
    is_target = oof_pool["is_target"].to_numpy(dtype=np.float64)

    def objective(theta: np.ndarray) -> float:
        w = np.exp(np.clip(theta[:m], -5.0, 5.0))
        t = np.exp(np.clip(theta[m : 2 * m], -1.5, 2.0))
        miss_p = float(np.exp(np.clip(theta[2 * m], -2.0, 3.0)))
        sym_p = float(np.exp(np.clip(theta[2 * m + 1], -4.0, 3.0)))
        scores = score_pool(oof_pool, exp_names, w, t, miss_p, sym_p)
        g_max = np.full(n_groups, -1e18, dtype=np.float64)
        np.maximum.at(g_max, row_codes, scores)
        ex = np.exp(np.clip(scores - g_max[row_codes], -60.0, 0.0))
        g_sum = np.zeros(n_groups, dtype=np.float64)
        np.add.at(g_sum, row_codes, ex)
        log_p = scores - g_max[row_codes] - np.log(np.maximum(g_sum[row_codes], 1e-12))
        nll = -float((log_p * is_target).sum()) / max(float(is_target.sum()), 1.0)
        # Light L2 regularization toward equal weights and unit temperatures prevents OOF overfitting.
        reg = 1e-3 * float(np.sum(theta[: 2 * m] ** 2))
        return nll + reg

    init = np.zeros(2 * m + 2, dtype=np.float64)
    init[2 * m] = math.log(4.0)
    init[2 * m + 1] = math.log(0.5)
    res = minimize(objective, init, method="Nelder-Mead", options={"maxiter": 1500})
    th = res.x
    w = np.exp(np.clip(th[:m], -5.0, 5.0))
    w = w / w.sum()
    t = np.exp(np.clip(th[m : 2 * m], -1.5, 2.0))
    miss_p = float(np.exp(np.clip(th[2 * m], -2.0, 3.0)))
    sym_p = float(np.exp(np.clip(th[2 * m + 1], -4.0, 3.0)))
    return w, t, miss_p, sym_p


def rank_pool_to_candidates(pool_df: pd.DataFrame, scores: np.ndarray, top_k: int = 8) -> pd.DataFrame:
    df = pool_df[["row_id", "task_id", "split_type", "candidate"]].copy()
    df["log_prob"] = scores
    df = df.sort_values(["row_id", "log_prob"], ascending=[True, False])
    df["rank"] = df.groupby("row_id").cumcount() + 1
    df = df[df["rank"] <= top_k].reset_index(drop=True)
    return df[["row_id", "task_id", "split_type", "rank", "candidate", "log_prob"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool, calibrate, rerank, and ensemble candidates for Accuracy@2.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--exps", nargs="+", required=True, help="Experiment IDs under cache/preds/.")
    parser.add_argument("--out-exp-id", type=str, default="exp07_ensemble_acc2")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()

    val_t_df = pd.read_parquet(SPLITS_DIR / "val_t_fold0.parquet")
    val_t_dev = val_t_df[val_t_df["is_dev"]].copy().reset_index(drop=True)
    val_tr_df = pd.read_parquet(SPLITS_DIR / "val_tr_eval.parquet")
    truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)

    te = pd.read_csv(args.data_dir / "test.csv")
    te_q = te[te["role"] == "query"].copy().reset_index(drop=True)
    te_q["split_type"] = np.where(te_q["task_id"].str.startswith("TR"), "TR", "T")
    te_q["raw_last_word"] = te_q["input"].str.split().str[-1]

    train_inv_df = pd.read_parquet(FEATURES_DIR / "train_invariants.parquet")
    test_inv_df = pd.read_parquet(FEATURES_DIR / "test_invariants.parquet")
    train_inv_map = {str(r["task_id"]): r for r in train_inv_df.to_dict(orient="records")}
    test_inv_map = {str(r["task_id"]): r for r in test_inv_df.to_dict(orient="records")}

    oof_dfs: dict[str, pd.DataFrame] = {}
    test_dfs: dict[str, pd.DataFrame] = {}
    print("=== Single-Model OOF Benchmark ===")
    for exp in args.exps:
        oof_p = PREDS_DIR / exp / "oof_candidates.parquet"
        test_p = PREDS_DIR / exp / "test_candidates.parquet"
        oof_dfs[exp] = pd.read_parquet(oof_p)
        test_dfs[exp] = pd.read_parquet(test_p)
        m = evaluate_candidates(oof_dfs[exp], truth_df)
        print(
            f"  {exp:<28s}: Acc@1={m['acc1']:.4f} | Acc@2={m['acc2']:.4f} | "
            f"Acc@5={m['acc5']:.4f} | LB_proxy={m.get('lb_proxy_acc2', m['acc2']):.4f}"
        )

    exp_names = list(args.exps)
    oof_pool = build_union_pool(oof_dfs, truth_df, train_inv_map)
    test_pool = build_union_pool(test_dfs, te_q, test_inv_map)

    # Evaluate ensemble honestly using 5-fold task-grouped nested OOF CV.
    gkf = GroupKFold(n_splits=5)
    nested_scores = np.zeros(len(oof_pool), dtype=np.float64)
    fold_params = []
    for tr_idx, va_idx in gkf.split(oof_pool, groups=oof_pool["task_id"]):
        w, t, miss_p, sym_p = fit_ensemble_params(oof_pool.iloc[tr_idx], exp_names)
        nested_scores[va_idx] = score_pool(oof_pool.iloc[va_idx], exp_names, w, t, miss_p, sym_p)
        fold_params.append((w, t, miss_p, sym_p))

    oof_ens_cands = rank_pool_to_candidates(oof_pool, nested_scores, top_k=args.top_k)
    ens_metrics = evaluate_candidates(oof_ens_cands, truth_df)

    # Fit final calibration parameters on the full OOF pool for test inference.
    final_w, final_t, final_miss, final_sym = fit_ensemble_params(oof_pool, exp_names)
    test_scores = score_pool(test_pool, exp_names, final_w, final_t, final_miss, final_sym)
    test_ens_cands = rank_pool_to_candidates(test_pool, test_scores, top_k=args.top_k)

    # Compute union oracle recall across all candidate strings before truncation.
    oracle_df = oof_pool.groupby("row_id")["is_target"].max()
    ens_metrics["union_oracle_recall"] = float(oracle_df.mean())

    meta = {
        "exp_id": args.out_exp_id,
        "model_family": "acc2_ensemble",
        "source_exps": exp_names,
        "weights": {k: float(v) for k, v in zip(exp_names, final_w)},
        "temperatures": {k: float(v) for k, v in zip(exp_names, final_t)},
        "missing_penalty": final_miss,
        "symbolic_penalty": final_sym,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": ens_metrics,
    }
    sub_path = save_experiment_outputs(
        exp_id=args.out_exp_id,
        oof_df=oof_ens_cands,
        test_df=test_ens_cands,
        meta=meta,
        sample_sub_path=args.data_dir / "sample_submission.csv",
        emit_submission=True,
    )
    print("\n=== Nested OOF Ensemble Results ===")
    for k, v in ens_metrics.items():
        print(f"  {k:<24s}: {v:.4f}" if isinstance(v, float) else f"  {k:<24s}: {v}")
    print(f"Weights: {meta['weights']} | Temps: {meta['temperatures']} | sym_penalty={final_sym:.3f}")
    print(f"Saved ensemble submission: {sub_path}")


if __name__ == "__main__":
    main()
