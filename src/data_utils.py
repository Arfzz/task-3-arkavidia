"""Data loading, dynamic episode sampling, candidate aggregation, and Accuracy@2 metrics."""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import LB_WEIGHT_T, LB_WEIGHT_TR, PREDS_DIR, SUBMISSIONS_DIR

VALID_WORD_RE = re.compile(r"^[a-z]+$")


def clean_candidate_word(text: str) -> str:
    """Extract a clean lowercase [a-z]+ final word from decoded text."""
    s = text.strip().lower()
    if not s:
        return ""
    last_tok = s.split()[-1]
    cleaned = re.sub(r"[^a-z]", "", last_tok)
    return cleaned


def load_task_tables(data_dir: Path) -> tuple[dict[str, list[tuple[str, str, str]]], pd.DataFrame, pd.DataFrame]:
    """Load train tasks grouped by task_id (sorted by row_id) plus test support/query frames."""
    tr = pd.read_csv(data_dir / "train.csv")
    te = pd.read_csv(data_dir / "test.csv")
    tr = tr.sort_values(["task_id", "row_id"]).reset_index(drop=True)

    train_tasks: dict[str, list[tuple[str, str, str]]] = {}
    tids = tr["task_id"].to_numpy()
    rids = tr["row_id"].to_numpy()
    inps = tr["input"].to_numpy()
    outs = tr["output"].to_numpy()
    n = len(tr)
    start = 0
    while start < n:
        end = start + 1
        tid = tids[start]
        while end < n and tids[end] == tid:
            end += 1
        train_tasks[tid] = [(rids[i], inps[i], outs[i]) for i in range(start, end)]
        start = end

    te_support = te[te["role"] == "support"].copy().reset_index(drop=True)
    te_query = te[te["role"] == "query"].copy().reset_index(drop=True)
    return train_tasks, te_support, te_query


def build_test_episode_lookup(
    train_tasks: dict[str, list[tuple[str, str, str]]],
    te_support: pd.DataFrame,
) -> dict[str, list[tuple[str, str]]]:
    """Return support (input, output) pairs for all 1,000 test tasks (6 for T, 13 for TR)."""
    supports: dict[str, list[tuple[str, str]]] = {}
    for tid, g in te_support.sort_values(["task_id", "row_id"]).groupby("task_id"):
        supports[str(tid)] = list(zip(g["input"].tolist(), g["output"].tolist()))
    for tid, rows in train_tasks.items():
        if tid not in supports:
            supports[tid] = [(inp, out) for _, inp, out in rows]
    return supports


def sample_training_episode(
    task_rows: list[tuple[str, str, str]],
    rng: random.Random,
    mode: str = "last_word",
    t_regime_prob: float = 0.72,
    len1_boost_prob: float = 0.22,
) -> tuple[list[tuple[str, str]], str, str]:
    """Build one randomized (supports, query_input, target_text) episode enforcing unseen last word.

    Rows 0..7 are long support sentences and rows 8..12 are short query sentences whose last words
    never appear in rows 0..7. Mixing K=6 with K=5..12 prepares the model for both T and TR tasks.
    """
    n_rows = len(task_rows)
    if rng.random() < t_regime_prob:
        k_sup = 6
        sup_indices = rng.sample(range(min(8, n_rows)), k=min(k_sup, n_rows - 1))
        rem_indices = [i for i in range(n_rows) if i not in sup_indices]
    else:
        k_sup = rng.choice([5, 7, 8, 10, 11, 12])
        k_sup = min(k_sup, n_rows - 1)
        all_idx = list(range(n_rows))
        rng.shuffle(all_idx)
        sup_indices = all_idx[:k_sup]
        rem_indices = all_idx[k_sup:]

    rng.shuffle(sup_indices)
    supports = [(task_rows[i][1], task_rows[i][2]) for i in sup_indices]
    support_words = {w for s_in, _ in supports for w in s_in.split()}

    # Collect unseen-last-word prefix candidates from held-out rows to match test invariants.
    unseen_len1: list[tuple[str, str, str]] = []
    unseen_multi: list[tuple[str, str, str]] = []
    fallback: list[tuple[str, str, str]] = []

    for idx in rem_indices:
        in_words = task_rows[idx][1].split()
        out_words = task_rows[idx][2].split()
        for end_pos in range(1, len(in_words) + 1):
            last_w = in_words[end_pos - 1]
            q_in = " ".join(in_words[:end_pos])
            tgt = out_words[end_pos - 1] if mode == "last_word" else " ".join(out_words[:end_pos])
            item = (q_in, tgt, last_w)
            fallback.append(item)
            if last_w not in support_words:
                if end_pos == 1:
                    unseen_len1.append(item)
                else:
                    unseen_multi.append(item)

    if unseen_len1 and (rng.random() < len1_boost_prob or not unseen_multi):
        q_in, tgt, _ = rng.choice(unseen_len1)
    elif unseen_multi:
        q_in, tgt, _ = rng.choice(unseen_multi)
    else:
        q_in, tgt, _ = rng.choice(fallback)
    return supports, q_in, tgt


def aggregate_candidates_logsumexp(
    candidates: list[tuple[str, float]],
    fallback_word: str,
    top_k: int = 8,
) -> list[tuple[str, float]]:
    """Deduplicate decoded words by logsumexp probability aggregation and guarantee >= 2 distinct words."""
    buckets: dict[str, list[float]] = defaultdict(list)
    for raw_w, lp in candidates:
        w = clean_candidate_word(raw_w)
        if not w or not math.isfinite(lp):
            continue
        buckets[w].append(min(float(lp), 0.0))

    merged: list[tuple[str, float]] = []
    for w, lps in buckets.items():
        m = max(lps)
        lse = m + math.log(sum(math.exp(x - m) for x in lps))
        merged.append((w, min(lse, 0.0)))

    merged.sort(key=lambda x: x[1], reverse=True)
    merged = merged[:top_k]

    # Guarantee at least two valid lowercase candidates so Accuracy@2 slot 2 is never empty or duplicate.
    fb = clean_candidate_word(fallback_word) or "a"
    seen = {w for w, _ in merged}
    if not merged:
        merged.append((fb, -20.0))
        seen.add(fb)
    if len(merged) < 2:
        alt = fb if fb not in seen else (fb[:-1] + ("a" if fb[-1] != "a" else "e"))
        if alt in seen:
            alt = fb + "a"
        merged.append((alt, merged[-1][1] - 5.0))
    return merged


def evaluate_candidates(
    cand_df: pd.DataFrame,
    truth_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Acc@1, Acc@2, Acc@5, Acc@Union, and stratified query-length slices."""
    truth = truth_df[["row_id", "task_id", "split_type", "n_words", "target_word"]].copy()
    grouped: dict[str, list[str]] = defaultdict(list)
    ordered = cand_df.sort_values(["row_id", "rank"])
    for rid, cand in zip(ordered["row_id"].to_numpy(), ordered["candidate"].to_numpy()):
        grouped[str(rid)].append(str(cand))

    hit1, hit2, hit5, hit_any = [], [], [], []
    for rid, tgt in zip(truth["row_id"].to_numpy(), truth["target_word"].to_numpy()):
        cands = grouped.get(str(rid), [])
        hit1.append(1.0 if len(cands) >= 1 and cands[0] == tgt else 0.0)
        hit2.append(1.0 if tgt in cands[:2] else 0.0)
        hit5.append(1.0 if tgt in cands[:5] else 0.0)
        hit_any.append(1.0 if tgt in cands else 0.0)

    truth["hit1"] = hit1
    truth["hit2"] = hit2
    truth["hit5"] = hit5
    truth["hit_any"] = hit_any

    metrics: dict[str, Any] = {
        "n_queries": int(len(truth)),
        "acc1": float(np.mean(hit1)) if hit1 else 0.0,
        "acc2": float(np.mean(hit2)) if hit2 else 0.0,
        "acc5": float(np.mean(hit5)) if hit5 else 0.0,
        "acc_union": float(np.mean(hit_any)) if hit_any else 0.0,
    }

    for st in ("T", "TR"):
        sub = truth[truth["split_type"] == st]
        if len(sub) > 0:
            metrics[f"{st.lower()}_n"] = int(len(sub))
            metrics[f"{st.lower()}_acc1"] = float(sub["hit1"].mean())
            metrics[f"{st.lower()}_acc2"] = float(sub["hit2"].mean())
            metrics[f"{st.lower()}_acc5"] = float(sub["hit5"].mean())

    if "t_acc2" in metrics and "tr_acc2" in metrics:
        metrics["lb_proxy_acc2"] = float(
            LB_WEIGHT_T * metrics["t_acc2"] + LB_WEIGHT_TR * metrics["tr_acc2"]
        )
    elif "t_acc2" in metrics:
        metrics["lb_proxy_acc2"] = float(metrics["t_acc2"])

    len1 = truth[truth["n_words"] == 1]
    len23 = truth[truth["n_words"].isin([2, 3])]
    len4p = truth[truth["n_words"] >= 4]
    if len(len1) > 0:
        metrics["len1_acc2"] = float(len1["hit2"].mean())
    if len(len23) > 0:
        metrics["len23_acc2"] = float(len23["hit2"].mean())
    if len(len4p) > 0:
        metrics["len4p_acc2"] = float(len4p["hit2"].mean())
    return metrics


def save_experiment_outputs(
    exp_id: str,
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    meta: dict[str, Any],
    sample_sub_path: Path | None = None,
    emit_submission: bool = True,
) -> Path | None:
    """Persist standardized candidate Parquets, meta.json, and optional submission CSV."""
    out_dir = PREDS_DIR / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_dir / "oof_candidates.parquet", index=False)
    test_df.to_parquet(out_dir / "test_candidates.parquet", index=False)
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if not emit_submission or sample_sub_path is None:
        return None

    sub_df = candidates_to_submission(test_df, sample_sub_path)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sub_path = SUBMISSIONS_DIR / f"sub_{exp_id}.csv"
    sub_df.to_csv(sub_path, index=False)
    return sub_path


def candidates_to_submission(test_cand_df: pd.DataFrame, sample_sub_path: Path) -> pd.DataFrame:
    """Convert ranked test_candidates.parquet into exact sample_submission row_id order."""
    sample = pd.read_csv(sample_sub_path)
    ordered = test_cand_df.sort_values(["row_id", "rank"])
    top2: dict[str, tuple[str, str]] = {}
    for rid, g in ordered.groupby("row_id", sort=False):
        cands = [clean_candidate_word(c) for c in g["candidate"].tolist()]
        cands = [c for c in cands if c]
        uniq: list[str] = []
        for c in cands:
            if c not in uniq:
                uniq.append(c)
            if len(uniq) == 2:
                break
        if len(uniq) >= 2:
            top2[str(rid)] = (uniq[0], uniq[1])
        elif len(uniq) == 1:
            top2[str(rid)] = (uniq[0], uniq[0])

    pred1, pred2 = [], []
    for rid, fb in zip(sample["row_id"].tolist(), sample["pred_1"].tolist()):
        p1, p2 = top2.get(str(rid), (clean_candidate_word(str(fb)) or "a", clean_candidate_word(str(fb)) or "a"))
        pred1.append(p1)
        pred2.append(p2)
    return pd.DataFrame({"row_id": sample["row_id"], "pred_1": pred1, "pred_2": pred2})
