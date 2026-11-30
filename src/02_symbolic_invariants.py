#!/usr/bin/env python3
"""Per-machine symbolic invariant profiler and fast CPU baseline (exp01_symbolic_base)."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATA_DIR,
    FEATURES_DIR,
    SEED,
    SPLITS_DIR,
    VOWELS,
    ensure_dirs,
    seed_everything,
)
from src.data_utils import (
    aggregate_candidates_logsumexp,
    build_test_episode_lookup,
    evaluate_candidates,
    load_task_tables,
    save_experiment_outputs,
)


def extract_task_invariants(task_id: str, supports: list[tuple[str, str]]) -> dict[str, Any]:
    """Detect support-verified deterministic invariants for one cipher machine."""
    word_pairs: list[tuple[str, str]] = []
    for s_in, s_out in supports:
        word_pairs.extend(zip(s_in.split(), s_out.split()))

    diffs = [len(o) - len(w) for w, o in word_pairs]
    ratios = [len(o) / max(len(w), 1) for w, o in word_pairs]
    diff_set = set(diffs)

    exact_same_len = diff_set == {0}
    exact_const_diff = next(iter(diff_set)) if len(diff_set) == 1 else -999
    exact_palindrome = all(o == o[::-1] for _, o in word_pairs)
    exact_pal_2l_m1 = exact_palindrome and all(len(o) == 2 * len(w) - 1 for w, o in word_pairs)

    # Check exact vowel/consonant preservation on same-length tasks.
    exact_vowels_fixed = False
    exact_cons_fixed = False
    if exact_same_len:
        exact_vowels_fixed = all(
            all(c == oc for c, oc in zip(w, o) if c in VOWELS) for w, o in word_pairs
        )
        exact_cons_fixed = all(
            all(c == oc for c, oc in zip(w, o) if c not in VOWELS) for w, o in word_pairs
        )

    last_chars = {o[-1] for _, o in word_pairs if o}
    exact_last_char = next(iter(last_chars)) if len(last_chars) == 1 else ""

    # Detect <last_vowel_of_input> + constant_char suffix (observed in T10164 and TR00006).
    vowel_suffix_ok = bool(exact_last_char) and all(len(o) >= 2 for _, o in word_pairs)
    if vowel_suffix_ok:
        for w, o in word_pairs:
            w_vowels = [c for c in w if c in VOWELS]
            if not w_vowels or o[-2] != w_vowels[-1]:
                vowel_suffix_ok = False
                break

    # Detect simple reversal tendency on same-length outputs.
    rev_match_sum = 0
    fwd_match_sum = 0
    for w, o in word_pairs:
        if len(w) == len(o):
            fwd_match_sum += sum(c == oc for c, oc in zip(w, o))
            rev_match_sum += sum(c == oc for c, oc in zip(w[::-1], o))
    total_same_chars = sum(len(w) for w, o in word_pairs if len(w) == len(o))
    fwd_identity_rate = fwd_match_sum / max(total_same_chars, 1)
    rev_identity_rate = rev_match_sum / max(total_same_chars, 1)

    # Detect first-syllable rotation + <last_vowel>+c suffix (e.g., nobelatde -> belatdeno + en).
    out_charset = "".join(sorted({ch for _, o in word_pairs for ch in o}))

    # Measure statefulness via distinct outputs per repeated word.
    by_word: dict[str, set[str]] = defaultdict(set)
    for w, o in word_pairs:
        by_word[w].add(o)
    multi_out_counts = [len(v) for v in by_word.values() if len(v) > 0]

    return {
        "task_id": task_id,
        "n_support_words": int(len(word_pairs)),
        "exact_same_len": bool(exact_same_len),
        "exact_const_diff": int(exact_const_diff),
        "exact_palindrome": bool(exact_palindrome),
        "exact_pal_2l_m1": bool(exact_pal_2l_m1),
        "exact_vowels_fixed": bool(exact_vowels_fixed),
        "exact_cons_fixed": bool(exact_cons_fixed),
        "exact_last_char": exact_last_char,
        "exact_vowel_const_suffix": bool(vowel_suffix_ok),
        "min_len_ratio": float(min(ratios)) if ratios else 1.0,
        "max_len_ratio": float(max(ratios)) if ratios else 1.0,
        "mean_len_ratio": float(np.mean(ratios)) if ratios else 1.0,
        "fwd_identity_rate": float(fwd_identity_rate),
        "rev_identity_rate": float(rev_identity_rate),
        "max_word_variants": int(max(multi_out_counts)) if multi_out_counts else 1,
        "out_charset": out_charset,
    }


def _build_char_table(word_pairs: list[tuple[str, str]], reverse_in: bool = False) -> dict[str, Counter[str]]:
    """Build per-character substitution counts from equal-length aligned word pairs."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for w, o in word_pairs:
        src = w[::-1] if reverse_in else w
        if len(src) == len(o):
            for c, oc in zip(src, o):
                counts[c][oc] += 1
        elif len(o) > 0:
            # Coarse proportional alignment when lengths differ.
            for idx, c in enumerate(src):
                o_idx = min(len(o) - 1, int(round(idx * (len(o) - 1) / max(len(src) - 1, 1))))
                counts[c][o[o_idx]] += 1
    return counts


def predict_symbolic_candidates(
    supports: list[tuple[str, str]],
    inv: dict[str, Any],
    raw_last_word: str,
    top_k: int = 8,
) -> list[tuple[str, float]]:
    """Generate fast CPU symbolic + character-substitution top-K candidates for one query."""
    word_pairs: list[tuple[str, str]] = []
    for s_in, s_out in supports:
        word_pairs.extend(zip(s_in.split(), s_out.split()))

    # Strip deterministic morphological wrappers before estimating the inner character map.
    core_pairs: list[tuple[str, str]] = []
    suffix_mode = bool(inv["exact_vowel_const_suffix"])
    pal_mode = bool(inv["exact_pal_2l_m1"])
    rev_mode = float(inv["rev_identity_rate"]) > float(inv["fwd_identity_rate"]) + 0.15

    for w, o in word_pairs:
        core = o
        if pal_mode and len(o) == 2 * len(w) - 1:
            core = o[: len(w)]
        elif suffix_mode and len(o) > 2:
            core = o[:-2]
        core_pairs.append((w, core))

    table = _build_char_table(core_pairs, reverse_in=rev_mode)
    src_w = raw_last_word[::-1] if rev_mode else raw_last_word

    # Beam-decode the top character substitutions using empirical support probabilities.
    beams: list[tuple[str, float]] = [("", 0.0)]
    for ch in src_w:
        cnt = table.get(ch)
        if not cnt:
            choices = [(ch, -0.5)]
        else:
            tot = sum(cnt.values())
            top_chars = cnt.most_common(3)
            choices = [(oc, math.log((v + 0.1) / (tot + 0.3))) for oc, v in top_chars]
        next_beams: list[tuple[str, float]] = []
        for pref, score in beams:
            for oc, lp in choices:
                next_beams.append((pref + oc, score + lp))
        next_beams.sort(key=lambda x: x[1], reverse=True)
        beams = next_beams[: max(top_k * 2, 16)]

    # Re-apply deterministic wrapper invariants (palindrome mirror or <last_vowel>+c suffix).
    w_vowels = [c for c in raw_last_word if c in VOWELS]
    last_v = w_vowels[-1] if w_vowels else "a"
    wrapped: list[tuple[str, float]] = []
    for core_pred, lp in beams:
        if pal_mode:
            out_w = core_pred + core_pred[:-1][::-1]
        elif suffix_mode:
            out_w = core_pred + last_v + str(inv["exact_last_char"])
        else:
            out_w = core_pred
        wrapped.append((out_w, lp))

    return aggregate_candidates_logsumexp(wrapped, fallback_word=raw_last_word, top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract symbolic invariants and run fast CPU baseline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--emit-baseline", action="store_true", help="Run exp01_symbolic_base on OOF + test.")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    seed_everything(SEED)
    ensure_dirs()

    train_tasks, te_support, te_query = load_task_tables(args.data_dir)
    test_supports = build_test_episode_lookup(train_tasks, te_support)

    # Compute support-verified invariants for all 30,600 train tasks (from rows _00.._05) and 1,000 test tasks.
    train_inv_rows = []
    for tid, rows in train_tasks.items():
        s6 = [(inp, out) for _, inp, out in rows[:6]]
        train_inv_rows.append(extract_task_invariants(tid, s6))
    train_inv_df = pd.DataFrame(train_inv_rows)
    train_inv_df.to_parquet(FEATURES_DIR / "train_invariants.parquet", index=False)

    test_tids = sorted(te_query["task_id"].unique())
    test_inv_rows = [extract_task_invariants(tid, test_supports[tid]) for tid in test_tids]
    test_inv_df = pd.DataFrame(test_inv_rows)
    test_inv_df.to_parquet(FEATURES_DIR / "test_invariants.parquet", index=False)

    print(f"Saved {FEATURES_DIR / 'train_invariants.parquet'} ({len(train_inv_df)} tasks)")
    print(f"Saved {FEATURES_DIR / 'test_invariants.parquet'} ({len(test_inv_df)} tasks)")
    for col in ("exact_same_len", "exact_palindrome", "exact_vowels_fixed", "exact_cons_fixed", "exact_vowel_const_suffix"):
        print(
            f"  {col:<26s}: train={int(train_inv_df[col].sum()):5d} ({100*train_inv_df[col].mean():5.2f}%) | "
            f"test={int(test_inv_df[col].sum()):4d} ({100*test_inv_df[col].mean():5.2f}%)"
        )

    if not args.emit_baseline:
        return

    val_t_path = SPLITS_DIR / "val_t_fold0.parquet"
    val_tr_path = SPLITS_DIR / "val_tr_eval.parquet"
    if not val_t_path.exists() or not val_tr_path.exists():
        raise FileNotFoundError("Run src/00_eda_audit.py first to build canonical CV splits.")

    val_t = pd.read_parquet(val_t_path)
    val_t_dev = val_t[val_t["is_dev"]].copy()
    val_tr = pd.read_parquet(val_tr_path)
    truth_df = pd.concat([val_t_dev, val_tr], ignore_index=True)

    train_inv_map = {r["task_id"]: r for r in train_inv_rows}
    test_inv_map = {r["task_id"]: r for r in test_inv_rows}

    # Evaluate identity baseline (sample_submission strategy) on the exact same OOF split for reference.
    id_acc = float((truth_df["raw_last_word"] == truth_df["target_word"]).mean())

    oof_records = []
    for r in truth_df.itertuples(index=False):
        tid = str(r.task_id)
        if r.split_type == "T":
            sup = [(inp, out) for _, inp, out in train_tasks[tid][:6]]
            inv = train_inv_map[tid]
        else:
            sup = [(inp, out) for _, inp, out in train_tasks[tid][:10]]
            inv = extract_task_invariants(tid, sup)
        cands = predict_symbolic_candidates(sup, inv, str(r.raw_last_word), top_k=args.top_k)
        for rank, (cand, lp) in enumerate(cands, start=1):
            oof_records.append(
                {
                    "row_id": str(r.row_id),
                    "task_id": tid,
                    "split_type": str(r.split_type),
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    oof_cand_df = pd.DataFrame(oof_records)
    metrics = evaluate_candidates(oof_cand_df, truth_df)
    metrics["identity_baseline_acc2"] = id_acc

    test_records = []
    for r in te_query.itertuples(index=False):
        tid = str(r.task_id)
        split_type = "TR" if tid.startswith("TR") else "T"
        raw_last = str(r.input).split()[-1]
        cands = predict_symbolic_candidates(test_supports[tid], test_inv_map[tid], raw_last, top_k=args.top_k)
        for rank, (cand, lp) in enumerate(cands, start=1):
            test_records.append(
                {
                    "row_id": str(r.row_id),
                    "task_id": tid,
                    "split_type": split_type,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    test_cand_df = pd.DataFrame(test_records)

    meta = {
        "exp_id": "exp01_symbolic_base",
        "model_family": "symbolic_base",
        "decoding_mode": "last_word",
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    sub_path = save_experiment_outputs(
        exp_id="exp01_symbolic_base",
        oof_df=oof_cand_df,
        test_df=test_cand_df,
        meta=meta,
        sample_sub_path=args.data_dir / "sample_submission.csv",
        emit_submission=True,
    )
    print("\n=== exp01_symbolic_base OOF Results ===")
    for k, v in metrics.items():
        print(f"  {k:<24s}: {v:.4f}" if isinstance(v, float) else f"  {k:<24s}: {v}")
    print(f"Wrote baseline submission: {sub_path}")


if __name__ == "__main__":
    main()
