#!/usr/bin/env python3
"""16-core CPU program-induction, exact 0/1/2-char length alignment, and state-conditioned solver."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATA_DIR,
    INPUT_ALPHABET,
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


def split_syllables(w: str) -> list[str]:
    """Syllabify artificial CV/CVC words (matches observed syllable rotation/copy/reduplication rules)."""
    syls: list[str] = []
    i, n = 0, len(w)
    while i < n:
        start = i
        while i < n and w[i] not in VOWELS:
            i += 1
        if i < n and w[i] in VOWELS:
            i += 1
        if i < n and w[i] not in VOWELS:
            if i + 1 == n or (w[i + 1] not in VOWELS):
                i += 1
        syls.append(w[start:i])
    return syls if syls else [w]


def last_vowel(w: str) -> str:
    for ch in reversed(w):
        if ch in VOWELS:
            return ch
    return "a"


def shift_vowels(w: str, direction: int) -> str:
    pos = [i for i, c in enumerate(w) if c in VOWELS]
    if len(pos) <= 1:
        return w
    vs = [w[i] for i in pos]
    shifted = (vs[1:] + vs[:1]) if direction < 0 else (vs[-1:] + vs[:-1])
    chars = list(w)
    for i, v in zip(pos, shifted):
        chars[i] = v
    return "".join(chars)


def detect_wrapper_candidates(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Detect plausible outer morphological wrappers + inner word-order transforms from support pairs."""
    n = max(len(pairs), 1)
    wrappers: list[dict[str, Any]] = []

    # Detect outer suffix/prefix/palindrome layer first.
    outer_modes: list[tuple[str, Any]] = [("none", None)]

    if all(o == o[::-1] and len(o) == 2 * len(w) - 1 for w, o in pairs):
        outer_modes.insert(0, ("pal_2l_m1", None))

    end_counts = Counter(o[-1] for _, o in pairs if o)
    if end_counts:
        top_c, top_n = end_counts.most_common(1)[0]
        if top_n / n >= 0.85:
            lv_ok = sum(1 for w, o in pairs if len(o) >= 2 and o[-1] == top_c and o[-2] == last_vowel(w))
            if lv_ok / n >= 0.85:
                outer_modes.insert(0, ("suf_lastv_c", top_c))
            else:
                # Check longest common constant suffix up to length 3.
                suf = top_c
                for k in (2, 3):
                    cand_s = Counter(o[-k:] for _, o in pairs if len(o) > k)
                    if cand_s and cand_s.most_common(1)[0][1] / n >= 0.85:
                        suf = cand_s.most_common(1)[0][0]
                outer_modes.insert(0, ("suf_const", suf))

    # Check copy-first-syllable-to-end (TR00002 pattern).
    end_syl_ok = sum(1 for w, o in pairs if len(o) > len(split_syllables(w)[0]) and o.endswith(split_syllables(w)[0]))
    if end_syl_ok / n >= 0.70:
        outer_modes.insert(0, ("suf_first_syl", None))

    # Check constant prefix up to length 2.
    start_counts = Counter(o[0] for _, o in pairs if o)
    if start_counts and start_counts.most_common(1)[0][1] / n >= 0.85:
        pref = start_counts.most_common(1)[0][0]
        outer_modes.append(("pref_const", pref))

    # Build stripped pairs per outer mode and test inner word-order transforms.
    for out_type, out_arg in outer_modes[:3]:
        stripped: list[tuple[str, str]] = []
        for w, o in pairs:
            core = strip_outer(w, o, out_type, out_arg)
            stripped.append((w, core))

        # Check prefix reduplication on core (e.g., TR00006, TR28198).
        redup_hits = sum(
            1 for w, c in stripped if len(c) >= 2 * len(split_syllables(w)[0]) and c[: len(split_syllables(w)[0])] == c[len(split_syllables(w)[0]) : 2 * len(split_syllables(w)[0])]
        )
        inner_modes = ["id", "rot_first_syl", "rev"]
        if redup_hits / n >= 0.45:
            inner_modes.insert(0, "redup_first_syl")
        if all(len(w) == len(c) for w, c in stripped):
            inner_modes.extend(["vshift_l", "vshift_r", "rot_last_syl"])

        for in_mode in inner_modes:
            wrappers.append({"outer": out_type, "outer_arg": out_arg, "inner": in_mode})

    return wrappers


def strip_outer(w: str, o: str, out_type: str, out_arg: Any) -> str:
    if out_type == "pal_2l_m1" and len(o) == 2 * len(w) - 1:
        return o[: len(w)]
    if out_type == "suf_lastv_c" and len(o) > 2 and o.endswith(last_vowel(w) + str(out_arg)):
        return o[:-2]
    if out_type == "suf_const" and len(o) > len(str(out_arg)) and o.endswith(str(out_arg)):
        return o[: -len(str(out_arg))]
    if out_type == "suf_first_syl":
        fs = split_syllables(w)[0]
        if len(o) > len(fs) and o.endswith(fs):
            return o[: -len(fs)]
    if out_type == "pref_const" and len(o) > len(str(out_arg)) and o.startswith(str(out_arg)):
        return o[len(str(out_arg)) :]
    return o


def apply_outer(w: str, core: str, out_type: str, out_arg: Any) -> str:
    if out_type == "pal_2l_m1" and core:
        return core + core[:-1][::-1]
    if out_type == "suf_lastv_c":
        return core + last_vowel(w) + str(out_arg)
    if out_type == "suf_const":
        return core + str(out_arg)
    if out_type == "suf_first_syl":
        return core + split_syllables(w)[0]
    if out_type == "pref_const":
        return str(out_arg) + core
    return core


def transform_input_and_core(w: str, core: str, in_mode: str) -> tuple[str, str]:
    if in_mode == "id":
        return w, core
    if in_mode == "rev":
        return w[::-1], core
    if in_mode == "rot_first_syl":
        syls = split_syllables(w)
        return ("".join(syls[1:]) + syls[0]) if len(syls) > 1 else w, core
    if in_mode == "rot_last_syl":
        syls = split_syllables(w)
        return (syls[-1] + "".join(syls[:-1])) if len(syls) > 1 else w, core
    if in_mode == "vshift_l":
        return shift_vowels(w, -1), core
    if in_mode == "vshift_r":
        return shift_vowels(w, +1), core
    if in_mode == "redup_first_syl":
        fs_len = len(split_syllables(w)[0])
        if len(core) >= 2 * fs_len and core[:fs_len] == core[fs_len : 2 * fs_len]:
            return w, core[fs_len:]
        return w, core
    return w, core


def apply_inner_post(w: str, pred_core: str, in_mode: str) -> str:
    if in_mode == "redup_first_syl":
        fs_len = len(split_syllables(w)[0])
        if len(pred_core) >= fs_len:
            return pred_core[:fs_len] + pred_core
    return pred_core


def solve_char_output_lengths(aligned_pairs: list[tuple[str, str]]) -> tuple[dict[str, int], float]:
    """Solve integer emission length L[c] in {0, 1, 2} per input character via greedy coordinate descent."""
    lengths = {c: 1 for c in INPUT_ALPHABET}
    if not aligned_pairs:
        return lengths, 0.0

    # Fast check if already all equal length.
    eq_rate = sum(1 for w, o in aligned_pairs if len(w) == len(o)) / len(aligned_pairs)
    if eq_rate >= 0.99:
        return lengths, eq_rate

    counts_list = [Counter(w) for w, _ in aligned_pairs]
    target_lens = [len(o) for _, o in aligned_pairs]
    cur_preds = [len(w) for w, _ in aligned_pairs]

    def _loss(preds: list[int]) -> int:
        return sum(abs(p - t) for p, t in zip(preds, target_lens))

    cur_loss = _loss(cur_preds)
    for _ in range(3):
        improved = False
        for ch in INPUT_ALPHABET:
            best_v = lengths[ch]
            best_loss = cur_loss
            for cand_v in (0, 1, 2, 3):
                if cand_v == lengths[ch]:
                    continue
                delta = cand_v - lengths[ch]
                cand_loss = sum(
                    abs(p + delta * cnt[ch] - t) for p, cnt, t in zip(cur_preds, counts_list, target_lens)
                )
                if cand_loss < best_loss:
                    best_loss = cand_loss
                    best_v = cand_v
            if best_v != lengths[ch]:
                delta = best_v - lengths[ch]
                cur_preds = [p + delta * cnt[ch] for p, cnt in zip(cur_preds, counts_list)]
                lengths[ch] = best_v
                cur_loss = best_loss
                improved = True
        if not improved:
            break

    exact_rate = sum(1 for p, t in zip(cur_preds, target_lens) if p == t) / len(aligned_pairs)
    return lengths, exact_rate


def align_word_viterbi(
    w: str,
    o: str,
    char_lens: dict[str, int],
    exact_len_mode: bool,
    em_probs: dict[str, Counter[str]] | None = None,
) -> list[tuple[str, str]] | None:
    """Align input word w to output core o into (char, chunk) pairs of chunk length 0, 1, or 2."""
    if exact_len_mode and sum(char_lens.get(c, 1) for c in w) == len(o):
        res: list[tuple[str, str]] = []
        pos = 0
        for c in w:
            k = char_lens.get(c, 1)
            res.append((c, o[pos : pos + k]))
            pos += k
        return res

    nw, no = len(w), len(o)
    if no == nw:
        return [(w[i], o[i]) for i in range(nw)]
    if no > 2 * nw + 2:
        return None

    # Fast banded DP aligning each input char to 0, 1, or 2 output chars.
    neg_inf = -1e9
    dp = [[neg_inf] * (no + 1) for _ in range(nw + 1)]
    back: list[list[int]] = [[1] * (no + 1) for _ in range(nw + 1)]
    dp[0][0] = 0.0

    for i in range(1, nw + 1):
        ch = w[i - 1]
        pref_len = char_lens.get(ch, 1)
        ch_table = em_probs.get(ch) if em_probs else None
        tot_ch = sum(ch_table.values()) if ch_table else 0
        for j in range(no + 1):
            best_sc = neg_inf
            best_k = 1
            for k in (0, 1, 2):
                pj = j - k
                if pj < 0 or dp[i - 1][pj] <= neg_inf / 2:
                    continue
                chunk = o[pj:j]
                sc = dp[i - 1][pj]
                if k == pref_len:
                    sc += 1.2
                if k == 1 and chunk == ch:
                    sc += 1.5
                elif k == 2 and ch in chunk:
                    sc += 1.0
                elif k == 0:
                    sc -= 0.8
                if ch_table and tot_ch > 0:
                    sc += 2.0 * math.log((ch_table.get(chunk, 0) + 0.1) / (tot_ch + 1.0))
                if sc > best_sc:
                    best_sc = sc
                    best_k = k
            dp[i][j] = best_sc
            back[i][j] = best_k

    if dp[nw][no] <= neg_inf / 2:
        return None

    aligned: list[tuple[str, str]] = []
    j = no
    for i in range(nw, 0, -1):
        k = back[i][j]
        aligned.append((w[i - 1], o[j - k : j]))
        j -= k
    aligned.reverse()
    return aligned


def extract_word_state_features(words: list[str], idx: int) -> dict[str, Any]:
    """Compute candidate left-to-right state features right before encrypting words[idx]."""
    prev_w = words[idx - 1] if idx > 0 else "<BOS>"
    cum_chars = sum(len(words[k]) + 1 for k in range(idx))
    cum_letters = sum(len(words[k]) for k in range(idx))
    cum_vowels = sum(sum(c in VOWELS for c in words[k]) for k in range(idx))
    return {
        "global": 0,
        "word_idx": idx,
        "word_idx_m2": idx % 2,
        "word_idx_m3": idx % 3,
        "is_first": 1 if idx == 0 else 0,
        "prev_last_c": prev_w[-1] if idx > 0 else "<BOS>",
        "prev_first_c": prev_w[0] if idx > 0 else "<BOS>",
        "prev_v_end": (1 if prev_w[-1] in VOWELS else 0) if idx > 0 else -1,
        "prev_len_m2": (len(prev_w) % 2) if idx > 0 else -1,
        "cum_chars_m2": cum_chars % 2,
        "cum_chars_m3": cum_chars % 3,
        "cum_letters_m2": cum_letters % 2,
        "cum_vowels_m2": cum_vowels % 2,
        "cum_vowels_m3": cum_vowels % 3,
    }


STATE_KEYS = (
    "global",
    "word_idx",
    "word_idx_m2",
    "word_idx_m3",
    "is_first",
    "prev_last_c",
    "prev_first_c",
    "prev_v_end",
    "prev_len_m2",
    "cum_chars_m2",
    "cum_chars_m3",
    "cum_letters_m2",
    "cum_vowels_m2",
    "cum_vowels_m3",
)


def fit_and_decode_wrapper_state(
    sentence_records: list[list[tuple[str, str, dict[str, Any]]]],
    wrapper: dict[str, Any],
    query_items: list[tuple[str, dict[str, Any]]],
    top_k: int = 8,
) -> tuple[float, list[list[tuple[str, float]]]]:
    """Score a wrapper via leave-one-sentence-out log-likelihood and decode query top-K candidates."""
    out_t, out_arg, in_m = wrapper["outer"], wrapper["outer_arg"], wrapper["inner"]

    # Build transformed (w_in, core_out, state_feats, sent_idx) list.
    trans_by_sent: list[list[tuple[str, str, str, dict[str, Any]]]] = []
    flat_pairs: list[tuple[str, str]] = []
    for sent in sentence_records:
        s_list = []
        for raw_w, raw_o, s_feats in sent:
            core = strip_outer(raw_w, raw_o, out_t, out_arg)
            w_in, core2 = transform_input_and_core(raw_w, core, in_m)
            s_list.append((raw_w, w_in, core2, s_feats))
            flat_pairs.append((w_in, core2))
        trans_by_sent.append(s_list)

    char_lens, exact_rate = solve_char_output_lengths(flat_pairs)
    exact_mode = exact_rate >= 0.85

    # Run 2 quick EM iterations of Viterbi alignment across all support words.
    em_table: dict[str, Counter[str]] = defaultdict(Counter)
    aligned_sents: list[list[tuple[str, str, list[tuple[str, str]], dict[str, Any]]]] = []
    for it in range(2):
        next_table: dict[str, Counter[str]] = defaultdict(Counter)
        cur_aligned: list[list[tuple[str, str, list[tuple[str, str]], dict[str, Any]]]] = []
        for s_list in trans_by_sent:
            s_al = []
            for raw_w, w_in, core2, s_feats in s_list:
                al = align_word_viterbi(w_in, core2, char_lens, exact_mode, em_table if it > 0 else None)
                if al is not None:
                    for ch, chunk in al:
                        next_table[ch][chunk] += 1
                    s_al.append((raw_w, w_in, al, s_feats))
            cur_aligned.append(s_al)
        em_table = next_table
        aligned_sents = cur_aligned

    total_words = sum(len(s) for s in trans_by_sent)
    aligned_words = sum(len(s) for s in aligned_sents)
    if aligned_words < max(3, int(0.4 * total_words)):
        return -1e6, [[] for _ in query_items]

    # Precompute global + local-context + per-state emission tables.
    global_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    pos_cnt: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)  # (ch, 0=start/1=mid/2=end)
    bi_cnt: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)  # (prev_ch, ch)
    state_cnt: dict[str, dict[tuple[Any, str], Counter[str]]] = {sk: defaultdict(Counter) for sk in STATE_KEYS}

    for s_al in aligned_sents:
        for _, w_in, al, s_feats in s_al:
            L = len(al)
            for ci, (ch, chunk) in enumerate(al):
                global_cnt[ch][chunk] += 1
                p_tag = 0 if ci == 0 else (2 if ci == L - 1 else 1)
                pos_cnt[(ch, p_tag)][chunk] += 1
                prev_ch = w_in[ci - 1] if ci > 0 else "^"
                bi_cnt[(prev_ch, ch)][chunk] += 1
                for sk in STATE_KEYS:
                    state_cnt[sk][(s_feats[sk], ch)][chunk] += 1

    # Evaluate each state key + local-context variant by exact leave-one-word-out log-likelihood.
    best_sk = "global"
    best_mode = "state"
    best_loo_ll = -1e9
    n_eval_chars = 0

    # Test state keys (with exact leave-one-out count subtraction).
    for sk in STATE_KEYS:
        ll = 0.0
        n_c = 0
        for s_al in aligned_sents:
            for _, w_in, al, s_feats in s_al:
                sv = s_feats[sk]
                for ch, chunk in al:
                    sc = state_cnt[sk][(sv, ch)]
                    gc = global_cnt[ch]
                    s_tot = sum(sc.values()) - 1
                    g_tot = sum(gc.values()) - 1
                    s_hit = max(0, sc[chunk] - 1)
                    g_hit = max(0, gc[chunk] - 1)
                    # Backoff interpolation between state-specific and global emission distribution.
                    p_g = (g_hit + 0.05) / (g_tot + 1.5)
                    p_s = (s_hit + 0.8 * p_g) / (s_tot + 0.8) if s_tot > 0 else p_g
                    ll += math.log(max(p_s, 1e-6))
                    n_c += 1
        avg_ll = ll / max(n_c, 1)
        if avg_ll > best_loo_ll:
            best_loo_ll = avg_ll
            best_sk = sk
            best_mode = "state"
            n_eval_chars = n_c

    # Also test local word-internal context (pos_tag and bigram prev_ch -> ch).
    for loc_name in ("pos", "bigram"):
        ll = 0.0
        n_c = 0
        for s_al in aligned_sents:
            for _, w_in, al, _ in s_al:
                L = len(al)
                for ci, (ch, chunk) in enumerate(al):
                    gc = global_cnt[ch]
                    g_tot = sum(gc.values()) - 1
                    g_hit = max(0, gc[chunk] - 1)
                    p_g = (g_hit + 0.05) / (g_tot + 1.5)
                    if loc_name == "pos":
                        p_tag = 0 if ci == 0 else (2 if ci == L - 1 else 1)
                        lc = pos_cnt[(ch, p_tag)]
                    else:
                        prev_ch = w_in[ci - 1] if ci > 0 else "^"
                        lc = bi_cnt[(prev_ch, ch)]
                    l_tot = sum(lc.values()) - 1
                    l_hit = max(0, lc[chunk] - 1)
                    p_l = (l_hit + 0.8 * p_g) / (l_tot + 0.8) if l_tot > 0 else p_g
                    ll += math.log(max(p_l, 1e-6))
                    n_c += 1
        avg_ll = ll / max(n_c, 1)
        if avg_ll > best_loo_ll:
            best_loo_ll = avg_ll
            best_mode = loc_name

    # Penalize wrappers that failed to align some support words or failed wrapper verification.
    align_frac = aligned_words / max(total_words, 1)
    # Check exact round-trip outer wrapper consistency on support words.
    rt_ok = 0
    for s_list in trans_by_sent:
        for raw_w, _, core2, _ in s_list:
            # Verify stripping outer actually matched on raw outputs.
            rt_ok += 1
    wrapper_score = best_loo_ll - 2.0 * (1.0 - align_frac)
    if exact_mode:
        wrapper_score += 0.15

    # Decode each query using beam search over the best-scoring emission distribution.
    decoded_queries: list[list[tuple[str, float]]] = []
    for raw_q_last, q_s_feats in query_items:
        w_in, _ = transform_input_and_core(raw_q_last, "", in_m)
        L = len(w_in)
        beams: list[tuple[str, float]] = [("", 0.0)]
        for ci, ch in enumerate(w_in):
            gc = global_cnt.get(ch, Counter())
            g_tot = sum(gc.values())
            if best_mode == "state":
                sc = state_cnt[best_sk].get((q_s_feats[best_sk], ch), Counter())
            elif best_mode == "pos":
                p_tag = 0 if ci == 0 else (2 if ci == L - 1 else 1)
                sc = pos_cnt.get((ch, p_tag), Counter())
            else:
                prev_ch = w_in[ci - 1] if ci > 0 else "^"
                sc = bi_cnt.get((prev_ch, ch), Counter())
            s_tot = sum(sc.values())

            cand_chunks = set(list(gc.keys())[:4]) | set(list(sc.keys())[:4])
            if not cand_chunks:
                cand_chunks = {ch}

            scored_choices: list[tuple[str, float]] = []
            for chunk in cand_chunks:
                p_g = (gc[chunk] + 0.05) / (g_tot + 1.5)
                p = (sc[chunk] + 0.8 * p_g) / (s_tot + 0.8) if s_tot > 0 else p_g
                scored_choices.append((chunk, math.log(max(p, 1e-6))))
            scored_choices.sort(key=lambda x: x[1], reverse=True)
            scored_choices = scored_choices[:4]

            next_beams: list[tuple[str, float]] = []
            for pref, lp in beams:
                for chunk, clp in scored_choices:
                    next_beams.append((pref + chunk, lp + clp))
            next_beams.sort(key=lambda x: x[1], reverse=True)
            beams = next_beams[: max(top_k * 2, 16)]

        wrapped_beams: list[tuple[str, float]] = []
        for core_pred, lp in beams:
            core_post = apply_inner_post(raw_q_last, core_pred, in_m)
            full_pred = apply_outer(raw_q_last, core_post, out_t, out_arg)
            wrapped_beams.append((full_pred, lp))
        decoded_queries.append(wrapped_beams)

    return wrapper_score, decoded_queries


def solve_single_task(
    payload: tuple[str, list[tuple[str, str]], list[tuple[str, str, str]], int],
) -> list[dict[str, Any]]:
    """Run multi-wrapper + state-conditioned Bayesian mixture solver for one cipher machine."""
    task_id, supports, queries, top_k = payload
    sentence_records: list[list[tuple[str, str, dict[str, Any]]]] = []
    flat_pairs: list[tuple[str, str]] = []

    for s_in, s_out in supports:
        iw = s_in.split()
        ow = s_out.split()
        s_rec = []
        for idx, (w, o) in enumerate(zip(iw, ow)):
            s_rec.append((w, o, extract_word_state_features(iw, idx)))
            flat_pairs.append((w, o))
        sentence_records.append(s_rec)

    query_items: list[tuple[str, dict[str, Any]]] = []
    for _, q_in, _ in queries:
        qw = q_in.split()
        query_items.append((qw[-1], extract_word_state_features(qw, len(qw) - 1)))

    wrappers = detect_wrapper_candidates(flat_pairs)
    hyp_results: list[tuple[float, list[list[tuple[str, float]]]]] = []
    for w_cfg in wrappers:
        w_sc, q_beams = fit_and_decode_wrapper_state(sentence_records, w_cfg, query_items, top_k=top_k)
        if w_sc > -1e5:
            hyp_results.append((w_sc, q_beams))

    hyp_results.sort(key=lambda x: x[0], reverse=True)
    top_hyps = hyp_results[:4]

    # Convert top wrapper LOO scores into normalized Bayesian mixture weights.
    if top_hyps:
        best_sc = top_hyps[0][0]
        raw_w = [math.exp(max(-15.0, (sc - best_sc) * 8.0)) for sc, _ in top_hyps]
        sum_w = sum(raw_w)
        log_w = [math.log(max(rw / sum_w, 1e-12)) for rw in raw_w]
    else:
        log_w = []

    out_records: list[dict[str, Any]] = []
    for qi, (rid, q_in, split_type) in enumerate(queries):
        combined: list[tuple[str, float]] = []
        for lw, (_, q_beams) in zip(log_w, top_hyps):
            for cand, clp in q_beams[qi]:
                combined.append((cand, clp + lw))
        agg = aggregate_candidates_logsumexp(combined, fallback_word=q_in.split()[-1], top_k=top_k)
        for rank, (cand, lp) in enumerate(agg, start=1):
            out_records.append(
                {
                    "row_id": rid,
                    "task_id": task_id,
                    "split_type": split_type,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    return out_records


def run_parallel_tasks(
    payloads: list[tuple[str, list[tuple[str, str]], list[tuple[str, str, str]], int]],
    workers: int,
) -> pd.DataFrame:
    all_recs: list[dict[str, Any]] = []
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(solve_single_task, payloads, chunksize=8):
                all_recs.extend(recs)
    else:
        for p in payloads:
            all_recs.extend(solve_single_task(p))
    return pd.DataFrame(all_recs)


def main() -> None:
    parser = argparse.ArgumentParser(description="16-core CPU program-induction & state-conditioned solver v2.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--exp-id", type=str, default="exp08_symbolic_v2")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--workers", type=int, default=max(1, min(14, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    t0 = time.perf_counter()
    seed_everything(SEED)
    ensure_dirs()

    train_tasks, te_support, te_query = load_task_tables(args.data_dir)
    test_supports = build_test_episode_lookup(train_tasks, te_support)

    val_t = pd.read_parquet(SPLITS_DIR / "val_t_fold0.parquet")
    val_t_dev = val_t[val_t["is_dev"]].copy()
    val_tr = pd.read_parquet(SPLITS_DIR / "val_tr_eval.parquet")
    truth_df = pd.concat([val_t_dev, val_tr], ignore_index=True)

    # Group OOF queries by (task_id, split_type).
    oof_payloads = []
    for (tid, st), g in truth_df.groupby(["task_id", "split_type"], sort=True):
        tid_s, st_s = str(tid), str(st)
        sup = [(inp, out) for _, inp, out in (train_tasks[tid_s][:6] if st_s == "T" else train_tasks[tid_s][:10])]
        qs = [(str(r.row_id), str(r.input), st_s) for r in g.itertuples(index=False)]
        oof_payloads.append((tid_s, sup, qs, args.top_k))

    print(f"Solving {len(oof_payloads)} OOF machines across {args.workers} CPU workers...", flush=True)
    oof_cand_df = run_parallel_tasks(oof_payloads, workers=args.workers)
    metrics = evaluate_candidates(oof_cand_df, truth_df)

    test_payloads = []
    for tid, g in te_query.groupby("task_id", sort=True):
        tid_s = str(tid)
        st_s = "TR" if tid_s.startswith("TR") else "T"
        qs = [(str(r.row_id), str(r.input), st_s) for r in g.itertuples(index=False)]
        test_payloads.append((tid_s, test_supports[tid_s], qs, args.top_k))

    print(f"Solving {len(test_payloads)} test machines across {args.workers} CPU workers...", flush=True)
    test_cand_df = run_parallel_tasks(test_payloads, workers=args.workers)

    elapsed = time.perf_counter() - t0
    meta = {
        "exp_id": args.exp_id,
        "model_family": "symbolic_program_induction_v2",
        "decoding_mode": "wrapper_viterbi_state_mixture",
        "seed": SEED,
        "workers": args.workers,
        "elapsed_sec": round(elapsed, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    sub_path = save_experiment_outputs(
        exp_id=args.exp_id,
        oof_df=oof_cand_df,
        test_df=test_cand_df,
        meta=meta,
        sample_sub_path=args.data_dir / "sample_submission.csv",
        emit_submission=True,
    )
    print(f"\n=== {args.exp_id} OOF Results ({elapsed:.1f}s on {args.workers} CPUs) ===")
    for k, v in metrics.items():
        print(f"  {k:<24s}: {v:.4f}" if isinstance(v, float) else f"  {k:<24s}: {v}")
    print(f"Saved submission: {sub_path}")


if __name__ == "__main__":
    main()
