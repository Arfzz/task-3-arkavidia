#!/usr/bin/env python3
"""Leave-One-Out Test-Time Training (TTT) + Support-Permutation TTA for CharMetaEncDec checkpoints."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config import DEFAULT_DATA_DIR, SEED, SPLITS_DIR, VOCAB, ensure_dirs, seed_everything
from src.data_utils import (
    aggregate_candidates_logsumexp,
    build_test_episode_lookup,
    evaluate_candidates,
    load_task_tables,
    save_experiment_outputs,
)

_encdec_mod = importlib.import_module("src.03_train_encdec")
CharMetaEncDec = _encdec_mod.CharMetaEncDec
beam_decode_batch = _encdec_mod.beam_decode_batch
collate_encdec = _encdec_mod.collate_encdec
permute_supports_deterministic = _encdec_mod.permute_supports_deterministic


def build_loo_episodes(
    supports: list[tuple[str, str]],
    mode: str,
    max_src_len: int,
) -> list[tuple[list[int], list[int]]]:
    """Build K leave-one-out support episodes per machine (never touches query rows)."""
    episodes: list[tuple[list[int], list[int]]] = []
    k = len(supports)
    for hold_idx in range(k):
        rem = [supports[j] for j in range(k) if j != hold_idx]
        q_in_full, q_out_full = supports[hold_idx]
        iw = q_in_full.split()
        ow = q_out_full.split()
        # Use multiple prefix cuts in last_word mode so adaptation covers both short and long horizons.
        cuts = sorted({1, max(1, len(iw) // 2), len(iw)}) if mode == "last_word" else [len(iw)]
        for cut in cuts:
            q_in = " ".join(iw[:cut])
            tgt = ow[cut - 1] if mode == "last_word" else " ".join(ow[:cut])
            src_ids = VOCAB.encode_episode_src(rem, q_in, mode=mode, max_len=max_src_len)
            tgt_ids = VOCAB.encode_target(tgt)
            episodes.append((src_ids, tgt_ids))
    return episodes


def compute_loo_nll(
    model: CharMetaEncDec,
    episodes: list[tuple[list[int], list[int]]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> float:
    model.eval()
    src, tgt_in, tgt_out = collate_encdec(episodes)
    src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        logits = model(src, tgt_in)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB.vocab_size), tgt_out.reshape(-1), ignore_index=VOCAB.pad_id)
    return float(loss.item())


def adapt_and_decode_task(
    model: CharMetaEncDec,
    base_state: dict[str, torch.Tensor],
    task_id: str,
    supports: list[tuple[str, str]],
    task_queries: list[tuple[str, str, str]],
    mode: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    ttt_steps: int,
    ttt_lr: float,
    l2_anchor: float,
    min_loo_nll: float,
    beam_size: int,
    tta_perms: int,
    max_src_len: int,
    top_k: int = 8,
) -> tuple[list[dict], bool]:
    """Adapt freshly restored base weights on one machine's leave-one-out supports, then decode its queries."""
    model.load_state_dict(base_state)
    episodes = build_loo_episodes(supports, mode=mode, max_src_len=max_src_len)
    init_nll = compute_loo_nll(model, episodes, device, amp_dtype)
    adapted = False

    if ttt_steps > 0 and init_nll >= min_loo_nll:
        adapted = True
        model.train()
        src, tgt_in, tgt_out = collate_encdec(episodes)
        src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)

        # Keep an explicit anchor tensor copy on GPU to prevent catastrophic drift on 6 supports.
        anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(model.parameters(), lr=ttt_lr, weight_decay=0.0)
        use_scaler = device.type == "cuda" and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        for _ in range(ttt_steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                logits = model(src, tgt_in)
                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB.vocab_size),
                    tgt_out.reshape(-1),
                    ignore_index=VOCAB.pad_id,
                )
                if l2_anchor > 0.0:
                    reg = sum((p - anchor_params[n]).pow(2).sum() for n, p in model.named_parameters() if p.requires_grad)
                    loss = loss + 0.5 * l2_anchor * reg
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

    # Decode all queries of this machine with full supports and Support-Permutation TTA.
    max_new = 26 if mode == "last_word" else 96
    per_q_raw: list[list[tuple[str, float]]] = [[] for _ in range(len(task_queries))]
    shift = -math.log(tta_perms)
    for p_idx in range(tta_perms):
        sup_p = permute_supports_deterministic(supports, task_id, p_idx)
        src_batch = [VOCAB.encode_episode_src(sup_p, q_in, mode=mode, max_len=max_src_len) for _, q_in, _ in task_queries]
        batch_out = beam_decode_batch(
            model,
            src_batch,
            device=device,
            amp_dtype=amp_dtype,
            beam_size=beam_size,
            max_new_tokens=max_new,
        )
        for i, cands in enumerate(batch_out):
            per_q_raw[i].extend([(c, lp + shift) for c, lp in cands])

    records = []
    for i, (rid, q_in, split_type) in enumerate(task_queries):
        agg = aggregate_candidates_logsumexp(per_q_raw[i], fallback_word=q_in.split()[-1], top_k=top_k)
        for rank, (cand, lp) in enumerate(agg, start=1):
            records.append(
                {
                    "row_id": rid,
                    "task_id": task_id,
                    "split_type": split_type,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    return records, adapted


def run_ttt_over_df(
    model: CharMetaEncDec,
    base_state: dict[str, torch.Tensor],
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    mode: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, int]:
    all_records = []
    n_adapted = 0
    grouped = list(query_df.groupby("task_id", sort=True))
    for tid, g in tqdm(grouped, desc="TTT per-machine", leave=False):
        tid_s = str(tid)
        task_q = [
            (
                str(r.row_id),
                str(r.input),
                str(getattr(r, "split_type", "TR" if tid_s.startswith("TR") else "T")),
            )
            for r in g.itertuples(index=False)
        ]
        recs, did_adapt = adapt_and_decode_task(
            model=model,
            base_state=base_state,
            task_id=tid_s,
            supports=support_lookup[tid_s],
            task_queries=task_q,
            mode=mode,
            device=device,
            amp_dtype=amp_dtype,
            ttt_steps=args.ttt_steps,
            ttt_lr=args.ttt_lr,
            l2_anchor=args.l2_anchor,
            min_loo_nll=args.min_loo_nll,
            beam_size=args.beam_size,
            tta_perms=args.tta_perms,
            max_src_len=args.max_src_len,
        )
        all_records.extend(recs)
        if did_adapt:
            n_adapted += 1
    model.load_state_dict(base_state)
    return pd.DataFrame(all_records), n_adapted


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Leave-One-Out TTT + Support-Permutation TTA.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt", required=True, type=Path, help="Path to best.pt from 03_train_encdec.py.")
    parser.add_argument("--exp-id", type=str, default="exp06_encdec_ttt_f0")
    parser.add_argument("--ttt-steps", type=int, default=8)
    parser.add_argument("--ttt-lr", type=float, default=1.5e-4)
    parser.add_argument("--l2-anchor", type=float, default=1e-2)
    parser.add_argument("--min-loo-nll", type=float, default=0.05, help="Skip TTT when leave-one-out NLL is already tiny.")
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--tta-perms", type=int, default=4)
    parser.add_argument("--max-src-len", type=int, default=2048)
    parser.add_argument("--val-only", action="store_true", help="Tune TTT on OOF validation before running test.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    ensure_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    mode = str(cfg["mode"])
    model = CharMetaEncDec(
        d_model=int(cfg["d_model"]),
        n_heads=int(cfg["n_heads"]),
        enc_layers=int(cfg["enc_layers"]),
        dec_layers=int(cfg["dec_layers"]),
        d_ff=int(cfg["d_ff"]),
        dropout=0.0,
        max_len=int(cfg["max_src_len"]) + 64,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    base_state = copy.deepcopy(model.state_dict())

    train_tasks, te_support, te_query = load_task_tables(args.data_dir)
    test_supports = build_test_episode_lookup(train_tasks, te_support)

    val_t_df = pd.read_parquet(SPLITS_DIR / "val_t_fold0.parquet")
    val_t_dev = val_t_df[val_t_df["is_dev"]].copy().reset_index(drop=True)
    val_tr_df = pd.read_parquet(SPLITS_DIR / "val_tr_eval.parquet")
    val_truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)

    val_support_lookup: dict[str, list[tuple[str, str]]] = {}
    for tid in val_t_dev["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:6]]
    for tid in val_tr_df["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:10]]

    oof_cands, n_val_adapted = run_ttt_over_df(
        model, base_state, val_truth_df, val_support_lookup, mode, device, amp_dtype, args
    )
    metrics = evaluate_candidates(oof_cands, val_truth_df)
    metrics["val_tasks_adapted"] = int(n_val_adapted)
    print(f"[{args.exp_id}] OOF TTT metrics: {json.dumps(metrics, indent=2)}")

    if args.val_only:
        return

    test_cands, n_test_adapted = run_ttt_over_df(
        model, base_state, te_query, test_supports, mode, device, amp_dtype, args
    )
    meta = {
        "exp_id": args.exp_id,
        "model_family": f"ttt_{mode}",
        "base_ckpt": str(args.ckpt),
        "ttt_steps": args.ttt_steps,
        "ttt_lr": args.ttt_lr,
        "l2_anchor": args.l2_anchor,
        "min_loo_nll": args.min_loo_nll,
        "tta_perms": args.tta_perms,
        "test_tasks_adapted": int(n_test_adapted),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }
    sub_path = save_experiment_outputs(
        exp_id=args.exp_id,
        oof_df=oof_cands,
        test_df=test_cands,
        meta=meta,
        sample_sub_path=args.data_dir / "sample_submission.csv",
        emit_submission=True,
    )
    print(f"Saved TTT submission: {sub_path}")


if __name__ == "__main__":
    main()
