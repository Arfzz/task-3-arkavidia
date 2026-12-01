#!/usr/bin/env python3
"""2-GPU Leave-One-Out Test-Time Training (TTT) + Support-Permutation TTA for CausalRoPETransformer."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import importlib
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F

from src.config import DEFAULT_DATA_DIR, SEED, SPLITS_DIR, VOCAB, ensure_dirs, seed_everything
from src.data_utils import (
    aggregate_candidates_logsumexp,
    build_test_episode_lookup,
    evaluate_candidates,
    load_task_tables,
    save_experiment_outputs,
)

_rope_mod = importlib.import_module("src.04_train_decoder_rope")
CausalRoPETransformer = _rope_mod.CausalRoPETransformer
collate_causal = _rope_mod.collate_causal
decode_task_queries_cached = _rope_mod.decode_task_queries_cached
pack_word_aligned_episode = _rope_mod.pack_word_aligned_episode
permute_supports_det = _rope_mod.permute_supports_det
select_amp_dtype = _rope_mod.select_amp_dtype


def build_loo_causal_batch(
    supports: list[tuple[str, str]],
    max_len: int = 1920,
    max_episodes: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build leave-one-out word-aligned episodes solely from a machine's labeled support sentences."""
    k = len(supports)
    # For T (k=6) use all 6 LOO folds; for TR (k=10..13) sample up to max_episodes evenly spaced folds.
    hold_indices = list(range(k)) if k <= max_episodes else [int(round(i * (k - 1) / (max_episodes - 1))) for i in range(max_episodes)]
    episodes = []
    for hold_idx in hold_indices:
        rem = [supports[j] for j in range(k) if j != hold_idx]
        held = [supports[hold_idx]]
        # Rotate remaining supports per fold so adaptation sees diverse support orders.
        rot = hold_idx % max(len(rem), 1)
        rem_rot = rem[rot:] + rem[:rot]
        episodes.append(
            pack_word_aligned_episode(
                rem_rot,
                held,
                max_len=max_len,
                unsupervised_prefix_supports=max(1, len(rem_rot) - 2),
            )
        )
    return collate_causal(episodes)


def _compute_weighted_loss(
    model: CausalRoPETransformer,
    inp: torch.Tensor,
    lbl: torch.Tensor,
    wts: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        logits = model(inp)
        per_tok = F.cross_entropy(
            logits.float().reshape(-1, VOCAB.vocab_size),
            lbl.reshape(-1),
            ignore_index=-100,
            reduction="none",
        )
        w_flat = wts.reshape(-1)
        return (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)


def adapt_and_decode_single_machine(
    model: CausalRoPETransformer,
    base_state: dict[str, torch.Tensor],
    task_id: str,
    supports: list[tuple[str, str]],
    query_items: list[tuple[str, str, str]],
    device: torch.device,
    amp_dtype: torch.dtype,
    ttt_steps: int,
    ttt_lr: float,
    l2_anchor: float,
    min_loo_loss: float,
    beam_size: int,
    tta_perms: int,
    max_len: int,
    max_episodes: int = 6,
    top_k: int = 8,
) -> tuple[list[dict[str, Any]], bool, float, float]:
    """Run regularized leave-one-out TTT on one machine's supports, decode its queries, and restore weights."""
    model.load_state_dict(base_state)
    inp, lbl, wts = build_loo_causal_batch(supports, max_len=max_len, max_episodes=max_episodes)
    inp = inp.to(device, non_blocking=True)
    lbl = lbl.to(device, non_blocking=True)
    wts = wts.to(device, non_blocking=True)

    model.eval()
    with torch.no_grad():
        init_loss = float(_compute_weighted_loss(model, inp, lbl, wts, device, amp_dtype).item())
    final_loss = init_loss
    adapted = False

    if ttt_steps > 0 and init_loss >= min_loo_loss:
        adapted = True
        # Give harder/OOD machines (such as unconditional palindrome T10081) extra adaptation steps.
        steps_here = ttt_steps + (4 if init_loss >= 0.35 else 0)
        model.train()
        for mod in model.modules():
            if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
                mod.dropout = 0.0

        optimizer = torch.optim.AdamW(model.parameters(), lr=ttt_lr, betas=(0.9, 0.95), weight_decay=0.0)
        use_scaler = device.type == "cuda" and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        for _ in range(steps_here):
            optimizer.zero_grad(set_to_none=True)
            ce_loss = _compute_weighted_loss(model, inp, lbl, wts, device, amp_dtype)
            loss = ce_loss
            if l2_anchor > 0.0:
                reg = torch.zeros((), device=device, dtype=torch.float32)
                for n, p in model.named_parameters():
                    if p.requires_grad:
                        reg = reg + (p.float() - base_state[n].float()).pow(2).sum()
                loss = ce_loss + 0.5 * l2_anchor * reg
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        with torch.no_grad():
            final_loss = float(_compute_weighted_loss(model, inp, lbl, wts, device, amp_dtype).item())
        if not math.isfinite(final_loss) or final_loss > init_loss:
            model.load_state_dict(base_state)
            final_loss = init_loss
            adapted = False

    model.eval()
    q_ins = [q[1] for q in query_items]
    per_q_raw: list[list[tuple[str, float]]] = [[] for _ in query_items]
    shift = -math.log(tta_perms)
    for p_idx in range(tta_perms):
        sup_p = permute_supports_det(supports, task_id, p_idx)
        beams_list = decode_task_queries_cached(
            model,
            sup_p,
            q_ins,
            device=device,
            amp_dtype=amp_dtype,
            beam_size=beam_size,
        )
        for qi, b_cands in enumerate(beams_list):
            per_q_raw[qi].extend([(c, lp + shift) for c, lp in b_cands])

    model.load_state_dict(base_state)

    records = []
    for qi, (rid, q_in, split_type) in enumerate(query_items):
        agg = aggregate_candidates_logsumexp(per_q_raw[qi], fallback_word=q_in.split()[-1], top_k=top_k)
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
    return records, adapted, init_loss, final_loss


def run_ttt_dataframe(
    base_model_cpu: CausalRoPETransformer,
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    args: argparse.Namespace,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
    log_tag: str = "TTT",
) -> tuple[pd.DataFrame, dict[str, float]]:
    task_groups: list[tuple[str, list[tuple[str, str, str]]]] = []
    for tid, g in query_df.groupby("task_id", sort=True):
        tid_s = str(tid)
        q_items = [
            (
                str(r.row_id),
                str(r.input),
                str(getattr(r, "split_type", "TR" if tid_s.startswith("TR") else "T")),
            )
            for r in g.itertuples(index=False)
        ]
        task_groups.append((tid_s, q_items))

    def _run_on_device(
        dev: torch.device,
        sub_groups: list[tuple[str, list[tuple[str, str, str]]]],
        log_progress: bool,
    ) -> tuple[list[dict[str, Any]], int, list[float], list[float]]:
        amp_dtype = select_amp_dtype(dev)
        mod = copy.deepcopy(base_model_cpu).to(dev)
        base_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

        recs: list[dict[str, Any]] = []
        n_adapt = 0
        inits: list[float] = []
        finals: list[float] = []
        t_w0 = time.perf_counter()
        n_sub = len(sub_groups)
        for local_i, (tid_s, q_items) in enumerate(sub_groups, start=1):
            r_list, did_ad, l0, l1 = adapt_and_decode_single_machine(
                model=mod,
                base_state=base_state,
                task_id=tid_s,
                supports=support_lookup[tid_s],
                query_items=q_items,
                device=dev,
                amp_dtype=amp_dtype,
                ttt_steps=args.ttt_steps,
                ttt_lr=args.ttt_lr,
                l2_anchor=args.l2_anchor,
                min_loo_loss=args.min_loo_loss,
                beam_size=args.beam_size,
                tta_perms=args.tta_perms,
                max_len=args.max_len,
                max_episodes=args.max_episodes,
            )
            recs.extend(r_list)
            if did_ad:
                n_adapt += 1
            inits.append(l0)
            finals.append(l1)
            if log_progress and (local_i == 25 or local_i % 150 == 0 or local_i == n_sub):
                el_m = (time.perf_counter() - t_w0) / 60.0
                eta_m = el_m * (n_sub - local_i) / max(local_i, 1)
                print(
                    f"  [{log_tag} GPU0] {local_i}/{n_sub} tasks ({el_m:.1f}m, eta {eta_m:.1f}m) | "
                    f"adapted={n_adapt}/{local_i} | loo_loss={sum(inits)/local_i:.4f}->{sum(finals)/local_i:.4f}",
                    flush=True,
                )
        mod.load_state_dict(base_state)
        return recs, n_adapt, inits, finals

    all_recs: list[dict[str, Any]] = []
    tot_adapt = 0
    all_inits: list[float] = []
    all_finals: list[float] = []

    if ddp_world_size > 1:
        dev = torch.device(f"cuda:{ddp_rank}") if torch.cuda.is_available() else torch.device("cpu")
        local_payload = _run_on_device(dev, task_groups[ddp_rank::ddp_world_size], log_progress=(ddp_rank == 0))
        gathered: list[object] = [None] * ddp_world_size
        dist.all_gather_object(gathered, local_payload)
        if ddp_rank != 0:
            return pd.DataFrame(), {}
        for recs, n_ad, l0s, l1s in gathered:
            all_recs.extend(recs)
            tot_adapt += n_ad
            all_inits.extend(l0s)
            all_finals.extend(l1s)
    else:
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        devices = [torch.device(f"cuda:{g}") for g in range(n_gpus)] if n_gpus > 0 else [torch.device("cpu")]
        if len(devices) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as ex:
                futs = [
                    ex.submit(_run_on_device, devices[g], task_groups[g :: len(devices)], g == 0)
                    for g in range(len(devices))
                ]
                for fut in futs:
                    recs, n_ad, l0s, l1s = fut.result()
                    all_recs.extend(recs)
                    tot_adapt += n_ad
                    all_inits.extend(l0s)
                    all_finals.extend(l1s)
        else:
            recs, n_ad, l0s, l1s = _run_on_device(devices[0], task_groups, True)
            all_recs.extend(recs)
            tot_adapt += n_ad
            all_inits.extend(l0s)
            all_finals.extend(l1s)

    stats = {
        "n_tasks": int(len(task_groups)),
        "n_adapted": int(tot_adapt),
        "mean_init_loo_loss": float(sum(all_inits) / max(len(all_inits), 1)),
        "mean_final_loo_loss": float(sum(all_finals) / max(len(all_finals), 1)),
    }
    return pd.DataFrame(all_recs), stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-One-Out TTT + TTA for CausalRoPETransformer.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ckpt", required=True, type=Path, help="Path to CausalRoPE best.pt checkpoint.")
    parser.add_argument("--exp-id", type=str, default="exp05_turbo_rope_ttt")
    parser.add_argument("--ttt-steps", type=int, default=6)
    parser.add_argument("--ttt-lr", type=float, default=1.5e-4)
    parser.add_argument("--l2-anchor", type=float, default=1e-2)
    parser.add_argument("--min-loo-loss", type=float, default=0.08)
    parser.add_argument("--max-episodes", type=int, default=6)
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--tta-perms", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=1920)
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_ddp = local_rank >= 0
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=90))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        rank = 0
        world_size = 1
    is_main = rank == 0

    t0 = time.perf_counter()
    seed_everything(args.seed + rank)
    if is_main:
        ensure_dirs()
    if is_ddp:
        dist.barrier()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    base_model_cpu = CausalRoPETransformer(
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        n_kv_heads=int(cfg["n_kv_heads"]),
        d_ff=int(cfg["d_ff"]),
        dropout=0.0,
        max_len=max(int(cfg["max_len"]), 2048) + 256,
    )
    base_model_cpu.load_state_dict(ckpt["model_state_dict"])
    if is_main:
        print(
            f"[{args.exp_id}] Loaded {args.ckpt} (ep={ckpt.get('epoch')}, best_acc2={ckpt.get('best_lb_proxy_acc2', -1):.4f}, world={world_size})",
            flush=True,
        )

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

    oof_cands, val_stats = run_ttt_dataframe(
        base_model_cpu, val_truth_df, val_support_lookup, args, ddp_rank=rank, ddp_world_size=world_size, log_tag="TTT-OOF"
    )
    metrics: dict[str, Any] = {}
    if is_main:
        metrics = evaluate_candidates(oof_cands, val_truth_df)
        metrics.update({f"val_{k}": v for k, v in val_stats.items()})
        print(f"[{args.exp_id}] OOF TTT metrics: {json.dumps(metrics, indent=2)}", flush=True)

    if args.val_only:
        if is_ddp:
            dist.barrier()
            dist.destroy_process_group()
        return

    test_cands, test_stats = run_ttt_dataframe(
        base_model_cpu, te_query, test_supports, args, ddp_rank=rank, ddp_world_size=world_size, log_tag="TTT-TEST"
    )
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return

    elapsed_m = (time.perf_counter() - t0) / 60.0
    meta = {
        "exp_id": args.exp_id,
        "model_family": "ttt_causal_rope",
        "base_ckpt": str(args.ckpt),
        "ttt_steps": args.ttt_steps,
        "ttt_lr": args.ttt_lr,
        "l2_anchor": args.l2_anchor,
        "min_loo_loss": args.min_loo_loss,
        "beam_size": args.beam_size,
        "tta_perms": args.tta_perms,
        "elapsed_min": round(elapsed_m, 2),
        "test_ttt_stats": test_stats,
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
    print(f"[{args.exp_id}] Finished in {elapsed_m:.1f}m | Test stats: {test_stats} | Sub: {sub_path}", flush=True)


if __name__ == "__main__":
    main()
