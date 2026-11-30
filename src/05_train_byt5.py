#!/usr/bin/env python3
"""Family 4: Pretrained byte-level ByT5 meta-learner for compositional OOD generalization."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import CHECKPOINTS_DIR, DEFAULT_DATA_DIR, SEED, SPLITS_DIR, ensure_dirs, seed_everything
from src.data_utils import (
    aggregate_candidates_logsumexp,
    build_test_episode_lookup,
    evaluate_candidates,
    load_task_tables,
    sample_training_episode,
    save_experiment_outputs,
)


def format_byt5_source(supports: list[tuple[str, str]], query_input: str, mode: str) -> str:
    prefix = "L|" if mode == "last_word" else "F|"
    sup_str = "|".join(f"{s_in}>{s_out}" for s_in, s_out in supports)
    return f"{prefix}{sup_str}?{query_input}"


class ByT5CipherDataset(Dataset):
    def __init__(
        self,
        task_ids: list[str],
        train_tasks: dict[str, list[tuple[str, str, str]]],
        mode: str = "last_word",
        samples_per_epoch: int = 80000,
        seed: int = SEED,
    ) -> None:
        self.task_ids = task_ids
        self.train_tasks = train_tasks
        self.mode = mode
        self.samples_per_epoch = samples_per_epoch
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[str, str]:
        rng = random.Random(self.base_seed + self.epoch * 1_000_033 + idx)
        tid = self.task_ids[idx % len(self.task_ids)] if idx < len(self.task_ids) else rng.choice(self.task_ids)
        supports, q_in, tgt = sample_training_episode(self.train_tasks[tid], rng=rng, mode=self.mode)
        return format_byt5_source(supports, q_in, mode=self.mode), tgt


@torch.no_grad()
def predict_byt5_dataframe(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    mode: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    tta_perms: int = 1,
    batch_size: int = 16,
    max_src_len: int = 2048,
    top_k: int = 8,
) -> pd.DataFrame:
    model.eval()
    max_new = 26 if mode == "last_word" else 96
    rows = list(query_df.itertuples(index=False))
    per_row_raw: list[list[tuple[str, float]]] = [[] for _ in range(len(rows))]

    for p_idx in range(tta_perms):
        prompts = []
        for r in rows:
            tid = str(r.task_id)
            sup = list(support_lookup[tid])
            if p_idx > 0:
                h = int(hashlib.md5(f"{tid}_{p_idx}".encode("utf-8")).hexdigest()[:8], 16)
                random.Random(h).shuffle(sup)
            prompts.append(format_byt5_source(sup, str(r.input), mode=mode))

        shift = -math.log(tta_perms)
        for start in tqdm(range(0, len(prompts), batch_size), desc=f"ByT5 decode p={p_idx+1}/{tta_perms}", leave=False):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_src_len,
            ).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                gen = model.generate(
                    **enc,
                    num_beams=beam_size,
                    num_return_sequences=beam_size,
                    max_new_tokens=max_new,
                    length_penalty=0.0,
                    early_stopping=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            decoded = tokenizer.batch_decode(gen.sequences, skip_special_tokens=True)
            # With length_penalty=0.0, sequences_scores equals the unnormalized sequence log-probability.
            seq_scores = gen.sequences_scores.float().cpu().tolist()
            for i in range(len(batch_prompts)):
                for b in range(beam_size):
                    idx_flat = i * beam_size + b
                    per_row_raw[start + i].append((decoded[idx_flat], float(seq_scores[idx_flat]) + shift))

    records = []
    for idx, r in enumerate(rows):
        raw_last = str(r.input).split()[-1]
        agg = aggregate_candidates_logsumexp(per_row_raw[idx], fallback_word=raw_last, top_k=top_k)
        split_type = str(getattr(r, "split_type", "TR" if str(r.task_id).startswith("TR") else "T"))
        for rank, (cand, lp) in enumerate(agg, start=1):
            records.append(
                {
                    "row_id": str(r.row_id),
                    "task_id": str(r.task_id),
                    "split_type": split_type,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune pretrained ByT5 meta-learner on Task-3.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-name", type=str, default="google/byt5-small")
    parser.add_argument("--mode", choices=["last_word", "full_sentence"], default="last_word")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--exp-id", type=str, default="exp05_byt5_small_f0")
    parser.add_argument("--max-src-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--tta-perms", type=int, default=2)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    seed_everything(args.seed)
    ensure_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ByT5 models overflow under fp16; fall back to fp32 when bf16 is unavailable on older GPUs.
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )

    folds_df = pd.read_parquet(SPLITS_DIR / "task_folds.parquet")
    val_t_df = pd.read_parquet(SPLITS_DIR / "val_t_fold0.parquet")
    val_t_dev = val_t_df[val_t_df["is_dev"]].copy().reset_index(drop=True)
    val_tr_df = pd.read_parquet(SPLITS_DIR / "val_tr_eval.parquet")

    train_tasks, te_support, te_query = load_task_tables(args.data_dir)
    test_supports = build_test_episode_lookup(train_tasks, te_support)

    train_tids = folds_df[folds_df["fold"] != args.fold]["task_id"].tolist()
    val_tr_tids = set(val_tr_df["task_id"].unique())
    filtered_train_tasks = {
        tid: (train_tasks[tid][:10] if tid in val_tr_tids else train_tasks[tid]) for tid in train_tids
    }

    val_support_lookup: dict[str, list[tuple[str, str]]] = {}
    for tid in val_t_dev["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:6]]
    for tid in val_tr_df["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:10]]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    def collate_fn(batch: list[tuple[str, str]]) -> dict[str, torch.Tensor]:
        srcs, tgts = zip(*batch)
        enc = tokenizer(list(srcs), padding=True, truncation=True, max_length=args.max_src_len, return_tensors="pt")
        lab = tokenizer(text_target=list(tgts), padding=True, truncation=True, max_length=128, return_tensors="pt")
        labels = lab["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        enc["labels"] = labels
        return enc

    ds = ByT5CipherDataset(
        task_ids=train_tids,
        train_tasks=filtered_train_tasks,
        mode=args.mode,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)

    ckpt_dir = CHECKPOINTS_DIR / args.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_acc2 = -1.0
    val_truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)

    for epoch in range(1, args.epochs + 1):
        ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, nb = 0.0, 0
        for step_idx, batch in enumerate(tqdm(loader, desc=f"ByT5 Epoch {epoch}/{args.epochs}", leave=False), start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.bfloat16), dtype=amp_dtype):
                loss = model(**batch).loss
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            run_loss += float(loss.item())
            nb += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_cands = predict_byt5_dataframe(
            model,
            tokenizer,
            val_truth_df,
            val_support_lookup,
            mode=args.mode,
            device=device,
            amp_dtype=amp_dtype,
            beam_size=args.beam_size,
            tta_perms=1,
            batch_size=max(8, args.batch_size),
            max_src_len=args.max_src_len,
        )
        m = evaluate_candidates(val_cands, val_truth_df)
        score = m.get("lb_proxy_acc2", m["acc2"])
        print(f"Epoch {epoch:02d} | loss={run_loss/max(nb,1):.4f} | T_acc2={m.get('t_acc2',0):.4f} LB_proxy={score:.4f}")
        if score > best_acc2:
            best_acc2 = score
            model.save_pretrained(ckpt_dir / "best")
            tokenizer.save_pretrained(ckpt_dir / "best")

    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt_dir / "best").to(device)
    oof_cands = predict_byt5_dataframe(
        model,
        tokenizer,
        val_truth_df,
        val_support_lookup,
        mode=args.mode,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        batch_size=max(8, args.batch_size),
        max_src_len=args.max_src_len,
    )
    final_metrics = evaluate_candidates(oof_cands, val_truth_df)
    test_cands = predict_byt5_dataframe(
        model,
        tokenizer,
        te_query,
        test_supports,
        mode=args.mode,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        batch_size=max(8, args.batch_size),
        max_src_len=args.max_src_len,
    )
    meta = {
        "exp_id": args.exp_id,
        "model_family": "byt5_meta",
        "pretrained_source": args.model_name,
        "decoding_mode": args.mode,
        "fold": args.fold,
        "seed": args.seed,
        "beam_size": args.beam_size,
        "tta_perms": args.tta_perms,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": final_metrics,
    }
    sub_path = save_experiment_outputs(
        exp_id=args.exp_id,
        oof_df=oof_cands,
        test_df=test_cands,
        meta=meta,
        sample_sub_path=args.data_dir / "sample_submission.csv",
        emit_submission=True,
    )
    print(f"\n[{args.exp_id}] Final ByT5 OOF metrics: {json.dumps(final_metrics, indent=2)}")
    print(f"Saved submission: {sub_path}")


if __name__ == "__main__":
    main()
