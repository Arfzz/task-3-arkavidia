#!/usr/bin/env python3
"""Family 3: Packed Causal Decoder-Only RoPE/SwiGLU/GQA Character Transformer."""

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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    DEFAULT_DATA_DIR,
    SEED,
    SPLITS_DIR,
    VOCAB,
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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (1, 1, T, D/2)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalGQABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + F.dropout(self.wo(attn_out), p=self.dropout, training=self.training)
        h2 = self.norm2(x)
        ff = self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x + F.dropout(ff, p=self.dropout, training=self.training)


class CausalRoPETransformer(nn.Module):
    """Causal character Transformer with RoPE, RMSNorm, SwiGLU, and GQA up to 2,304 tokens."""

    def __init__(
        self,
        vocab_size: int = VOCAB.vocab_size,
        d_model: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        d_ff: int = 1536,
        dropout: float = 0.05,
        max_len: int = 2304,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=VOCAB.pad_id)
        self.blocks = nn.ModuleList(
            [CausalGQABlock(d_model, n_heads, n_kv_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        cos, sin = precompute_rope(d_model // n_heads, max_len)
        self.register_buffer("rope_cos", cos[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", sin[None, None, :, :], persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.size(1)
        x = self.embed(input_ids)
        cos = self.rope_cos[:, :, :t, :].to(x.dtype)
        sin = self.rope_sin[:, :, :t, :].to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.lm_head(self.norm(x))


def pack_causal_episode(
    supports: list[tuple[str, str]],
    queries: list[tuple[str, str]],
    max_len: int = 2048,
    loss_after_k_supports: int = 4,
) -> tuple[list[int], list[int]]:
    """Pack support pairs and query pairs into one dense causal sequence with output-only loss masks.

    Loss is active on output spans after the first 4 support sentences and on all query outputs,
    giving dense multi-sentence state-tracking supervision per GPU step.
    """
    tokens: list[int] = [VOCAB.bos_id]
    labels: list[int] = [-100]

    for idx, (s_in, s_out) in enumerate(supports):
        in_toks = [VOCAB.sup_id] + VOCAB.encode_text(s_in) + [VOCAB.io_id]
        out_toks = VOCAB.encode_text(s_out) + [VOCAB.eos_id]
        if len(tokens) + len(in_toks) + len(out_toks) > max_len:
            break
        tokens.extend(in_toks)
        labels.extend([-100] * len(in_toks))
        tokens.extend(out_toks)
        if idx >= loss_after_k_supports:
            labels.extend(out_toks)
        else:
            labels.extend([-100] * len(out_toks))

    for q_in, q_out in queries:
        in_toks = [VOCAB.qry_id] + VOCAB.encode_text(q_in) + [VOCAB.io_id]
        out_toks = VOCAB.encode_text(q_out) + [VOCAB.eos_id]
        if len(tokens) + len(in_toks) + len(out_toks) > max_len:
            break
        tokens.extend(in_toks)
        labels.extend([-100] * len(in_toks))
        tokens.extend(out_toks)
        labels.extend(out_toks)

    return tokens, labels


class PackedCausalDataset(Dataset):
    def __init__(
        self,
        task_ids: list[str],
        train_tasks: dict[str, list[tuple[str, str, str]]],
        samples_per_epoch: int = 60000,
        max_len: int = 2048,
        seed: int = SEED,
    ) -> None:
        self.task_ids = task_ids
        self.train_tasks = train_tasks
        self.samples_per_epoch = samples_per_epoch
        self.max_len = max_len
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        rng = random.Random(self.base_seed + self.epoch * 999_983 + idx)
        tid = self.task_ids[idx % len(self.task_ids)] if idx < len(self.task_ids) else rng.choice(self.task_ids)
        rows = self.train_tasks[tid]
        n = len(rows)

        # Sample 6 supports (T regime) most of the time, plus full 10-12 supports for TR regime.
        k_sup = 6 if rng.random() < 0.70 else min(rng.choice([8, 10, 11, 12]), n - 1)
        long_pool = list(range(min(8, n)))
        if k_sup <= len(long_pool):
            sup_idx = rng.sample(long_pool, k_sup)
            rem_idx = [i for i in range(n) if i not in sup_idx]
        else:
            all_i = list(range(n))
            rng.shuffle(all_i)
            sup_idx, rem_idx = all_i[:k_sup], all_i[k_sup:]
        rng.shuffle(sup_idx)
        rng.shuffle(rem_idx)

        supports = [(rows[i][1], rows[i][2]) for i in sup_idx]
        queries: list[tuple[str, str]] = []
        for qi in rem_idx[:5]:
            iw = rows[qi][1].split()
            ow = rows[qi][2].split()
            cut = rng.randint(1, len(iw)) if rng.random() < 0.5 else len(iw)
            queries.append((" ".join(iw[:cut]), " ".join(ow[:cut])))

        return pack_causal_episode(supports, queries, max_len=self.max_len)


def collate_causal(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _ in batch)
    bsz = len(batch)
    inp = torch.full((bsz, max_t - 1), VOCAB.pad_id, dtype=torch.long)
    lbl = torch.full((bsz, max_t - 1), -100, dtype=torch.long)
    for i, (toks, labs) in enumerate(batch):
        L = len(toks) - 1
        inp[i, :L] = torch.tensor(toks[:-1], dtype=torch.long)
        lbl[i, :L] = torch.tensor(labs[1:], dtype=torch.long)
    return inp, lbl


def build_causal_prompt(supports: list[tuple[str, str]], query_input: str, max_len: int = 2048) -> list[int]:
    toks = [VOCAB.bos_id]
    for s_in, s_out in supports:
        toks.append(VOCAB.sup_id)
        toks.extend(VOCAB.encode_text(s_in))
        toks.append(VOCAB.io_id)
        toks.extend(VOCAB.encode_text(s_out))
        toks.append(VOCAB.eos_id)
    tail = [VOCAB.qry_id] + VOCAB.encode_text(query_input) + [VOCAB.io_id]
    if len(toks) + len(tail) > max_len - 100:
        toks = toks[: max(1, max_len - 100 - len(tail))]
    return toks + tail


@torch.no_grad()
def causal_beam_decode_single(
    model: CausalRoPETransformer,
    prompt_ids: list[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    max_new_tokens: int = 96,
) -> list[tuple[str, float]]:
    """Beam-decode one full encrypted query sentence and return (decoded_text, log_prob) beams."""
    model.eval()
    base = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    prompt_len = base.size(1)

    seqs = base.expand(beam_size, prompt_len).clone()
    scores = torch.full((beam_size,), -1e9, dtype=torch.float32, device=device)
    scores[0] = 0.0
    finished = torch.zeros((beam_size,), dtype=torch.bool, device=device)
    vocab_size = VOCAB.vocab_size

    for _ in range(max_new_tokens):
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
            logits = model(seqs)[:, -1, :]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        if finished.any():
            log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -1e9)
            log_probs[:, VOCAB.pad_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, VOCAB.pad_id])

        cand = scores.unsqueeze(-1) + log_probs
        top_scores, top_idx = torch.topk(cand.view(-1), k=beam_size)
        b_idx = top_idx // vocab_size
        t_idx = top_idx % vocab_size

        seqs = torch.cat([seqs[b_idx], t_idx.unsqueeze(-1)], dim=-1)
        scores = top_scores
        finished = finished[b_idx] | t_idx.eq(VOCAB.eos_id)
        if finished.all():
            break

    out: list[tuple[str, float]] = []
    for b in range(beam_size):
        gen_ids = seqs[b, prompt_len:].cpu().tolist()
        out.append((VOCAB.decode_ids(gen_ids, stop_at_eos=True), float(scores[b].item())))
    return out


def predict_causal_dataframe(
    model: CausalRoPETransformer,
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    tta_perms: int = 1,
    max_len: int = 2048,
    top_k: int = 8,
) -> pd.DataFrame:
    records = []
    rows = list(query_df.itertuples(index=False))
    for r in tqdm(rows, desc=f"Causal decode (TTA={tta_perms}x)", leave=False):
        tid = str(r.task_id)
        raw_cands: list[tuple[str, float]] = []
        base_sup = support_lookup[tid]
        for p_idx in range(tta_perms):
            if p_idx == 0:
                sup = list(base_sup)
            else:
                h = int(hashlib.md5(f"{tid}_{p_idx}".encode("utf-8")).hexdigest()[:8], 16)
                rng = random.Random(h)
                sup = list(base_sup)
                rng.shuffle(sup)
            prompt = build_causal_prompt(sup, str(r.input), max_len=max_len)
            beams = causal_beam_decode_single(
                model,
                prompt,
                device=device,
                amp_dtype=amp_dtype,
                beam_size=beam_size,
                max_new_tokens=min(96, 16 * len(str(r.input).split()) + 8),
            )
            shift = -math.log(tta_perms)
            raw_cands.extend([(txt, lp + shift) for txt, lp in beams])

        agg = aggregate_candidates_logsumexp(raw_cands, fallback_word=str(r.input).split()[-1], top_k=top_k)
        split_type = str(getattr(r, "split_type", "TR" if tid.startswith("TR") else "T"))
        for rank, (cand, lp) in enumerate(agg, start=1):
            records.append(
                {
                    "row_id": str(r.row_id),
                    "task_id": tid,
                    "split_type": split_type,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Packed Causal RoPE/SwiGLU/GQA Meta-Learner.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--exp-id", type=str, default="exp04_decoder_rope_f0")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--tta-perms", type=int, default=2)
    parser.add_argument("--eval-max-queries", type=int, default=1500, help="Subsample val queries during mid-epoch checks.")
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
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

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

    ds = PackedCausalDataset(
        task_ids=train_tids,
        train_tasks=filtered_train_tasks,
        samples_per_epoch=args.samples_per_epoch,
        max_len=args.max_len,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_causal,
    )

    model = CausalRoPETransformer(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_len=args.max_len + 256,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.exp_id}] CausalRoPETransformer params={n_params:,} device={device} amp={amp_dtype}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    total_steps = max(1, (len(loader) // args.grad_accum) * args.epochs)
    warmup = max(100, int(0.03 * total_steps))

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_dir = CHECKPOINTS_DIR / args.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    best_acc2 = -1.0

    val_truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)
    quick_val_df = val_t_dev.iloc[: min(args.eval_max_queries, len(val_t_dev))].copy()

    for epoch in range(1, args.epochs + 1):
        ds.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, nb = 0.0, 0
        for step_idx, (inp, lbl) in enumerate(tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False), start=1):
            inp = inp.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB.vocab_size), lbl.reshape(-1), ignore_index=-100)
                loss_scaled = loss / args.grad_accum
            scaler.scale(loss_scaled).backward()
            run_loss += float(loss.item())
            nb += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        q_cands = predict_causal_dataframe(
            model,
            quick_val_df,
            val_support_lookup,
            device=device,
            amp_dtype=amp_dtype,
            beam_size=min(4, args.beam_size),
            tta_perms=1,
            max_len=args.max_len,
        )
        m = evaluate_candidates(q_cands, quick_val_df)
        print(f"Epoch {epoch:02d} | train_loss={run_loss/max(nb,1):.4f} | quick_T_acc1={m['acc1']:.4f} acc2={m['acc2']:.4f}")
        if m["acc2"] > best_acc2:
            best_acc2 = m["acc2"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "d_model": args.d_model,
                        "n_layers": args.n_layers,
                        "n_heads": args.n_heads,
                        "n_kv_heads": args.n_kv_heads,
                        "d_ff": args.d_ff,
                        "max_len": args.max_len,
                    },
                    "epoch": epoch,
                    "best_quick_acc2": best_acc2,
                },
                best_ckpt,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    oof_cands = predict_causal_dataframe(
        model,
        val_truth_df,
        val_support_lookup,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        max_len=args.max_len,
    )
    final_metrics = evaluate_candidates(oof_cands, val_truth_df)
    test_cands = predict_causal_dataframe(
        model,
        te_query,
        test_supports,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        max_len=args.max_len,
    )
    meta = {
        "exp_id": args.exp_id,
        "model_family": "decoder_rope",
        "decoding_mode": "full_sentence_causal",
        "fold": args.fold,
        "seed": args.seed,
        "n_params": int(n_params),
        "beam_size": args.beam_size,
        "tta_perms": args.tta_perms,
        "best_epoch": int(ckpt["epoch"]),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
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
    print(f"\n[{args.exp_id}] Final OOF metrics: {json.dumps(final_metrics, indent=2)}")
    print(f"Saved submission: {sub_path}")


if __name__ == "__main__":
    main()
