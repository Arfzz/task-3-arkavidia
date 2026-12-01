#!/usr/bin/env python3
"""Character-level Encoder-Decoder meta-learner (Family 1: last_word, Family 2: full_sentence CoT)."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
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
    clean_candidate_word,
    evaluate_candidates,
    load_task_tables,
    sample_training_episode,
    save_experiment_outputs,
)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2560) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CharMetaEncDec(nn.Module):
    """Pre-LN character-level Transformer Encoder-Decoder supporting up to 2,048-token contexts."""

    def __init__(
        self,
        vocab_size: int = VOCAB.vocab_size,
        d_model: int = 512,
        n_heads: int = 8,
        enc_layers: int = 8,
        dec_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 2560,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=VOCAB.pad_id)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=enc_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        # Proper std=0.02 init avoids step-0 logit explosion (previously +/-518) and keeps pos_enc scale balanced.
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[VOCAB.pad_id].zero_()
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for mod in self.modules():
            if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def encode(self, src_ids: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.pos_enc(self.embed(src_ids) * math.sqrt(self.d_model)))
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_len = tgt_ids.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(t_len, device=tgt_ids.device, dtype=torch.bool)
        y = self.drop(self.pos_enc(self.embed(tgt_ids) * math.sqrt(self.d_model)))
        h = self.decoder(
            y,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.lm_head(h)

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        src_pad = src_ids.eq(VOCAB.pad_id)
        tgt_pad = tgt_in_ids.eq(VOCAB.pad_id)
        memory = self.encode(src_ids, src_pad)
        return self.decode(tgt_in_ids, memory, src_pad, tgt_pad)


class DynamicCipherDataset(Dataset):
    """Samples fresh shuffled support/query episodes per task each step to prevent memorization."""

    def __init__(
        self,
        task_ids: list[str],
        train_tasks: dict[str, list[tuple[str, str, str]]],
        mode: str = "last_word",
        samples_per_epoch: int = 120000,
        max_src_len: int = 2048,
        batch_size: int = 32,
        seed: int = SEED,
    ) -> None:
        self.task_ids = task_ids
        self.train_tasks = train_tasks
        self.mode = mode
        self.samples_per_epoch = samples_per_epoch
        self.max_src_len = max_src_len
        self.batch_size = max(1, batch_size)
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        # Group K=6 and K=10..12 regimes by batch index to avoid padding short T episodes to TR lengths.
        batch_idx = idx // self.batch_size
        batch_rng = random.Random(self.base_seed + self.epoch * 97_777 + batch_idx)
        t_prob = 1.0 if batch_rng.random() < 0.72 else 0.0
        rng = random.Random(self.base_seed + self.epoch * 1_000_003 + idx)
        tid = self.task_ids[idx % len(self.task_ids)] if idx < len(self.task_ids) else rng.choice(self.task_ids)
        supports, q_in, tgt = sample_training_episode(
            self.train_tasks[tid],
            rng=rng,
            mode=self.mode,
            t_regime_prob=t_prob,
        )
        src_ids = VOCAB.encode_episode_src(supports, q_in, mode=self.mode, max_len=self.max_src_len)
        tgt_ids = VOCAB.encode_target(tgt)
        return src_ids, tgt_ids


def collate_encdec(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_s = max(len(s) for s, _ in batch)
    max_t = max(len(t) for _, t in batch)
    bsz = len(batch)
    src = torch.full((bsz, max_s), VOCAB.pad_id, dtype=torch.long)
    tgt_in = torch.full((bsz, max_t - 1), VOCAB.pad_id, dtype=torch.long)
    tgt_out = torch.full((bsz, max_t - 1), VOCAB.pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_in[i, : len(t) - 1] = torch.tensor(t[:-1], dtype=torch.long)
        tgt_out[i, : len(t) - 1] = torch.tensor(t[1:], dtype=torch.long)
    return src, tgt_in, tgt_out


def _precompute_cross_kv(
    model: CharMetaEncDec,
    memory: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Project encoder memory into cross-attention K/V once per layer without expanding across beams."""
    bsz, s_len, d_model = memory.shape
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in model.decoder.layers:
        ca = layer.multihead_attn
        n_heads = ca.num_heads
        head_dim = d_model // n_heads
        w_k = ca.in_proj_weight[d_model : 2 * d_model]
        w_v = ca.in_proj_weight[2 * d_model : 3 * d_model]
        b_k = ca.in_proj_bias[d_model : 2 * d_model] if ca.in_proj_bias is not None else None
        b_v = ca.in_proj_bias[2 * d_model : 3 * d_model] if ca.in_proj_bias is not None else None
        k_enc = F.linear(memory, w_k, b_k).view(bsz, s_len, n_heads, head_dim).transpose(1, 2).contiguous()
        v_enc = F.linear(memory, w_v, b_v).view(bsz, s_len, n_heads, head_dim).transpose(1, 2).contiguous()
        cross_kv.append((k_enc, v_enc))
    return cross_kv


def _decode_step_cached(
    model: CharMetaEncDec,
    tok_ids: torch.Tensor,
    step_pos: int,
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
    mem_keep_mask: torch.Tensor,
    self_kv: list[tuple[torch.Tensor, torch.Tensor] | None],
) -> torch.Tensor:
    """Run one incremental Pre-LN decoder step using cached self-attention and encoder K/V tensors."""
    bsz, beam_size = tok_ids.shape
    d_model = model.d_model
    x = model.embed(tok_ids) * math.sqrt(d_model) + model.pos_enc.pe[:, step_pos : step_pos + 1, :]

    for li, layer in enumerate(model.decoder.layers):
        sa = layer.self_attn
        n_heads = sa.num_heads
        head_dim = d_model // n_heads
        h1 = layer.norm1(x)
        q_s, k_s, v_s = F.linear(h1, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
        q_s = q_s.view(bsz * beam_size, n_heads, 1, head_dim)
        k_s = k_s.view(bsz, beam_size, n_heads, 1, head_dim)
        v_s = v_s.view(bsz, beam_size, n_heads, 1, head_dim)

        prev = self_kv[li]
        if prev is None:
            k_all, v_all = k_s, v_s
        else:
            k_all = torch.cat([prev[0], k_s], dim=3)
            v_all = torch.cat([prev[1], v_s], dim=3)
        self_kv[li] = (k_all, v_all)

        t_cur = k_all.size(3)
        sa_out = F.scaled_dot_product_attention(
            q_s,
            k_all.reshape(bsz * beam_size, n_heads, t_cur, head_dim),
            v_all.reshape(bsz * beam_size, n_heads, t_cur, head_dim),
        )
        x = x + sa.out_proj(sa_out.transpose(1, 2).reshape(bsz, beam_size, d_model))

        ca = layer.multihead_attn
        h2 = layer.norm2(x)
        w_q = ca.in_proj_weight[:d_model]
        b_q = ca.in_proj_bias[:d_model] if ca.in_proj_bias is not None else None
        # Keep K/V unexpanded at (B, H, S, Dh) by treating beam_size as query length.
        q_c = F.linear(h2, w_q, b_q).view(bsz, beam_size, n_heads, head_dim).transpose(1, 2)
        k_enc, v_enc = cross_kv[li]
        ca_out = F.scaled_dot_product_attention(q_c, k_enc, v_enc, attn_mask=mem_keep_mask)
        x = x + ca.out_proj(ca_out.transpose(1, 2).reshape(bsz, beam_size, d_model))

        h3 = layer.norm3(x)
        x = x + layer.linear2(layer.activation(layer.linear1(h3)))

    if model.decoder.norm is not None:
        x = model.decoder.norm(x)
    return model.lm_head(x)


@torch.no_grad()
def beam_decode_batch(
    model: CharMetaEncDec,
    src_batch: list[list[int]],
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    max_new_tokens: int = 28,
) -> list[list[tuple[str, float]]]:
    """Run exact KV-cached batched beam search returning decoded strings and log-probabilities."""
    model.eval()
    bsz = len(src_batch)
    max_s = max(len(s) for s in src_batch)
    src = torch.full((bsz, max_s), VOCAB.pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(src_batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    src_pad = src.eq(VOCAB.pad_id)
    mem_keep_mask = (~src_pad)[:, None, None, :]

    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        memory = model.encode(src, src_pad)
        cross_kv = _precompute_cross_kv(model, memory)

    seqs = torch.full((bsz, beam_size, 1), VOCAB.bos_id, dtype=torch.long, device=device)
    cur_tok = seqs[:, :, 0]
    scores = torch.full((bsz, beam_size), -1e9, dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros((bsz, beam_size), dtype=torch.bool, device=device)
    self_kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.decoder.layers)
    vocab_size = VOCAB.vocab_size

    for step_pos in range(max_new_tokens):
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
            logits = _decode_step_cached(model, cur_tok, step_pos, cross_kv, mem_keep_mask, self_kv)
        log_probs = F.log_softmax(logits.float(), dim=-1)

        # Freeze finished beams so they only emit PAD with zero added penalty.
        if finished.any():
            log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -1e9)
            log_probs[:, :, VOCAB.pad_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, :, VOCAB.pad_id])

        cand_scores = scores.unsqueeze(-1) + log_probs
        cand_flat = cand_scores.view(bsz, beam_size * vocab_size)
        top_scores, top_idx = torch.topk(cand_flat, k=beam_size, dim=-1)

        beam_idx = top_idx // vocab_size
        tok_idx = top_idx % vocab_size

        gather_idx = beam_idx.unsqueeze(-1).expand(bsz, beam_size, seqs.size(2))
        seqs = torch.cat([seqs.gather(1, gather_idx), tok_idx.unsqueeze(-1)], dim=-1)
        scores = top_scores
        finished = finished.gather(1, beam_idx) | tok_idx.eq(VOCAB.eos_id)

        # Reorder cached self-attention KV states to match the selected beams.
        for li, kv in enumerate(self_kv):
            assert kv is not None
            k_all, v_all = kv
            b_gather = beam_idx[:, :, None, None, None].expand(
                bsz, beam_size, k_all.size(2), k_all.size(3), k_all.size(4)
            )
            self_kv[li] = (k_all.gather(1, b_gather), v_all.gather(1, b_gather))

        cur_tok = tok_idx
        if finished.all():
            break

    results: list[list[tuple[str, float]]] = []
    seqs_cpu = seqs.cpu().tolist()
    scores_cpu = scores.cpu().tolist()
    for i in range(bsz):
        item_cands: list[tuple[str, float]] = []
        for b in range(beam_size):
            txt = VOCAB.decode_ids(seqs_cpu[i][b][1:], stop_at_eos=True)
            item_cands.append((txt, float(scores_cpu[i][b])))
        results.append(item_cands)
    return results


@torch.no_grad()
def teacher_force_rescore(
    model: CharMetaEncDec,
    src_ids: list[int],
    candidates: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> list[float]:
    """Compute exact sequence log-probability log P(y | src) for a list of candidate strings."""
    if not candidates:
        return []
    model.eval()
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_pad = src.eq(VOCAB.pad_id)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        mem = model.encode(src, src_pad)

    tgt_seqs = [VOCAB.encode_target(c) for c in candidates]
    n_c = len(tgt_seqs)
    max_t = max(len(t) for t in tgt_seqs)
    tgt_in = torch.full((n_c, max_t - 1), VOCAB.pad_id, dtype=torch.long, device=device)
    tgt_out = torch.full((n_c, max_t - 1), VOCAB.pad_id, dtype=torch.long, device=device)
    for i, t in enumerate(tgt_seqs):
        tgt_in[i, : len(t) - 1] = torch.tensor(t[:-1], dtype=torch.long, device=device)
        tgt_out[i, : len(t) - 1] = torch.tensor(t[1:], dtype=torch.long, device=device)

    mem_exp = mem.expand(n_c, mem.size(1), mem.size(2))
    pad_exp = src_pad.expand(n_c, src_pad.size(1))
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        logits = model.decode(tgt_in, mem_exp, pad_exp, tgt_in.eq(VOCAB.pad_id))
    log_p = F.log_softmax(logits.float(), dim=-1)
    mask = tgt_out.ne(VOCAB.pad_id)
    safe_tgt = tgt_out.masked_fill(~mask, 0)
    tok_lp = log_p.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1) * mask.float()
    return tok_lp.sum(dim=-1).cpu().tolist()


def permute_supports_deterministic(supports: list[tuple[str, str]], task_id: str, perm_idx: int) -> list[tuple[str, str]]:
    if perm_idx == 0:
        return list(supports)
    h = int(hashlib.md5(f"{task_id}_{perm_idx}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(h)
    out = list(supports)
    rng.shuffle(out)
    return out


def predict_dataframe(
    model: CharMetaEncDec,
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    mode: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    tta_perms: int = 1,
    batch_size: int = 32,
    max_src_len: int = 2048,
    top_k: int = 8,
) -> pd.DataFrame:
    """Decode top-K deduplicated candidates with KV-cached beam search, 2-GPU parallelism, and TTA."""
    max_new = 26 if mode == "last_word" else 96
    per_row_raw: list[list[tuple[str, float]]] = [[] for _ in range(len(query_df))]

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    gpu_models: list[tuple[torch.device, CharMetaEncDec]] = []
    if n_gpus > 1:
        gpu_models.append((torch.device("cuda:0"), model))
        for g in range(1, n_gpus):
            dev_g = torch.device(f"cuda:{g}")
            gpu_models.append((dev_g, copy.deepcopy(model).to(dev_g).eval()))

    rows = list(query_df.itertuples(index=False))
    shift = -math.log(tta_perms)
    for p_idx in range(tta_perms):
        src_list = []
        for r in rows:
            sup = permute_supports_deterministic(support_lookup[str(r.task_id)], str(r.task_id), p_idx)
            src_list.append(VOCAB.encode_episode_src(sup, str(r.input), mode=mode, max_len=max_src_len))
        # Sort by source length so T (~750) and TR (~1,400) queries do not pad each other during beam search.
        order = sorted(range(len(src_list)), key=lambda i: len(src_list[i]))
        chunks = [order[start : start + batch_size] for start in range(0, len(order), batch_size)]

        if len(gpu_models) > 1:
            def _worker(g_idx: int) -> list[tuple[list[int], list[list[tuple[str, float]]]]]:
                dev_g, mod_g = gpu_models[g_idx]
                local_out = []
                for chunk_idx in chunks[g_idx :: len(gpu_models)]:
                    out = beam_decode_batch(
                        model=mod_g,
                        src_batch=[src_list[i] for i in chunk_idx],
                        device=dev_g,
                        amp_dtype=amp_dtype,
                        beam_size=beam_size,
                        max_new_tokens=max_new,
                    )
                    local_out.append((chunk_idx, out))
                return local_out

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_models)) as ex:
                for worker_res in ex.map(_worker, range(len(gpu_models))):
                    for chunk_idx, batch_out in worker_res:
                        for orig_i, cands in zip(chunk_idx, batch_out):
                            per_row_raw[orig_i].extend([(c, lp + shift) for c, lp in cands])
        else:
            for chunk_idx in tqdm(chunks, desc=f"Decode p={p_idx+1}/{tta_perms}", leave=False):
                batch_out = beam_decode_batch(
                    model=model,
                    src_batch=[src_list[i] for i in chunk_idx],
                    device=device,
                    amp_dtype=amp_dtype,
                    beam_size=beam_size,
                    max_new_tokens=max_new,
                )
                for orig_i, cands in zip(chunk_idx, batch_out):
                    per_row_raw[orig_i].extend([(c, lp + shift) for c, lp in cands])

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
    parser = argparse.ArgumentParser(description="Train Character-Level Encoder-Decoder Meta-Learner.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mode", choices=["last_word", "full_sentence"], default="last_word")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--exp-id", type=str, default="exp02_encdec_last_f0")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--enc-layers", type=int, default=8)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-src-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--samples-per-epoch", type=int, default=120000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--tta-perms", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-max-queries", type=int, default=1500, help="Fast mid-epoch val cap (0 = full).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/<exp_id>/last.pt if present.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run TTA OOF + test decoding from --ckpt.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path for --eval-only or --resume.")
    parser.add_argument("--max-hours", type=float, default=10.5, help="Stop training loop cleanly before platform timeout.")
    parser.add_argument("--num-workers", type=int, default=2)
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
    # Restrict TR_val tasks during training to rows 0..9 so rows 10..12 stay strictly held out.
    filtered_train_tasks: dict[str, list[tuple[str, str, str]]] = {}
    for tid in train_tids:
        rows = train_tasks[tid]
        filtered_train_tasks[tid] = rows[:10] if tid in val_tr_tids else rows

    val_support_lookup: dict[str, list[tuple[str, str]]] = {}
    for tid in val_t_dev["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:6]]
    for tid in val_tr_df["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:10]]

    ds = DynamicCipherDataset(
        task_ids=train_tids,
        train_tasks=filtered_train_tasks,
        mode=args.mode,
        samples_per_epoch=args.samples_per_epoch,
        max_src_len=args.max_src_len,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_encdec,
    )

    ckpt_dir = CHECKPOINTS_DIR / args.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.ckpt if (args.eval_only and args.ckpt is not None) else (ckpt_dir / "best.pt")
    last_ckpt = args.ckpt if (args.resume and args.ckpt is not None) else (ckpt_dir / "last.pt")

    if args.eval_only:
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found for --eval-only: {best_ckpt}")
        init_ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        cfg = init_ckpt["config"]
        args.mode = str(cfg["mode"])
        args.d_model = int(cfg["d_model"])
        args.n_heads = int(cfg["n_heads"])
        args.enc_layers = int(cfg["enc_layers"])
        args.dec_layers = int(cfg["dec_layers"])
        args.d_ff = int(cfg["d_ff"])
        args.dropout = 0.0
        args.max_src_len = int(cfg["max_src_len"])
        print(
            f"[{args.exp_id}] --eval-only loaded {best_ckpt} | "
            f"saved_epoch={init_ckpt.get('epoch')} | saved_best_lb_proxy={init_ckpt.get('best_lb_proxy_acc2', -1.0):.4f}",
            flush=True,
        )

    model = CharMetaEncDec(
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=args.max_src_len + 64,
    ).to(device)
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    train_model: nn.Module = nn.DataParallel(model) if n_gpus > 1 else model
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.exp_id}] CharMetaEncDec ({args.mode}) params={n_params:,} device={device} gpus={n_gpus} amp={amp_dtype}", flush=True)

    val_truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)

    if not args.eval_only:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay)
        total_opt_steps = max(1, (len(loader) // args.grad_accum) * args.epochs)
        warmup_steps = max(100, int(0.03 * total_opt_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_acc2 = -1.0
        # Stratified mid-epoch validation subset keeps each epoch check fast on T4 GPUs.
        if args.eval_max_queries > 0 and args.eval_max_queries < len(val_truth_df):
            n_t_mid = int(round(args.eval_max_queries * 0.85))
            n_tr_mid = max(1, args.eval_max_queries - n_t_mid)
            mid_val_df = pd.concat(
                [val_t_dev.iloc[: min(n_t_mid, len(val_t_dev))], val_tr_df.iloc[: min(n_tr_mid, len(val_tr_df))]],
                ignore_index=True,
            )
        else:
            mid_val_df = val_truth_df

        start_epoch = 1
        opt_step = 0
        if args.resume and last_ckpt.exists():
            state = torch.load(last_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            best_acc2 = float(state.get("best_lb_proxy_acc2", -1.0))
            start_epoch = int(state["epoch"]) + 1
            print(f"[{args.exp_id}] Resumed from {last_ckpt} at epoch {start_epoch} (best_acc2={best_acc2:.4f})", flush=True)

        model_cfg = {
            "mode": args.mode,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "enc_layers": args.enc_layers,
            "dec_layers": args.dec_layers,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
            "max_src_len": args.max_src_len,
        }

        t_start = time.time()
        for epoch in range(start_epoch, args.epochs + 1):
            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.max_hours and best_ckpt.exists():
                print(f"[{args.exp_id}] Reached --max-hours={args.max_hours:.1f}h; proceeding to final TTA eval.", flush=True)
                break
            ds.set_epoch(epoch)
            train_model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0

            pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
            for step_idx, (src, tgt_in, tgt_out) in enumerate(pbar, start=1):
                src = src.to(device, non_blocking=True)
                tgt_in = tgt_in.to(device, non_blocking=True)
                tgt_out = tgt_out.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    logits = train_model(src, tgt_in)
                    loss = F.cross_entropy(
                        logits.reshape(-1, VOCAB.vocab_size),
                        tgt_out.reshape(-1),
                        ignore_index=VOCAB.pad_id,
                    )
                    loss_scaled = loss / args.grad_accum

                scaler.scale(loss_scaled).backward()
                running_loss += float(loss.item())
                n_batches += 1

                if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    opt_step += 1
                    pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                val_cands = predict_dataframe(
                    model=model,
                    query_df=mid_val_df,
                    support_lookup=val_support_lookup,
                    mode=args.mode,
                    device=device,
                    amp_dtype=amp_dtype,
                    beam_size=args.beam_size,
                    tta_perms=1,
                    batch_size=max(16, args.batch_size),
                    max_src_len=args.max_src_len,
                )
                metrics = evaluate_candidates(val_cands, mid_val_df)
                score = metrics.get("lb_proxy_acc2", metrics["acc2"])
                print(
                    f"Epoch {epoch:02d} | train_loss={running_loss/max(n_batches,1):.4f} | "
                    f"T_acc1={metrics.get('t_acc1',0):.4f} T_acc2={metrics.get('t_acc2',0):.4f} "
                    f"TR_acc2={metrics.get('tr_acc2',0):.4f} LB_proxy={score:.4f}",
                    flush=True,
                )
                if score > best_acc2:
                    best_acc2 = score
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "config": model_cfg,
                            "epoch": epoch,
                            "best_lb_proxy_acc2": best_acc2,
                        },
                        best_ckpt,
                    )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": model_cfg,
                    "epoch": epoch,
                    "best_lb_proxy_acc2": best_acc2,
                },
                last_ckpt,
            )

    # Load best checkpoint and run Support-Permutation TTA inference on OOF + all 4,700 test queries.
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    oof_cands = predict_dataframe(
        model=model,
        query_df=val_truth_df,
        support_lookup=val_support_lookup,
        mode=args.mode,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        batch_size=max(16, args.batch_size),
        max_src_len=args.max_src_len,
    )
    final_metrics = evaluate_candidates(oof_cands, val_truth_df)

    test_cands = predict_dataframe(
        model=model,
        query_df=te_query,
        support_lookup=test_supports,
        mode=args.mode,
        device=device,
        amp_dtype=amp_dtype,
        beam_size=args.beam_size,
        tta_perms=args.tta_perms,
        batch_size=max(16, args.batch_size),
        max_src_len=args.max_src_len,
    )

    meta = {
        "exp_id": args.exp_id,
        "model_family": f"encdec_{args.mode}",
        "decoding_mode": args.mode,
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
    print(f"\n[{args.exp_id}] Final TTA={args.tta_perms}x OOF metrics: {json.dumps(final_metrics, indent=2)}")
    print(f"Saved submission: {sub_path}")


if __name__ == "__main__":
    main()
