#!/usr/bin/env python3
"""Flagship Family 3: Word-Aligned Packed Causal RoPE/SwiGLU/GQA Transformer with KV-Cache & 2-GPU Eval."""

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
    # x: (B, H, T, Dh); cos/sin: (1, 1, T, Dh/2)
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

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_cache: tuple[torch.Tensor, torch.Tensor] | None = (k, v)
            is_causal = t > 1
        else:
            new_cache = None
            is_causal = True

        k_att = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_att = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        if kv_cache is not None and t > 1:
            # Prefill-with-prefix causal mask: query index i attends to all cached positions plus <= i.
            k_len = k_att.size(2)
            past_len = k_len - t
            q_idx = torch.arange(t, device=x.device).unsqueeze(1) + past_len
            k_idx = torch.arange(k_len, device=x.device).unsqueeze(0)
            attn_mask = k_idx <= q_idx
            attn_out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask, dropout_p=0.0)
        else:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_att,
                v_att,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + F.dropout(self.wo(attn_out), p=self.dropout, training=self.training)
        h2 = self.norm2(x)
        ff = self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        x = x + F.dropout(ff, p=self.dropout, training=self.training)
        return x, new_cache


class CausalRoPETransformer(nn.Module):
    """Causal character Transformer with GPT/Llama std=0.02 init, RoPE, SwiGLU, GQA, and KV-cache."""

    def __init__(
        self,
        vocab_size: int = VOCAB.vocab_size,
        d_model: int = 512,
        n_layers: int = 12,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        d_ff: int = 1536,
        dropout: float = 0.05,
        max_len: int = 2560,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=VOCAB.pad_id)
        self.blocks = nn.ModuleList(
            [CausalGQABlock(d_model, n_heads, n_kv_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        cos, sin = precompute_rope(d_model // n_heads, max_len)
        self.register_buffer("rope_cos", cos[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", sin[None, None, :, :], persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        # Standard std=0.02 init keeps step-0 logits near zero and initial loss near ln(35) = 3.56.
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[VOCAB.pad_id].zero_()
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            for lin in (blk.wq, blk.wk, blk.wv, blk.w1, blk.w3):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            nn.init.normal_(blk.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.w2.weight, mean=0.0, std=resid_std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        t = input_ids.size(1)
        x = self.embed(input_ids)
        cos = self.rope_cos[:, :, :t, :].to(x.dtype)
        sin = self.rope_sin[:, :, :t, :].to(x.dtype)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, kv_cache=None)
        return self.lm_head(self.norm(x))

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        t = input_ids.size(1)
        past_len = 0 if past_kv is None else past_kv[0][0].size(2)
        x = self.embed(input_ids)
        cos = self.rope_cos[:, :, past_len : past_len + t, :].to(x.dtype)
        sin = self.rope_sin[:, :, past_len : past_len + t, :].to(x.dtype)

        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv[li]
            # Pass empty cache trigger on initial prefill so block returns (k, v) cache tensors.
            if layer_past is None:
                empty_k = torch.empty(
                    (input_ids.size(0), blk.n_kv_heads, 0, blk.head_dim),
                    device=x.device,
                    dtype=x.dtype,
                )
                layer_past = (empty_k, empty_k)
            x, kv_out = blk(x, cos, sin, kv_cache=layer_past)
            assert kv_out is not None
            new_kv.append(kv_out)
        return self.lm_head(self.norm(x)), new_kv


def encode_word_aligned_sentence(
    s_in: str,
    s_out: str,
    tag_id: int,
    supervise_weight: float,
) -> tuple[list[int], list[int], list[float]]:
    """Encode a sentence with each input word directly adjacent to its cipher output: w1<IO>o1 w2<IO>o2 ...

    Spaces never change in this competition, so exact 1-to-1 word alignment puts input/output pairs
    distance 1 apart while preserving left-to-right sentence order and hidden state transitions.
    """
    in_words = s_in.split()
    out_words = s_out.split()
    toks: list[int] = [tag_id]
    labs: list[int] = [-100]
    wts: list[float] = [0.0]

    n_w = len(in_words)
    for idx, (iw, ow) in enumerate(zip(in_words, out_words)):
        in_ids = VOCAB.encode_text(iw) + [VOCAB.io_id]
        delim = VOCAB.space_id if idx < n_w - 1 else VOCAB.eos_id
        out_ids = VOCAB.encode_text(ow) + [delim]

        toks.extend(in_ids)
        labs.extend([-100] * len(in_ids))
        wts.extend([0.0] * len(in_ids))

        toks.extend(out_ids)
        if supervise_weight > 0.0:
            # Upweight the final unseen word of query sentences slightly to align directly with test evaluation.
            w_mult = supervise_weight * (1.5 if (tag_id == VOCAB.qry_id and idx == n_w - 1) else 1.0)
            labs.extend(out_ids)
            wts.extend([w_mult] * len(out_ids))
        else:
            labs.extend([-100] * len(out_ids))
            wts.extend([0.0] * len(out_ids))
    return toks, labs, wts


def pack_word_aligned_episode(
    supports: list[tuple[str, str]],
    queries: list[tuple[str, str]],
    max_len: int = 2048,
    unsupervised_prefix_supports: int = 2,
) -> tuple[list[int], list[int], list[float]]:
    """Pack support and query sentences word-aligned with dense output-only loss weights."""
    tokens: list[int] = [VOCAB.bos_id]
    labels: list[int] = [-100]
    weights: list[float] = [0.0]

    for idx, (s_in, s_out) in enumerate(supports):
        sup_w = 1.0 if idx >= unsupervised_prefix_supports else 0.0
        t, l, w = encode_word_aligned_sentence(s_in, s_out, VOCAB.sup_id, supervise_weight=sup_w)
        if len(tokens) + len(t) > max_len:
            break
        tokens.extend(t)
        labels.extend(l)
        weights.extend(w)

    for q_in, q_out in queries:
        t, l, w = encode_word_aligned_sentence(q_in, q_out, VOCAB.qry_id, supervise_weight=2.0)
        if len(tokens) + len(t) > max_len:
            break
        tokens.extend(t)
        labels.extend(l)
        weights.extend(w)

    return tokens, labels, weights


class WordAlignedCausalDataset(Dataset):
    """Packs full machines word-aligned with length-bucketed T (6 supports) and TR (10-12 supports) batches."""

    def __init__(
        self,
        task_ids: list[str],
        train_tasks: dict[str, list[tuple[str, str, str]]],
        samples_per_epoch: int = 61200,
        max_len: int = 2048,
        batch_size: int = 32,
        seed: int = SEED,
    ) -> None:
        self.task_ids = task_ids
        self.train_tasks = train_tasks
        self.samples_per_epoch = samples_per_epoch
        self.max_len = max_len
        self.batch_size = max(1, batch_size)
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], list[float]]:
        batch_idx = idx // self.batch_size
        batch_rng = random.Random(self.base_seed + self.epoch * 91_117 + batch_idx)
        is_t_batch = batch_rng.random() < 0.72

        rng = random.Random(self.base_seed + self.epoch * 999_983 + idx)
        tid = self.task_ids[idx % len(self.task_ids)] if idx < len(self.task_ids) else rng.choice(self.task_ids)
        rows = self.train_tasks[tid]
        n = len(rows)

        if is_t_batch and n >= 11:
            # Mirror T test regime: 6 shuffled rows from _00.._07 + all 5 unseen-last-word rows _08.._12.
            sup_idx = rng.sample(range(8), 6)
            qry_idx = list(range(8, n))
        else:
            k_sup = min(rng.choice([8, 9, 10, 11, 12]), n - 1)
            all_i = list(range(n))
            rng.shuffle(all_i)
            sup_idx = all_i[:k_sup]
            qry_idx = all_i[k_sup:]

        rng.shuffle(sup_idx)
        rng.shuffle(qry_idx)
        supports = [(rows[i][1], rows[i][2]) for i in sup_idx]
        queries = [(rows[i][1], rows[i][2]) for i in qry_idx]
        return pack_word_aligned_episode(supports, queries, max_len=self.max_len)


def collate_causal(batch: list[tuple[list[int], list[int], list[float]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _, _ in batch)
    bsz = len(batch)
    inp = torch.full((bsz, max_t - 1), VOCAB.pad_id, dtype=torch.long)
    lbl = torch.full((bsz, max_t - 1), -100, dtype=torch.long)
    wts = torch.zeros((bsz, max_t - 1), dtype=torch.float32)
    for i, (toks, labs, ws) in enumerate(batch):
        L = len(toks) - 1
        inp[i, :L] = torch.tensor(toks[:-1], dtype=torch.long)
        lbl[i, :L] = torch.tensor(labs[1:], dtype=torch.long)
        wts[i, :L] = torch.tensor(ws[1:], dtype=torch.float32)
    return inp, lbl, wts


def build_support_prefix_ids(supports: list[tuple[str, str]], max_sup_len: int = 1850) -> list[int]:
    toks = [VOCAB.bos_id]
    for s_in, s_out in supports:
        t, _, _ = encode_word_aligned_sentence(s_in, s_out, VOCAB.sup_id, supervise_weight=0.0)
        if len(toks) + len(t) > max_sup_len:
            break
        toks.extend(t)
    return toks


def _clone_kv(kv: list[tuple[torch.Tensor, torch.Tensor]], expand_b: int = 1) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if expand_b == 1:
        return [(k.clone(), v.clone()) for k, v in kv]
    return [(k.expand(expand_b, -1, -1, -1).contiguous(), v.expand(expand_b, -1, -1, -1).contiguous()) for k, v in kv]


@torch.no_grad()
def decode_task_queries_cached(
    model: CausalRoPETransformer,
    supports: list[tuple[str, str]],
    query_inputs: list[str],
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    max_word_len: int = 24,
) -> list[list[tuple[str, float]]]:
    """Prefill a machine's support KV-cache once, then decode each query word-by-word with beam search on the last word."""
    model.eval()
    sup_ids = build_support_prefix_ids(supports)
    sup_tensor = torch.tensor(sup_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
        _, base_kv = model.forward_cached(sup_tensor, past_kv=None)

    all_query_beams: list[list[tuple[str, float]]] = []
    vocab_size = VOCAB.vocab_size
    stop_mask_ids = (VOCAB.space_id, VOCAB.eos_id)

    for q_in in query_inputs:
        words = q_in.split()
        cur_kv = _clone_kv(base_kv, expand_b=1)

        # Explicitly simulate left-to-right hidden state on prefix words w_1..w_{k-1}.
        prefix_toks = [VOCAB.qry_id]
        for w_idx in range(len(words) - 1):
            feed = prefix_toks + VOCAB.encode_text(words[w_idx]) + [VOCAB.io_id]
            prefix_toks = []
            feed_t = torch.tensor(feed, dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                logits, cur_kv = model.forward_cached(feed_t, past_kv=cur_kv)
            next_tok = int(logits[0, -1].argmax().item())
            for _ in range(max_word_len):
                if next_tok in stop_mask_ids:
                    break
                step_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    logits, cur_kv = model.forward_cached(step_t, past_kv=cur_kv)
                next_tok = int(logits[0, -1].argmax().item())
            # Always feed space after prefix output word before the next input word.
            prefix_toks = [VOCAB.space_id]

        # Feed the final target word prompt and run exact KV-cached beam search.
        last_feed = prefix_toks + VOCAB.encode_text(words[-1]) + [VOCAB.io_id]
        last_t = torch.tensor(last_feed, dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
            first_logits, cur_kv = model.forward_cached(last_t, past_kv=cur_kv)

        first_lp = F.log_softmax(first_logits[0, -1].float(), dim=-1)
        top_scores, top_toks = torch.topk(first_lp, k=beam_size)

        beam_kv = _clone_kv(cur_kv, expand_b=beam_size)
        seqs = top_toks.unsqueeze(1)  # (beam, 1)
        scores = top_scores
        finished = top_toks.eq(VOCAB.eos_id) | top_toks.eq(VOCAB.space_id)
        cur_tok = top_toks.unsqueeze(1)

        for _ in range(max_word_len - 1):
            if finished.all():
                break
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                step_logits, beam_kv = model.forward_cached(cur_tok, past_kv=beam_kv)
            lp = F.log_softmax(step_logits[:, -1, :].float(), dim=-1)
            if finished.any():
                lp = lp.masked_fill(finished.unsqueeze(-1), -1e9)
                lp[:, VOCAB.pad_id] = torch.where(finished, torch.zeros_like(scores), lp[:, VOCAB.pad_id])

            cand = scores.unsqueeze(-1) + lp
            top_s, top_idx = torch.topk(cand.view(-1), k=beam_size)
            b_idx = top_idx // vocab_size
            t_idx = top_idx % vocab_size

            seqs = torch.cat([seqs[b_idx], t_idx.unsqueeze(1)], dim=1)
            scores = top_s
            finished = finished[b_idx] | t_idx.eq(VOCAB.eos_id) | t_idx.eq(VOCAB.space_id)
            beam_kv = [(k[b_idx], v[b_idx]) for k, v in beam_kv]
            cur_tok = t_idx.unsqueeze(1)

        cands: list[tuple[str, float]] = []
        seqs_cpu = seqs.cpu().tolist()
        scores_cpu = scores.cpu().tolist()
        for b in range(beam_size):
            chars = []
            for tid_tok in seqs_cpu[b]:
                if tid_tok in (VOCAB.eos_id, VOCAB.space_id, VOCAB.pad_id):
                    break
                if tid_tok >= len(VOCAB.itos) or tid_tok < 8:
                    continue
                chars.append(VOCAB.itos[tid_tok])
            cands.append(("".join(chars), float(scores_cpu[b])))
        all_query_beams.append(cands)

    return all_query_beams


def permute_supports_det(supports: list[tuple[str, str]], task_id: str, perm_idx: int) -> list[tuple[str, str]]:
    if perm_idx == 0:
        return list(supports)
    h = int(hashlib.md5(f"{task_id}_{perm_idx}".encode("utf-8")).hexdigest()[:8], 16)
    out = list(supports)
    random.Random(h).shuffle(out)
    return out


def predict_causal_dataframe(
    model: CausalRoPETransformer,
    query_df: pd.DataFrame,
    support_lookup: dict[str, list[tuple[str, str]]],
    device: torch.device,
    amp_dtype: torch.dtype,
    beam_size: int = 8,
    tta_perms: int = 1,
    top_k: int = 8,
) -> pd.DataFrame:
    """Decode all queries grouped by task_id with shared support KV-cache and 2-GPU parallelism."""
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

    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    gpu_models: list[tuple[torch.device, CausalRoPETransformer]] = []
    if n_gpus > 1:
        gpu_models.append((torch.device("cuda:0"), model))
        for g in range(1, n_gpus):
            dev_g = torch.device(f"cuda:{g}")
            gpu_models.append((dev_g, copy.deepcopy(model).to(dev_g).eval()))

    shift = -math.log(tta_perms)
    per_row_raw: dict[str, list[tuple[str, float]]] = {}
    row_meta: dict[str, tuple[str, str, str]] = {}
    for tid_s, q_items in task_groups:
        for rid, q_in, st in q_items:
            per_row_raw[rid] = []
            row_meta[rid] = (tid_s, q_in, st)

    def _run_slice(
        dev_g: torch.device,
        mod_g: CausalRoPETransformer,
        sub_groups: list[tuple[str, list[tuple[str, str, str]]]],
        show_pbar: bool,
    ) -> list[tuple[str, list[tuple[str, float]]]]:
        out_list = []
        it = tqdm(sub_groups, desc=f"Causal KV-decode ({tta_perms}x TTA)", leave=False) if show_pbar else sub_groups
        for tid_s, q_items in it:
            q_ins = [q[1] for q in q_items]
            base_sup = support_lookup[tid_s]
            acc: list[list[tuple[str, float]]] = [[] for _ in q_items]
            for p_idx in range(tta_perms):
                sup_p = permute_supports_det(base_sup, tid_s, p_idx)
                beams_list = decode_task_queries_cached(
                    mod_g, sup_p, q_ins, device=dev_g, amp_dtype=amp_dtype, beam_size=beam_size
                )
                for qi, b_cands in enumerate(beams_list):
                    acc[qi].extend([(c, lp + shift) for c, lp in b_cands])
            for (rid, _, _), raw_c in zip(q_items, acc):
                out_list.append((rid, raw_c))
        return out_list

    if len(gpu_models) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_models)) as ex:
            futs = [
                ex.submit(_run_slice, gpu_models[g][0], gpu_models[g][1], task_groups[g :: len(gpu_models)], g == 0)
                for g in range(len(gpu_models))
            ]
            for fut in futs:
                for rid, raw_c in fut.result():
                    per_row_raw[rid].extend(raw_c)
    else:
        for rid, raw_c in _run_slice(device, model, task_groups, True):
            per_row_raw[rid].extend(raw_c)

    records = []
    for rid in query_df["row_id"].astype(str).tolist():
        tid_s, q_in, st = row_meta[rid]
        agg = aggregate_candidates_logsumexp(per_row_raw[rid], fallback_word=q_in.split()[-1], top_k=top_k)
        for rank, (cand, lp) in enumerate(agg, start=1):
            records.append(
                {
                    "row_id": rid,
                    "task_id": tid_s,
                    "split_type": st,
                    "rank": rank,
                    "candidate": cand,
                    "log_prob": float(lp),
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Word-Aligned Packed Causal RoPE/SwiGLU/GQA Meta-Learner.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--exp-id", type=str, default="exp04_decoder_rope_f0")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--samples-per-epoch", type=int, default=49000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--beam-size", type=int, default=8)
    parser.add_argument("--tta-perms", type=int, default=4)
    parser.add_argument("--eval-max-tasks", type=int, default=250, help="Fast mid-epoch val tasks cap.")
    parser.add_argument("--max-hours", type=float, default=9.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ckpt", type=Path, default=None)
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
    filtered_train_tasks = {
        tid: (train_tasks[tid][:10] if tid in val_tr_tids else train_tasks[tid]) for tid in train_tids
    }

    val_support_lookup: dict[str, list[tuple[str, str]]] = {}
    for tid in val_t_dev["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:6]]
    for tid in val_tr_df["task_id"].unique():
        val_support_lookup[str(tid)] = [(inp, out) for _, inp, out in train_tasks[str(tid)][:10]]

    ckpt_dir = CHECKPOINTS_DIR / args.exp_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.ckpt if (args.eval_only and args.ckpt is not None) else (ckpt_dir / "best.pt")
    last_ckpt = args.ckpt if (args.resume and args.ckpt is not None) else (ckpt_dir / "last.pt")

    if args.eval_only:
        init_ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
        cfg = init_ckpt["config"]
        args.d_model = int(cfg["d_model"])
        args.n_layers = int(cfg["n_layers"])
        args.n_heads = int(cfg["n_heads"])
        args.n_kv_heads = int(cfg["n_kv_heads"])
        args.d_ff = int(cfg["d_ff"])
        args.max_len = int(cfg["max_len"])

    model = CausalRoPETransformer(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_len=args.max_len + 256,
    ).to(device)
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    train_model: nn.Module = nn.DataParallel(model) if n_gpus > 1 else model
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.exp_id}] WordAligned CausalRoPETransformer params={n_params:,} gpus={n_gpus} amp={amp_dtype}", flush=True)

    val_truth_df = pd.concat([val_t_dev, val_tr_df], ignore_index=True)

    if not args.eval_only:
        ds = WordAlignedCausalDataset(
            task_ids=train_tids,
            train_tasks=filtered_train_tasks,
            samples_per_epoch=args.samples_per_epoch,
            max_len=args.max_len,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_causal,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
        total_steps = max(1, (len(loader) // args.grad_accum) * args.epochs)
        warmup = max(150, int(0.04 * total_steps))

        def lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # Stratified mid-epoch validation subset (fast ~20s check every epoch with KV-cache).
        t_tids = sorted(val_t_dev["task_id"].unique())[: args.eval_max_tasks]
        tr_tids = sorted(val_tr_df["task_id"].unique())[: max(30, args.eval_max_tasks // 4)]
        mid_val_df = pd.concat(
            [val_t_dev[val_t_dev["task_id"].isin(t_tids)], val_tr_df[val_tr_df["task_id"].isin(tr_tids)]],
            ignore_index=True,
        )

        best_acc2 = -1.0
        start_epoch = 1
        if args.resume and last_ckpt.exists():
            st = torch.load(last_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(st["model_state_dict"])
            optimizer.load_state_dict(st["optimizer_state_dict"])
            scheduler.load_state_dict(st["scheduler_state_dict"])
            best_acc2 = float(st.get("best_lb_proxy_acc2", -1.0))
            start_epoch = int(st["epoch"]) + 1
            print(f"[{args.exp_id}] Resumed from {last_ckpt} at epoch {start_epoch}", flush=True)

        model_cfg = {
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "n_kv_heads": args.n_kv_heads,
            "d_ff": args.d_ff,
            "max_len": args.max_len,
        }
        t_start = time.time()

        for epoch in range(start_epoch, args.epochs + 1):
            elapsed_h = (time.time() - t_start) / 3600.0
            if elapsed_h >= args.max_hours and best_ckpt.exists():
                print(f"[{args.exp_id}] Hit --max-hours={args.max_hours:.1f}h; running final TTA eval.", flush=True)
                break
            ds.set_epoch(epoch)
            train_model.train()
            optimizer.zero_grad(set_to_none=True)
            run_loss, nb = 0.0, 0

            for step_idx, (inp, lbl, wts) in enumerate(tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False), start=1):
                inp = inp.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                wts = wts.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=amp_dtype):
                    logits = train_model(inp)
                    per_tok = F.cross_entropy(
                        logits.float().reshape(-1, VOCAB.vocab_size),
                        lbl.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    w_flat = wts.reshape(-1)
                    loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)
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
                mid_val_df,
                val_support_lookup,
                device=device,
                amp_dtype=amp_dtype,
                beam_size=min(6, args.beam_size),
                tta_perms=1,
            )
            m = evaluate_candidates(q_cands, mid_val_df)
            score = m.get("lb_proxy_acc2", m["acc2"])
            el_m = (time.time() - t_start) / 60.0
            print(
                f"Epoch {epoch:02d} ({el_m:5.1f}m) | loss={run_loss/max(nb,1):.4f} | "
                f"T_acc1={m.get('t_acc1',0):.4f} T_acc2={m.get('t_acc2',0):.4f} "
                f"TR_acc2={m.get('tr_acc2',0):.4f} LB_proxy={score:.4f} | "
                f"len1={m.get('len1_acc2',0):.4f} len4p={m.get('len4p_acc2',0):.4f}",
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
    )
    meta = {
        "exp_id": args.exp_id,
        "model_family": "decoder_rope_word_aligned",
        "decoding_mode": "word_aligned_causal_cot",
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
    print(f"\n[{args.exp_id}] Final TTA={args.tta_perms}x OOF metrics: {json.dumps(final_metrics, indent=2)}", flush=True)
    print(f"Saved submission: {sub_path}", flush=True)


if __name__ == "__main__":
    main()
