---
name: ttt-adaptation
description: >-
  Pretrained ByT5 meta-fine-tuning, Support-Order Permutation TTA, and
  Leave-One-Out Test-Time Training (TTT) for unseen and compositional OOD
  cipher machines in Task-3 Datavidia 11.0.
---

# ByT5 Meta-Fine-Tuning, Support-Permutation TTA & Leave-One-Out TTT

## 1. Pretrained Byte-Level `ByT5` (`src/05_train_byt5.py`)

- Use `google/byt5-small` (Kaggle T4/P100 or Colab L4) or `google/byt5-base` (Colab A100) with `gradient_checkpointing=True` when VRAM <= 16 GB.
- Format prompt cleanly at byte level: `S: in_1 => out_1 | S: in_2 => out_2 | ... | Q: q_in` targeting `out(w_k)` (or full encrypted sentence).
- Export standardized top-8 beam candidate Parquet files matching the shared contract.

## 2. Support-Order Permutation TTA

- Support sentences form an unordered set. Generate `P = 4` to `8` deterministic permutations (seeded by `hash(task_id) + p`).
- Decode or teacher-forced rescore candidates across all `P` permutations and aggregate via probability averaging:
  `log_prob_tta(y) = logsumexp_p(log_prob_p(y)) - log(P)`.

## 3. Leave-One-Out Test-Time Training (`src/06_ttt_adapt.py`)

Target compositional OOD machines (such as `T10081`, `T35135`, `T35416` unconditional palindromes and high-expansion rules) cleanly without touching any query labels:
1. Snapshot base model weights (or freeze trunk and initialize a small rank-8/16 LoRA adapter per machine).
2. From the machine's `K` labeled support sentences (`K = 6` for `T`, `K = 13` for `TR`), build `K` leave-one-out episodes: input = `S \ {s_j}` + query `s_j`, target = `out(s_j)` (or random prefixes of `s_j`).
3. Run `5` to `15` AdamW steps (`lr = 1e-4..3e-4`, L2 anchor to base weights, grad clip `1.0`).
4. Decode all queries of that machine using ALL `K` supports, record candidates + `log_prob`, then **strictly restore base weights** before moving to the next machine.
5. Validate steps, LR, and optional entropy gating strictly on Fold-0 `T_val` before deploying on `test.csv`.
