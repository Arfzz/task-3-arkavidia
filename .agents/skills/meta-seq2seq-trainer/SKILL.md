---
name: meta-seq2seq-trainer
description: >-
  Trains character-level meta-learning Transformers (Encoder-Decoder direct
  last-word, Encoder-Decoder full-sentence CoT, and Packed Causal RoPE/SwiGLU)
  on Cloud GPU for Task-3 Datavidia 11.0.
---

# Character-Level Meta-Learning Transformer Training

## 1. Core Architectural Rules

1. **Character-level vocabulary only** (`src/config.py`: `35` tokens = special tokens + space + `a..z`). Never use BPE or WordPiece subword tokenizers.
2. **Zero-truncation context sizing**:
   - `T` tasks (`6` supports + query): up to `1,024` tokens.
   - `TR` tasks (`13` supports + query): up to `2,048` tokens. Always ensure positional encodings (`RoPE` or sinusoidal/learned up to `2,048`) support `TR` without clipping support sentences!
3. **Dynamic combinatorial episode sampling (`src/data_utils.py`)**:
   - Sample `K = 6` supports with prob `0.70`, `K in {5, 7, 8}` with `0.15`, `K in {10, 11, 12}` with `0.15`.
   - Shuffle support order every training example.
   - Sample prefixes `w_1..w_j` from held-out rows of the same task whose last word `w_j` never appears in the sampled supports, matching the `~22%` 1-word query distribution.

## 2. Three Complementary From-Scratch Families

- **Family 1 (`src/03_train_encdec.py --mode last_word`)**: Bidirectional encoder over supports + query; decoder emits `out(w_k)` directly with `beam = 8`.
- **Family 2 (`src/03_train_encdec.py --mode full_sentence`)**: Bidirectional encoder; decoder generates full encrypted query `out(w_1) ... out(w_k)` left-to-right (explicit state tracking), then extracts and `logsumexp`-aggregates the final word across `beam = 12`.
- **Family 3 (`src/04_train_decoder_rope.py`)**: Causal RoPE + SwiGLU + GQA decoder packing `[support_1 .. support_K | query_1 .. query_M]` up to `2,048` tokens, applying cross-entropy loss to every output token after early supports and all queries.

## 3. Cloud GPU Efficiency Defaults

- Enable `bf16` AMP on L4/A100 (`fp16` + `GradScaler` on T4/P100), PyTorch 2.x Flash/Memory-Efficient SDPA, cosine LR decay with linear warmup (`3%`), AdamW (`betas=(0.9, 0.98)`, `wd=0.01`), gradient clipping `1.0`, and `label_smoothing = 0.0` (avoid distorting beam log-probabilities needed for `Accuracy@2` calibration!).
- Save best checkpoint by **Fold-0 `T_val` exact `Acc@2`**, and export standardized `oof_candidates.parquet`, `test_candidates.parquet`, and `meta.json`.
