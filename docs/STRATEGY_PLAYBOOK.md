# Strategy Playbook: Winning Task-3 Datavidia 11.0 (Stateful Cipher Meta-Learning)

This playbook documents our 4-pillar architecture for solving few-shot stateful cipher transduction under **Accuracy@2**, built directly around verified properties of `Data/train.csv` and `Data/test.csv`.

---

## Core Diagnosis: Why Standard Baselines Underperform Here

1. **Word-Level Memorization Scores 0.0000**: In `test.csv`, `0 / 4,700` target last words appear in their machine's support set. Any model must infer character-level rules and state transitions, not memorize word pairs.
2. **Static Substitution Fails**: Within a single machine, identical words produce `2` to `8` distinct cipher outputs depending on left-to-right history (`word_only` consistency is only `35.51%`).
3. **Subword Tokenizers (BPE / WordPiece) Destroy Character Rules**: Rules operate on individual letters, vowels, syllables, insertions, deletions, reversals, and palindromes. Subword tokenization breaks character alignment and makes letter-level induction unnecessarily noisy. **Character-level or byte-level tokenization is mandatory.**
4. **Compositional OOD Shift Exists**: `train.csv` has `0` 100%-palindrome machines (`123` conditional palindrome machines), while `test_T` has `3` 100%-palindrome machines (`T10081`, `T35135`, `T35416`) and a slightly higher `p95` expansion ratio (`1.593` vs `1.499`). Pure in-distribution neural weights benefit substantially from **Test-Time Training (TTT)**, **pretrained `ByT5`**, and **symbolic invariant reranking**.
5. **Accuracy@2 Rewards Calibrated Top-2 Diversity**: Emitting `pred_1 == pred_2` wastes the second slot whenever uncertainty exists. Combining diverse candidate pools via exact cross-model teacher-forced rescoring directly optimizes `P(y in {pred_1, pred_2})`.

---

## Pillar 1: Character-Level Tokenization & Dynamic Combinatorial Meta-Training

### Compact Exact Character Vocabulary (34 Tokens)
Every character in both train and test fits in a tiny 34-token vocabulary:
- Special tokens (`7`): `<PAD>`, `<BOS>`, `<EOS>`, `<SUP>`, `<IO>`, `<QRY>`, `<MODE_LAST>`, `<MODE_FULL>` (35 tokens total including space and `a..z`).
- Space (`' '`) + lowercase ASCII `'a'..'z'` (`27` chars).

### Exact Zero-Truncation Context Packing
Pack each episode cleanly as:
```text
<SUP> in_1 <IO> out_1 <SUP> in_2 <IO> out_2 ... <SUP> in_K <IO> out_K <QRY> q_in
```
- For `T` machines (`K = 6` supports + 1 query): `~580..980` tokens (fits comfortably in `max_src_len = 1,024`).
- For `TR` machines (`K = 13` supports + 1 query): `~860..1,750` tokens (fits comfortably in `max_src_len = 2,048`).
- **Word-boundary & character-position awareness**: Because spaces separate words and state often tracks word index or character offset, explicit character-level embeddings with RoPE (or learned + relative bias) preserve exact positions without subword distortion.

### Dynamic Combinatorial Episode Sampler (Anti-Overfitting Engine)
Each of the `30,600` training tasks has `13` full labeled sentences (`_00.._07` long + `_08.._12` query-style). Instead of statically pairing `_00.._05 -> _08.._12`, dynamically construct episodes on every training step:
1. **Support count sampling**: Sample `K = 6` with probability `0.70` (matching `T`, 90.43% of LB), `K in {5, 7, 8}` with `0.15`, and `K in {10, 11, 12}` with `0.15` (matching `TR`, 9.57% of LB).
2. **Support order shuffling**: Randomly permute the `K` chosen support sentences every step so the model learns order invariance over the support set.
3. **Strict unseen-last-word prefix truncation**: Pick a held-out sentence `s_q = w_1 ... w_m` from the remaining `13 - K` rows, choose any prefix `w_1 ... w_j` (`1 <= j <= m`) whose last word `w_j` does **not** appear in the sampled `K` supports, and train to predict either `out(w_j)` (`last_word` mode) or `out(w_1) ... out(w_j)` (`full_sentence` mode).
4. **Weighted length matching**: Keep ~22% of sampled training queries at length `1` (matching the verified `22.23%` 1-word query share in `test.csv`).

---

## Pillar 2: Four Orthogonal Neural Meta-Learning Families

Diversity in inductive bias and decoding paradigm drives large `Accuracy@2` gains when combined via candidate pooling and rescoring:

### Family 1: `encdec_last` (Bidirectional Character Encoder-Decoder, Direct Last Word)
- **Architecture**: Pre-LN Transformer Encoder (`8` layers, `d_model = 512`, `8` heads, SwiGLU FFN, RoPE or learned positional encoding, FlashAttention SDPA) + Transformer Decoder (`6` layers, cross-attending to all support & query encoder states).
- **Strength**: Bidirectional self-attention across all `K` support pairs lets the encoder directly compare multiple occurrences of the same word across different sentences to reverse-engineer the hidden state machine. Beam search (`beam = 8`) devotes 100% of its budget to the target last word `out(w_k)` (`1..20` tokens).

### Family 2: `encdec_cot_full` (Bidirectional Character Encoder-Decoder, Full-Sentence CoT State Tracking)
- **Architecture**: Same backbone scale as Family 1, trained to autoregressively generate the **entire encrypted query sentence** `out(w_1) out(w_2) ... out(w_k)` from left to right, then extract the final space-delimited token `out(w_k)`.
- **Strength**: Generating `out(w_1) ... out(w_{k-1})` acts as explicit left-to-right state simulation! Remember `45.83%` of non-last words in `test_T` queries appear in the support set; emitting their ciphers anchors the exact hidden state trajectory right up to `w_k`.
- **Decoding nuance**: When extracting top-`K` unique last-word candidates from full-sentence beam search (`beam = 12`), aggregate probabilities of beams that share the same final word `out(w_k)` via `logsumexp` marginalization over prefix cipher paths!

### Family 3: `decoder_only_rope` (Packed Multi-Sentence Causal RoPE/SwiGLU/GQA Transformer)
- **Architecture**: Modern causal character Transformer (`12` layers, `d_model = 512`, `8` query heads / `4` KV heads, RMSNorm, RoPE with base `10000`, SwiGLU FFN, FlashAttention SDPA, `~42M` params).
- **Strength**: Packs `[support_1 .. support_K | query_1 .. query_M]` into a single causal sequence (`max_len = 2,048`) and computes teacher-forced cross-entropy loss across **every output word of later support sentences AND all query sentences** simultaneously!
  - Trains on 5x to 10x more target tokens per GPU step than single-query Encoder-Decoder.
  - RoPE extrapolates smoothly between `K = 6` (`T`, ~750 chars) and `K = 13` (`TR`, ~1,300 chars).
  - Causal left-to-right induction provides genuine architectural orthogonality to bidirectional cross-attention encoders.

### Family 4: `byt5_meta` (Pretrained `google/byt5-small` / `google/byt5-base` Fine-Tuning)
- **Architecture**: Pretrained byte-level T5 (`google/byt5-small`, 300M params, encoder-heavy 12-enc / 4-dec design; or `byt5-base` on A100/L4).
- **Strength**: Pretrained on diverse morphological, phonological, and string-transformation patterns across 100+ languages at raw UTF-8 byte resolution. Brings strong out-of-distribution priors for copying, reversing, mirroring/palindromes, affixation, and consonant/vowel mutations on novel rule combinations like `T10081`.

---

## Pillar 3: Support-Permutation TTA & Leave-One-Out Test-Time Training (TTT)

### 3A. Support-Order Permutation TTA (Zero Training Cost, Pure Variance Reduction)
Because a machine's `K` support sentences form an unordered set, presenting them in `P = 4` to `8` distinct permutations shifts encoder/causal attention patterns slightly. For each query `i`, run decoding across `P` permutations (or rescore union candidates across `P` permutations) and average exact candidate probabilities:
$$P_{\text{TTA}}(y \mid x_i, S_i) = \frac{1}{P} \sum_{p=1}^{P} P(y \mid x_i, \pi_p(S_i))$$

### 3B. Leave-One-Out Test-Time Training (TTT) for Unseen & OOD Machines
For any single test machine with `K` labeled support sentences (`K = 6` for `T`, `K = 13` for `TR`):
1. Build `K` leave-one-out adaptation episodes: for each `j in 1..K`, condition on `S \ {s_j}` and predict the full output sentence `out(s_j)` (or all word prefixes of `s_j`).
2. Starting from the base meta-learner checkpoint (fresh copy or lightweight LoRA adapter per machine so tasks never bleed into each other!), run `5` to `15` gradient steps with small learning rate (`lr = 1e-4` to `5e-4`), weight decay / L2 anchor toward base weights, and gradient clipping (`1.0`).
3. Decode all queries of that machine using the adapted weights on the full `K` supports, then reset weights for the next machine.
4. **Why this unlocks compositional OOD machines (like `T10081` palindrome)**: Even if the base model hesitates between conditional and unconditional palindrome rules, 6 leave-one-out support examples where 100% of words are palindromes rapidly lock the adapted weights onto that machine's exact rule!
5. **Selective Gating**: Validate on Fold-0 `T_val` whether uniform TTT or entropy/loss-gated TTT (adapt harder/higher-entropy tasks with more steps) yields the highest OOF `Accuracy@2`.

### 3C. Dedicated `TR` Regime Handling (150 Seen Machines, 9.57% of LB)
For the `150` `TR` test tasks:
- Provide ALL `13` labeled sentences from `Data/train.csv` in the context window (`max_len = 2,048`) at inference time.
- In 5-fold GroupKFold, `4` of `5` fold models saw that `TR` machine during training (and `1` fold held it out); in final inference, ensemble all folds AND apply 13-sentence leave-one-out TTT specifically tuned on `TR_val`.

---

## Pillar 4: Symbolic Invariants, Exact Cross-Model Rescoring & `Accuracy@2` Decoding

### 4A. Automated Per-Machine Symbolic Invariant Profiler (`src/02_symbolic_invariants.py`)
Across all `~45` (`T`) or `~95` (`TR`) labeled word pairs in a machine's support set, automatically detect hard support-verified invariants (requiring `100%` consistency across `>= 30` support words):
- `exact_same_len`: `len(out) == len(in)` for every support word.
- `exact_const_diff`: `len(out) - len(in) == d` constant across every support word.
- `exact_palindrome`: `out == out[::-1]` for every support word (and `exact_pal_2L_m1`: `len(out) == 2*len(in) - 1`).
- `exact_vowels_fixed` / `exact_cons_fixed`: vowels or consonants unchanged in exact positions.
- `exact_last_char` / `exact_vowel_plus_const_suffix`: e.g., every output word ends with `<last_vowel_of_in> + c` (as seen in `T10164` and `TR00006`).
- `min_len_ratio` / `max_len_ratio` and `observed_output_charset`.

### 4B. Cross-Model Union Candidate Pool & Exact Teacher-Forced Rescoring
1. Collect top-`8` beam candidates from every trained model family + TTT variant -> union pool `C_i` per query (`~10..25` unique candidate strings).
2. Run a fast batched **teacher-forced rescoring pass** of EVERY model `m` over EVERY candidate `y in C_i` (with Support-Permutation TTA!) to obtain a complete `(len(C_i), M)` matrix of exact log-probabilities `log P_m(y | x_i, S_i)` with zero missing entries.
3. Fit per-model temperature `T_m` and ensemble weights `w_m` (separately for `T` and `TR` if validated!) plus symbolic invariant compliance penalties/bonuses strictly on OOF CV to maximize exact `Accuracy@2`:
   $$P_{\text{ens}}(y \mid x_i, S_i) = \sum_{m=1}^{M} w_m \, \frac{\exp(\log P_m(y) / T_m)}{\sum_{y' \in C_i} \exp(\log P_m(y') / T_m)}$$
   Optionally train a shallow regularized **Optuna-tuned LightGBM Candidate Reranker** on OOF candidate features (`log_prob_m`, `rank_m`, `margin_m`, `model_agreement_count`, `length_invariant_match`, `palindrome_match`, `suffix_match`, `query_n_words`) evaluated strictly via nested task-grouped CV.
4. **Bayes-Optimal Distinct Top-2 Selection**:
   - `pred_1 = argmax_{y in C_i} P_ens(y)`
   - `pred_2 = argmax_{y in C_i, y != pred_1} P_ens(y)` (never empty, never duplicate when a second valid candidate exists!).
