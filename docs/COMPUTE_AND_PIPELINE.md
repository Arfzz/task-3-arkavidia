# Compute, Architecture Registry & Pipeline Contracts: Task-3 Datavidia 11.0

## 1. Hardware Split & Training Budget Estimates

- **Local Machine (Windows)**: 16 logical CPU cores, 16 GB RAM, no NVIDIA GPU.
  - Runs `src/00_eda_audit.py` (~15s), `src/02_symbolic_invariants.py` (~25s), `src/07_ensemble_acc2.py` (~10s), and `verify_submission.py` (~2s).
- **Cloud GPU (Kaggle T4x2 / P100 or Google Colab L4 / A100)**:
  - Runs all neural meta-learning training (`src/03`, `src/04`, `src/05`), Support-Permutation TTA, teacher-forced candidate rescoring, and Leave-One-Out TTT (`src/06`).
  - Always enable `torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)` and PyTorch 2.x Flash/Memory-Efficient SDPA (`F.scaled_dot_product_attention`).

### Architecture & Compute Registry

| Family Tag | Script | Backbone Spec | Params | Context Len | Est. Speed (T4 / L4 / A100) | Decoding Role |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `symbolic_base` | `02_symbolic_invariants.py` | Per-machine support invariant + char alignment stats | 0 | N/A | < 30s on CPU | Sanity anchor + symbolic reranking features |
| `encdec_last` | `03_train_encdec.py --mode last_word` | 8-enc / 6-dec Pre-LN Transformer (`d=512, h=8, ff=2048`) | ~48M | `1024` (`2048` TR) | ~2.5h (L4) / ~5h (T4) for 60k steps | Direct top-8 beam posterior on last word |
| `encdec_cot` | `03_train_encdec.py --mode full_sentence` | 8-enc / 6-dec Pre-LN Transformer (`d=512, h=8, ff=2048`) | ~48M | `1024` (`2048` TR) | ~3h (L4) / ~6h (T4) for 60k steps | Explicit left-to-right CoT state tracking |
| `decoder_rope` | `04_train_decoder_rope.py` | 12-layer Causal RoPE/SwiGLU/GQA (`d=512, h=8, kv=4`) | ~42M | `2048` native | ~2h (L4) / ~4.5h (T4) for 50k steps | Packed multi-sentence causal dense loss |
| `byt5_small` | `05_train_byt5.py` | `google/byt5-small` (pretrained byte-level T5, 12-enc/4-dec) | ~300M | `1024` (`2048` TR) | ~3h (L4) / ~1.5h (A100) | Pretrained morphological OOD prior |
| `ttt_adapt` | `06_ttt_adapt.py` | Leave-One-Out per-machine adaptation (5-15 steps) on best ckpt | Base | `1024` / `2048` | ~15-30m (L4) for 1,000 test tasks | Per-machine OOD lock-in (e.g., `T10081`) |

*Note for Kaggle T4 (`16 GB` VRAM)*: Use `fp16` with `GradScaler`, `batch_size = 16`, `grad_accum = 4` (effective batch 64), and `gradient_checkpointing` for `byt5-small`. On Colab L4 (`24 GB`) / A100 (`40/80 GB`), use native `bf16` without `GradScaler` and larger micro-batches (`32` to `64`).

---

## 2. Artifact Caching & Directory Layout

```text
Task-3-Arkavidia/
├── Data/                                 # Read-only raw competition CSVs
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── Task-guidelines/                      # Competition screenshots
├── docs/                                 # Governance, strategy, validation, logs
├── .agents/                              # Specialist subagent blueprints & skills
├── src/                                  # Modular pipeline code
│   ├── config.py                         # Paths, seeds, char vocab, constants
│   ├── data_utils.py                     # Episode packing, unseen-word sampler, metrics
│   ├── 00_eda_audit.py                   # Forensic audit + canonical 5-fold splits
│   ├── 02_symbolic_invariants.py         # Support invariant detector + CPU baseline
│   ├── 03_train_encdec.py                # Family 1 (last_word) & Family 2 (full_sentence)
│   ├── 04_train_decoder_rope.py          # Family 3 (packed causal RoPE/SwiGLU/GQA)
│   ├── 05_train_byt5.py                  # Family 4 (pretrained ByT5 fine-tuning)
│   ├── 06_ttt_adapt.py                   # Leave-One-Out TTT + Support-Permutation TTA
│   └── 07_ensemble_acc2.py               # Union pooling, calibration, reranking, Acc@2
├── notebooks/
│   └── 01_eda_and_pipeline_runner.ipynb  # Kaggle/Colab turnkey runner notebook
├── cache/
│   ├── splits/
│   │   ├── task_folds.parquet            # 30,600 task_ids -> fold 0..4 + structural family
│   │   ├── val_t_fold0.parquet           # Canonical unseen-machine T_val queries
│   │   └── val_tr_eval.parquet           # Canonical seen-machine TR_val queries
│   ├── features/
│   │   ├── train_invariants.parquet      # Per-task symbolic support invariants (30,600)
│   │   └── test_invariants.parquet       # Per-task symbolic support invariants (1,000)
│   └── preds/
│       └── <exp_id>/
│           ├── oof_candidates.parquet    # row_id, task_id, split_type, rank, candidate, log_prob
│           ├── test_candidates.parquet   # row_id, task_id, split_type, rank, candidate, log_prob
│           └── meta.json                 # Provenance, versions, hardware, verified CV metrics
├── checkpoints/                          # Best model weights (gitignored)
└── submissions/                          # Generated & verified submission CSVs
```

---

## 3. Shared Data Contracts & Alignment Invariants

1. **Candidate Parquet Schema (`oof_candidates.parquet` / `test_candidates.parquet`)**:
   - Required columns: `row_id`, `task_id`, `split_type` (`"T"` or `"TR"`), `rank` (`1..K`), `candidate` (`^[a-z]+$`), `log_prob` (`float64`, finite, `<= 0.0`).
   - Every query `row_id` MUST have at least `2` distinct candidate rows (`K >= 8` recommended).
   - No duplicate `(row_id, candidate)` rows within a single experiment's Parquet (aggregate duplicates from full-sentence CoT or TTA via `logsumexp` before saving).
2. **Submission CSV Contract (`submissions/sub_<exp_id>.csv`)**:
   - Exact header: `row_id,pred_1,pred_2`.
   - Exact `4,700` rows matching `Data/sample_submission.csv` `row_id`s with zero nulls, zero empty strings, strictly `[a-z]+`.
   - Verified by `.agents/skills/submission-verifier/scripts/verify_submission.py`.
3. **Reproducibility Logging**:
   - Every training run pins `SEED = 42` (`random`, `numpy`, `torch`, `torch.cuda.manual_seed_all`) and records `python`, `torch`, `transformers`, `lightgbm`, `optuna`, and GPU device name into `meta.json`.
