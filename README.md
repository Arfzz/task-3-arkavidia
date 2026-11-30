# Task-3 Arkavidia (Datavidia 11.0): Stateful Cipher Machines

Meta-learning and neuro-symbolic sequence modeling pipeline for **Task-3 Datavidia 11.0**: inferring hidden left-to-right stateful cipher rules from 6 to 13 labeled support sentences and predicting the encrypted last word of 4,700 test queries evaluated by **Accuracy@2**.

## Problem Summary
- **Training set (`Data/train.csv`)**: 30,600 cipher machines (`TR00000`..`TR30599`) x 13 labeled sentences (397,800 rows).
- **Test set (`Data/test.csv`)**: 1,000 cipher machines with 4,700 queries total:
  - 850 unseen `T` machines: 6 `support` sentences + 5 `query` sentences (4,250 queries = 90.43% of LB).
  - 150 seen `TR` machines (present in `train.csv` with 13 labeled sentences): 3 `query` sentences each (450 queries = 9.57% of LB).
- **Key verified invariants**:
  - 100% deterministic left-to-right machines; spaces never change (exact word count preserved).
  - 100% of test queries (4,700 / 4,700) ask for a target last word that never appears in that machine's support set.
  - Shared 300-word artificial input vocabulary (`19` lowercase letters); output uses all `26` lowercase letters (`a..z`).
  - Metric: **Accuracy@2** (`1[y == pred_1 or y == pred_2]`).

## Quick Start (Local CPU EDA + Cloud GPU Training)

```bash
git clone https://github.com/Arfzz/task-3-arkavidia.git
cd task-3-arkavidia
pip install -r requirements.txt
```

Or open [notebooks/01_eda_and_pipeline_runner.ipynb](./notebooks/01_eda_and_pipeline_runner.ipynb) directly on Kaggle GPU (T4x2 / P100) or Google Colab (L4 / A100).

### Pipeline Execution Order

```bash
# Phase 0: Full dataset audit + canonical 5-fold task_id splits (T_val & TR_val)
python src/00_eda_audit.py --data-dir Data

# Phase 0B: Per-machine support symbolic invariants + fast CPU baseline submission
python src/02_symbolic_invariants.py --data-dir Data --emit-baseline

# Phase 1: Character-level Encoder-Decoder (direct last-word mode, GPU)
python src/03_train_encdec.py --data-dir Data --mode last_word --fold 0 --exp-id exp02_encdec_last_f0

# Phase 2A: Character-level Encoder-Decoder (full-sentence CoT state-tracking mode, GPU)
python src/03_train_encdec.py --data-dir Data --mode full_sentence --fold 0 --exp-id exp03_encdec_cot_f0

# Phase 2B: Packed Causal Decoder-Only RoPE/SwiGLU Transformer (GPU)
python src/04_train_decoder_rope.py --data-dir Data --fold 0 --exp-id exp04_decoder_rope_f0

# Phase 2C: Pretrained ByT5 Meta-Learner for compositional OOD generalization (GPU)
python src/05_train_byt5.py --data-dir Data --model-name google/byt5-small --fold 0 --exp-id exp05_byt5_small_f0

# Phase 3: Leave-One-Out Test-Time Training (TTT) + Support-Permutation TTA (GPU)
python src/06_ttt_adapt.py --data-dir Data --ckpt checkpoints/exp02_encdec_last_f0/best.pt --exp-id exp06_encdec_ttt_f0

# Phase 4: Cross-Model Candidate Pooling, Calibration, Symbolic Reranking & Acc@2 Ensembling
python src/07_ensemble_acc2.py --data-dir Data --exps exp02_encdec_last_f0 exp03_encdec_cot_f0 exp04_decoder_rope_f0 exp05_byt5_small_f0

# Mandatory Pre-Upload Gatekeeper
python .agents/skills/submission-verifier/scripts/verify_submission.py \
  --sub submissions/sub_exp07_ensemble.csv \
  --sample Data/sample_submission.csv \
  --invariants cache/features/test_invariants.parquet
```

## Key Documentation
- Mission & 48h roadmap: [goals.md](./goals.md)
- Operating protocol & artifact contracts: [AGENTS.md](./AGENTS.md)
- Competition spec & verified data schema: [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md)
- Modeling & neuro-symbolic strategy playbook: [docs/STRATEGY_PLAYBOOK.md](./docs/STRATEGY_PLAYBOOK.md)
- Leak-free validation & error analysis protocol: [docs/VALIDATION_AND_ERROR_ANALYSIS.md](./docs/VALIDATION_AND_ERROR_ANALYSIS.md)
- Compute, architecture registry & pipeline contracts: [docs/COMPUTE_AND_PIPELINE.md](./docs/COMPUTE_AND_PIPELINE.md)
- Experiment ledger & provenance log: [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md)
