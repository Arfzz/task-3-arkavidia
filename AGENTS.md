# AGENTS.md: Task-3 Arkavidia (Datavidia 11.0) Operating Protocol

This workspace targets a top leaderboard finish on **Task-3 Datavidia 11.0 (Stateful Cipher Machine Meta-Learning)**, predicting the encrypted last word of **4,700 test queries across 1,000 cipher machines** evaluated by **Accuracy@2**.

Read [goals.md](./goals.md) and [docs/COMPETITION_SPEC.md](./docs/COMPETITION_SPEC.md) before starting any modeling or engineering task.

---

## 1. Non-Negotiable Competition Rules & Engineering Firewall

Every agent MUST enforce these hard gates:

1. **Competition Data Only & Zero Leakage**:
   - Use ONLY `Data/train.csv`, `Data/test.csv`, and `Data/sample_submission.csv`.
   - Zero external datasets and zero manual per-query hand-editing of test predictions.
   - All `T`-machine validation MUST use **strict `task_id` GroupKFold** so no machine appears in both train and validation splits.
   - Every local validation query MUST enforce the verified test invariant: **target last word never appears in that machine's support set** (100.00% true in both `test.csv` and `train.csv` rows `_08.._12`).
   - Test-Time Training (TTT) on test tasks may read ONLY `role == "support"` labeled sentences for `T` tasks (and `train.csv` sentences for `TR` tasks), NEVER query targets.
2. **Exact Submission Contract (`Accuracy@2`)**:
   - Header MUST be exact: `row_id,pred_1,pred_2`.
   - Exact **4,700** rows covering every `row_id` in `Data/sample_submission.csv` with zero duplicates, zero NaNs, and zero empty strings (empty predictions are scored wrong; case-sensitive lowercase `a..z`; leading/trailing whitespace stripped).
   - Output alphabet is strictly lowercase ASCII `a` to `z` with no internal spaces (target is always a single word: the cipher of the query's last word).
   - Maximize `Accuracy@2` by outputting **two distinct top-posterior hypotheses (`pred_1 != pred_2`)** whenever posterior mass on `pred_1` is below 1.0.
   - Every candidate CSV MUST pass `.agents/skills/submission-verifier/scripts/verify_submission.py`.
3. **Reproducibility & Provenance**:
   - Pin random seeds (`SEED = 42`), log exact model architectures, parameter counts, pretrained checkpoint IDs (if any, e.g., `google/byt5-small`), library versions, GPU hardware, and verified CV metrics in [docs/EXPERIMENT_LOG.md](./docs/EXPERIMENT_LOG.md).
   - Never fabricate or estimate metrics. Log only numbers verified by code execution.
4. **Hardware Split**:
   - Local Windows host (16 logical CPUs, 16 GB RAM, no NVIDIA GPU) is used for authoring, fast CPU forensic EDA, symbolic invariant analysis, candidate ensembling, and submission verification.
   - Deep meta-learning training (`encdec_last`, `encdec_cot_full`, `decoder_only_rope`, `byt5_meta`, and TTT) runs on **Kaggle GPU (T4x2 / P100)** or **Google Colab (L4 / A100)**, exporting standardized candidate-score Parquet artifacts under `cache/preds/<exp_id>/`.

---

## 2. Shared Artifact & Prediction Contract

To enable clean cross-family candidate pooling, exact teacher-forced rescoring, and Bayes-optimal `Accuracy@2` ensembling, every model experiment `<exp_id>` MUST export:

1. `cache/preds/<exp_id>/oof_candidates.parquet` (on canonical CV validation queries) and `cache/preds/<exp_id>/test_candidates.parquet` (on all 4,700 test queries) with columns:
   - `row_id` (str): exact query ID
   - `task_id` (str): machine ID
   - `split_type` (str): `"T"` (unseen machine, 6 supports) or `"TR"` (seen machine, 13 supports)
   - `rank` (int): 1-indexed beam rank (`1..K`, `K >= 8`)
   - `candidate` (str): predicted cipher word (`[a-z]+`)
   - `log_prob` (float64): exact sequence log-probability under the model
2. `cache/preds/<exp_id>/meta.json`:
   - `exp_id`, `model_family`, `decoding_mode` (`last_word` or `full_sentence_cot`), `seed`, `fold_ids`, `tta_perms`, `ttt_steps`, `t_acc1`, `t_acc2`, `t_acc5`, `tr_acc1`, `tr_acc2`, `lb_proxy_acc2`, `hardware`, `versions`, `timestamp`.

---

## 3. Workspace Skills Routing

Load the matching workspace skill in `.agents/skills/` before running work in its domain:

| Task Domain | Workspace Skill |
| :--- | :--- |
| Sprint planning, subagent coordination, milestone gates, write-up tracking | `.agents/skills/competition-orchestrator/SKILL.md` |
| Cipher forensics, state-transition probing, symbolic invariants, task-fold splits | `.agents/skills/cipher-eda-forensics/SKILL.md` |
| Character-level Encoder-Decoder & Decoder-Only RoPE meta-learning training | `.agents/skills/meta-seq2seq-trainer/SKILL.md` |
| Support-permutation TTA & leave-one-out Test-Time Training (TTT) | `.agents/skills/ttt-adaptation/SKILL.md` |
| Cross-model teacher-forced rescoring, symbolic reranking, `Accuracy@2` ensembling | `.agents/skills/acc2-ensembler/SKILL.md` |
| Pre-upload submission integrity verification & leakage audit | `.agents/skills/submission-verifier/SKILL.md` |

---

## 4. Specialist Agent Roster (Subagent / Swarm Setup)

Load prompt blueprints from `.agents/agents/` when delegating via `define_subagent` + `invoke_subagent` (or `/teamwork`):

1. **`cipher-forensics-specialist`** (`.agents/agents/cipher-forensics-agent.md`): Dataset audits, canonical 5-fold `task_id` split generation, hidden-state probing, support-verified symbolic invariant detection, and fast CPU symbolic baseline.
2. **`meta-transformer-specialist`** (`.agents/agents/meta-transformer-agent.md`): From-scratch character-level Encoder-Decoder (`last_word` and `full_sentence_cot` modes) and Decoder-Only RoPE/SwiGLU meta-learning architectures with dynamic combinatorial support/query sampling.
3. **`byt5-ttt-specialist`** (`.agents/agents/byt5-ttt-agent.md`): Pretrained byte-level `ByT5` meta-fine-tuning for compositional OOD generalization, plus Leave-One-Out Test-Time Training (TTT) and Support-Permutation TTA.
4. **`acc2-ensemble-specialist`** (`.agents/agents/acc2-ensemble-agent.md`): Multi-family beam candidate unioning, cross-model exact teacher-forced rescoring, symbolic-invariant reranking, temperature calibration, and Bayes-optimal distinct top-2 (`pred_1`, `pred_2`) decoding.
5. **`qa-submission-auditor`** (`.agents/agents/qa-submission-auditor.md`): Independent red-team reviewer enforcing zero leakage, unseen-last-word validation parity, `T` vs `TR` regime separation, and `verify_submission.py` gatekeeping.
