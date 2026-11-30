---
name: competition-orchestrator
description: >-
  Orchestrates the 48-hour sprint for Task-3 Datavidia 11.0 (Stateful Cipher
  Machines, Accuracy@2). Use when planning milestones, coordinating specialist
  subagents, auditing CV-to-LB parity, or enforcing pre-upload submission gates.
---

# Competition Orchestrator: Task-3 Datavidia 11.0

Use this runbook to coordinate the multi-agent workflow while preserving zero leakage, clean candidate contracts, and steady **Accuracy@2** progression.

## 1. Session Startup Checklist

1. Read [goals.md](../../../goals.md), [docs/COMPETITION_SPEC.md](../../../docs/COMPETITION_SPEC.md), and [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md).
2. Check existing cached artifacts under `cache/` (`splits/`, `features/`, `preds/`).
3. Enforce the core invariants on every experiment:
   - Strict `task_id` GroupKFold separation for unseen `T` validation (`90.43%` LB weight).
   - `100.00%` unseen target last word on all validation queries (`T_val` and `TR_val`).
   - Exact candidate Parquet schema (`row_id, task_id, split_type, rank, candidate, log_prob`) with `K >= 8` distinct `[a-z]+` hypotheses per query.

## 2. Spawning Specialist Subagents

Load exact prompts from `.agents/agents/` and invoke only specialists relevant to the active phase:

| Phase | Specialist Blueprints | Parallelizable? |
| :--- | :--- | :--- |
| Phase 0 | `cipher-forensics-agent.md` | Single focus (local CPU) |
| Phase 1 to 2 | `meta-transformer-agent.md` + `byt5-ttt-agent.md` (`byt5` branch) | Yes (parallel across GPU runs) |
| Phase 3 | `byt5-ttt-agent.md` (Leave-One-Out TTT + Support-Permutation TTA) | Yes (by checkpoint) |
| Phase 4 to 5 | `acc2-ensemble-agent.md` + `qa-submission-auditor.md` | Sequential with mandatory QA audit |

## 3. Milestone Go / No-Go Gate

Before uploading ANY submission CSV to Kaggle:
1. Run `qa-submission-auditor` leakage & truncation review.
2. Run `.agents/skills/submission-verifier/scripts/verify_submission.py --sub <csv> --sample Data/sample_submission.csv --invariants cache/features/test_invariants.parquet`.
3. Confirm nested OOF **LB-Proxy `Acc@2`** improved over the current best, distinct top-2 rate (`pred_1 != pred_2`) is high, and symbolic invariant violation rates are low (especially on `same_len`, `const_diff_+2`, and palindrome tasks like `T10081`).
4. Record verified metrics, hardware, seed, and provenance in [docs/EXPERIMENT_LOG.md](../../../docs/EXPERIMENT_LOG.md).
