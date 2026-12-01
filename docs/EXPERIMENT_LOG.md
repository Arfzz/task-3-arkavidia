# Experiment Log & Provenance Ledger: Task-3 Datavidia 11.0

> **Logging Rules**:
> 1. Record ONLY verified numbers produced by executed code. Never estimate or fabricate scores.
> 2. Report `T_val` (`6` unseen supports, 90.43% LB weight), `TR_val` (seen machines, 9.57% LB weight), and combined `LB-Proxy Acc@2 = 0.9043 * T_Acc@2 + 0.0957 * TR_Acc@2`.
> 3. Track `Acc@1`, `Acc@2`, `Acc@5`, `n_words=1` vs `n_words>=4` slices, exact model provenance, seeds, and GPU hardware for every experiment.

---

## 1. Benchmark & Target Ladder

| Milestone | LB-Proxy `Acc@2` | Description |
| :--- | :---: | :--- |
| Sample Submission (Identity Last Word) | `0.0000` (verified OOF) | Unencrypted last input word copied into `pred_1` and `pred_2` |
| Milestone 0 (`exp01_symbolic_base`) | `0.1397` (`0.1406` reranked) | Fast CPU per-machine invariant + char-alignment baseline |
| Milestone 1 (`exp02_encdec_last`) | Target `>= 0.65` | Character-level Encoder-Decoder (direct last-word, `beam=8`) |
| Milestone 2 (`exp03` + `exp04`) | Target `>= 0.78` | Full-sentence CoT Encoder-Decoder + Packed Causal RoPE/SwiGLU |
| Milestone 3 (`exp05` + `exp06`) | Target `>= 0.85+` | Pretrained `ByT5` + Support-Permutation TTA + Leave-One-Out TTT |
| Milestone 4 (`exp07_ensemble`) | Maximize | Cross-model exact rescoring + symbolic reranking + distinct top-2 |

---

## 2. Model Provenance & Environment Log

| Model Tag | Source / Architecture | Params | Context Len | Pretrained? | Hardware / Libs |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `symbolic_base` | `src/02_symbolic_invariants.py` | 0 | N/A | No | Local CPU (Python 3.11) |
| `encdec_last` | `src/03_train_encdec.py --mode last_word` | ~48M | 1024 / 2048 | No (from scratch) | TBD (Kaggle/Colab GPU) |
| `encdec_cot` | `src/03_train_encdec.py --mode full_sentence` | ~48M | 1024 / 2048 | No (from scratch) | TBD (Kaggle/Colab GPU) |
| `decoder_rope` | `src/04_train_decoder_rope.py` | ~42M | 2048 | No (from scratch) | TBD (Kaggle/Colab GPU) |
| `byt5_small` | `google/byt5-small` via `src/05_train_byt5.py` | ~300M | 1024 / 2048 | Yes (public HF) | TBD (Kaggle/Colab GPU) |

---

## 3. Experiment Ledger

| Exp ID | Date / Time | Model Family | Key Hypothesis / Config | `T_val` Acc@1 / **Acc@2** / Acc@5 | `TR_val` **Acc@2** | LB-Proxy **Acc@2** | Slice (`len=1` / `len>=4`) | Public LB **Acc@2** | Status | Artifact Path |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp00` | 2026-11-30 | Forensic EDA + Splits | Canonical 5-fold `task_id` splits + invariant audit (`30,600` train / `1,000` test) | - | - | - | - | - | `DONE` | `cache/splits/` |
| `exp01` | 2026-11-30 | `symbolic_base` | CPU invariant + char-alignment baseline (`identity_acc2 = 0.0000`) | `0.0952` / **`0.1396`** / `0.2086` | **`0.1406`** | **`0.1397`** | `0.1293` / `0.1410` | - | `DONE` | `cache/preds/exp01_symbolic_base/` |
| `exp01b` | 2026-11-30 | `symbolic_rerank` | Nested OOF temperature + symbolic invariant penalty (`07_ensemble_acc2.py`) | `0.0936` / **`0.1406`** / `0.2080` | **`0.1406`** | **`0.1406`** | `0.1327` / `0.1421` | - | `DONE` | `cache/preds/exp01_symbolic_reranked/` |
| `exp02` | 2026-12-01 | `encdec_last` (v1) | Old unaligned + default `nn.Embedding` init (`init_loss=443.96`, timed out Ep16) | - / **`0.0021`** / - | - | **`0.0021`** | - | - | `FAILED (FIXED)` | `task3-exp02-encdec-last-f0` |
| `exp04` | 2026-12-01 | `decoder_rope` (v2) | Fixed `std=0.02` init, word-aligned `w<IO>o` (stopped Ep2 due to deadline; Ep1 loss `2.9491`) | `0.0000` / **`0.0000`** / - | `0.0000` | **`0.0000`** | - | - | `CANCELLED` | `task3-exp04-causal-rope-f0` |
| `exp08` | 2026-12-01 | `symbolic_v2` (CPU) | 14-core CPU wrapper + integer 0/1/2 length solver + Viterbi EM + state-conditioned mixture (`40.5s`) | `0.2424` / **`0.3158`** / `0.4128` | **`0.3322`** | **`0.3174`** | `0.3320` / `0.3153` | - | `DONE` | `cache/preds/exp08_symbolic_v2/` |
| `exp08b` | 2026-12-01 | `symbolic_ens` (CPU) | Nested OOF ensemble (`exp08_symbolic_v2` + `exp01_symbolic_base` + symbolic reranking) | `0.2422` / **`0.3176`** / `0.4124` | **`0.3333`** | **`0.3191`** | `0.3333` / `0.3173` | - | `DONE` | `submissions/sub_exp08_symbolic_ens.csv` |
| `exp05` | TBD | `byt5_small` | Pretrained `google/byt5-small` meta-fine-tuned for OOD generalization | - | - | - | - | - | `PENDING` | `cache/preds/exp05_byt5_small_f0/` |
| `exp06` | TBD | `ttt_adapt` | Leave-One-Out TTT + 4x/8x Support-Permutation TTA | - | - | - | - | - | `PENDING` | `cache/preds/exp06_ttt_f0/` |
| `exp07` | TBD | `acc2_ensemble` | Union pool + exact teacher-forced rescoring + symbolic reranker | - | - | - | - | - | `PENDING` | `submissions/sub_exp07_ensemble.csv` |

---

## 4. Submission History

| Sub # | Timestamp | Exp ID | File | LB-Proxy `Acc@2` | Public LB `Acc@2` | Distinct Top-2 Rate (`pred_1 != pred_2`) | Verifier Pass? | Selected? |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | 2026-12-01 | `exp01_symbolic_reranked` | `submissions/sub_exp01_symbolic_reranked.csv` | `0.1406` | - | `100.00%` (`4700/4700`) | `PASS` | Backup |
| 1 | 2026-12-01 | `exp08_symbolic_ens` | `submissions/sub_exp08_symbolic_ens.csv` | **`0.3191`** | - | `100.00%` (`4700/4700`) | `PASS` | Current Best |

---

## 5. Forensic Discovery Notes

- **2026-11-30 (Initial Audit)**:
  - Verified exact shapes: `train.csv` `397,800` rows (`30,600` tasks x `13`), `test.csv` `9,800` rows (`850` `T` tasks x `(6 sup + 5 qry)` + `150` `TR` tasks x `3 qry` = `4,700` queries).
  - Verified `100.00%` determinism (`0` conflicts over `1,296` exact prefix matches) and `100.00%` equal word counts.
  - Verified `100.00%` unseen target last word in BOTH `test.csv` (`4,700 / 4,700`) and `train.csv` rows `_08.._12` vs `_00.._07` (`10,000 / 10,000` sampled).
  - Verified `300` shared artificial input words (`19` letters) and `26`-letter lowercase output alphabet.
  - Verified compositional OOD shift: `0` 100%-palindrome tasks in `train.csv` (`123` conditional palindrome tasks) vs `3` 100%-palindrome tasks (`T10081`, `T35135`, `T35416`) in `test_T`, plus higher `p95` expansion ratio (`1.593` vs `1.499`).
