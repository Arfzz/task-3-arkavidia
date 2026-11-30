# Competition Specification & Verified Data Schema: Task-3 Datavidia 11.0

Sources: `Task-guidelines/` competition screenshots (Overview, Description, Data, Evaluation) and direct forensic inspection of `Data/train.csv`, `Data/test.csv`, and `Data/sample_submission.csv`.

---

## 1. Problem Overview

Each `task_id` represents one unique deterministic cipher machine with internal memory:

- **Reading direction**: Left to right, character by character, including spaces.
- **Memory (Statefulness)**: The encrypted output of a word can depend on preceding words and characters in the same sentence. A simple static letter substitution table cannot explain a machine.
- **Spaces**: Never altered. A sentence with $n$ words always maps to an output sentence with $n$ words.
- **Vocabulary**: All input words are artificial (`300` unique words shared 100% between train and test), so natural-language dictionaries do not help.
- **Alphabets**:
  - Input: `19` lowercase letters (`a e i o u p t k b d g m n s l r w y h`) plus space.
  - Output: All `26` lowercase ASCII letters (`a`..`z`) plus space.
- **Task objective**: Given labeled `support` sentences for a machine, predict the cipher of the **last word** of each `query` sentence.

---

## 2. Dataset Structure & Verified Counts

| File | Rows | Columns | Verified Details |
| :--- | :---: | :--- | :--- |
| `Data/train.csv` | `397,800` | `task_id, row_id, input, output` | `30,600` machines (`TR00000`..`TR30599`), exactly `13` rows per machine (`_00`..`_12`), `0` nulls. |
| `Data/test.csv` | `9,800` | `task_id, row_id, role, input, output` | `1,000` machines: `5,100` `support` rows + `4,700` `query` rows (`output` empty on `query`). |
| `Data/sample_submission.csv` | `4,700` | `row_id, pred_1, pred_2` | Exact query `row_id` order matching `test.csv`; baseline copies the unencrypted last word. |

### Test Machine Split (Critical LB Composition)

| Machine Type | `task_id` Prefix | Machines | Labeled Support Source | Queries / Machine | Total Queries | LB Share |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Unseen machine** | `T` (e.g., `T10081`) | `850` | `6` `support` rows (`_s00`..`_s05`) in `test.csv` | `5` (`_q0`..`_q4`) | `4,250` | **90.43%** |
| **Seen train machine** | `TR` (e.g., `TR00021`) | `150` | `13` rows (`_00`..`_12`) in `train.csv` | `3` (`_x0`..`_x2`) | `450` | **9.57%** |
| **Total** | | `1,000` | | | `4,700` | **100.00%** |

---

## 3. Verified Structural & Statistical Findings

1. **Train Row Partitioning Mirrors Test**:
   - In `train.csv`, rows `_00.._07` have `5..8` words (`mean 7.45`), identical in length distribution to `test.csv` `T` supports (`5..8` words, `median 8`).
   - Rows `_08.._12` have `1..7` words (`mean 3.71`), identical to `test.csv` queries (`1..7` words, `median 3`).
2. **Zero Target-Word Overlap (100% Unseen Last Word)**:
   - `test.csv` `T` queries: `0 / 4,250` (`0.00%`) target last words appear in their 6 support sentences.
   - `test.csv` `TR` queries: `0 / 450` (`0.00%`) target last words appear in their 13 `train.csv` rows.
   - `train.csv` rows `_08.._12` vs `_00.._07`: `0 / 10,000` (`0.00%`, first 2,000 tasks checked) target last words appear in `_00.._07`.
   - Context-word overlap (non-last words of query appearing in support): `45.83%` on `test_T`, `49.63%` on `train` `_08.._12`.
3. **Query Length Distribution (`test.csv`, `n = 4,700`)**:
   - `1` word (initial state `s_0`, zero preceding context): `1,045` (`22.23%`: `939` in `T`, `106` in `TR`).
   - `2` words: `670` (`14.26%`); `3` words: `644` (`13.70%`); `4` words: `681` (`14.49%`); `5` words: `619` (`13.17%`); `6` words: `539` (`11.47%`); `7` words: `502` (`10.68%`).
4. **Character & Context Sequence Lengths**:
   - Packed `T` support pairs (`6` rows): `min 545`, `median 692`, `p99 873`, `max 936` chars.
   - Packed `TR` support pairs (`13` rows): `min 826`, `median 1,164`, `p99 1,483`, `max 1,683` chars.
   - Input word length: `3..9` chars (`median 6`).
   - Output word length: `1..20` chars (`median 7`, `p99 13`).
5. **Determinism & Observed Rule Families**:
   - Exact-prefix determinism: `1,296 / 1,296` (`100.00%`, `0` conflicts).
   - Observed compositional primitives include: state-switched consonant/vowel substitution, cyclic vowel shift, first-syllable rotation or copy-to-end, prefix reduplication, `<last_vowel> + n` suffixing, letter insertion/deletion, word reversal, and odd-length palindrome mirroring (`w + rev(w[:-1])`).
   - Compositional shift between `train` (`30,600`) and `test_T` (`850`):
     - `same_len`: `18.84%` train vs `15.88%` test_T.
     - `const_diff_+2`: `6.00%` train vs `5.29%` test_T.
     - `all_palindrome`: `0.00%` train (`123` train tasks have `>= 3` palindrome words conditionally) vs `0.35%` (`3` tasks: `T10081`, `T35135`, `T35416`) in test_T.
     - `p95` task length ratio `mean(len_out / len_in)`: `1.499` train vs `1.593` test_T.

---

## 4. Evaluation Metric & Submission Contract

$$\text{Accuracy@2} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\!\left[y_i = a_i \;\lor\; y_i = b_i\right]$$

where $N = 4,700$, $y_i$ is the ground-truth cipher of query $i$'s last word, and $(a_i, b_i)$ are `pred_1` and `pred_2`.

- Case-sensitive exact match (`a`..`z`); leading and trailing spaces are ignored; empty predictions count as wrong.
- Every `row_id` must appear exactly once; row order does not affect scoring, though matching `sample_submission.csv` order is enforced by our verifier.
- Both guesses may be equal per Kaggle rules, but emitting two distinct top-posterior guesses strictly dominates duplicating `pred_1` whenever model uncertainty is non-zero.
