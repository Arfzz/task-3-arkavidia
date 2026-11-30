#!/usr/bin/env python3
"""Strict pre-upload submission gatekeeper for Task-3 Datavidia 11.0 (Accuracy@2)."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

EXPECTED_ROWS = 4700
VALID_WORD_RE = re.compile(r"^[a-z]+$")


def read_submission_csv(path: Path) -> tuple[list[str], list[tuple[str, str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"Empty CSV file: {path}")
        rows = []
        for r in reader:
            if len(r) >= 3:
                rows.append((r[0].strip(), r[1].strip(), r[2].strip()))
            else:
                rows.append((r[0].strip() if r else "", "", ""))
    return header, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Task-3 Datavidia 11.0 submission CSV.")
    parser.add_argument("--sub", required=True, type=Path, help="Candidate submission CSV.")
    parser.add_argument("--sample", type=Path, default=None, help="Path to Data/sample_submission.csv.")
    parser.add_argument("--test", type=Path, default=None, help="Optional Data/test.csv for input-word checks.")
    parser.add_argument("--invariants", type=Path, default=None, help="Optional test_invariants.parquet.")
    parser.add_argument("--prev", type=Path, default=None, help="Optional previous best submission CSV for diff.")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    if not args.sub.exists():
        print(f"[FAIL] Submission file not found: {args.sub}")
        return 1

    header, rows = read_submission_csv(args.sub)
    if header != ["row_id", "pred_1", "pred_2"]:
        errors.append(f"Invalid header {header!r}; expected ['row_id', 'pred_1', 'pred_2'].")

    if len(rows) != EXPECTED_ROWS:
        errors.append(f"Row count mismatch: got {len(rows)}, expected {EXPECTED_ROWS}.")

    ids = [r[0] for r in rows]
    p1s = [r[1] for r in rows]
    p2s = [r[2] for r in rows]

    empty_ids = sum(1 for x in ids if not x)
    empty_p1 = sum(1 for x in p1s if not x)
    empty_p2 = sum(1 for x in p2s if not x)
    if empty_ids:
        errors.append(f"Found {empty_ids} empty row_id values.")
    if empty_p1:
        errors.append(f"Found {empty_p1} empty pred_1 values (empty predictions score 0).")
    if empty_p2:
        errors.append(f"Found {empty_p2} empty pred_2 values (empty predictions score 0).")

    bad_p1 = [(r[0], r[1]) for r in rows if r[1] and not VALID_WORD_RE.match(r[1])]
    bad_p2 = [(r[0], r[2]) for r in rows if r[2] and not VALID_WORD_RE.match(r[2])]
    if bad_p1:
        errors.append(f"Found {len(bad_p1)} non-[a-z]+ pred_1 values (examples: {bad_p1[:5]}).")
    if bad_p2:
        errors.append(f"Found {len(bad_p2)} non-[a-z]+ pred_2 values (examples: {bad_p2[:5]}).")

    dups = [k for k, v in Counter(ids).items() if v > 1]
    if dups:
        errors.append(f"Found {len(dups)} duplicate row_id values (examples: {dups[:5]}).")

    if args.sample is not None:
        if not args.sample.exists():
            errors.append(f"Sample submission file not found: {args.sample}")
        else:
            _, sample_rows = read_submission_csv(args.sample)
            sample_ids = [r[0] for r in sample_rows]
            missing = sorted(set(sample_ids) - set(ids))
            extra = sorted(set(ids) - set(sample_ids))
            if missing:
                errors.append(f"Missing {len(missing)} sample row_ids (examples: {missing[:5]}).")
            if extra:
                errors.append(f"Found {len(extra)} unknown extra row_ids (examples: {extra[:5]}).")
            if not missing and not extra and ids != sample_ids:
                warnings.append("Row order differs from sample_submission.csv (allowed, exact order preferred).")

    total = max(len(rows), 1)
    distinct_top2 = sum(1 for _, a, b in rows if a and b and a != b)
    distinct_pct = 100.0 * distinct_top2 / total
    t_rows = [r for r in rows if not r[0].startswith("TR")]
    tr_rows = [r for r in rows if r[0].startswith("TR")]
    len_p1 = [len(a) for a in p1s if a]
    len_p2 = [len(b) for b in p2s if b]

    print("\n=== Task-3 Datavidia 11.0 Submission Verification ===")
    print(f"File: {args.sub} ({len(rows)} rows: {len(t_rows)} T queries, {len(tr_rows)} TR queries)")
    print(f"Distinct Top-2 (pred_1 != pred_2): {distinct_top2}/{total} ({distinct_pct:.2f}%)")
    if len_p1:
        print(
            f"pred_1 len min/med/max: {min(len_p1)} / {sorted(len_p1)[len(len_p1)//2]} / {max(len_p1)} | "
            f"pred_2 len min/med/max: {min(len_p2)} / {sorted(len_p2)[len(len_p2)//2]} / {max(len_p2)}"
        )

    if distinct_pct < 80.0:
        warnings.append(
            f"Only {distinct_pct:.2f}% rows have distinct pred_1 != pred_2; duplicating wastes Accuracy@2 slot 2."
        )

    # Check identity copy rate and support-verified symbolic invariants when test metadata is provided.
    query_meta: dict[str, tuple[str, str]] = {}
    if args.test is not None and args.test.exists():
        with args.test.open("r", encoding="utf-8-sig", newline="") as f:
            for rec in csv.DictReader(f):
                if rec.get("role") == "query":
                    words = rec["input"].strip().split()
                    query_meta[rec["row_id"].strip()] = (rec["task_id"].strip(), words[-1] if words else "")
        id_copy_p1 = sum(1 for rid, a, _ in rows if rid in query_meta and a == query_meta[rid][1])
        id_copy_pct = 100.0 * id_copy_p1 / total
        print(f"Identity copy rate (pred_1 == raw last input word): {id_copy_p1}/{total} ({id_copy_pct:.2f}%)")
        if id_copy_pct > 25.0:
            warnings.append(f"High identity-copy rate ({id_copy_pct:.2f}%) suggests undertrained or fallback output.")

    if args.invariants is not None and args.invariants.exists() and query_meta:
        try:
            import pandas as pd

            inv_df = pd.read_parquet(args.invariants).set_index("task_id")
            checks = {
                "same_len": [0, 0],
                "const_diff": [0, 0],
                "all_palindrome": [0, 0],
                "const_last_char": [0, 0],
            }
            for rid, p1, _ in rows:
                if rid not in query_meta or not p1:
                    continue
                tid, raw_w = query_meta[rid]
                if tid not in inv_df.index:
                    continue
                inv = inv_df.loc[tid]
                if bool(inv.get("exact_same_len", False)):
                    checks["same_len"][1] += 1
                    if len(p1) == len(raw_w):
                        checks["same_len"][0] += 1
                cd = int(inv.get("exact_const_diff", -999))
                if cd != -999 and cd != 0:
                    checks["const_diff"][1] += 1
                    if len(p1) - len(raw_w) == cd:
                        checks["const_diff"][0] += 1
                if bool(inv.get("exact_palindrome", False)):
                    checks["all_palindrome"][1] += 1
                    if p1 == p1[::-1]:
                        checks["all_palindrome"][0] += 1
                clc = str(inv.get("exact_last_char", ""))
                if clc:
                    checks["const_last_char"][1] += 1
                    if p1[-1] == clc:
                        checks["const_last_char"][0] += 1
            print("\nSupport-Verified Symbolic Invariant Compliance (pred_1):")
            for cname, (ok, n) in checks.items():
                if n > 0:
                    rate = 100.0 * ok / n
                    print(f"  {cname:<18s}: {ok:4d}/{n:4d} ({rate:5.2f}%)")
                    if rate < 85.0:
                        warnings.append(f"Low invariant compliance on '{cname}': {ok}/{n} ({rate:.2f}%).")
        except Exception as exc:
            warnings.append(f"Could not evaluate symbolic invariants from {args.invariants}: {exc}")

    if args.prev is not None and args.prev.exists():
        _, prev_rows = read_submission_csv(args.prev)
        prev_map = {r[0]: (r[1], r[2]) for r in prev_rows}
        sub_map = {r[0]: (r[1], r[2]) for r in rows}
        common = sorted(set(prev_map) & set(sub_map))
        p1_diff = sum(1 for k in common if prev_map[k][0] != sub_map[k][0])
        set_diff = sum(1 for k in common if set(prev_map[k]) != set(sub_map[k]))
        print(
            f"\nDiff vs Previous ({args.prev.name}): "
            f"pred_1 changed {p1_diff}/{len(common)} ({100.0 * p1_diff / max(len(common), 1):.2f}%), "
            f"top-2 set changed {set_diff}/{len(common)} ({100.0 * set_diff / max(len(common), 1):.2f}%)"
        )

    if warnings:
        print("\n[WARNINGS]")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("\n[FAIL] Blocking errors detected:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\n[PASS] Submission passed all hard integrity checks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
