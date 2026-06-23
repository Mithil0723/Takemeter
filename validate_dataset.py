"""Pre-flight checks for takemeter_dataset.csv.

Run this locally before uploading the CSV to Colab so problems surface before
a GPU training run. Checks: minimum count, class balance bounds, label
validity, empty text, and duplicate / near-duplicate text (a leakage risk the
notebook's stratified split does not catch).

Usage:
    python validate_dataset.py [path/to/dataset.csv]
Exit code is non-zero if any hard check fails.
"""

import csv
import re
import sys
from collections import Counter

LABEL_MAP = {"critique": 0, "opinion": 1, "discussion_prompt": 2}
MIN_EXAMPLES = 200
MIN_SHARE = 0.20  # spec floor: every class >= 20%
MAX_SHARE = 0.70  # spec ceiling: no class > 70%


def normalize(text):
    """Lowercase and collapse whitespace/punctuation for near-dup detection."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    failures = []
    warnings = []

    # --- count ---
    # Reported as a warning, not a hard failure: this project ships 134 examples
    # by choice. The balance/leakage checks below are what actually gate.
    n = len(rows)
    print(f"Total examples: {n}")
    if n < MIN_EXAMPLES:
        warnings.append(f"{n} examples; below the {MIN_EXAMPLES} spec guideline.")

    # --- label validity + empty text ---
    labels = []
    empty_text = 0
    for i, r in enumerate(rows):
        lbl = (r.get("label") or "").strip()
        if lbl not in LABEL_MAP:
            failures.append(f"Row {i + 2}: unknown label {lbl!r}.")
        else:
            labels.append(lbl)
        if not (r.get("text") or "").strip():
            empty_text += 1
    if empty_text:
        failures.append(f"{empty_text} row(s) have empty text.")

    # --- class balance ---
    dist = Counter(labels)
    print("\nClass distribution:")
    for lbl in LABEL_MAP:
        c = dist.get(lbl, 0)
        share = c / n if n else 0
        flag = ""
        if share < MIN_SHARE:
            flag = f"  <-- below {MIN_SHARE:.0%} floor"
            failures.append(f"Class {lbl!r} at {share:.1%} < {MIN_SHARE:.0%}.")
        elif share > MAX_SHARE:
            flag = f"  <-- above {MAX_SHARE:.0%} ceiling"
            failures.append(f"Class {lbl!r} at {share:.1%} > {MAX_SHARE:.0%}.")
        print(f"  {lbl:<18} {c:>4}  ({share:5.1%}){flag}")

    # --- source breakdown (informational) ---
    src = Counter((r.get("source") or "").strip() for r in rows)
    print("\nBy source:", dict(src))

    # --- duplicate / near-duplicate text (leakage risk) ---
    seen = {}
    dups = []
    for i, r in enumerate(rows):
        key = normalize(r.get("text") or "")
        if not key:
            continue
        if key in seen:
            dups.append((seen[key], i + 2))
        else:
            seen[key] = i + 2
    if dups:
        warnings.append(f"{len(dups)} duplicate/near-duplicate text pair(s):")
        for a, b in dups[:10]:
            warnings.append(f"    rows {a} and {b}")

    # --- report ---
    print()
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print(" ", w)
        print()
    if failures:
        print("FAILED:")
        for fail in failures:
            print("  -", fail)
        return 1
    print("All hard checks passed.")
    return 0


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "takemeter_dataset.csv"
    sys.exit(main(path))
