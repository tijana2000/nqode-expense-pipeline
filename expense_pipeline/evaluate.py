"""Compare results.csv with hand-labelled answers: python -m expense_pipeline.evaluate"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

FIELDS = ("decision", "category", "amount_eur")


def read_rows(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def compare(results_path: Path, expected_path: Path) -> List[str]:
    """Return one line per difference. Labels like 'equipment|other' accept either value."""
    results, expected = read_rows(results_path), read_rows(expected_path)
    differences = []
    for claim_id, label in expected.items():
        row = results.get(claim_id)
        if row is None:
            differences.append(f"claim {claim_id}: missing in the results")
            continue
        for name in FIELDS:
            if row[name] not in label[name].split("|"):
                differences.append(
                    f"claim {claim_id}: {name} is {row[name]}, expected {label[name]}"
                    f"\n    {row['reasoning']}"
                )
    return differences


def main() -> int:
    results_path = Path(sys.argv[1] if len(sys.argv) > 1 else "results.csv")
    expected_path = Path(sys.argv[2] if len(sys.argv) > 2 else "tests/expected.csv")
    differences = compare(results_path, expected_path)
    print("\n".join(differences) if differences else "All results match the expected answers.")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
