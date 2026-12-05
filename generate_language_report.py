"""Generate an auditable deterministic parser regression report (NOT OPT scores).

Run: python generate_language_report.py
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
from tests.test_real_world_language import EXAMPLES
import advisor as A


def generate(path=None):
    path = Path(path or Path(__file__).parent / "results" / "language_normalization_test_report.csv")
    data = A.load_engine().d
    rows = []
    for text, expected in EXAMPLES:
        req = A.rule_requirements(text, data)
        actual = {k: req.get(k) for k in expected}
        passed = all((sorted(actual[k]) == sorted(v) if isinstance(v, list) else actual[k] == v)
                     for k, v in expected.items())
        rows.append({
            "user_request": text,
            "normalized_request": req.get("corrected_text"),
            "expected_fields_json": json.dumps(expected, ensure_ascii=False, sort_keys=True),
            "actual_fields_json": json.dumps(actual, ensure_ascii=False, sort_keys=True),
            "passed": passed,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Passed {sum(r['passed'] for r in rows)}/{len(rows)} labelled parser regression cases -> {path}")
    return rows


if __name__ == "__main__":
    generate()
