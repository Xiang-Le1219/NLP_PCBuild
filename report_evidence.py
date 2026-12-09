"""Generate reproducible, offline report evidence from the real application code.

Run: python report_evidence.py
Does not download OPT checkpoints or modify trained models/evaluation results.
For new OPT accuracy measurements, run the Colab training notebook.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import advisor as A
import pc_engine as E

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report_evidence"

CASES = [
    ("mixed_language_gaming", "Nak PC untuk gaming, bajet RM4500, Ryzen CPU, 16GB RAM, 1TB SSD dan monitor"),
    ("office_with_exclusion", "Need PC for office work, RM2500, 16GB RAM, no monitor"),
    ("gpu_preference", "Gaming PC RM6000 32GB RAM 1TB SSD Nvidia GPU"),
]


def check_explanation(result):
    """Compare generated explanation against build facts for successful builds."""
    explanation = E.template_explanation(result)
    largest = max(result["items"], key=lambda i: i["price_myr"])
    share = 100 * largest["price_myr"] / result["total_myr"]
    required_names = [i["name"] for i in result["items"]
                      if i["category"] in {"cpu", "gpu", "mobo", "ram", "ssd", "psu"}]
    checks = {
        "core_names_match": all(name in explanation for name in required_names),
        "largest_expense_matches": (f"largest individual expense is {largest['name']} at "
                                    f"RM {largest['price_myr']:,.2f} ({share:.1f}%" in explanation),
        "total_matches": (f"Total: RM {result['total_myr']:,.2f}" in explanation
                          and abs(sum(i["price_myr"] for i in result["items"]) - result["total_myr"]) < 0.05),
        "budget_matches": f"Budget: RM {result['budget_myr']:,.2f}" in explanation,
        "remaining_matches": (f"Remaining: RM {result['left_myr']:,.2f}" in explanation
                              and abs(result["budget_myr"] - result["total_myr"] - result["left_myr"]) < 0.05),
        "graphics_mode_matches": ("No separate graphics card is included" in explanation)
                                  == (not any(i["category"] == "gpu" for i in result["items"])),
        "compatibility_limitations_present": all(term in explanation for term in
                                                  ("CPU-cooler socket support", "radiator mounting", "GPU clearance")),
        "build_warnings_present": all(str(note) in explanation for note in result.get("warnings", [])),
        "no_old_hardcoded_claim": "Most of the budget goes to" not in explanation,
    }
    return explanation, checks


def main() -> None:
    OUT.mkdir(exist_ok=True)
    engine = A.load_engine()
    demos = []
    all_parts = []
    explanation_rows = []

    for case_id, query in CASES:
        req, source, _, _ = A.analyse_requirements(query, engine.d, mode=A.BASELINE)
        reviewed = dict(req)
        reviewed["budget_strategy"] = "best_value"  # existing engine's Best Match setting
        result, violations = A.recommend(engine, reviewed)
        budget = float(req["budget"])
        total = float(result.get("total_myr") or 0)
        record = {
            "case_id": case_id,
            "input": query,
            "method": source,
            "extracted_requirements": {key: req.get(key) for key in (
                "use_case", "budget", "currency", "cpu_brand", "gpu_brand",
                "ram_gb", "storage_gb", "extras", "compact")},
            "build_generated": bool(result.get("ok")),
            "budget_myr": budget,
            "total_myr": round(total, 2) if result.get("ok") else None,
            "within_budget": bool(result.get("ok") and total <= budget + 0.01),
            "prototype_compatibility_flags": list(violations),
            "item_count": len(result.get("items") or []),
            "warnings": list(result.get("warnings") or []),
        }
        demos.append(record)
        if result.get("ok"):
            explanation, checks = check_explanation(result)
            explanation_rows.append({"case_id": case_id, **checks,
                                     "checks_passed": sum(checks.values()),
                                     "checks_total": len(checks), "explanation": explanation})
            for item in result.get("items", []):
                all_parts.append({
                    "case_id": case_id,
                    "category": item.get("category", ""),
                    "product": item.get("name", ""),
                    "price_myr": round(float(item.get("price_myr") or 0), 2),
                })

    (OUT / "demo_extraction_and_builds.json").write_text(
        json.dumps(demos, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    with (OUT / "demo_parts.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "category", "product", "price_myr"])
        writer.writeheader()
        writer.writerows(all_parts)

    if explanation_rows:
        with (OUT / "demo_explanation_checks.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(explanation_rows[0]))
            writer.writeheader()
            writer.writerows(explanation_rows)
        for row in explanation_rows:
            print(f"- {row['case_id']}: explanation checks {row['checks_passed']}/{row['checks_total']}")

    # Copy only the relevant saved evaluation rows as explicitly HISTORICAL evidence.
    # This file is not a new model run.
    metrics_path = ROOT / "results" / "opt125m_evaluation.csv"
    if metrics_path.is_file():
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            manual_rows = [r for r in csv.DictReader(handle) if r["test_set"] == "manual_ood"]
        for row in manual_rows:
            row["evidence_status"] = "HISTORICAL_SAVED_RESULT_NOT_RERUN"
        if manual_rows:
            with (OUT / "saved_model_results_HISTORICAL.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(manual_rows[0]))
                writer.writeheader()
                writer.writerows(manual_rows)

    print("Report evidence generated in:", OUT)
    for demo in demos:
        print(f"- {demo['case_id']}: build={demo['build_generated']}, "
              f"within_budget={demo['within_budget']}, "
              f"flags={len(demo['prototype_compatibility_flags'])}")
    print("Note: OPT accuracy values remain historical until Colab is rerun.")


if __name__ == "__main__":
    main()
