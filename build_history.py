"""Session-scoped PC build archive and portable JSON/CSV exports.

No database or global file writes are used. A user's saved builds live in their
Streamlit session and can be downloaded/restored as JSON for longer-term storage.
"""
from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from typing import Any

MAX_BUILDS = 100


def _json_ready(value: Any) -> Any:
    """Make a detached, JSON-safe copy of catalogue/model values."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _amount(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def archive_build(
    history: list[dict[str, Any]],
    result: dict[str, Any],
    confirmed: dict[str, Any],
    query: str,
    actual_source: str,
    selected_mode: str = "",
    *,
    at: str | None = None,
    uid: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Store a successful build once, returning newest-first snapshots.

    This function deliberately does not save failed configurations.
    Call it only in the button-submit branch (not on Streamlit rerenders).
    """
    if not result.get("ok", False):
        return list(history), None

    items = []
    for item in result.get("items", []):
        items.append(_json_ready({
            "category": str(item.get("category", "")),
            "name": str(item.get("name", "")),
            "spec": str(item.get("spec", "")),
            "price_myr": _amount(item.get("price_myr")),
            "attributes": item.get("attributes", {}),
        }))
    total = _amount(result.get("total_myr"))
    budget = _amount(result.get("budget_myr"))
    entry = {
        "id": uid or uuid.uuid4().hex,
        "created_at": at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": str(query),
        "extraction_method": str(actual_source),
        "selected_mode": str(selected_mode),
        "use_case": str(confirmed.get("use_case", "general")),
        "budget_myr": budget,
        "total_myr": total,
        "remaining_myr": round(budget - total, 2),
        "confirmed_requirements": _json_ready(confirmed),
        "items": items,
        "warnings": _json_ready(result.get("warnings", [])),
        "compatibility_issues": _json_ready(result.get("compatibility_issues", [])),
    }
    updated = [entry] + [x for x in history if x.get("id") != entry["id"]]
    return updated[:MAX_BUILDS], entry


def export_json(history: list[dict[str, Any]]) -> str:
    return json.dumps({
        "format": "pcbuild-advisor-history-v1",
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builds": _json_ready(history),
    }, ensure_ascii=False, indent=2)


def import_json(payload: bytes | str, current: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Read an exported build backup, merging nonduplicate entries."""
    obj = json.loads(payload)
    if not isinstance(obj, dict) or obj.get("format") != "pcbuild-advisor-history-v1":
        raise ValueError("This isn't a PC Build Advisor history backup.")
    builds = obj.get("builds", [])
    if not isinstance(builds, list) or len(builds) > MAX_BUILDS:
        raise ValueError("The backup contains too many builds.")
    for entry in builds:
        if (not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
                or not isinstance(entry.get("items"), list)
                or not isinstance(entry.get("confirmed_requirements"), dict)):
            raise ValueError("The backup contains an invalid build entry.")
        if any(not isinstance(item, dict) for item in entry["items"]):
            raise ValueError("The backup contains an invalid component.")
    merged = list(current or [])
    known = {entry.get("id") for entry in merged}
    for entry in builds:
        if entry["id"] not in known:
            merged.append(_json_ready(entry))
            known.add(entry["id"])
    return sorted(merged, key=lambda entry: str(entry.get("created_at", "")), reverse=True)[:MAX_BUILDS]


def _csv_value(value: Any) -> str:
    result = str(value if value is not None else "")
    if result.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + result  # Prevent spreadsheet formula execution on downloaded CSV.
    return result


def parts_csv(entry: dict[str, Any]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Component", "Selected product", "Specification", "Price (RM)"])
    for item in entry.get("items", []):
        writer.writerow([
            _csv_value(item.get("category", "")),
            _csv_value(item.get("name", "")),
            _csv_value(item.get("spec", "")),
            f"{_amount(item.get('price_myr')):.2f}",
        ])
    return buffer.getvalue().encode("utf-8-sig")


def summary_csv(history: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Date (UTC)", "Purpose", "Original request", "Budget (RM)",
                     "Total (RM)", "Remaining (RM)", "NLP method", "Parts"])
    for entry in history:
        writer.writerow([
            _csv_value(entry.get("created_at", "")),
            _csv_value(entry.get("use_case", "")),
            _csv_value(entry.get("query", "")),
            f"{_amount(entry.get('budget_myr')):.2f}",
            f"{_amount(entry.get('total_myr')):.2f}",
            f"{_amount(entry.get('remaining_myr')):.2f}",
            _csv_value(entry.get("extraction_method", "")),
            len(entry.get("items", [])),
        ])
    return buffer.getvalue().encode("utf-8-sig")
