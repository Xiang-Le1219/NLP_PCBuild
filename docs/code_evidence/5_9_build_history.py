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
