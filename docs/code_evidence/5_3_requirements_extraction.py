def rule_requirements(text, data=None):
    """Rule-based baseline plus catalogue-derived component attribute parsing."""
    corrected, typo_changes = C.correct_typos(text)
    rules, corrected = _explicit_core_fields(corrected)
    preferences, corrected, _ = C.extract_component_preferences(corrected, data or {})
    # The generic catalogue patterns can accidentally treat the SSD number
    # following 'RAM' as RAM (e.g. '8GB RAM 256GB SSD'). Explicitly parsed
    # core capacities are authoritative; remove false numeric constraints.
    if "ram" in preferences:
        preferences["ram"].pop("total_gb", None)
    if "ssd" in preferences:
        preferences["ssd"].pop("capacity", None)
    if rules.get("ram_gb"):
        preferences.setdefault("ram", {})["total_gb"] = {"min": rules["ram_gb"]}
    if rules.get("storage_gb"):
        preferences.setdefault("ssd", {})["capacity"] = {"min": rules["storage_gb"]}
    # A component mentioned only to exclude it must never impose an
    # accidental catalogue preference such as 'no white monitor'.
    for unwanted_peripheral in ("monitor", "keyboard", "mouse"):
        if unwanted_peripheral not in rules.get("extras", []):
            preferences.pop(unwanted_peripheral, None)
    rules["component_preferences"] = preferences
    rules["typo_corrections"] = typo_changes
    rules["corrected_text"] = corrected
    rules["attribute_count"] = sum(len(v) for v in preferences.values())
    return rules
