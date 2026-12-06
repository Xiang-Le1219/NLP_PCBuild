"""Build a complete *editable* review from extracted catalogue preferences.

The NLP model predicts high-level fields; catalog_nlu extracts additional
explicit dataset-backed component attributes. Neither guesses unmentioned values.
This module keeps the core form and detailed component constraints in sync.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re

import pandas as pd

import catalog_nlu as C
import full_catalog as FC

# These fields are edited in the main form and synchronized by advisor.recommend.
CORE_LINKS = {("cpu", "brand"), ("gpu", "brand"), ("ram", "total_gb"), ("ssd", "capacity")}
OPERATORS = ("min", "max", "eq", "contains", "in", "not_empty")
SCHEMA = {
    (comp, column): (label, kind)
    for comp, fields in C.FIELD_SCHEMA.items()
    for _, label, column, kind in fields
}


def present(value):
    """Human-readable rule value for review fields."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def rows_for_review(preferences: dict, dataset: dict) -> list[dict]:
    """Include EVERY extracted preference except the four mirrored core inputs.

    Fields not present after catalogue cleaning are still shown, but marked
    unavailable rather than silently presented as an enforceable filter.
    """
    output = []
    for comp, fields in (preferences or {}).items():
        for column, rule in (fields or {}).items():
            if (comp, column) in CORE_LINKS:
                continue
            label, kind = SCHEMA.get((comp, column), (column, "text"))
            frame = dataset.get(comp)
            available = bool(frame is not None and column in frame and frame[column].notna().any())
            if isinstance(rule, dict) and rule:
                op, value = next(iter(rule.items()))
            else:
                op, value = "eq", rule
            output.append({
                "Use": available,
                "Component": comp.upper(),
                "Attribute": label,
                "Operator": op,
                "Value": present(value),
                "Dataset status": "Available" if available else "Not available",
                "Column": column,
            })
    return output


def _parse_value(operator: str, text: str, kind: str):
    text = str(text).strip()
    if operator == "not_empty":
        return True
    if not text:
        raise ValueError("A value is required")
    if operator == "in":
        values = [v.strip() for v in text.split(",") if v.strip()]
        if not values:
            raise ValueError("Provide at least one comma-separated value")
        return values
    if operator in {"min", "max"} or kind == "number" and operator == "eq":
        try:
            number = float(text)
            if not math.isfinite(number):
                raise ValueError()
            return int(number) if number.is_integer() else number
        except (ValueError, OverflowError) as exc:
            raise ValueError("A finite number is required") from exc
    if kind == "bool" and operator == "eq":
        if text.lower() in {"true", "yes", "1", "on"}:
            return True
        if text.lower() in {"false", "no", "0", "off"}:
            return False
        raise ValueError("Expected yes/no or true/false")
    return text


def validate_row(component: str, column: str, operator: str, text: str,
                 dataset: dict):
    component = str(component).lower()
    column = str(column)
    operator = str(operator).strip().lower()
    if (component, column) not in SCHEMA:
        raise ValueError(f"Unknown attribute: {component}.{column}")
    if (component, column) in CORE_LINKS:
        raise ValueError(f"Edit {column} using the main requirement fields")
    if operator not in OPERATORS:
        raise ValueError(f"Unsupported comparison: {operator}")
    frame = dataset.get(component)
    if frame is None or column not in frame or not frame[column].notna().any():
        raise ValueError(f"{component}.{column} is unavailable in the cleaned catalogue")
    kind = SCHEMA[(component, column)][1]
    if operator in {"min", "max"} and kind != "number":
        raise ValueError(f"{operator} requires a numeric attribute")
    if kind == "bool" and operator not in {"eq", "not_empty"}:
        raise ValueError("Boolean attributes support only eq or not_empty")
    return {operator: _parse_value(operator, text, kind)}


def merge_review(preferences: dict, displayed: pd.DataFrame | list[dict],
                 dataset: dict, additions: dict | None = None) -> dict:
    """Return reviewed preferences or raise a clear validation error.

    Removed/unchecked extracted rows no longer affect the build. The raw source
    dictionary is never modified; this keeps repeated form submissions safe.
    """
    result = deepcopy(preferences or {})
    if isinstance(displayed, pd.DataFrame):
        rows = displayed.to_dict(orient="records")
    else:
        rows = list(displayed or [])
    for row in rows:
        comp = str(row["Component"]).lower()
        col = str(row.get("Column") or "")
        # Streamlit can omit an intentionally hidden source-key column from
        # edited results. Recover it from the immutable human-readable label.
        if not col:
            matches = [field for (name, field), (label, _) in SCHEMA.items()
                       if name == comp and label == row.get("Attribute")]
            if len(matches) != 1:
                raise ValueError(f"Could not resolve attribute for {comp}: {row.get('Attribute')}")
            col = matches[0]
        if (comp, col) in CORE_LINKS:
            continue
        if comp in result:
            result[comp].pop(col, None)
        if bool(row.get("Use", False)):
            try:
                rule = validate_row(comp, col, row["Operator"], row.get("Value", ""), dataset)
            except ValueError as exc:
                raise ValueError(f"{comp.upper()} — {row.get('Attribute', col)}: {exc}") from exc
            result.setdefault(comp, {})[col] = rule
    for (comp, col), (op, value) in (additions or {}).items():
        result.setdefault(comp, {})[col] = validate_row(comp, col, op, value, dataset)
    return {comp: cols for comp, cols in result.items() if cols}


def additional_fields(dataset: dict, current: dict):
    """All valid catalogue attributes not already stated and not in the core form."""
    options = {}
    for (component, column), (label, kind) in SCHEMA.items():
        if (component, column) in CORE_LINKS:
            continue
        frame = dataset.get(component)
        if frame is None or column not in frame or not frame[column].notna().any():
            continue
        if column in (current or {}).get(component, {}):
            continue
        options[(component, column)] = f"{component.upper()} · {label}"
    return options


def addon_context(text: str, categories: list[str]) -> list[dict]:
    """Show nearby original wording for optional categories (unverified filters).

    The add-on catalogue only automatically enforces a subset of properties.
    This is a traceable request preview, not an unsupported promise that each
    mentioned specification was understood or applied.
    """
    raw = str(text or "")
    low = raw.lower()
    rows = []
    for category in categories:
        locations = [m for word in FC.ADDON_ALIASES.get(category, [])
                     for m in re.finditer(r"(?<!\w)" + re.escape(word) + r"(?!\w)", low)]
        if not locations:
            continue
        anchor = min(locations, key=lambda m: m.start())
        left, right = max(0, anchor.start()-28), min(len(raw), anchor.end()+34)
        piece = raw[left:right].strip(" ,;:.")
        rows.append({"Accessory": FC.LABELS.get(category, category),
                     "Wording near accessory": ("…" if left else "") + piece + ("…" if right < len(raw) else ""),
                     "Note": "Confirm exact specifications in Full Catalogue"})
    return rows
