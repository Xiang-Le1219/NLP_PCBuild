def evaluate(preds, golds):
    """preds: list of dict|None (None = invalid JSON). golds: label dicts."""
    n = len(golds)
    if n == 0 or len(preds) != n:
        raise ValueError("Predictions and gold labels must have equal nonzero length")
    valid = sum(p is not None for p in preds)
    field_ok = {k: 0 for k in KEYS}
    exact = 0
    for p, g in zip(preds, golds):
        pn, gn = normalise(p), normalise(g)
        ok_all = p is not None
        for k in KEYS:
            ok = (pn[k] == gn[k]) and p is not None
            field_ok[k] += ok
            ok_all &= ok
        exact += ok_all
    res = {"json_valid_%": 100 * valid / n, "exact_match_%": 100 * exact / n}
    for k in KEYS:
        res[f"{k}_%"] = 100 * field_ok[k] / n
    res["mean_field_acc_%"] = sum(100 * field_ok[k] / n for k in KEYS) / len(KEYS)
    return res
