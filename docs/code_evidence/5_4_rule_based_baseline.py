def rule_extract(text):
    """Keyword / regex baseline (no learning)."""
    t = text.lower()
    out = dict(use_case="general", budget=None, currency="MYR", cpu_brand="any",
               gpu_brand="any", ram_gb=None, storage_gb=None, extras=[], compact=False)
    for uc, pat in _UC_RULES:
        if re.search(pat, t):
            out["use_case"] = uc
            break
    budget_info = extract_budget_amount(t)
    if budget_info is not None:
        out["budget"], out["currency"] = budget_info
    if re.search(r"all amd|semua amd|full amd|amd everything", t):
        out["cpu_brand"] = out["gpu_brand"] = "amd"
    elif re.search(r"intel and nvidia|intel cpu with nvidia|intel \+ rtx", t):
        out["cpu_brand"], out["gpu_brand"] = "intel", "nvidia"
    else:
        if re.search(r"ryzen|amd cpu|guna amd|\br[3579]\s*\d{4,5}\b", t):
            out["cpu_brand"] = "amd"
        elif re.search(r"intel (cpu|core|chip)|guna intel|prefer intel|\bcore\s*i[3579]\b|\bi[3579][\- ]?\d{4,5}\b", t):
            out["cpu_brand"] = "intel"
        if re.search(r"nvidia|rtx|geforce", t):
            out["gpu_brand"] = "nvidia"
        elif re.search(r"radeon|amd graphics|amd gpu", t):
            out["gpu_brand"] = "amd"
        elif re.search(r"arc", t):
            out["gpu_brand"] = "intel"
    # 'no Nvidia' must never become a positive Nvidia preference.
    if re.search(r"\b(?:no|not|without|avoid|exclude|don't\s+(?:want|need))\s+(?:an?\s+)?(?:nvidia|geforce|rtx|radeon|amd\s+gpu|intel\s+arc)\b", t):
        out["gpu_brand"] = "any"
    if re.search(r"\b(?:no|not|without|avoid|exclude|don't\s+(?:want|need))\s+(?:an?\s+)?(?:intel|ryzen|amd\s+cpu)\b", t):
        out["cpu_brand"] = "any"
    out["ram_gb"], out["storage_gb"] = extract_memory_storage(t)
    # Determine which peripherals the customer wants *included* in the build.
    # Negated groups stop at a clause boundary (but / however / punctuation),
    # so 'no mouse but add a monitor' keeps the monitor.
    peripherals = {"monitor": r"\b(?:monitor|display|screen)\b",
                   "keyboard": r"\b(?:keyboard|papan kekunci)\b",
                   "mouse": r"\b(?:mouse|tetikus)\b"}
    negation = (r"(?:don't\s+need|dont\s+need|do\s+not\s+need|without|no|"
                r"already\s+have|have\s+my\s+own|exclude|skip|not|"
                r"tak\s+nak|tak\s+perlu|jangan|not\s+include|don't\s+include)")
    per = r"(?:monitor|display|screen|keyboard|papan kekunci|mouse|tetikus)"
    modifiers = (r"(?:(?:a|an|the|my|any|extra|wireless|wired|rgb|gaming|"
                 r"mechanical|black|white|new|old|big|small|high\s+refresh|"
                 r"\d{2}(?:-?inch)?|inch)\s+){0,3}")
    list_group = (rf"{modifiers}{per}"
                  rf"(?:\s*(?:,|and|or|&|dan|/)\s*{modifiers}{per})*")
    negatives = set()
    for match in re.finditer(rf"\b{negation}\s+{list_group}", t):
        segment = match.group(0)
        for key, pat in peripherals.items():
            if re.search(pat, segment):
                negatives.add(key)
    for key, pat in peripherals.items():
        # A clear positive confirmation takes priority over a comma-delimited
        # negation list: 'no monitor, keyboard yes'.
        positively_confirmed = bool(re.search(rf"{pat}\s+(?:yes|included)\b", t))
        if re.search(pat, t) and (key not in negatives or positively_confirmed):
            out["extras"].append(key)
    # Wide scope: these phrases explicitly exclude every peripheral.
    if re.search(r"\b(?:only\s+(?:pc\s+)?tower|just\s+(?:pc\s+)?tower|"
                 r"just\s+the\s+system\s+unit|pc\s+only|no\s+peripherals?|"
                 r"without\s+peripherals?|don't\s+need\s+peripherals?)\b", t):
        out["extras"] = []
    out["compact"] = bool(re.search(r"small form|compact|mini[ -]?itx|pc kecil|small casing|as small|sff|mini pc", t))
    return out
