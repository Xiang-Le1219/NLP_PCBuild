def normalize(text: str):
    """Return (canonical string, human-readable change records)."""
    original = str(text or "")
    result = original.replace("’", "'").replace("×", "x")
    # Safe colloquial "w/" = "with" (avoid treating watts / model names as words).
    result = re.sub(r"(?i)\bw\s*/\s*(?=[a-z0-9])", "with ", result)
    # Join ultra-common budget shorthand with a following value ('bjt3k').
    result = re.sub(r"(?i)\b(bjt|bjet|bajt|bgt|bdgt|budgt|bajet|budget)(?=\d)", r"\1 ", result)
    # Explicitly written quantity words, only in numerical hardware context.
    for words, digits in (("one", "1"), ("two", "2"), ("three", "3"),
                          ("four", "4"), ("eight", "8"), ("sixteen", "16"),
                          ("thirty two", "32"), ("thirty-two", "32")):
        result = re.sub(rf"(?i)\b{re.escape(words)}\s+(?=(?:tb|gb|terabytes?|gigabytes?|gigs?)\b)", digits + " ", result)
    # Use word boundaries when splitting quantities. Do NOT modify model codes
    # such as RTX4060, R5-5600G, DDR5-6000 or storage model IDs.
    result = re.sub(r"(?i)(?<=\d)(?=ribu\b)", " ", result)
    result = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*[-]?\s*(gb|tb|g|t)(?=(?:ram|ssd|nvme|storage|mem)\b)", r"\1\2 ", result)
    result = re.sub(r"(?i)\b(\d{1,3})\s*g(?=\s*(?:ram|memory|ssd|nvme)\b)", r"\1gb", result)
    result = re.sub(r"(?i)\b(\d+)\s*gb\s*(?:of\s+)?mem\b", r"\1gb memory", result)
    result = re.sub(r"(?i)\b(\d+)\s*gigs?\b", r"\1gb", result)
    result = re.sub(r"(?i)\b(\d+)\s*gb\s*\+\s*", r"\1gb and ", result)
    result = re.sub(r"(?i)\b(\d+)\s*\*\s*(\d+)\s*gb\b", r"\1x\2gb", result)
    # RM followed by a numeric amount is currency, not a PC component.
    # Never rewrite 'rm' in '16g rm' as RAM: it is ambiguous.

    # Match product requirements regardless of omitted whitespace.
    result = re.sub(r"(?i)\b(ram|ssd|nvme|budget|bajet)(?=\d)", r"\1 ", result)
    result = re.sub(r"(?i)(?<=\d)(gb|tb)(?=(?:ram|ssd|nvme)\b)", r"\1 ", result)
    result = re.sub(r"(?i)\b(r\s*\.?\s*m\.?)(?=\s*\d)", "RM", result)
    # Common compact GPU/CPU product notation, e.g. RTX5070, Ryzen7.
    result = re.sub(r"(?i)\b(rtx|gtx|ryzen)(?=\d)", r"\1 ", result)
    # Don't fuzzy-correct quantities, technical IDs (RTX5070, 7800X3D, DDR5), or short words.
    context = bool(TECH_CONTEXT.search(result))

    for wrong, right in sorted(SPELLINGS.items(), key=lambda p: len(p[0]), reverse=True):
        result = re.sub(rf"(?i)\b{re.escape(wrong)}\b", right, result)

    if context:
        tokens = sorted(set(re.findall(r"[A-Za-z]{5,}", result)), key=len, reverse=True)
        for token in tokens:
            word = token.lower()
            if word in VOCAB or word in PROTECT:
                continue
            matches = difflib.get_close_matches(word, VOCAB, n=2, cutoff=0.87)
            if len(matches) != 1:
                continue  # ambiguous spelling; don't invent a requirement
            target = matches[0]
            if target in {"white", "black", "colour"}:
                continue  # false colours may impose strict catalogue filters
            if _distance(word, target) > (1 if len(word) <= 6 else 2):
                continue
            result = re.sub(rf"(?i)\b{re.escape(token)}\b", target, result)

    for pattern, replacement in PHRASES:
        result = re.sub(pattern, replacement, result, flags=re.I)
    # ``16GBRAM`` or ``1TBSSD`` are now readable by the capacity parser.
    result = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*(gb|tb)\s*(ram|ssd|nvme)\b",
                    r"\1\2 \3", result)
    # Merge common explicit capacity forms without touching '4k monitor'
    # (which indicates resolution, not a budget).
    result = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*tb\b", r"\1tb", result)
    result = re.sub(r"(?i)\b(\d+(?:\.\d+)?)\s*gb\b", r"\1gb", result)
    result = re.sub(r"\s{2,}", " ", result).strip()
    changes = ([{"original": original, "corrected": result}] if result != original else [])
    return result, changes
