def few_shot_prompt(text, shots):
    body = "".join(f"Message: {t}\nJSON: {to_json(l)}\n\n" for t, l in shots)
    return f"{EXTRACT_HEAD}\n{body}Message: {text}\nJSON:"
