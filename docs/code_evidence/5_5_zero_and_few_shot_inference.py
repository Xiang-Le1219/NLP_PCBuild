def run_extraction(model, tok, texts, shots=None, batch_size=8,
                   prompt_builder=None):
    """Returns (list of dict|None, seconds_per_example, raw text)."""
    if shots:
        prompts = [N.few_shot_prompt(t, shots) for t in texts]
    else:
        build_prompt = prompt_builder or N.extract_prompt
        prompts = [build_prompt(t) for t in texts]
    t0 = time.time()
    raw = generate(model, tok, prompts, max_new_tokens=128,
                   batch_size=batch_size, stop=["}"])
    dt = (time.time() - t0) / max(len(texts), 1)
    preds = [N.parse_model_output(r) for r in raw]
    return preds, dt, raw
