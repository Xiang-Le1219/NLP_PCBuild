def correct_typos(text: str):
    """Normalize realistic English / Malay / Manglish spelling variants safely."""
    from language_normalization import normalize
    return normalize(text)
