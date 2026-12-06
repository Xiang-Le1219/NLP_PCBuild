# Simplified Review and Best Match defaults

- Removed **+ Add more component specifications from the dataset** from the Review screen. Users continue to see **every supported requirement detected** in their description, and can edit or remove those rows.
- Preserved the manual **Other wishes** note and the full accessory catalogue page.
- Set **Best Match** (`best_value`) as the Streamlit build strategy and the engine's default for API calls missing a strategy. The UI no longer offers “Closest under budget” (the underlying engine still supports it if explicitly requested by code).
- Best Match aims to select suitable parts without attempting to consume the entire maximum budget. The hardware compatibility and budget constraints still apply.
- No NLP model, trained weights, experimental results or CSV datasets were changed.

## GitHub
Upload the extracted project contents to the repository root, or use the small patch ZIP containing `app.py`, `advisor.py`, and `pc_engine.py`.
