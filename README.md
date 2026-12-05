# PC Build Advisor — OPT-125M

A streamlined Streamlit app that turns natural-language requests into a recommended PC parts list. It supports English, Malay and Manglish, typo and shorthand normalization, budget-aware matching and simplified compatibility checks.

## Fixed header visibility and consistent theme

The title card previously started underneath Streamlit’s translucent top toolbar. The updated `app.py` reserves toolbar clearance, increases contrast, and keeps the design compact. Upload **both** `app.py` and `.streamlit/config.toml` from the UI-only patch to ensure the indigo accent replaces any earlier red theme. No model retraining is required.

## Compact, low-scroll interface

The app now opens in a **four-view layout**, instead of a single long page:

1. **Describe**: enter requirements (or click a sample prompt).
2. **Review**: confirm budget, RAM, SSD, CPU, GPU, case, and peripherals.
3. **Your build**: see the budget summary and a compact components table; inspect individual parts without scrolling through a grid of cards.
4. **Models**: compare saved model accuracy and download previous evaluation results.

After analysis, the app navigates to Review; after generating a build, it navigates to Your build. Navigation always remains near the top. Optional raw OPT output, per-component specifications, evaluation downloads and diagnostic details sit behind expanders. The main views are designed to fit typical desktop/laptop screens, though smaller displays may still require some scrolling. The recommendation engine, three NLP modes, saved scores and LoRA adapter are unchanged.

## Deploy from GitHub

1. Extract the GitHub-ready ZIP. **Upload the extracted contents** to your repository root, ensuring `app.py` is at the top level and `.streamlit/config.toml` is included.
2. In Streamlit Community Cloud, select the GitHub repository, `main` branch and **`app.py`** as the main file. Use **Python 3.11** for the pinned model dependencies.
3. Push/commit changes. Streamlit should update; reboot the app if necessary.

If you already deployed an older version, use the smaller header-fix UI-only ZIP containing `app.py`, `.streamlit/config.toml`, and `README.md`. All three models and trained weights remain untouched; no retraining is necessary.

## Model choices

| Method | How it works |
| --- | --- |
| Rule-based baseline | Uses local rules to extract PC requirements |
| Pretrained OPT-125M (few-shot) | Downloads `facebook/opt-125m` at runtime and uses few-shot prompts |
| Fine-tuned OPT-125M (LoRA) | Downloads the same base model and loads the included `adapters/extract_125m/` weights |

The sidebar's accuracy values are **saved evaluation results**, not live accuracy on the user's latest request. See `results/opt125m_evaluation.csv`. A model that fails to download or run may trigger a rule-based fallback, which must not be presented as an OPT prediction.

## Files needed for deployment

- `app.py`, `.streamlit/config.toml`, `requirements.txt`: Streamlit UI and deployment.
- `advisor.py`, `nlu_data.py`, `catalog_nlu.py`, `language_normalization.py`, `opt_nlu.py`, `pc_engine.py`, `evaluation_summary.py`: NLP, evaluation display and recommendation logic.
- `data/processed/engine/*.csv`: cleaned product catalogue.
- `data/nlu/*.jsonl`: saved examples used for training / few-shot prompting.
- `adapters/extract_125m/`: genuine previously trained LoRA weights (not the full base model).
- `results/`: previously recorded metrics and predictions.
- `notebooks/01_Train_and_Compare_3_Methods.ipynb`: rerun training and evaluation with the original raw `csv.zip` in Google Colab if you need new results.

## Run locally

```bash
python -m pip install -r requirements.txt
python smoke_test.py
python -m unittest discover -s tests -v
streamlit run app.py
```

**Important:** The app uses a fixed USD-to-MYR dataset conversion, not live shopping prices. Component fit and hardware compatibility follow simplified rules and should be checked against actual product specifications before purchasing. Actual OPT downloads/inference still need to be verified in the target Streamlit Cloud account.
