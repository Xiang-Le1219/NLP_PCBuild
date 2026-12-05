# PC Build Advisor — OPT-125M

A streamlined Streamlit app that turns natural-language requests into a recommended PC parts list. It supports English, Malay and Manglish, typo and shorthand normalization, budget-aware matching and simplified compatibility checks.

## Clean UI edition

The light interface is built around three actions: **Describe your PC → Review requirements → Explore your build**. It includes example prompts, editable RAM/SSD/budget preferences, individual component cards, a budget bar, downloadable recommendations and saved model-accuracy comparisons. All model and recommendation logic is preserved from the previous release.

## Deploy from GitHub

1. Extract the GitHub-ready ZIP. **Upload the extracted contents** to your repository root, ensuring `app.py` is at the top level and `.streamlit/config.toml` is included.
2. In Streamlit Community Cloud, select the GitHub repository, `main` branch and **`app.py`** as the main file. Use **Python 3.11** for the pinned model dependencies.
3. Push/commit changes. Streamlit should update; reboot the app if necessary.

If you already deployed an older version, you can upload only the three files in the `UI-Only-Changes.zip` package: `app.py`, `.streamlit/config.toml` and this `README.md`. No model retraining is required for visual changes.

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
