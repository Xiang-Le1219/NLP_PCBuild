# ⚡ PC Build Studio — UI redesign

**New Streamlit dashboard:** darker gaming-inspired theme, quick request examples,
step-by-step requirement review, clearer RAM/SSD/budget chips, hardware cards,
budget visualizer, downloadable build list, model accuracy comparison, and
diagnostics. The underlying three NLP approaches and hardware selection engine
are unchanged. The Streamlit entrypoint remains **`app.py`**.

**Deploy:** Extract the ZIP, upload the files inside `NLP_PCBuild-main/` to your
GitHub repository root, replacing the previous `app.py` and uploading the new
`.streamlit/config.toml`. Keep the `adapters/`, `results/` and `data/` folders.
Streamlit Cloud can redeploy on commit; reboot if necessary. The OPT base model
still downloads at runtime. Saved accuracy is historical, not real-time.

---

# Minimal GitHub edition — PC Build Advisor with OPT-125M

This reduced package keeps **all runtime inputs** needed by the current Streamlit app,
plus the Google Colab training/evaluation notebook and a small set of saved experiment files.
It omits duplicate catalogues, intermediate cleaned CSV samples, old debug reports,
and optional training reports. **It is a deployment/academic demonstration package, not a raw-data archive.**

## Quick deployment

1. **Extract this ZIP**. Upload the contents to your GitHub repository root so `app.py` is at the top level (do not upload the ZIP itself).
2. Deploy `app.py` on Streamlit Community Cloud with Python 3.11.
3. Select a rule-based or OPT mode. Both OPT modes download `facebook/opt-125m` at runtime; `adapters/extract_125m/` contains LoRA fine-tuned weights **only**, not the base model.
4. The sidebar accuracy numbers are **historical saved offline metrics** in `results/opt125m_evaluation.csv`, not live accuracy estimates.

## Rerun training (optional, for revised experiments)

Open `notebooks/01_Train_and_Compare_3_Methods.ipynb` in Google Colab, select a GPU,
and upload the **original raw hardware `csv.zip` dataset** when prompted. The raw `csv.zip`
is intentionally **not bundled** in this slim deployment package. The notebook exports
an update ZIP with new `adapters/`, `results/`, and `data/nlu/` files for GitHub.

## What's intentionally not included

- `data/processed/catalog/`: extra processed copies of product listings; Streamlit uses the 11 tables under `data/processed/engine/`.
- `results/catalog_cleaned_samples/` and numerous debug reports: optional preprocessing artifacts.
- Duplicate adapter tokenizer assets: Streamlit loads the tokenizer from the official pretrained checkpoint.
- Long-form archived tests and supplementary docs. Keep your full original ZIP as an assessment backup.

Run `python smoke_test.py` after installing requirements for an offline functional check. This check does **not** test model downloads or live OPT inference.

---

> **Ready for GitHub:** The repo is already assembled. Extract the ZIP and upload its contents to the repository root. See [GITHUB_UPLOAD_GUIDE.md](GITHUB_UPLOAD_GUIDE.md) for the exact steps. The notebook and latest model training results are included.

# Current Google Colab → GitHub workflow

**Start here:** [TRAINING_WORKFLOW.md](TRAINING_WORKFLOW.md). New notebook: `notebooks/01_Train_and_Compare_3_Methods.ipynb`. This notebook uploads `csv.zip`, preprocesses the catalogue, compares **rule-based**, **pretrained OPT-125M few-shot**, and **LoRA fine-tuned OPT-125M**, and exports `PCBuild-OPT-GitHub-Update-After-Training.zip` for merging back into GitHub. The saved accuracy sidebar will automatically read the newly exported `results/opt125m_evaluation.csv`. **Only LoRA actually trains; the other two methods are baselines.**

---

# PC Build Advisor using OPT-125M

A Streamlit PC recommendation prototype that extracts requirements from English, Malay and Manglish, searches a cleaned PC parts catalogue, checks simplified hardware compatibility and presents a budget-aware build.

## GitHub → Streamlit Community Cloud

1. **Extract** the distributed ZIP. Upload the **contents** (including the hidden `.streamlit/` folder) to the root of your GitHub repository, not the ZIP itself or a nested parent folder.
2. In Streamlit Community Cloud, choose that repository's `main` branch and set main file `app.py`. Choose **Python 3.11** in Advanced Settings when creating the app. The pinned CPU PyTorch requirements can fail on unsupported new Python versions.
3. Deploy and select one of the three NLP modes in the sidebar. The first use of either OPT mode may need to download the ~125-million-parameter base checkpoint from Hugging Face. **The base checkpoint is NOT stored in this ZIP**, since it is too large for ordinary GitHub file uploads.
4. If the base checkpoint cannot be downloaded or the free Streamlit instance runs out of memory, the app warns and falls back to the rule-based parser. A fallback is **not** evidence that OPT successfully ran.
5. Keep the repository private for coursework unless your tutor and data licences permit sharing. The dataset has static USD prices and the displayed RM estimates use a **fixed** 4.30 multiplier, not current Malaysian store prices.

## Included models and saved results

| Mode | Shipped in this ZIP? | How it runs |
| --- | --- | --- |
| Rule-based baseline | Yes | Local Python; no model download |
| Pretrained OPT-125M (few-shot) | Model *code* and labelled prompt examples; **not base weights** | Downloads `facebook/opt-125m`, adds 4 labelled examples, runs inference |
| Fine-tuned OPT-125M (LoRA) | **Genuine `adapters/extract_125m/` weights included**, from the user's earlier training run | Downloads the same base checkpoint, applies saved LoRA adapter, runs inference |

The latest user-supplied Colab run recorded 2,219 training examples (including augmentation) and three epochs. Its recorded metrics are preserved, **not recreated**:

- `results/opt125m_training.csv` – saved training loss.
- `results/opt125m_evaluation.csv` – rule baseline, LoRA, pretrained zero-shot/few-shot on the earlier held-out and manually written examples.
- `results/opt125m_predictions.csv` – saved model-level responses from that run.
- `results/model_comparison.csv` and `results/opt_raw_predictions.csv` – original, separate evaluations bundled with the most recent project.
- `results/run_manifest.json` – dataset, checkpoint and provenance information.

**Do not combine metrics from separate runs as if they share an identical test setup.** If the rubric requires a strict head-to-head, evaluate both current models on a common held-out set in Colab (see `notebooks/Train_OPT125M_for_Streamlit.ipynb`). We could not run actual OPT inference in the packaging environment; only code and offline engine tests were run.

In the Streamlit UI, **Saved OPT-125M experimental results** displays/downloads these files. **Download this analysis (JSON)** and **Download session predictions CSV** save genuine live outputs for queries you submit, including model-only JSON and verified requirements. Streamlit Community Cloud session history is not persistent: download it before closing the session. No user queries are automatically pushed to GitHub.

## Requirements and budget bug fixes

- RAM/SSD: `8GB RAM 256GB SSD`, `32GB RAM 1TB NVMe`, `RAM: 32GB SSD: 512GB`, `16GB DDR5 RAM` and 24GB minimum memory requests are parsed and shown in **Review core requirements**.
- A RAM/storage request is a **minimum**; a compatible 32GB kit can satisfy a 24GB minimum. SSD selection no longer rejects larger drives arbitrarily.
- The manual review form can override previously extracted RAM and SSD constraints; stale catalogue filters are removed.
- If the selected budget cannot afford a discrete GPU and there is no explicit GPU constraint, the solver can find a compatible integrated-graphics alternative. **Gaming with an iGPU is clearly flagged as performance-limited.**
- The engine reports infeasible catalogue constraints separately from an insufficient budget, and can show the cheapest available candidate when found.
- Product compatibility is only checked against simplified rules in this dataset; real BIOS, connector, memory-QVL, PSU transient, GPU clearance and cooler mounting need independent verification.

## Run and test locally

Use Python 3.11:

```sh
python -m pip install -r requirements.txt
python smoke_test.py
streamlit run app.py
```

`smoke_test.py` performs **offline** tests covering RAM/storage detection, tight budgets, compatibility checks, manual corrections and adapter file presence. It does **not** prove that the on-demand pretrained model downloads or that live OPT inference works on a specific hosting account.

## Project layout

- `app.py` – Streamlit interface and per-session result export.
- `advisor.py`, `nlu_data.py`, `catalog_nlu.py`, `opt_nlu.py` – NLP model and preference extraction.
- `pc_engine.py` – parts recommendation and compatibility engine.
- `data/processed/catalog/` – all 25 cleaned source categories.
- `data/processed/engine/` – eleven tables used for build generation.
- `adapters/extract_125m/` – real fine-tuned LoRA adapter, **not** a complete base model.
- `results/` – saved experiments, documentation and summaries.
- `notebooks/` – original dedicated OPT training/retraining notebook.

Please declare AI tools/assistance and comply with copyright, dataset licensing and your institution's academic integrity rules.

## December update — Best Match, honest model accuracy, typo handling

- The sidebar's **Best Value** label is now **Best Match**. Internally it still uses the `best_value` ranking strategy, so no model retraining or changes to saved builds are required.
- **Model accuracy (saved evaluation)** now appears in the Streamlit sidebar. **Model accuracy comparison — saved offline evaluation** shows mean field accuracy, complete-message exact-match accuracy, valid JSON rate and sample size for three methods, read from the *same* original 37-query `manual_ood` evaluation in `results/opt125m_evaluation.csv`:

  | Original evaluation method | Mean field accuracy | Exact match | Valid JSON |
  | --- | ---: | ---: | ---: |
  | Rule-based baseline | 97.00% | 75.68% | 100.00% |
  | Pretrained OPT-125M, few-shot | 52.85% | 0.00% | 89.19% |
  | Fine-tuned OPT-125M, LoRA | 93.09% | 51.35% | 100.00% |

  **These scores are from the latest uploaded Colab offline model-only experiment (`results/opt125m_run_info.json`, `generated_utc` 2026-12-05T17:43:12Z), not live Streamlit accuracy.** For an accurate A/B comparison of the new application, rerun the full test set with model inference enabled in Colab. A live OPT failure may fall back to the baseline and must **not** count as a successful OPT prediction.
- Added `language_normalization.py` for high-precision, domain-limited spelling fixes, missing spaces in specifications, compact CPU/GPU notation, colloquial Malay/Manglish aliases and cautious fuzzy corrections. User-visible interpretation is shown in the NLP results. **Corrections are suggestions**, not a guarantee of perfect understanding; review the extracted requirements before generating a build.
- Improved the separate RAM and SSD quantity parsers (`16 RAM 500GB SSD`, `RAM:32GB SSD:512GB`, `2TB SSD 32GB RAM`, `2x16GB RAM`), negative peripheral requests (`don't need keyboard or monitor`), workload synonyms and assignment of colours to the correct component (`black keyboard and white case`).
- Reproducible offline regression tests: `python -m unittest discover -s tests -v` and `python smoke_test.py`. The file `results/language_normalization_test_report.csv` contains **deterministic parser test cases only**, not pretrained or fine-tuned OPT model measurements.
