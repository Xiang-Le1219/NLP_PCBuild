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

The earlier training generated the LoRA adapter using 2,000 synthetic examples and three epochs. Its recorded metrics are preserved, **not recreated**:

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

- The sidebar's **Best value** label is now **Best Match**. Internally it still uses the `best_value` ranking strategy, so no model retraining or changes to saved builds are required.
- **Model accuracy (saved evaluation)** now appears in the Streamlit sidebar. **Model accuracy comparison — saved offline evaluation** shows mean field accuracy, complete-message exact-match accuracy, valid JSON rate and sample size for three methods, read from the *same* original 37-query `manual_ood` evaluation in `results/opt125m_evaluation.csv`:

  | Original evaluation method | Mean field accuracy | Exact match | Valid JSON |
  | --- | ---: | ---: | ---: |
  | Rule-based baseline | 96.10% | 67.57% | 100% |
  | Pretrained OPT-125M, few-shot | 44.44% | 0.00% | 94.59% |
  | Fine-tuned OPT-125M, LoRA | 93.39% | 51.35% | 100% |

  **These scores are from the earlier offline model-only experiment, not live test accuracy or a new benchmark of this updated parser.** For an accurate A/B comparison of the new application, rerun the full test set with model inference enabled in Colab. A live OPT failure may fall back to the baseline and must **not** count as a successful OPT prediction.
- Added `language_normalization.py` for high-precision, domain-limited spelling fixes, missing spaces in specifications, compact CPU/GPU notation, colloquial Malay/Manglish aliases and cautious fuzzy corrections. User-visible interpretation is shown in the NLP results. **Corrections are suggestions**, not a guarantee of perfect understanding; review the extracted requirements before generating a build.
- Improved the separate RAM and SSD quantity parsers (`16 RAM 500GB SSD`, `RAM:32GB SSD:512GB`, `2TB SSD 32GB RAM`, `2x16GB RAM`), negative peripheral requests (`don't need keyboard or monitor`), workload synonyms and assignment of colours to the correct component (`black keyboard and white case`).
- Reproducible offline regression tests: `python -m unittest discover -s tests -v` and `python smoke_test.py`. The file `results/language_normalization_test_report.csv` contains **deterministic parser test cases only**, not pretrained or fine-tuned OPT model measurements.
