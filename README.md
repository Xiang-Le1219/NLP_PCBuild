# PC Build Advisor — OPT-125M and build history

PC Build Advisor uses rule-based extraction, pretrained OPT-125M (few-shot), or a fine-tuned OPT-125M (LoRA) to understand English/Malay/Manglish PC requirements. The OPT routes retain parsed model predictions, apply deterministic field safeguards, and show model, rule and final values in the Advanced extraction details. The core hardware selector uses curated catalogue data and simplified compatibility checks. **Best Match** is the default build strategy.

## Streamlit interface

The top navigation contains **Build PC**, **History**, **Model Evaluation**, and **About**.

**Build PC:** Describe your requirements → Review extracted values → Your build. After a successful build, use **Build another PC** to start fresh; this keeps all previously saved builds in History. The main purposes have quick examples (Gaming, Programming, Editing, Office, General, Streaming and AI/ML).

**History:** Each successful build is saved automatically for the **current browser session**, including the original request, confirmed requirements, the extraction method used, selected parts, estimated prices, and budget. Previous builds are never overwritten when you start another PC. View any saved build, download its parts CSV, or download the full history as JSON / summary CSV. You can **restore the JSON backup** on a later visit. You can also remove individual builds or clear history.

> **Storage notice:** Streamlit session history is not a permanent database. It may be lost on a browser refresh, disconnected session, app restart, or redeployment. Download **All history (JSON)** to keep it, then use **Restore a history backup** on the History page. History is not automatically committed to GitHub and is not shared across users.

**Model Evaluation:** Saved evaluation scores are historical and are not live accuracy measurements. The OPT base model is fetched from Hugging Face on first use when model inference is enabled; the LoRA adapter is included at `adapters/extract_125m/`.

The 25-category raw dataset is retained for optional accessory recommendations and training/reproducibility, even though the separate Full Catalogue navigation tab is no longer shown. The core PC compatibility rules do **not** cover all accessory connection, fit or software requirements. Prices use a fixed dataset conversion rather than live retailer prices.

## Deploy

Extract the GitHub-ready ZIP and upload its **contents** into the root of your existing GitHub repository. Make sure `app.py`, `build_history.py` and `requirements.txt` are together at the root. Streamlit Community Cloud should launch `app.py`. Python 3.11 is recommended for the pinned ML dependencies.

For an existing deployment, replace the updated files at their original relative paths. Commit changes, then refresh/reboot the Streamlit app. Keep the existing datasets, notebook and adapter unless you intentionally perform a new experiment.

## Run locally

From the repository root, install the dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Offline testing

```bash
python smoke_test.py
python -m unittest tests_report_evidence -v
```

If the optional documentation folder has been removed, also remove the `test_diagram_and_code_snippets_present` method from `tests_report_evidence.py` before running the unit tests.

The tests check explanation facts and the hybrid extraction comparison (with stubbed model inference). `python report_evidence.py` also writes `report_evidence/demo_explanation_checks.csv` for the three baseline demo builds. These are limited automated checks, not a general explanation accuracy benchmark.

The tests do not download pretrained OPT weights or verify live Streamlit rendering. Verify both OPT modes on the deployed server and check model download/memory limitations before the final demonstration.

## Report evidence (BMDS2123)

The repository retains the source code, training notebook, datasets, trained adapter and testing evidence for the BMDS2123 assignment:

- `report_evidence.py` — run `python report_evidence.py` to regenerate real baseline/build examples under `report_evidence/` (no GPU needed).
- `notebooks/PC_Build_Advisor_Three_Methods_Colab.ipynb` — **readable Colab notebook** uploading six ordinary source `.py` files plus the hardware `csv.zip`. It compares the three extraction methods: rule baseline, few-shot OPT and LoRA OPT. It saves actual evaluation CSVs, errors, graphs and the adapter after a successful GPU run. Use `RUN_MODE='full'` when reporting results.

The reported three-method accuracy currently included in `results/` is **historical** and may not reflect later language/UX changes. The notebook contains outputs from a different run; do not combine these with the historical CSV values or assume they describe the packaged adapter. Session History is not a permanent database; catalogue prices and compatibility checks are approximate. Source code and documentation must be understood, verified, attributed and declared according to the assignment requirements.
