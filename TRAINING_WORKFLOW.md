# Two-ZIP workflow — Google Colab → GitHub → Streamlit

## A. Upload this project to GitHub once
Extract `PCBuild-OPT-3-Method-Training-GitHub-Ready.zip`. Upload the **contents** (not the zip, and not a nested folder) to the root of your existing GitHub repository. Keep `app.py` at repository root. The existing LoRA adapter and historical results remain included for continuity; **the notebook will replace both with newly trained and evaluated outputs**.

## B. Run the new notebook in Google Colab
Open `notebooks/01_Train_and_Compare_3_Methods.ipynb` in Colab (also supplied as a standalone `.ipynb` download). Select a **T4 GPU**, run all, and upload **your original `csv.zip`** containing PC hardware parts when asked.

The notebook:
1. Validates and cleans hardware CSVs and saves `results/dataset_preprocessing_report.csv` and cleaned catalogue samples for auditing.
2. Generates a labelled English/Malay/Manglish NLP training set, small typo augmentation, validation set and **separate** held-out evaluation sets (100 synthetic, 37 manually written by default).
3. Evaluates the existing **rule-based baseline** (not trained).
4. Loads and evaluates **pretrained OPT-125M with few-shot prompts** (not fine-tuned).
5. Trains **OPT-125M with LoRA** and evaluates its reloaded adapter on the same sets.
6. Computes 9-field accuracy, exact-message accuracy, valid-JSON rate, prediction-level errors and timings **from actual predictions**, with no prefilled scores.
7. Exports `PCBuild-OPT-GitHub-Update-After-Training.zip`.

**Colab runtime:** Do not install the Streamlit CPU-only `requirements.txt` in the GPU notebook. The notebook installs its own CUDA-compatible Hugging Face dependencies while leaving Colab's PyTorch intact. The full experiment may require sufficient GPU time and internet connectivity.

## C. Upload the notebook-generated ZIP to the same GitHub repository
Download and extract `PCBuild-OPT-GitHub-Update-After-Training.zip`. Upload the extracted `adapters/`, `results/`, `data/nlu/` folders and `model_registry.json` at the root of the **same** GitHub repo and commit. **Do not upload the ZIP as a lone file.** The archive paths are intentionally relative to GitHub root.

The newly generated `results/opt125m_evaluation.csv` is **exactly** the file the Streamlit sidebar reads. It compares `rule_baseline`, `OPT125M_few_shot`, and `OPT125M_LoRA` on the same `manual_ood` test set. The notebook also saves an identical comparison on a distinct held-out synthetic set.

## Why only one trained adapter is exported
There are three **NLP approaches**, not three separately trained transformers. Rule-based extraction has rules, not weights; OPT few-shot uses unchanged pretrained base weights from `facebook/opt-125m`; only the LoRA approach needs newly trained adapter weights under `adapters/extract_125m/`. The original base weights are large and downloaded by Streamlit at runtime, not committed to GitHub.

## Evaluation transparency
- Scores measure **model-only extraction** on **held-out labelled messages**. Streamlit's reviewed hybrid output can differ because of rule-based safety checks.
- Model ranking is not predetermined; a tuned deterministic system can outperform a small language model on limited structured fields.
- The 37 manually written test queries are **not a representative human study**, and the synthetic split is generated. For stronger claims, collect additional consented and independently labelled requests.
- `RUN_MODE='quick'` is a smoke test, **not a final experiment**. Use full mode for final reported results.
- The raw catalogue is cleaned for audit purposes and is not used as labelled NLP chat training data. The existing processed engine tables are intentionally retained to avoid invalidating derived compatibility attributes.
- A LoRA adapter is not a full language model; both OPT modes still download the base checkpoint from Hugging Face.
- The Streamlit Cloud instance may be memory constrained; fallback to rule-based extraction is correctly labelled as a failure to run OPT.
- Preserve source attribution, dataset terms, and declare AI assistance for assessment.
