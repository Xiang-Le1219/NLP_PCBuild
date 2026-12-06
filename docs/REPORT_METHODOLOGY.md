# 4.0 Methodology / Proposed Solution — report writing guide

**Base this section on the workflow diagrams below.** Adapt this wording to your own work and verify which experiments you actually ran. Avoid presenting the diagrams as a substitute for explaining each stage.

![Figure 4.1: Application workflow](figures/workflow_application.png)

*Figure 4.1. Workflow of the PC Build Advisor from a multilingual natural-language request to a saved parts list.*

![Figure 4.2: NLP training and evaluation workflow](figures/workflow_experiment.png)

*Figure 4.2. Three production NLP methods and the extra zero-shot diagnostic, evaluated using common labelled test sets.*

## 4.1 Input collection and preprocessing

The Streamlit Describe page accepts PC shopping requests written in English, Malay and informal Manglish. The request is passed through spelling/short-form normalization (`catalog_nlu.correct_typos` and supporting language normalization functions). The goal is not sentiment analysis; it is **structured requirement extraction**. The app recognizes explicit statements such as RM4.5k, 16GB RAM, Ryzen and monitor. The tokenizer used by OPT maps text to numerical token IDs; it is different from the application's spelling normalization.

## 4.2 Structured requirement extraction

The project compares (1) deterministic rule-based extraction, (2) **pretrained** `facebook/opt-125m` with four few-shot prompt examples, and (3) OPT-125M **fine-tuned** with LoRA on labelled request-to-JSON pairs. The report objectives mention **zero-shot** too: the updated notebook additionally evaluates the unchanged OPT checkpoint *without examples* and saves its results separately. The zero-shot model is **not** a fourth production option in Streamlit. In the app, explicit requirements are protected by rule checks, and the selected model's raw prediction is also recorded for transparency.

The nine scored NLP schema fields are: `use_case`, `budget`, `currency`, `cpu_brand`, `gpu_brand`, `ram_gb`, `storage_gb`, `extras`, `compact`. Additional catalogue attribute preferences may also be extracted, but they are not part of the nine-field comparison metric.

## 4.3 Training and evaluation data

The labelled NLP training data are generated English/Malay/Manglish **PC-request sentences**, paired with JSON targets. These must be kept separate from test examples. The notebook uses training and validation samples, a separate held-out synthetic set, and **37 manually written out-of-distribution (OOD)** requests. Synthetic augmentation may produce typos, but is training-only. The original 25-category hardware CSVs are a **different resource**: they supply the product catalogue and preprocessing report, not OPT supervision labels.

## 4.4 LoRA fine-tuning

Only the third production method trains model parameters. `opt_nlu._SFTData` tokenizes prompts and desired completions, and assigns `-100` to prompt-token labels so the loss is computed over completion tokens. The notebook calls `opt_nlu.finetune_lora`, saves LoRA adapter weights, and reloads them for actual testing. The rule-based and original pretrained models remain untrained in this experiment.

## 4.5 Recommendation and verification

Users confirm budget, purpose and preferences on the Review screen. `advisor.recommend` passes them to the rule-based `pc_engine.BuildEngine`. The engine selects eligible products from 11 cleaned core component tables; optional accessories can be chosen from the original 25-category data. It calculates estimated prices and performs simplified budget and compatibility checks (including motherboard/CPU socket and RAM generation matching). Some fit, electrical and software constraints are **not verified**; dataset prices are **not live retail quotations**.

## 4.6 Output and history

The resulting parts list appears on the Your Build page. A successful recommendation is saved in the Streamlit **session** History page via `build_history.py`, with JSON/CSV exports for manual backup. Session history is not persistent across browser/server session resets unless restored from a backup.

## 4.7 Measures used in the experiment

The notebook evaluates all production methods on identical samples with **mean field accuracy**, **exact-match accuracy** and **valid JSON percentage** (plus time per query). The extra zero-shot diagnostic uses the same labels. The scores are **model-only** measurements, without Streamlit's rule-confirmation layer. Use results from an actual Colab run when reporting new model performance.
