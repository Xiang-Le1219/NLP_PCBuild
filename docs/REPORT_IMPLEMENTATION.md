# 5.0 Implementation / Analysis — code screenshot and explanation guide

In this section, **show what was implemented**, not only a diagram or GUI screenshot. Screenshots of `docs/code_evidence/*.py` contain **actual extracts from the supplied project**. The linked notebook shows how the evaluation and LoRA training are run in Colab. Each screenshot should display the filename/cell heading and enough of the code to be readable.

| Report subsection | Actual code to screenshot | Input → process → output |
|---|---|---|
| 5.1 Load & clean hardware catalogue | Notebook Section 3, `pc_engine.clean_cpu`, `clean_storage`, `clean_motherboard` | Raw product CSVs → pricing/feature filtering → cleaned tables and cleaning report |
| 5.2 Text normalization | `code_evidence/5_2_language_normalization.py`, `5_2_typo_correction.py` | Informal input → spell/term correction → more consistent text |
| 5.3 Labelled training data | Notebook Section 4, `nlu_data.make_sample` | Generated requests → standardized nine-field labels and independent splits |
| 5.4 Rule baseline | `code_evidence/5_4_rule_based_baseline.py`, `5_3_requirements_extraction.py` | Corrected request → keyword/number rules → requirements dictionary |
| 5.5 Zero-shot / few-shot OPT | `code_evidence/5_5_zero_and_few_shot_inference.py`, `5_5_few_shot_prompt.py`, Notebook Section 6 | Tokenized prompt (without/with examples) → OPT inference → parsed JSON |
| 5.6 LoRA training | `code_evidence/5_6_tokenization_for_lora.py`, `5_6_lora_training.py`, Notebook Section 7 | Prompt + target JSON → masked labels + LoRA training → adapter checkpoint |
| 5.7 Metrics & error analysis | `code_evidence/5_7_accuracy_evaluation.py`, Notebook Sections 8–9B | Predicted JSON + gold labels → field/exact/JSON metrics and error CSV |
| 5.8 Build selection & checks | `code_evidence/5_8_compatibility_checks.py`, `pc_engine.BuildEngine`, `advisor.recommend` | Reviewed constraints + cleaned catalogue → component list and flags |
| 5.9 Streamlit and History | `app.py` and `code_evidence/5_9_build_history.py` | Describe → Review → Your Build; valid build → session History and downloads |

## 5.1–5.3 Data processing explanation

The application has two types of data. The original hardware CSV dataset provides components, prices and product attributes. The labelled NLP dataset pairs sentences with expected JSON objects. The notebook saves audit tables for the hardware preprocessing and prepares training/validation/test splits for NLP. This separation avoids falsely saying OPT was trained directly on product listings.

The text input undergoes typo correction. For example, informal phrasing such as `bajet RM4500` and `16GB RAM` should map to the **budget** and **memory** fields, rather than being treated as arbitrary numbers. `advisor.rule_requirements` coordinates extraction and retains source wording for review.

## 5.4–5.5 Baseline and pretrained OPT explanation

The baseline applies deterministic rules, so it does not require gradient training. `opt_nlu.run_extraction` builds an input prompt, asks OPT to generate text, and attempts to parse the response as JSON. The zero-shot diagnostic uses a task instruction without examples; few-shot prompting inserts four labelled training examples. **Both use the same pretrained model weights** and differ only in prompting.

## 5.6 LoRA explanation

LoRA attaches trainable low-rank components to the pretrained model while keeping most pretrained parameters fixed. The `-100` label mask in `opt_nlu._SFTData` tells the PyTorch loss function to ignore the input prompt tokens and calculate loss for the target completion. After fine-tuning, the LoRA adapter is exported separately and reloaded for evaluation.

## 5.7 Accuracy explanation

The evaluation compares predictions to expected nine-field JSON labels, with all methods tested against the same examples. Field accuracy measures average correctness across fields, exact-match requires the complete output to be correct, and valid JSON checks whether the model response can be parsed. A JSON-valid response may still contain incorrect requirements. Discuss mistakes using `opt125m_error_analysis.csv` (new Colab run) rather than reporting accuracy alone.

## 5.8–5.9 Recommendation explanation and reproducible demonstration

Run `python report_evidence.py` locally. This executes **real app functions** for three fixed prompts and writes `report_evidence/demo_extraction_and_builds.json` and `report_evidence/demo_parts.csv`. A suitable walkthrough prompt is:

> Nak PC untuk gaming, bajet RM4500, Ryzen CPU, 16GB RAM, 1TB SSD dan monitor

The correct **extraction** is gaming, RM4,500, AMD CPU, 16GB RAM, 1000GB SSD and monitor requested. The build engine then searches the processed components, selects eligible parts and calculates the cost. Show both the JSON output and a Streamlit screenshot with **actual products and prices**. The recommendation is only checked against **implemented** rules; full physical compatibility cannot be guaranteed.

## What screenshots to collect yourself

1. Notebook: cleaned CSV preview + cleaning counts, labelled example and dataset split sizes.
2. Notebook: tokenization/masked labels, LoRA configuration/training and completed training log.
3. Notebook: score table, accuracy bar chart, JSON validity comparison and selected error examples.
4. Streamlit: Describe input, Review with extracted values, generated parts list and History entry.

Screenshots should be from **actual executed code and your own Streamlit session**. This project supplies diagrams and snippet sources, not fabricated interface or training screenshots.

## Ready-made code screenshots

The `docs/code_evidence/screenshots/` folder contains eight **rendered excerpts of the exact Python source**, with original filename and line numbers shown. They are suitable as readable starting figures for Section 5; captions should state what the highlighted code does. These are source-code renderings, **not evidence that a GPU training run has completed**. Colab execution screenshots must still be taken from your run.
