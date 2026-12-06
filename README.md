## Complete requirement review (updated)

The **Build PC → Review** step now shows every detected specification
supported by the cleaned 11-category PC builder, rather than only budget,
CPU/GPU brands, RAM, SSD, and peripherals. Component details such as GPU
chipset, PSU wattage/efficiency, RAM DDR/speed, monitor resolution/refresh,
mouse connection, keyboard lighting, component colour, and motherboard
form factor appear as editable catalogue filters when detected.

- Change an operator/value, or untick **Use** to drop a restriction.
- Open **Add more component specifications from the dataset** to manually add
  any other attribute supported by the cleaned PC engine.
- Optional categories from the full 25-category catalogue are listed with
  nearby wording. Exact accessory specifications must be verified in **Full
  Catalogue**, because not every catalogue field has automated parsing and
  compatibility checking.
- Unrecognized wishes can be recorded, but are clearly labelled **not
  automatically enforced**; the review screen does not claim to understand
  every possible natural-language expression.
- The Build step lets users inspect and download the final confirmed requirements.

This UI change does not retrain the OPT models or change saved historical
accuracy scores. It preserves the LoRA adapter and source dataset.

# PC Build Advisor — Full 25-Category Catalogue

Streamlit + OPT-125M / LoRA PC Build Advisor. The app accepts English, Malay and Manglish requests, lets users review extracted requirements, recommends a compatible **core PC** from its curated hardware tables, and provides a searchable **Full Catalogue** from all 25 original uploaded CSV categories.

## What's new

- **Full Catalogue** top navigation displays all 25 raw CSV product categories and all source columns, including items with missing prices. Search any original column, filter a named field or maximum MYR price, and export matching rows.
- **14 additional product categories** (e.g., headphones, speakers, webcam, Wi-Fi card, operating system, UPS, case fans) can contribute priced products to a PC build.
- Mentioning an additional category in the original PC request suggests it during Review. The app proposes the cheapest priced option that meets a few explicit supported attributes (e.g., wireless headset, 1080p webcam). Users can choose another specific item in Full Catalogue.
- **Accessory prices are reserved before the main PC is configured**, so the final displayed total includes the accessories and respects the original overall budget.
- **11 essential PC categories** continue to use the existing cleaned, eligibility-filtered compatibility engine. *A row being present in the raw CSV does not mean it is safe or eligible as a core PC component.*

## Important boundaries

- The app can **browse/search every original product category and field**, but natural-language extraction does **not automatically understand every possible source column**. Use the Full Catalogue filters and manually confirm the add-ons for detailed requests.
- The optional categories do **not** have verified case clearance, network interface, socket, electrical/OS compatibility or installation checks. Core compatibility is still simplified and should be independently confirmed before purchasing.
- Original rows without a usable price remain searchable, but cannot be included in a budgeted build. In this uploaded dataset, `case-accessory.csv` has no positively priced items.
- All pricing uses an unchanged, fixed USD 1 = MYR 4.30 dataset conversion; prices are **not live retailer prices**.
- Model accuracy values are from saved earlier evaluations and do not measure full-catalogue attribute search. OPT weights, training and saved evaluation metrics are unchanged.

## Deployment

Extract the **complete** ZIP and upload **its contents** directly to your GitHub repository root (not the ZIP itself). Set `app.py` as the main file in Streamlit Community Cloud and choose Python 3.11. Private GitHub visibility is recommended for coursework. Check the source dataset licence before uploading raw data to remote services.

Required files include:

```text
app.py                           Streamlit UI
full_catalog.py                  Raw 25-category loader, search, optional add-on logic
advisor.py, pc_engine.py         Core recommendation and validation
catalog_nlu.py, nlu_data.py      Requirement extraction
language_normalization.py       Typos and shorthand
opt_nlu.py                       OPT model integration
evaluation_summary.py            Saved evaluation scores
requirements.txt                 Runtime packages
.streamlit/config.toml           Visual theme
csv/*.csv                        All 25 original product datasets
data/processed/engine/*.csv      Curated 11-category compatible PC data
adapters/extract_125m/*         LoRA adapter
results/*.csv                    Historical model results
data/nlu/train.jsonl             Few-shot examples
notebooks/*.ipynb                Training and evaluation workflow
```

To keep the repository smaller, you can omit the notebook and regression tests from **Streamlit deployment**, but keep copies for submission/reproducibility. Avoid removing the LoRA adapter, raw `csv` folder or curated `data/processed/engine` folder.

## Local verification

```bash
pip install -r requirements.txt
python smoke_test.py
python -m unittest discover -s tests -v
streamlit run app.py
```

All tests listed here are offline checks. The complete Streamlit browser interface and Hugging Face checkpoint download still require verification after deployment.
