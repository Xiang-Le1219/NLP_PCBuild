# PC Build Advisor — OPT-125M and build history

PC Build Advisor uses rule-based extraction, pretrained OPT-125M (few-shot), or a fine-tuned OPT-125M (LoRA) to understand English/Malay/Manglish PC requirements. The core hardware selector uses curated catalogue data and simplified compatibility checks. **Best Match** is the default build strategy.

## Streamlit interface

The top navigation contains **Build PC**, **History**, **Model Evaluation**, and **About**.

**Build PC:** Describe your requirements → Review extracted values → Your build. After a successful build, use **Build another PC** to start fresh; this keeps all previously saved builds in History. The main purposes have quick examples (Gaming, Programming, Editing, Office, General, Streaming and AI/ML).

**History:** Each successful build is saved automatically for the **current browser session**, including the original request, confirmed requirements, the extraction method used, selected parts, estimated prices, and budget. Previous builds are never overwritten when you start another PC. View any saved build, download its parts CSV, or download the full history as JSON / summary CSV. You can **restore the JSON backup** on a later visit. You can also remove individual builds or clear history.

> **Storage notice:** Streamlit session history is not a permanent database. It may be lost on a browser refresh, disconnected session, app restart, or redeployment. Download **All history (JSON)** to keep it, then use **Restore a history backup** on the History page. History is not automatically committed to GitHub and is not shared across users.

**Model Evaluation:** Saved evaluation scores are historical and are not live accuracy measurements. The OPT base model is fetched from Hugging Face on first use when model inference is enabled; the LoRA adapter is included at `adapters/extract_125m/`.

The 25-category raw dataset is retained for optional accessory recommendations and training/reproducibility, even though the separate Full Catalogue navigation tab is no longer shown. The core PC compatibility rules do **not** cover all accessory connection, fit or software requirements. Prices use a fixed dataset conversion rather than live retailer prices.

## Deploy

Extract the GitHub-ready ZIP and upload its **contents** into the root of your existing GitHub repository. Make sure `app.py`, `build_history.py` and `requirements.txt` are together at the root. Streamlit Community Cloud should launch `app.py`. Python 3.11 is recommended for the pinned ML dependencies.

For an existing deployment, use the **Update-Only ZIP** to replace just `app.py`, add `build_history.py` and optionally replace `README.md`. Commit changes, then refresh/reboot the Streamlit app.

## Offline testing

```bash
python smoke_test.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

The tests do not download pretrained OPT weights or verify live Streamlit rendering. Verify both OPT modes on the deployed server and check model download/memory limitations before the final demonstration.
