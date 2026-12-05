# Real-world language improvements (6 December 2026)

This update is based on the user-supplied `NLP_PCBuild-main(1).zip`. It keeps the existing Streamlit application, hardware catalogues, saved LoRA adapter, pretrained OPT loader, and historical model-comparison results.

## What's improved

- More typo corrections for PC components, game names, graphics brands, storage, peripherals, and budget wording.
- Informal English, Malay, and Manglish: examples include `nak`, `utk`, `2ribu`, `keje`, `xnak`, `bjet3k`, `3 grand`, `valo`, `gamming`.
- RAM and SSD requirements: `ram16`, `32g ram`, `2x8 RAM`, `RAM:32GB`, `SSD512`, `512 NVMe`, `1 tera storage`, and `2TB SSD`.
- Safer budget recognition: `PC 3k`, `RM4.5k`, `2ribu`, `under 5k`; avoid treating `4K monitor` or `144Hz monitor` as a budget.
- Peripheral inclusion and exclusion: `already have mouse`, `don't need keyboard & monitor`, `no black keyboard`, `include monitor but not mouse`.
- Prevent excluded peripherals from leaving unwanted catalogue filters behind.
- Avoid turning `no Nvidia` or `no Intel` into positive brand requests.
- Example queries and an explicit warning in Streamlit for `no dedicated GPU`, which the recommendation engine does **not** strictly guarantee.
- Added offline regression tests for realistic user requests and ambiguous values.

## Test commands

```bash
python smoke_test.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

## Important limitations

- Only **high-confidence**, domain-specific spelling changes are automatic. A typo correction can still be wrong, so the user should inspect **Review core requirements**.
- Ambiguous expressions like `1k SSD` or `16GB` without a component label are deliberately not guessed.
- `no dedicated GPU` is flagged for review but not enforced by all engine profiles. Exact hardware models must also be checked for availability.
- The existing **saved accuracy numbers** are from the previous offline model evaluation. They are not recalculated by these typo and application updates. Re-evaluate all three models on the same new held-out dataset if you want to report post-update accuracy.
- The LoRA adapter was not retrained or changed here. Both OPT inference modes still load the original base model when Streamlit runs them. Live cloud inference has not been reverified in this offline update.
