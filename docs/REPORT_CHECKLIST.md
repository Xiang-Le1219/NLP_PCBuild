# BMDS2123 report-to-project checklist

Use your existing report template `NLP.pdf` as the structure. The project can supply reproducible evidence, but **cannot automatically complete your team's written report, signed declaration, citations, screenshots or unexecuted GPU experiments**.

| Report requirement | Project support | Still to do |
|---|---|---|
| 1.0 Introduction | Existing `NLP.pdf` draft, project `README.md` | Proofread and cite relevant background sources |
| 2.0 Objectives | Existing draft and 9-field schema | Align zero-shot wording with notebook's added diagnostic |
| 3.0 Problem statement | Existing report draft | Verify scope of compatibility/price claims |
| **4.0 Methodology + workflow** | `docs/figures/workflow_application.png`, `workflow_experiment.png`; `docs/REPORT_METHODOLOGY.md` | Insert figures into actual report, add captions and own explanation |
| **5.0 Implementation + code explanation** | `docs/REPORT_IMPLEMENTATION.md`, `docs/code_evidence/*.py`, training notebook, `report_evidence.py` | Capture readable actual code/Colab/Streamlit screenshots; explain each stage |
| **6.0 Results & Discussion** | Historical results CSVs, offline demo, error analysis, Colab chart cells | Rerun GPU experiments to claim fresh values; show actual Streamlit UI and discuss errors |
| **7.0 Conclusion (3 paragraphs minimum)** | `docs/REPORT_RESULTS_AND_CONCLUSION.md` | Write completed 3-paragraph conclusion matching actual results |
| Source code ZIP | Included app, processed hardware, 25 raw CSVs, LoRA adapter, notebook | Submit required code/documentation on time |
| Originality, role contribution, AI declaration | Documentation checklist | Fill actual team roles, citations, original contribution and AI declaration |

## Source of truth

- Report template: uploaded `NLP.pdf` pages 8–11 require workflow, implementation screenshots/explanations, accuracy/results and a 3-paragraph conclusion.
- Official assignment specification: the OPT option requires a selected application, preprocessing/representation (if applicable), a unique solution and a working prototype. Declare AI assistance. The official specification also requires source submission and a demo.

## How to produce evidence

1. `python report_evidence.py` — offline deterministic extraction and parts tests (no GPU).
2. Open `notebooks/01_Train_and_Compare_3_Methods.ipynb` in **GPU Colab**. Upload the six `.py` modules and `csv.zip`, run **full** mode. Collect training log, score tables, figures and exported adapter.
3. Launch `streamlit run app.py` to capture genuine Describe → Review → Build → History screenshots.
4. Put figures/code screenshots/results into the actual Google Doc template. Use true run dates and do not replace new metrics with previously saved scores.
