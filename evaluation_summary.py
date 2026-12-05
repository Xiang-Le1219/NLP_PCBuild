"""Display historical, like-for-like OPT extraction metrics honestly.

Numbers are *read* from the saved original experimental run; the current
application's normalization changes have NOT been rerun on these tests.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

MODELS = (
    ("rule_baseline", "Rule-based baseline"),
    ("OPT125M_few_shot", "Pretrained OPT-125M (few-shot)"),
    ("OPT125M_LoRA", "Fine-tuned OPT-125M (LoRA)"),
)


def read_accuracy_table(root: Path, test_set="manual_ood") -> pd.DataFrame:
    path = Path(root) / "results" / "opt125m_evaluation.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    needed = {"model", "test_set", "n", "mean_field_acc_%", "exact_match_%", "json_valid_%"}
    if not needed.issubset(df.columns):
        return pd.DataFrame()
    subset = df[df["test_set"].eq(test_set)].copy()
    if subset.duplicated("model").any():
        return pd.DataFrame()  # provenance ambiguity; do not display arbitrary row
    rows = []
    for key, label in MODELS:
        matching = subset.loc[subset["model"].eq(key)]
        if len(matching) != 1:
            return pd.DataFrame()  # do not silently compare different datasets
        r = matching.iloc[0]
        rows.append({
            "Model": label,
            "Field accuracy (%)": float(r["mean_field_acc_%"]),
            "Exact-match accuracy (%)": float(r["exact_match_%"]),
            "Valid JSON (%)": float(r["json_valid_%"]),
            "Test queries": int(r["n"]),
        })
    result = pd.DataFrame(rows)
    if result["Test queries"].nunique() != 1 or result["Test queries"].iloc[0] <= 0:
        return pd.DataFrame()
    return result
