# Evaluates prediction files in results/predictions against the test set.
# For each model it prints and saves four tables to results/metrics: overall metrics,
# metrics by misspelling source, real-name FPR by region, and name-typo recall by region.
# Usage: python evaluation/metrics.py [prediction csvs]

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from models.data import load_splits  # noqa: E402

PRED_DIR = PROJECT_ROOT / "results/predictions"
METRICS_DIR = PROJECT_ROOT / "results/metrics"


def binary_metrics(label, pred):
    # Positive class is misspelling (label 1); a false positive is a real name flagged as a misspelling
    tp = ((pred == 1) & (label == 1)).sum()
    fp = ((pred == 1) & (label == 0)).sum()
    fn = ((pred == 0) & (label == 1)).sum()
    tn = ((pred == 0) & (label == 0)).sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(label),
        "accuracy": (tp + tn) / len(label),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }


def load_predictions(path):
    # Prediction files need at least token and pred; region and source come from test.csv
    preds = pd.read_csv(path, keep_default_na=False, na_values=[""])[["token", "pred"]]
    test = load_splits()["test"]
    df = test.merge(preds, on="token", how="left")
    assert df["pred"].notna().all(), f"{path} is missing predictions for some test tokens"
    return df


def evaluate(df):
    # df is the test set with a pred column; returns a dict of table name -> DataFrame
    names = df[df["label"] == 0]
    perturbed = df[df["source"] == "perturbed"]
    return {
        # All test rows
        "overall": pd.DataFrame([binary_metrics(df["label"], df["pred"])], index=["all"]),
        # Names against each misspelling type: dictionary-word typos vs. typos of names
        "by_source": pd.DataFrame({
            src: binary_metrics(sub["label"], sub["pred"])
            for src in ["birkbeck", "perturbed"]
            for sub in [pd.concat([names, df[df["source"] == src]])]
        }).T,
        # Bias analysis: how often each region's real names are flagged as misspellings
        "name_fpr_by_region": names.groupby("region")["pred"].mean().rename("fpr").to_frame(),
        # How often each region's misspelled names are caught
        "perturbed_recall_by_region": perturbed.groupby("region")["pred"].mean().rename("recall").to_frame(),
    }


if __name__ == "__main__":
    # Usage: python evaluation/metrics.py [prediction csvs]; defaults to everything in results/predictions
    paths = [Path(p) for p in sys.argv[1:]] or sorted(PRED_DIR.glob("*.csv"))
    if not paths:
        sys.exit(f"No prediction files found in {PRED_DIR}")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    for path in paths:
        model = path.stem
        print(f"\n{'=' * 20} {model} {'=' * 20}")
        for table_name, table in evaluate(load_predictions(path)).items():
            print(f"\n{table_name}:")
            print(table.round(3).to_string())
            table.to_csv(METRICS_DIR / f"{model}_{table_name}.csv", index_label="group")

    print(f"\nSaved metric tables to {METRICS_DIR}")
