# Loads the Kaggle forenames file, cleans it, maps countries to regions, and saves data/interim/names_clean.csv
from pathlib import Path

import pandas as pd


# Read forenames.csv, drop rows with a missing name, country, or count, and lowercase the names
def load_names(path):
    df = pd.read_csv(path, dtype=str, usecols=["forename", "country", "count"],
                     keep_default_na=False, na_values=[""])
    df["count"] = pd.to_numeric(df["count"], errors="coerce")
    df = df.dropna(subset=["forename", "country", "count"])
    df["name"] = df["forename"].str.lower()
    return df[["name", "country", "count"]]


if __name__ == "__main__":
    import yaml
    from clean import clean_names

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    df = load_names(PROJECT_ROOT / "data/raw/names/forenames.csv")
    print(f"Loaded {len(df)} raw rows")

    with open(PROJECT_ROOT / "configs/preprocess.yaml") as f:
        regions = yaml.safe_load(f)["regions"]

    names = clean_names(df, regions)
    out = PROJECT_ROOT / "data/interim/names_clean.csv"
    names.to_csv(out, index=False)
    print(f"Saved to {out}")