# Merges the cleaned Birkbeck misspellings and names into data/interim/combined.csv,
# after dropping Birkbeck tokens that are also real names.
# Run after load_birkbeck.py and load_names.py.

from pathlib import Path

import pandas as pd

from clean import remove_name_overlap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERIM = PROJECT_ROOT / "data/interim"

# Load the cleaned files (run load_birkbeck.py and load_names.py first)
bb = pd.read_csv(INTERIM / "birkbeck_clean.csv", keep_default_na=False)
nm = pd.read_csv(INTERIM / "names_clean.csv", keep_default_na=False)
print(f"Birkbeck: {len(bb)} rows, names: {len(nm)} rows")

# Drop Birkbeck tokens that are also names, save them for analysis
bb = remove_name_overlap(bb, nm, INTERIM / "overlap.csv")

# Combine into one dataset
combined = pd.concat([bb, nm], ignore_index=True)
out = INTERIM / "combined.csv"
combined.to_csv(out, index=False)

print(f"\nCombined: {len(combined)} rows")
print(combined["label"].value_counts().rename({0: "names", 1: "misspellings"}))
print(f"Saved to {out}")