# Exploratory check (not part of the pipeline): how many names survive different minimum-count
# thresholds and the a-z filter, with and without unidecode, and how they spread across regions.
# Needs the raw names data. Usage: python notebooks/inspect_names.py

import pandas as pd
import yaml  # pip install pyyaml
from unidecode import unidecode  # pip install unidecode

# Load forenames
df = pd.read_csv("data/raw/names/forenames.csv", dtype=str,
                 usecols=["forename", "country", "count"],
                 keep_default_na=False, na_values=[""])
df["count"] = pd.to_numeric(df["count"], errors="coerce")
df = df.dropna(subset=["forename", "country", "count"])
df["name"] = df["forename"].str.lower()

# 1. Overall counts
print("Unique names:", df["name"].nunique())
print("Unique a-z names:", df.loc[df["name"].str.fullmatch(r"[a-z]+"), "name"].nunique())

# 2. One row per name: total count and most common country
totals = df.groupby("name")["count"].sum()
top_country = df.loc[df.groupby("name")["count"].idxmax()].set_index("name")["country"]

names = pd.DataFrame({"total": totals, "country": top_country})
names["ascii"] = names.index.map(unidecode).str.lower()
names["is_az"] = names.index.str.fullmatch(r"[a-z]+")
is_latin = names.index.str.fullmatch(r"[a-z\u00c0-\u024f]+")
names["az_after_unidecode"] = is_latin & names["ascii"].str.fullmatch(r"[a-z]+")

# 3. How the count threshold and a-z filter combine
for t in [10, 50, 100]:
    keep = names[names["total"] >= t]
    print(f"\nCount >= {t}: {len(keep)} names")
    print("  a-z as-is:", keep["is_az"].sum())
    print("  a-z after unidecode:", keep["az_after_unidecode"].sum())

# 4. Region coverage after filtering
with open("configs/preprocess.yaml") as f:
    regions = yaml.safe_load(f)["regions"]
code_to_region = {c: r for r, codes in regions.items() for c in codes}

all_codes = set(pd.read_csv("data/raw/names/country_codes.csv", dtype=str,
                            keep_default_na=False)["country_code"])
print("\nCodes not in any region:", sorted(all_codes - set(code_to_region)))

keep = names[(names["total"] >= 50) & names["az_after_unidecode"]].copy()
keep["region"] = keep["country"].map(code_to_region)
print("\nNames per region (count >= 50, unidecode):")
print(keep["region"].value_counts(dropna=False))