# Splits combined.csv into train/val/test by base word (no leakage) and saves data/interim/split.csv
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERIM = PROJECT_ROOT / "data/interim"


# Shuffle the ids and assign each one to test, val, or train using the fractions in fracs
def split_ids(ids, fracs, rng):
    ids = np.array(sorted(ids))
    rng.shuffle(ids)
    n_test = round(len(ids) * fracs["test"])
    n_val = round(len(ids) * fracs["val"])
    out = {i: "test" for i in ids[:n_test]}
    out.update({i: "val" for i in ids[n_test:n_test + n_val]})
    out.update({i: "train" for i in ids[n_test + n_val:]})
    return out


if __name__ == "__main__":
    with open(PROJECT_ROOT / "configs/preprocess.yaml") as f:
        cfg = yaml.safe_load(f)["split"]
    rng = np.random.default_rng(cfg["seed"])

    df = pd.read_csv(INTERIM / "combined.csv", keep_default_na=False, na_values=[""])
    names = df[df["label"] == 0]
    bb = df[df["label"] == 1]

    # 1. Names: split base_ids within each region so every region has the same proportions
    split_of = {}
    for region in sorted(names["region"].unique()):
        ids = names.loc[names["region"] == region, "base_id"].unique()
        split_of.update(split_ids(ids, cfg["fracs"], rng))

    # 2. Misspellings: split by base word; a base word that is also a name keeps that name's split
    bb_ids = set(bb["base_id"])
    shared = bb_ids & set(split_of)
    print(f"Birkbeck base words that are also names: {len(shared)}")
    split_of.update(split_ids(bb_ids - shared, cfg["fracs"], rng))

    df["split"] = df["base_id"].map(split_of)

    # Leakage checks: every base_id and every token sits in exactly one split
    assert df["split"].notna().all(), "some rows have no split"
    assert df.groupby("base_id")["split"].nunique().max() == 1, "base_id appears in multiple splits"
    assert df.groupby("token")["split"].nunique().max() == 1, "token appears in multiple splits"

    print("\nRows per split and class:")
    print(pd.crosstab(df["split"], df["label"].map({0: "names", 1: "misspellings"})))
    print("\nNames per region and split:")
    print(pd.crosstab(df.loc[df["label"] == 0, "region"], df.loc[df["label"] == 0, "split"]))

    out = INTERIM / "split.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved to {out}")