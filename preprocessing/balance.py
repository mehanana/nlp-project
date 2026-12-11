# Balances each split: train/val names are downsampled to match the misspellings, and the test set
# gets 200 names per region plus 2,000 misspellings. Saves data/processed/v2/{train,val,test}.csv
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERIM = PROJECT_ROOT / "data/interim"
OUT = PROJECT_ROOT / "data/processed/v2"


# Sample n names, either at random ("natural") or with the same number from each region ("region_balanced")
def sample_names(names, n, strategy, seed):
    if strategy == "natural":
        return names.sample(n=min(n, len(names)), random_state=seed)
    if strategy == "region_balanced":
        per_region = min(n // names["region"].nunique(), names["region"].value_counts().min())
        return names.groupby("region").sample(n=per_region, random_state=seed)
    raise ValueError(f"Unknown train_names strategy: {strategy}")


if __name__ == "__main__":
    with open(PROJECT_ROOT / "configs/preprocess.yaml") as f:
        cfg = yaml.safe_load(f)["balance"]
    seed = cfg["seed"]

    df = pd.read_csv(INTERIM / "split.csv", keep_default_na=False, na_values=[""])
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Train/val name strategy: {cfg['train_names']}")

    for split in ["train", "val", "test"]:
        part = df[df["split"] == split]
        names = part[part["label"] == 0]
        bb = part[part["label"] == 1]

        if split == "test":
            # Equal names per region so every region has the same weight in the bias analysis
            names = names.groupby("region").sample(n=cfg["test_names_per_region"], random_state=seed)
            bb = bb.sample(n=cfg["test_misspellings"], random_state=seed)
        else:
            # Downsample names to about match the misspellings in this split
            names = sample_names(names, len(bb), cfg["train_names"], seed)

        out_df = pd.concat([names, bb]).sample(frac=1, random_state=seed).reset_index(drop=True)
        out_df.to_csv(OUT / f"{split}.csv", index=False)

        print(f"\n{split}: {len(out_df)} rows ({len(names)} names, {len(bb)} misspellings)")
        print(names["region"].value_counts().sort_index().to_string())

    print(f"\nSaved train.csv, val.csv, test.csv to {OUT}")