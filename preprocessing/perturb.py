# Makes misspelled versions of real names with one keyboard-style typo each
# (delete, insert, substitute with a neighboring key, or swap two letters).
# Reads the balanced splits in data/processed/v2 and writes data/processed/final.
# The test set always gets name typos; train/val get them only if perturb.add_to_train_val is true.

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERIM = PROJECT_ROOT / "data/interim"
IN_DIR = PROJECT_ROOT / "data/processed/v2"
OUT_DIR = PROJECT_ROOT / "data/processed/final"
KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def read(path):
    # keep_default_na=False so names like "Nan" or "Null" aren't read as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def keyboard_neighbors():
    # Map each letter to the letters next to it on a QWERTY keyboard (including diagonals)
    pos = {c: (r, i) for r, row in enumerate(KEYBOARD_ROWS) for i, c in enumerate(row)}
    return {c: [d for d, (r2, i2) in pos.items() if d != c and abs(r - r2) <= 1 and abs(i - i2) <= 1]
            for c, (r, i) in pos.items()}


def perturb_once(name, rng, nbrs):
    # Apply one random typo at a random position; returns the new token and the edit type
    op = str(rng.choice(["delete", "insert", "substitute", "transpose"]))
    i = int(rng.integers(len(name)))
    if op == "delete":
        return name[:i] + name[i + 1:], op
    if op == "insert":
        # Either a neighboring key or a doubled letter
        c = str(rng.choice(nbrs[name[i]])) if rng.random() < 0.5 else name[i]
        return name[:i] + c + name[i:], op
    if op == "substitute":
        return name[:i] + str(rng.choice(nbrs[name[i]])) + name[i + 1:], op
    # Transpose: swap the letter at i with the next one
    i = min(i, len(name) - 2)
    return name[:i] + name[i + 1] + name[i] + name[i + 2:], op


def make_misspelled(names, rng, nbrs, blocked, max_tries=10):
    # One typo per name (names shorter than 3 letters are skipped); tries up to max_tries times
    # to get a token that isn't already a real name, a Birkbeck token or an earlier typo
    rows = []
    for r in names.to_dict("records"):
        name = r["token"]
        if len(name) < 3:
            continue
        for _ in range(max_tries):
            tok, op = perturb_once(name, rng, nbrs)
            # Reject no-ops, real names, Birkbeck tokens, and tokens already generated
            if tok != name and len(tok) >= 2 and tok not in blocked:
                blocked.add(tok)
                rows.append({**r, "token": tok, "base_id": name, "label": 1,
                             "source": "perturbed", "perturb_op": op})
                break
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with open(PROJECT_ROOT / "configs/preprocess.yaml") as f:
        cfg = yaml.safe_load(f)["perturb"]
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    nbrs = keyboard_neighbors()

    # Typos may not match any real name or Birkbeck token
    blocked = set(read(INTERIM / "names_clean.csv")["token"]) | set(read(INTERIM / "birkbeck_clean.csv")["token"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Add misspelled names to train/val: {cfg['add_to_train_val']}")

    for split in ["test", "val", "train"]:
        df = read(IN_DIR / f"{split}.csv")
        names, bb = df[df["label"] == 0], df[df["label"] == 1]

        if split == "test":
            # One misspelled name per test name, so about 200 per region
            bad = make_misspelled(names, rng, nbrs, blocked)
        elif cfg["add_to_train_val"]:
            # Swap part of Birkbeck for misspelled names so the classes stay 50/50
            n = round(cfg["train_val_share"] * len(bb))
            bad = make_misspelled(names.sample(n=n, random_state=seed), rng, nbrs, blocked)
            bb = bb.sample(n=len(bb) - len(bad), random_state=seed)
        else:
            bad = pd.DataFrame()

        out = pd.concat([names, bb, bad]).sample(frac=1, random_state=seed).reset_index(drop=True)
        out.to_csv(OUT_DIR / f"{split}.csv", index=False)

        print(f"\n{split}: {len(out)} rows")
        print(out["source"].value_counts().to_string())
        if len(bad):
            print("Misspelled names per region:")
            print(bad["region"].value_counts().sort_index().to_string())
            print("By edit type:")
            print(bad["perturb_op"].value_counts().to_string())

    print(f"\nSaved train.csv, val.csv, test.csv to {OUT_DIR}")