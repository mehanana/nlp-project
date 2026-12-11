# Rule-based spellchecker baseline built on pyspellchecker's edit-distance lookup.
# A token is flagged as a misspelling if it is not in the dictionary but is within max_distance
# edits of a dictionary word. Runs three dictionaries (English only, English + Western names,
# English + all names) and picks the edit-distance cutoff for each on the val set.
# Usage: python models/rule_based.py

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from nltk.metrics.distance import edit_distance
from spellchecker import SpellChecker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.metrics import PRED_DIR, binary_metrics  # noqa: E402
from models.data import load_splits  # noqa: E402

MAX_DISTANCES = [1, 2]  # edit-distance cutoffs tried on val
_spell = None  # one spellchecker per worker process


def build_checker(names=None):
    # English word list from pyspellchecker, optionally extended with known names
    spell = SpellChecker(distance=max(MAX_DISTANCES))
    if names is not None:
        spell.word_frequency.load_words(names)
    return spell


def _init_worker(names):
    # Each worker process builds its own spellchecker once, since it can't be shared between processes
    global _spell
    _spell = build_checker(names)


def _nearest(token):
    # Closest dictionary word and its edit distance (0 if the token is in the dictionary, None if nothing is close)
    if token in _spell:
        return token, 0
    nearest = _spell.correction(token)
    if nearest is None:
        return None, None
    return nearest, edit_distance(token, nearest, transpositions=True)


def find_nearest(tokens, names=None, desc="tokens"):
    # Search every token once at the largest distance, split across all CPU cores
    rows = []
    with Pool(initializer=_init_worker, initargs=(names,)) as pool:
        for row in pool.imap(_nearest, tokens, chunksize=50):
            rows.append(row)
            if len(rows) % 500 == 0 or len(rows) == len(tokens):
                print(f"\r{desc}: {len(rows)}/{len(tokens)} tokens", end="", flush=True)
    print()
    return pd.DataFrame(rows, columns=["nearest", "distance"], index=tokens.index)


def predict(nearest, max_distance):
    # In the dictionary: valid. Close to a dictionary word: misspelling. Close to nothing: unfamiliar name.
    d = nearest["distance"]
    return (d.notna() & (d >= 1) & (d <= max_distance)).astype(int)


if __name__ == "__main__":
    splits = load_splits()
    # Full cleaned names list (all regions), used to extend the English dictionary
    # keep_default_na=False so names like "Nan" or "Null" aren't read as missing
    all_names = pd.read_csv(PROJECT_ROOT / "data/interim/names_clean.csv",
                            keep_default_na=False, na_values=[""])
    # Western-only lexicon mimics a typical autocorrect dictionary
    western = all_names.loc[all_names["region"].isin(["anglophone", "western_northern_europe"]), "token"].tolist()
    lexicons = [
        ("rule_based_english_only", None),
        ("rule_based_western_names", western),
        ("rule_based_all_names", all_names["token"].tolist()),
    ]
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    # Run every dictionary: tune the cutoff on val, then predict on test
    for model, names in lexicons:
        print(f"\n{'=' * 20} {model} {'=' * 20}")

        # Pick the edit-distance cutoff with the best val F1
        val = splits["val"]
        val_nearest = find_nearest(val["token"], names, desc="val")
        val_f1 = {d: binary_metrics(val["label"], predict(val_nearest, d))["f1"] for d in MAX_DISTANCES}
        for d, f1 in val_f1.items():
            print(f"max distance {d}: val F1 = {f1:.3f}")
        best = max(val_f1, key=val_f1.get)
        print(f"Using max distance {best}")

        test = splits["test"]
        start = time.perf_counter()
        test_nearest = find_nearest(test["token"], names, desc="test")
        elapsed = time.perf_counter() - start
        print(f"Test runtime: {elapsed:.2f}s ({elapsed / len(test) * 1000:.3f} ms per token, all CPU cores)")

        out = pd.concat([test[["token", "label"]], test_nearest], axis=1)
        out["pred"] = predict(test_nearest, best)
        out.to_csv(PRED_DIR / f"{model}.csv", index=False)
        print(f"Saved predictions to {PRED_DIR / f'{model}.csv'}")
