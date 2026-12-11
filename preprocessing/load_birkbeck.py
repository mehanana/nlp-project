# Loads the Birkbeck spelling error corpus, cleans it, and saves data/interim/birkbeck_clean.csv
from pathlib import Path


# Parse birkbeck.dat: a "$word" line gives the correct spelling, and the lines after it are its misspellings.
# Returns one dict per misspelling (label 1), keeping its correct word as base_id.
def load_birkbeck(path):
    rows, correct, cap = [], None, False
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("$"):
            raw = line[1:].strip()
            correct, cap = raw.lower(), raw[:1].isupper()
        elif correct:
            rows.append({"token": line.lower(), "base_id": correct, "label": 1,
                         "source": "birkbeck", "base_capitalized": cap})
    return rows


if __name__ == "__main__":
    from clean import clean_birkbeck

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    rows = load_birkbeck(PROJECT_ROOT / "data/raw/birkbeck/birkbeck.dat")
    print(f"Loaded {len(rows)} raw rows")

    df = clean_birkbeck(rows)
    out = PROJECT_ROOT / "data/interim/birkbeck_clean.csv"
    df.to_csv(out, index=False)
    print(f"Saved to {out}")