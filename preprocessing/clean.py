import pandas as pd
from unidecode import unidecode

def clean_birkbeck(rows):
    df = pd.DataFrame(rows)
    correct_words = set(df["base_id"])
    steps = [
        ("capitalized base word", ~df["base_capitalized"]),
        ("non a-z token", df["token"].str.fullmatch(r"[a-z]+")),
        ("multi-word base", ~df["base_id"].str.contains(r"[\s_]")),
        ("token == base", df["token"] != df["base_id"]),
        ("single character", df["token"].str.len() > 1),
        ("real-word error", ~df["token"].isin(correct_words)),
    ]
    for name, mask in steps:
        before = len(df)
        df = df[mask.reindex(df.index)]
        print(f"Dropped {before - len(df)} ({name})")
    df = df.drop_duplicates(subset="token", keep="first")
    print(f"Final: {len(df)} rows")
    return df.drop(columns="base_capitalized")

def _drop(df, mask, name):
    print(f"Dropped {(~mask).sum()} ({name})")
    return df[mask]


def clean_names(df, regions, min_count=50):
    code_to_region = {c: r for r, codes in regions.items() for c in codes}

    # Row-level filters
    df = _drop(df, df["name"].str.fullmatch(r"[a-z\u00c0-\u024f]+"), "non-Latin script rows")
    ascii_map = {n: unidecode(n).lower() for n in df["name"].unique()}
    df = df.assign(token=df["name"].map(ascii_map))
    df = _drop(df, df["token"].str.fullmatch(r"[a-z]+"), "rows not a-z after unidecode")

    # One row per name: total count, most common country, and that country's share
    by_country = df.groupby(["token", "country"], as_index=False)["count"].sum()
    grouped = by_country.groupby("token")["count"]
    totals = grouped.sum()
    top = by_country.loc[grouped.idxmax()].set_index("token")["country"]
    top_share = grouped.max() / totals
    names = pd.DataFrame({"count": totals, "country": top, "top_share": top_share}).reset_index()
    print(f"Unique names: {len(names)}")

    # Name-level filters
    names = _drop(names, names["count"] >= min_count, f"count < {min_count}")
    names = _drop(names, names["token"].str.len() > 1, "single character")
    names["region"] = names["country"].map(code_to_region)
    names = _drop(names, names["region"].notna(), "country not in any region")

    names = names.assign(base_id=names["token"], label=0, source="kaggle")
    print(f"Final: {len(names)} rows")
    return names[["token", "base_id", "label", "source", "country", "region", "count", "top_share"]]

def remove_name_overlap(bb, nm, overlap_path=None):
    overlap_mask = bb["token"].isin(nm["token"])
    print(f"Dropped {overlap_mask.sum()} (Birkbeck tokens that are names)")

    if overlap_path is not None:
        overlap = nm[nm["token"].isin(bb.loc[overlap_mask, "token"])]
        overlap = overlap.merge(
            bb.loc[overlap_mask, ["token", "base_id"]].rename(columns={"base_id": "birkbeck_base_id"}),
            on="token",
        )
        overlap.to_csv(overlap_path, index=False)
        print(f"Saved {len(overlap)} overlap rows to {overlap_path}")

    return bb[~overlap_mask]