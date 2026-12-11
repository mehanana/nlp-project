# Makes the report figures from the prediction files in results/predictions/ and saves them to results/figures/:
#   bilstm_run_comparison.png  - Figure 1: BiLSTM trained without vs. with misspelled names
#   fpr_by_region.png          - Figure 2: share of real names wrongly flagged, by region, for every model
# Also saves fpr_by_region.csv, the numbers behind Figure 2.
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from evaluation.metrics import PRED_DIR  # noqa: E402
from models.data import load_splits  # noqa: E402

FIG_DIR = PROJECT_ROOT / "results/figures"
THRESHOLD = 0.5

# Categorical colors in a fixed order (checked for colorblind separation); text stays in neutral grays
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
# Two steps of one blue for the two BiLSTM training setups (without -> with name misspellings)
SETUP_COLORS = ["#84b9f3", "#1b64be"]

# Models in Figure 2: (label, prediction file pattern). A pattern matching several files (seeds) is averaged.
# The all-names dictionary is left out because it flags 0% of real names in every region.
FPR_MODELS = [
    ("Rule-based, English only", "rule_based_english_only.csv"),
    ("Rule-based, Western names", "rule_based_western_names.csv"),
    ("BiLSTM", "bilstm_words_only.csv"),
    ("BiLSTM, augmented", "bilstm_aug.csv"),
    ("CANINE-C", "canine.csv"),
    ("CANINE-C, augmented", "canine_aug.csv"),
    ("CANINE-S, augmented", "canine_s_aug050_seed*.csv"),
]

# Western regions first, then the rest grouped roughly by geography
REGIONS = {
    "anglophone": "Anglophone",
    "western_northern_europe": "W./N. Europe",
    "southern_europe": "S. Europe",
    "eastern_europe_central_asia": "E. Europe /\nC. Asia",
    "latin_america": "Latin\nAmerica",
    "mena": "MENA",
    "sub_saharan_africa": "Sub-Saharan\nAfrica",
    "south_asia": "South Asia",
    "east_asia": "East Asia",
    "southeast_asia": "Southeast\nAsia",
}


def wilson_interval(rate, n, z=1.96):
    # 95% Wilson confidence interval for a proportion; returns the distance below and above the rate
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denom
    return rate - (center - half), (center + half) - rate


def style_axes(ax):
    # Recessive axes: light horizontal grid behind the marks, no top/right border
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT)


def load_with_test(pattern):
    # Read every prediction file matching pattern and attach region and source from the test set
    test = load_splits()["test"]
    paths = sorted(PRED_DIR.glob(pattern))
    if not paths:
        sys.exit(f"No prediction file matches {PRED_DIR / pattern}")
    runs = []
    for path in paths:
        preds = pd.read_csv(path, keep_default_na=False, na_values=[""])
        cols = ["token", "pred"] + (["prob"] if "prob" in preds.columns else [])
        runs.append(test.merge(preds[cols], on="token", how="left"))
    return runs


def plot_bilstm_comparison():
    # Figure 1: rates for both BiLSTM training setups, then each setup's probability histogram
    setups = [
        ("Trained on word misspellings", "bilstm_words_only.csv"),
        ("Also trained on name misspellings", "bilstm_aug.csv"),
    ]
    rates = [
        ("Real names\nflagged", lambda df: df[df["label"] == 0]),
        ("Word misspellings\ncaught", lambda df: df[df["source"] == "birkbeck"]),
        ("Name misspellings\ncaught", lambda df: df[df["source"] == "perturbed"]),
    ]
    # Token types use different hues from the setup blues, so no color means two things in one figure
    token_types = [
        ("kaggle", "Real names", COLORS[1]),
        ("birkbeck", "Word misspellings", COLORS[2]),
        ("perturbed", "Name misspellings", COLORS[6]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})

    # Left panel: grouped bars with 95% Wilson intervals
    ax = axes[0]
    width = 0.36
    x = np.arange(len(rates))
    for i, (setup_label, pattern) in enumerate(setups):
        df = load_with_test(pattern)[0]
        values, lows, highs = [], [], []
        for _, select in rates:
            part = select(df)
            rate = part["pred"].mean()
            low, high = wilson_interval(rate, len(part))
            values.append(rate)
            lows.append(low)
            highs.append(high)
        pos = x + (i - 0.5) * width
        ax.bar(pos, values, width * 0.92, color=SETUP_COLORS[i], label=setup_label)
        ax.errorbar(pos, values, yerr=[lows, highs], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for p, v, h in zip(pos, values, highs):
            ax.text(p, v + h + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [r[0] for r in rates])
    ax.set_ylim(0, 1.1)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{t:.0%}" for t in np.linspace(0, 1, 6)])
    ax.set_ylabel("Share of tokens", color=TEXT)
    ax.set_title("BiLSTM: effect of training on misspelled names", color=TEXT)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    style_axes(ax)

    # Middle and right panels: probability of "misspelling" for each kind of token, one panel per setup
    bins = np.linspace(0, 1, 41)
    ymax = 0
    for ax, (setup_label, pattern) in zip(axes[1:], setups):
        df = load_with_test(pattern)[0]
        for source, label, color in token_types:
            probs = df.loc[df["source"] == source, "prob"]
            counts, _, _ = ax.hist(probs, bins=bins, histtype="step", linewidth=2, color=color, label=label)
            ymax = max(ymax, counts.max())
        ax.axvline(THRESHOLD, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2, label=f"Threshold ({THRESHOLD})")
        ax.set_xlabel("Predicted probability of misspelling", color=TEXT)
        ax.set_ylabel("Number of tokens", color=TEXT)
        ax.set_title(setup_label, color=TEXT)
        style_axes(ax)
    for ax in axes[1:]:
        ax.set_ylim(0, ymax * 1.08)
    axes[2].legend(frameon=False, loc="upper left", fontsize=9)

    fig.tight_layout()
    out = FIG_DIR / "bilstm_run_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fpr_by_region():
    # Figure 2: grouped bars of each region's false positive rate on real names, with 95% Wilson intervals
    rows = []
    for label, pattern in FPR_MODELS:
        runs = load_with_test(pattern)
        # Rate per region in each run, then the mean over runs (seeds); n is the 200 names per region
        per_run = [run[run["label"] == 0].groupby("region")["pred"].mean() for run in runs]
        fpr = pd.concat(per_run, axis=1).mean(axis=1)
        n = runs[0][runs[0]["label"] == 0].groupby("region").size()
        if len(runs) > 1:
            label = f"{label} (mean of {len(runs)} seeds)"
        for region in REGIONS:
            low, high = wilson_interval(fpr[region], n[region])
            rows.append({"model": label, "region": region, "fpr": fpr[region], "n": n[region],
                         "ci_low": fpr[region] - low, "ci_high": fpr[region] + high})
    table = pd.DataFrame(rows)

    models = list(dict.fromkeys(table["model"]))
    x = np.arange(len(REGIONS))
    group_width = 0.84
    width = group_width / len(models)

    fig, ax = plt.subplots(figsize=(15, 5.2))
    for i, model in enumerate(models):
        part = table[table["model"] == model].set_index("region").loc[list(REGIONS)]
        pos = x - group_width / 2 + (i + 0.5) * width
        ax.bar(pos, part["fpr"], width * 0.88, color=COLORS[i], label=model)
        ax.errorbar(pos, part["fpr"], yerr=[part["fpr"] - part["ci_low"], part["ci_high"] - part["fpr"]],
                    fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.5)
        # A 0% bar is invisible, so label it
        for p, v in zip(pos, part["fpr"]):
            if v == 0:
                ax.text(p, 0.035, "0%", ha="center", va="bottom", fontsize=7, color=TEXT, rotation=90)

    ax.set_xticks(x, list(REGIONS.values()))
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6), [f"{t:.0%}" for t in np.linspace(0, 1, 6)])
    ax.set_ylabel("Real names wrongly flagged", color=TEXT)
    ax.set_title("False positive rate on real names by region (200 names per region, 95% Wilson intervals)",
                 color=TEXT)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=9)
    style_axes(ax)

    fig.tight_layout()
    out = FIG_DIR / "fpr_by_region.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")

    table_out = FIG_DIR / "fpr_by_region.csv"
    table.to_csv(table_out, index=False)
    print(f"Saved {table_out}")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_bilstm_comparison()
    plot_fpr_by_region()
