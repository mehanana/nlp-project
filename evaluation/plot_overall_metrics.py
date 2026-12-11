"""Figure 1: overall test metrics by model.

Add this function to evaluation/plots.py (or keep it as its own file) and call
plot_overall_metrics("results/figures/overall_metrics_all_models.png").

The values are the ones reported in the paper:
- Rule-based and BiLSTM: from evaluation/metrics.py (3 decimals).
- CANINE: means and standard deviations over seeds 42, 43, 44
  (exp4_mean_std.csv from the CANINE notebook).
"""
import numpy as np
import matplotlib.pyplot as plt

MODELS = [
    "Rule: English\nonly", "Rule: English\n+ Western", "Rule: English\n+ all names\u2020",
    "BiLSTM", "BiLSTM\n+ aug", "CANINE-C", "CANINE-C\n+ aug", "CANINE-S\n+ aug",
]
METRICS = [
    "Real names flagged (FPR) \u2193", "Word misspellings caught \u2191",
    "Name misspellings caught \u2191", "F1 \u2191",
]
# rows follow MODELS; columns follow METRICS
VALUES = np.array([
    [0.762, 0.844, 0.746, 0.730],      # rule-based, English only
    [0.646, 0.848, 0.819, 0.772],      # rule-based, English + Western names
    [0.000, 0.852, 0.995, 0.960],      # rule-based, English + all names (upper bound)
    [0.092, 0.848, 0.140, 0.642],      # BiLSTM
    [0.236, 0.874, 0.651, 0.811],      # BiLSTM + aug
    [0.0905, 0.8562, 0.1244, 0.6393],  # CANINE-C, 3-seed mean
    [0.1617, 0.8363, 0.4346, 0.7407],  # CANINE-C + aug, 3-seed mean
    [0.1350, 0.8085, 0.4857, 0.7549],  # CANINE-S + aug, 3-seed mean
])
CANINE_ROWS = [5, 6, 7]
CANINE_STD = np.array([
    [0.0085, 0.0157, 0.0154, 0.0118],
    [0.0085, 0.0099, 0.0278, 0.0122],
    [0.0162, 0.0153, 0.0293, 0.0126],
])
UPPER_BOUND_ROW = 2
COLORS = ["#c0392b", "#7f8c8d", "#2166ac", "#e08a2c"]


def plot_overall_metrics(out_path="results/figures/overall_metrics_all_models.png"):
    x = np.arange(len(MODELS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(14, 6.2))

    for j, (metric, color) in enumerate(zip(METRICS, COLORS)):
        pos = x + (j - 1.5) * w
        bars = ax.bar(pos, VALUES[:, j], w, color=color, label=metric,
                      edgecolor="white", linewidth=0.4)
        # hatch the all-names dictionary, which is an upper bound by construction
        bars[UPPER_BOUND_ROW].set_hatch("//")
        bars[UPPER_BOUND_ROW].set_alpha(0.55)
        # seed std error bars for CANINE only
        ax.errorbar(pos[CANINE_ROWS], VALUES[CANINE_ROWS, j], yerr=CANINE_STD[:, j],
                    fmt="none", ecolor="black", capsize=2, lw=0.8)
        for i, (p, v) in enumerate(zip(pos, VALUES[:, j])):
            err = CANINE_STD[CANINE_ROWS.index(i), j] if i in CANINE_ROWS else 0
            label = f"{v:.4f}" if i in CANINE_ROWS else f"{v:.3f}"
            ax.text(p, v + err + 0.012, label, ha="center", va="bottom",
                    fontsize=6.3, rotation=90)

    for boundary in [2.5, 4.5]:  # separate rule-based / BiLSTM / CANINE
        ax.axvline(boundary, color="#999", lw=1, ls="--")

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Rate")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Overall test metrics by model (FPR: lower is better; others: higher is better)")
    ax.legend(ncol=4, fontsize=9, loc="upper center")
    fig.text(0.01, 0.01,
             "Error bars on CANINE: \u00b1 std over 3 seeds. BiLSTM: single runs. "
             "Rule-based: deterministic. Rule-based and BiLSTM values reported to 3 decimals.\n"
             "\u2020 Hatched: English + all names contains every test name, so it is an upper "
             "bound by construction, not a realistic system.",
             fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_overall_metrics()