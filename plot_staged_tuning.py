"""Generate one publication-ready figure from staged GoEmotions tuning results.

Reads (created by train.py):
    outputs/experiments/stage_comparisons.csv
    outputs/validation/metrics.csv

Writes:
    outputs/figures/staged_tuning.pdf   (vector, recommended for LaTeX)
    outputs/figures/staged_tuning.png   (preview)

Usage: py plot_staged_tuning.py
Requires: matplotlib, pandas
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUTPUTS = Path("outputs")
NGRAMS = {"(1, 1)": "Unigram", "(2, 2)": "Bigram", "(3, 3)": "Trigram"}
METHODS = {
    "default_0.50": "Default (0.50)",
    "global_tuned": "Global tuned",
    "per_class_tuned": "Per-class tuned",
}


def load_table(path, required_columns):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run train.py first.")
    table = pd.read_csv(path, keep_default_na=False)
    missing = set(required_columns) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    table["macro_f1"] = pd.to_numeric(table["macro_f1"])
    return table


def plot_panel(ax, title, labels, scores):
    # Order categories top-to-bottom as supplied.
    y = list(range(len(labels)))
    bars = ax.barh(y, scores, height=0.63)
    best_bar = bars[scores.index(max(scores))]
    best_bar.set_linewidth(1.5)
    best_bar.set_edgecolor("black")

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.56)
    ax.set_xticks([0, 0.2, 0.4])
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10, loc="left", weight="bold", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    for yi, score in zip(y, scores):
        ax.text(score + 0.008, yi, f"{score:.4f}", va="center", fontsize=8)


def main():
    comparisons = load_table(
        OUTPUTS / "experiments/stage_comparisons.csv",
        ["stage", "ngram_range", "C", "class_weight", "macro_f1"],
    )
    methods = load_table(OUTPUTS / "validation/metrics.csv", ["method", "macro_f1"])

    ngram = comparisons[comparisons["stage"] == "ngram"].set_index("ngram_range")
    if len(ngram) != 3 or set(ngram.index) != set(NGRAMS):
        raise ValueError(
            "Stage 1 must contain independent (1,1), (2,2), (3,3) experiments."
        )
    ngram = ngram.loc[list(NGRAMS)]

    regularization = comparisons[comparisons["stage"] == "C"].copy()
    regularization["C"] = pd.to_numeric(regularization["C"])
    regularization = regularization.sort_values("C")
    if len(regularization) != 5 or set(regularization["C"]) != {0.1, 0.3, 1, 3, 10}:
        raise ValueError("Stage 2 must contain C = 0.1, 0.3, 1, 3, 10.")

    weights = comparisons[comparisons["stage"] == "class_weight"].set_index(
        "class_weight"
    )
    if len(weights) != 2 or set(weights.index) != {"None", "balanced"}:
        raise ValueError("Stage 3 must compare class_weight=None and balanced.")
    weights = weights.loc[["None", "balanced"]]

    methods = methods.set_index("method")
    if not set(METHODS).issubset(methods.index):
        raise ValueError(
            "Stage 4 needs default, global, and per-class threshold metrics."
        )
    methods = methods.loc[list(METHODS)]

    panels = [
        (
            "(a) N-gram representation",
            list(NGRAMS.values()),
            ngram["macro_f1"].tolist(),
        ),
        (
            "(b) Regularization (C)",
            [f"{c:g}" for c in regularization["C"]],
            regularization["macro_f1"].tolist(),
        ),
        ("(c) Class weighting", ["None", "Balanced"], weights["macro_f1"].tolist()),
        (
            "(d) Decision threshold",
            list(METHODS.values()),
            methods["macro_f1"].tolist(),
        ),
    ]

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), constrained_layout=True)
    for ax, (title, labels, scores) in zip(axes.flat, panels):
        plot_panel(ax, title, labels, scores)
        ax.set_xlabel("Validation macro-F1", fontsize=8)

    output_dir = OUTPUTS / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "staged_tuning.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "staged_tuning.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_dir / 'staged_tuning.pdf'} and .png")


if __name__ == "__main__":
    main()
