"""Plot aggregate and per-label comparison CSVs from compare_results.py."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    overall = pd.read_csv(args.input_dir / f"{args.split}_overall.csv")
    labels = pd.read_csv(args.input_dir / f"{args.split}_per_label.csv")
    if set(overall["our_split"]) != {args.split} or set(labels["our_split"]) != {args.split}:
        raise ValueError("Input split does not match requested split")
    if len(set(overall["our_method"])) != 1 or set(overall["our_method"]) != set(labels["our_method"]):
        raise ValueError("Overall and per-label results must use the same method")
    if len(labels) != 28 or labels["emotion"].nunique() != 28:
        raise ValueError("Expected 28 unique labels")
    metrics = ["macro_precision", "macro_recall", "macro_f1", "micro_f1"]
    overall = overall.set_index("metric").loc[metrics]
    if overall[["published_bert", "our_score"]].isna().any().any() or labels[["published_bert_f1", "our_f1", "our_support"]].isna().any().any():
        raise ValueError("Comparison data contains missing values")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "Validation vs published test (preliminary)" if args.split == "validation" else "Test vs published test (verify protocol)"
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    x = np.arange(len(metrics))
    ax.bar(x - 0.19, overall["published_bert"], width=0.38, label="Published BERT")
    ax.bar(x + 0.19, overall["our_score"], width=0.38, label="Our model")
    ax.set_xticks(x, ["Macro precision", "Macro recall", "Macro F1", "Micro F1"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(suffix)
    ax.legend()
    fig.savefig(args.output_dir / f"{args.split}_overall_comparison.png", dpi=180)
    fig.savefig(args.output_dir / f"{args.split}_overall_comparison.pdf")
    plt.close(fig)

    labels = labels.sort_values("our_f1", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 11), constrained_layout=True)
    y = np.arange(len(labels))
    ax.hlines(y, labels["published_bert_f1"], labels["our_f1"], color="0.75", linewidth=1)
    ax.scatter(labels["published_bert_f1"], y, label="Published BERT", s=23)
    ax.scatter(labels["our_f1"], y, label="Our model", s=23)
    ax.set_yticks(y, [f"{emotion} (n={support})" for emotion, support in zip(labels["emotion"], labels["our_support"])])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score; n = our split's support")
    ax.set_title(suffix)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(args.output_dir / f"{args.split}_per_label_comparison.png", dpi=180)
    fig.savefig(args.output_dir / f"{args.split}_per_label_comparison.pdf")
    plt.close(fig)
    print(f"Saved {args.split} overall and per-label plots in {args.output_dir}")


if __name__ == "__main__":
    main()
