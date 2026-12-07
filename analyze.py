"""Error analysis based on the presentation feedback (prof-feedback.md).

Uses the saved model and train/validation predictions from outputs/ to inspect
class overlap on high-loss training examples and do a closer look at
low-prevalence emotion classes.
"""

from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TRAIN_FILE = Path("outputs/analysis/train_predictions.parquet")
VAL_FILE = Path("outputs/validation/predictions.parquet")

LOW_PREVALENCE_CLASSES = [
    "grief",
    "pride",
    "relief",
    "nervousness",
    "embarrassment",
    "remorse"
]

def load_data():
    """Load the train predictions and return as a DataFrame."""
    df = pd.read_parquet(TRAIN_FILE)

    print(f"Loaded {len(df)} training examples from {TRAIN_FILE}.")

    return df

def calculate_loss(df):
    """Calculate binary cross-entropy loss for each example"""

    true_cols = [col for col in df.columns if col.startswith("y_true_")] # Actual labels
    prob_cols = [col for col in df.columns if col.startswith("y_prob_")] # Predicted probabilities

    y_true = df[true_cols].to_numpy()
    y_prob = df[prob_cols].to_numpy()

    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)  # Avoid log(0)

    # Calculate binary cross-entropy loss
    losses = - (y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob))

    # Average loss across all emotions
    df["loss"] = losses.mean(axis=1)

    return df

def inspect_high_loss(df): 
    """Inspect the gold and predicted labels for high-loss examples."""

    true_cols = [col for col in df.columns if col.startswith("y_true_")]
    prob_cols = [col for col in df.columns if col.startswith("y_prob_")]
    pred_cols = [col for col in df.columns if col.startswith("y_pred_")]

    top_examples = df.nlargest(10, "loss")

    for _, row in top_examples.iterrows():
        # Emotions actually assigned to this comment
        gold = [col.replace("y_true_", "") for col in true_cols if row[col] == 1]

        # Emotions predicted by the model
        pred = [col.replace("y_pred_", "") for col in pred_cols if row[col] == 1]

        print("\n" + "=" * 60)
        print("Comment:", row["text"])
        print("Loss:", round(row["loss"], 4))
        print("Gold labels:", gold)
        print("Predicted labels:", pred)

def analyze_class_overlap(df):
    """Find emotion labels that appear together in the dataset."""
    true_cols = [col for col in df.columns if col.startswith("y_true_")]

    # Count occurrences of each emotion
    emotion_counts = Counter()
    for _, row in df.iterrows():
        emotions = [col.replace("y_true_", "") for col in true_cols if row[col] == 1]
        
        for pair in combinations(sorted(emotions), 2):
            emotion_counts[pair] += 1

    # Count co-occurrences of emotion pairs
    print("\n\nHighest Co-occurrence Frequencies:")
    for (emotion1, emotion2), count in emotion_counts.most_common(15):
        print(f"  {emotion1} & {emotion2}: {count}")

def plot_cooccurrence_heatmap(df):
    """Plot a heatmap of emotion co-occurrences."""
    true_cols = sorted([col for col in df.columns if col.startswith("y_true_")])
    emotions = [col.replace("y_true_", "") for col in true_cols]

    # Create a co-occurrence matrix
    co_occurrence_matrix = np.zeros((len(emotions), len(emotions)), dtype=int)

    # Matrix contining actual labels
    y_true = df[true_cols].to_numpy(dtype=int)

    coocccurence = y_true.T @ y_true  # Matrix multiplication to get co-occurrences

    np.fill_diagonal(coocccurence, 0)  # Remove self-co-occurrences

    fig, ax = plt.subplots(figsize=(14, 12))

    heatmap = ax.imshow(coocccurence, cmap="Blues")

    ax.set_xticks(range(len(emotions)))
    ax.set_xticklabels(emotions, rotation=90)

    ax.set_yticks(range(len(emotions)))
    ax.set_yticklabels(emotions)

    ax.set_title("Emotion Co-occurrence Heatmap")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Emotion")

    fig.colorbar(heatmap, ax=ax, label="Co-occurrence Count")

    plt.tight_layout()

    output_file = Path("outputs/analysis/emotion_cooccurrence_heatmap.png")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_file)

    print(f"Saved co-occurrence heatmap to {output_file}.")

    plt.show()

def analyze_class_prevalence(df):
    """Count how often each emotion appears in the training dataset."""

    true_cols = [col for col in df.columns if col.startswith("y_true_")]

    emotion_counts = df[true_cols].sum().sort_values()

    print("\n\nEmotion Prevalence in Training Data:")

    for col, count in emotion_counts.items():
        emotion = col.replace("y_true_", "")
        percentage = (count / len(df)) * 100

        print(f"  {emotion:15} {count:6} ({percentage:.2f}%)")

    return emotion_counts

def inspect_validation_data():
    """Check the saved validation predictions"""
    
    df = pd.read_parquet(VAL_FILE)

    print("\n\nValidation dataset:")
    print(f"Number of examples: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")

    print("\nAvailable prediction columns:")
    print([col for col in df.columns if col.startswith("y_pred_")])

    print("\nAvailable gold-label columns:")
    print([col for col in df.columns if col.startswith("y_true_")])

def analyze_rare_classes():
    """Inspect the low-prevalence emotion classes in the training dataset"""

    df = pd.read_parquet(VAL_FILE)

    results = []

    for emotion in LOW_PREVALENCE_CLASSES:
        # Get actual labels and model predictions
        y_true = df[f"y_true_{emotion}"].to_numpy()
        y_pred = df[f"y_pred_{emotion}"].to_numpy()

        # Count correct and incorrect predictions
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        # Calculate precision, recall, and F1 score
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results.append({
            "emotion": emotion,
            "support": int(np.sum(y_true)),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

    results_df = pd.DataFrame(results)

    print("\n\nLow-Prevalence Emotion Class Analysis:")
    print(results_df.round(3).to_string(index=False))

    # Save results to CSV
    output_file = Path("outputs/analysis/low_prevalence_class_analysis.csv")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)

    print(f"\n Metrics saved to {output_file}.")

    return results_df

def inspect_rare_class_errors():
    """Inspect false positives and false negatives for rare emotions."""

    df = pd.read_parquet(VAL_FILE)

    classes_to_inspect = ["relief", "grief", "nervousness"]

    for emotion in classes_to_inspect:

        y_true = df[f"y_true_{emotion}"]
        y_pred = df[f"y_pred_{emotion}"]
        y_prob = df[f"y_prob_{emotion}"]

        # Find incorrectly predicted examples
        false_positives = df[(y_true == 0) & (y_pred == 1)].copy()
        false_negatives = df[(y_true == 1) & (y_pred == 0)].copy()

        print("\n" + "=" * 70)
        print(f"ERROR ANALYSIS: {emotion.upper()}")

        print("\nFALSE POSITIVES:")
        # five most confident incorrect predictions
        false_positives = false_positives.sort_values(
            f"y_prob_{emotion}", ascending=False
        )

        for _, row in false_positives.head(5).iterrows():
            other_gold = [
                col.replace("y_true_", "")
                for col in df.columns
                if col.startswith("y_true_")
                and col != f"y_true_{emotion}"
                and row[col] == 1
            ]

            print("\nComment:", row["text"])
            print("Probability:", round(row[f"y_prob_{emotion}"], 3))
            print("Other gold labels:", other_gold)

        print("\nFALSE NEGATIVES:")
        # five missed examples with the highest predicted probability
        false_negatives = false_negatives.sort_values(
            f"y_prob_{emotion}", ascending=False
        )

        for _, row in false_negatives.head(5).iterrows():
            other_gold = [
                col.replace("y_true_", "")
                for col in df.columns
                if col.startswith("y_true_")
                and col != f"y_true_{emotion}"
                and row[col] == 1
            ]

            other_predictions = [
                col.replace("y_pred_", "")
                for col in df.columns
                if col.startswith("y_pred_")
                and col != f"y_pred_{emotion}"
                and row[col] == 1
            ]

            print("\nComment:", row["text"])
            print("Probability:", round(row[f"y_prob_{emotion}"], 3))
            print("Other gold labels:", other_gold)
            print("Other predicted labels:", other_predictions)


def analyze_all_class_performance():
    """Calculate validation performance for all emotions."""
    train_df = pd.read_parquet(TRAIN_FILE)
    validation_df = pd.read_parquet(VAL_FILE)

    results = []

    true_cols = [
        col for col in train_df.columns
        if col.startswith("y_true_")
    ]

    for col in true_cols:
        emotion = col.replace("y_true_", "")

        y_train = train_df[col].to_numpy()
        y_true = validation_df[f"y_true_{emotion}"].to_numpy()
        y_pred = validation_df[f"y_pred_{emotion}"].to_numpy()

        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        results.append({
            "emotion": emotion,
            "train_support": int(np.sum(y_train)),
            "validation_support": int(np.sum(y_true)),
            "predicted_positives": int(np.sum(y_pred)),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("train_support")

    output_file = Path("outputs/analysis/all_class_metrics.csv")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)

    print("\nPerformance Across All 28 Emotions:")
    print(results_df.round(3).to_string(index=False))
    print(f"\nAll-class metrics saved to: {output_file}")

    return results_df


def plot_prevalence_vs_f1(results_df):
    """Compare training prevalence with validation F1."""

    fig, ax = plt.subplots(figsize=(12, 7))

    rare = results_df[results_df["emotion"].isin(LOW_PREVALENCE_CLASSES)]

    common = results_df[~results_df["emotion"].isin(LOW_PREVALENCE_CLASSES)]

    ax.scatter(
        common["train_support"],
        common["f1_score"],
        label="Other emotions",
        alpha=0.7,
        s=65
    )

    ax.scatter(
        rare["train_support"],
        rare["f1_score"],
        label="Low-prevalence emotions",
        s=85
    )

    for _, row in rare.iterrows():
        ax.annotate(
            row["emotion"],
            (row["train_support"], row["f1_score"]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Positive Training Examples (log scale)")
    ax.set_ylabel("Validation F1 Score")
    ax.set_title("Training Prevalence vs. Validation F1 Score")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    output_file = Path("outputs/analysis/prevalence_vs_f1.png")
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"\nPrevalence chart saved to: {output_file}")
    plt.show()


def plot_rare_class_metrics(results_df):
    """Compare all emotions, highlighting low-prevalence classes."""

    results = results_df.sort_values("train_support").copy()

    fig, ax = plt.subplots(figsize=(16, 9))

    x = np.arange(len(results))
    width = 0.25

    # Identify which emotions are low-prevalence.
    rare_mask = results["emotion"].isin(LOW_PREVALENCE_CLASSES)

    # Plot all emotions in neutral colors.
    ax.bar(
        x[~rare_mask] - width,
        results.loc[~rare_mask, "precision"],
        width,
        label="Precision",
        color="lightgray"
    )

    ax.bar(
        x[~rare_mask],
        results.loc[~rare_mask, "recall"],
        width,
        label="Recall",
        color="silver"
    )

    ax.bar(
        x[~rare_mask] + width,
        results.loc[~rare_mask, "f1_score"],
        width,
        label="F1 Score",
        color="darkgray"
    )

    # Highlight the six low-prevalence emotions.
    ax.bar(
        x[rare_mask] - width,
        results.loc[rare_mask, "precision"],
        width,
        color="tab:blue"
    )

    ax.bar(
        x[rare_mask],
        results.loc[rare_mask, "recall"],
        width,
        color="tab:orange"
    )

    ax.bar(
        x[rare_mask] + width,
        results.loc[rare_mask, "f1_score"],
        width,
        color="tab:green"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        results["emotion"],
        rotation=55,
        ha="right"
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_xlabel("Emotion")
    ax.set_title(
        "Precision, Recall, and F1 Across All Emotions\n"
        "Highlighted: Low-Prevalence Classes"
    )

    # Create metric legend and prevalence legend.
    from matplotlib.patches import Patch

    legend_items = [
        Patch(facecolor="tab:blue", label="Precision (rare classes)"),
        Patch(facecolor="tab:orange", label="Recall (rare classes)"),
        Patch(facecolor="tab:green", label="F1 (rare classes)"),
        Patch(facecolor="lightgray", label="Other emotions")
    ]

    ax.legend(handles=legend_items)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_file = Path(
        "outputs/analysis/all_emotions_metric_comparison.png"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"\nAll-emotion comparison saved to: {output_file}")

    plt.show()

def analyze_rare_class_confusions():
    """Find labels associated with false positives and false negatives."""

    df = pd.read_parquet(VAL_FILE)
    results = []

    for emotion in LOW_PREVALENCE_CLASSES:
        y_true = df[f"y_true_{emotion}"]
        y_pred = df[f"y_pred_{emotion}"]

        # False positives: predicted this emotion, but it was not a gold label.
        false_positives = df[(y_true == 0) & (y_pred == 1)]

        # False negatives: gold label contains this emotion, but it was missed.
        false_negatives = df[(y_true == 1) & (y_pred == 0)]

        fp_counts = Counter()
        fn_counts = Counter()

        # Find other gold labels associated with false positives.
        for _, row in false_positives.iterrows():
            other_gold = [
                col.replace("y_true_", "")
                for col in df.columns
                if col.startswith("y_true_")
                and col != f"y_true_{emotion}"
                and row[col] == 1
            ]
            fp_counts.update(other_gold)

        # Find other predicted labels associated with false negatives.
        for _, row in false_negatives.iterrows():
            other_predictions = [
                col.replace("y_pred_", "")
                for col in df.columns
                if col.startswith("y_pred_")
                and col != f"y_pred_{emotion}"
                and row[col] == 1
            ]
            fn_counts.update(other_predictions)

        # Store the five most frequent associations for each error type.
        for error_type, counts, error_total in [
            ("False Positive", fp_counts, len(false_positives)),
            ("False Negative", fn_counts, len(false_negatives))
        ]:
            for other_emotion, count in counts.most_common(5):
                results.append({
                    "rare_emotion": emotion,
                    "error_type": error_type,
                    "associated_emotion": other_emotion,
                    "count": count,
                    "error_examples": error_total
                })

    results_df = pd.DataFrame(results)

    output_file = Path("outputs/analysis/rare_class_associations.csv")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)

    print("\nMost Common Emotion Associations in Rare-Class Errors:")
    print(results_df.to_string(index=False))
    print(f"\nAssociations saved to: {output_file}")

    return results_df


def plot_rare_class_associations(results_df):
    """Plot the most common label associations for rare-class errors."""

    fig, axes = plt.subplots(
        nrows=len(LOW_PREVALENCE_CLASSES),
        ncols=2,
        figsize=(15, 20)
    )

    for i, emotion in enumerate(LOW_PREVALENCE_CLASSES):
        for j, error_type in enumerate(
            ["False Positive", "False Negative"]
        ):
            ax = axes[i, j]

            subset = results_df[
                (results_df["rare_emotion"] == emotion)
                & (results_df["error_type"] == error_type)
            ].sort_values("count")

            if subset.empty:
                ax.text(
                    0.5, 0.5,
                    "No associated labels found",
                    ha="center",
                    va="center"
                )
                ax.set_axis_off()
                continue

            ax.barh(
                subset["associated_emotion"],
                subset["count"]
            )

            ax.set_xlabel("Number of occurrences")
            ax.set_title(f"{emotion.title()} - {error_type}")
            ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Emotion Associations in Low-Prevalence Class Errors",
        fontsize=16,
        y=1.01
    )

    plt.tight_layout()

    output_file = Path(
        "outputs/analysis/rare_class_associations.png"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"\nAssociation chart saved to: {output_file}")

    plt.show()

if __name__ == "__main__":
    df = load_data()
    df = calculate_loss(df)
    inspect_high_loss(df)
    analyze_class_overlap(df)
    plot_cooccurrence_heatmap(df)
    emotion_counts = analyze_class_prevalence(df)
    inspect_validation_data()
    analyze_rare_classes()
    inspect_rare_class_errors()

    all_metrics = analyze_all_class_performance()
    plot_prevalence_vs_f1(all_metrics)
    plot_rare_class_metrics(all_metrics)

    associations = analyze_rare_class_confusions()
    plot_rare_class_associations(associations)