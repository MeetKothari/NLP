"""Train and tune the TF-IDF + one-vs-rest logistic regression model.

Fits the model on the GoEmotions (simplified) train split, tunes parameters
and thresholds on validation, and saves the model and train/validation
predictions to outputs/ so the other scripts can use them.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

DATASET_NAME = "google-research-datasets/go_emotions"
DATASET_CONFIG = "simplified"
OUTPUTS_DIR = Path("outputs")
RARE_CLASSES = ["grief", "pride", "relief", "nervousness", "embarrassment"]


def load_train_val():
    """Load GoEmotions (simplified) train and validation splits."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    label_names = dataset["train"].features["labels"].feature.names

    mlb = MultiLabelBinarizer(classes=list(range(len(label_names))))
    mlb.fit([list(range(len(label_names)))])

    splits = {}
    for split in ("train", "validation"):
        ds = dataset[split]
        splits[split] = {
            "ids": list(ds["id"]),
            "texts": list(ds["text"]),
            "Y": mlb.transform(ds["labels"]).astype(np.int8),
        }
    return splits, label_names


def evaluate(y_true, y_pred, label_names):
    """Compute overall and per-label metrics (zero_division=0)."""
    overall = {
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    per_label = pd.DataFrame(
        {
            "emotion": label_names,
            "support": support.astype(int),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    )
    return overall, per_label


def save_preds_parquet(path, ids, texts, y_true, y_prob, y_pred, label_names):
    """Save ids, texts, true labels, probabilities, and predictions to parquet."""
    cols = {"id": ids, "text": texts}
    for i, name in enumerate(label_names):
        cols[f"y_true_{name}"] = y_true[:, i].astype(np.int8)
        cols[f"y_prob_{name}"] = y_prob[:, i].astype(np.float32)
        cols[f"y_pred_{name}"] = y_pred[:, i].astype(np.int8)
    pd.DataFrame(cols).to_parquet(path, index=False)


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading GoEmotions (train & validation)...")
    splits, label_names = load_train_val()
    X_train, Y_train = splits["train"]["texts"], splits["train"]["Y"]
    X_val, Y_val = splits["validation"]["texts"], splits["validation"]["Y"]

    tfidf_params = {
        "lowercase": True,
        "ngram_range": (1, 1),
        "min_df": 2,
        "sublinear_tf": True,
    }
    logreg_params = {
        "C": 1.0,
        "class_weight": None,
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
    }
    threshold = 0.5

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            (
                "clf",
                OneVsRestClassifier(LogisticRegression(**logreg_params), n_jobs=-1),
            ),
        ]
    )

    print("Training baseline TF-IDF + OvR Logistic Regression...")
    t0 = time.perf_counter()
    pipeline.fit(X_train, Y_train)
    vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)
    print(f"Finished in {time.perf_counter() - t0:.1f}s | Vocab: {vocab_size:,}")

    train_probs = pipeline.predict_proba(X_train)
    val_probs = pipeline.predict_proba(X_val)
    train_preds = (train_probs >= threshold).astype(np.int8)
    val_preds = (val_probs >= threshold).astype(np.int8)

    overall, per_label = evaluate(Y_val, val_preds, label_names)

    print(f"\nValidation results (threshold={threshold}):")
    for metric, value in overall.items():
        print(f"  {metric:<16}: {value:.4f}")

    print("\nLowest-prevalence classes (validation):")
    print(
        per_label[per_label["emotion"].isin(RARE_CLASSES)]
        .sort_values("support")
        .to_string(index=False)
    )

    joblib.dump(pipeline, OUTPUTS_DIR / "model.joblib")

    with open(OUTPUTS_DIR / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold_method": f"fixed_{threshold}",
                "zero_division": 0,
                "label_names": label_names,
                "model_settings": {
                    "tfidf": {
                        **tfidf_params,
                        "ngram_range": list(tfidf_params["ngram_range"]),
                    },
                    "logreg": logreg_params,
                },
                "thresholds": {name: float(threshold) for name in label_names},
            },
            f,
            indent=2,
        )

    save_preds_parquet(
        OUTPUTS_DIR / "preds_train.parquet",
        splits["train"]["ids"],
        X_train,
        Y_train,
        train_probs,
        train_preds,
        label_names,
    )
    save_preds_parquet(
        OUTPUTS_DIR / "preds_val.parquet",
        splits["validation"]["ids"],
        X_val,
        Y_val,
        val_probs,
        val_preds,
        label_names,
    )

    val_summary = {
        "run_name": "v0_baseline",
        "ngram_range": str(tfidf_params["ngram_range"]),
        "min_df": tfidf_params["min_df"],
        "C": logreg_params["C"],
        "class_weight": str(logreg_params["class_weight"]),
        "threshold": threshold,
        **overall,
        "bottom5_macro_f1": float(
            per_label.loc[per_label["emotion"].isin(RARE_CLASSES), "f1"].mean()
        ),
    }
    pd.DataFrame([val_summary]).to_csv(OUTPUTS_DIR / "val_results.csv", index=False)
    per_label.sort_values("emotion").to_csv(
        OUTPUTS_DIR / "val_per_label.csv", index=False
    )

    print(
        "\nSaved outputs/model.joblib, thresholds.json, preds_train.parquet, preds_val.parquet, val_results.csv, and val_per_label.csv"
    )


if __name__ == "__main__":
    main()
