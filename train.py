"""Train and tune the GoEmotions TF-IDF + one-vs-rest logistic regression model.

Run: python train.py

Uses only the train/validation splits. Selects n-grams, C and class weights
using globally tuned validation macro-F1, then compares global versus per-label
thresholds for the winning model. The test split is never loaded.
"""

import json
import platform
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

DATASET = "google-research-datasets/go_emotions"
OUTPUT = Path("outputs")
NGRAMS = ((1, 1), (1, 2), (1, 3))
C_VALUES = (0.1, 0.3, 1.0, 3.0, 10.0)
THRESHOLDS = np.r_[0, 0.001, 0.002, 0.005, np.arange(1, 100) / 100, 1.0]
RARE_LABELS = {"grief", "pride", "relief", "nervousness", "embarrassment"}
SEED = 42


def load_data():
    train, validation = load_dataset(
        DATASET, "simplified", split=["train", "validation"]
    )
    labels = list(train.features["labels"].feature.names)
    splits = {}
    for split, ds in (("train", train), ("validation", validation)):
        gold = np.zeros((len(ds), len(labels)), dtype=bool)
        for i, label_ids in enumerate(ds["labels"]):
            gold[i, label_ids] = True
        splits[split] = {
            "text": list(ds["text"]),
            "id": list(ds["id"]),
            "gold": gold,
            "fingerprint": getattr(ds, "_fingerprint", None),
        }
    return splits, labels


def evaluate(gold, pred):
    """Exact multilabel metrics with zero_division=0, plus label-wise counts."""
    gold, pred = np.asarray(gold, bool), np.asarray(pred, bool)
    tp = np.sum(gold & pred, axis=0)
    fp = np.sum(~gold & pred, axis=0)
    fn = np.sum(gold & ~pred, axis=0)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp), float), where=tp + fp > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(tp), float), where=tp + fn > 0)
    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros(len(tp), float),
        where=2 * tp + fp + fn > 0,
    )
    total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
    micro_denom = 2 * total_tp + total_fp + total_fn
    overall = {
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "micro_f1": float(2 * total_tp / micro_denom) if micro_denom else 0.0,
        "hamming_loss": float((total_fp + total_fn) / gold.size),
    }
    labels = {
        "support": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return overall, labels


def label_table(names, values, method):
    return pd.DataFrame({"method": method, "emotion": names, **values})


def threshold_sweep(gold, prob, names, config):
    """Find the best common threshold; keep all scores for report plots."""
    rows = []
    for t in THRESHOLDS:
        scores, per_label = evaluate(gold, prob >= t)
        rare = [i for i, name in enumerate(names) if name in RARE_LABELS]
        rows.append(
            {
                "config": config,
                "threshold": float(t),
                **scores,
                "rare_macro_f1": float(per_label["f1"][rare].mean()) if rare else None,
            }
        )
    # Tie-break: prefer the threshold closest to the conventional 0.50.
    best = max(rows, key=lambda r: (r["macro_f1"], -abs(r["threshold"] - 0.5)))
    return best, rows


def tune_per_label(gold, prob, names, global_threshold):
    """Optimize each label's validation F1; tie-break toward global threshold."""
    selected = []
    for j in range(len(names)):
        best_t, best_f1 = float(global_threshold), -1.0
        for t in THRESHOLDS:
            p = prob[:, j] >= t
            tp = np.count_nonzero(gold[:, j] & p)
            fp = np.count_nonzero(~gold[:, j] & p)
            fn = np.count_nonzero(gold[:, j] & ~p)
            denom = 2 * tp + fp + fn
            f1 = 2 * tp / denom if denom else 0.0
            if f1 > best_f1 + 1e-12 or (
                abs(f1 - best_f1) <= 1e-12
                and abs(t - global_threshold) < abs(best_t - global_threshold)
            ):
                best_t, best_f1 = float(t), f1
        selected.append(best_t)
    return np.array(selected)


def fit_model(splits, ngrams, c, weight):
    tfidf = dict(lowercase=True, ngram_range=ngrams, min_df=2, sublinear_tf=True)
    logreg = dict(
        C=c, class_weight=weight, solver="lbfgs", max_iter=1000, random_state=SEED
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", OneVsRestClassifier(LogisticRegression(**logreg), n_jobs=1)),
        ]
    )
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(splits["train"]["text"], splits["train"]["gold"])
    seconds = time.perf_counter() - started
    prob = model.predict_proba(splits["validation"]["text"])
    convergence_warnings = sum(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )
    n_iter = [
        int(est.n_iter_.max()) if hasattr(est, "n_iter_") else 0
        for est in model.named_steps["clf"].estimators_
    ]
    info = {
        "ngram_range": str(ngrams),
        "C": c,
        "class_weight": str(weight),
        "vocabulary_size": len(model.named_steps["tfidf"].vocabulary_),
        "fit_seconds": round(seconds, 3),
        "max_iterations_used": max(n_iter),
        "classes_at_max_iter": sum(n >= 1000 for n in n_iter),
        "convergence_warnings": convergence_warnings,
    }
    return model, prob, info, tfidf, logreg


def save_predictions(path, ids, texts, gold, prob, pred, labels):
    """Retain texts, IDs, gold labels, probabilities and final predictions."""
    data = {"id": ids, "text": texts}
    for j, name in enumerate(labels):
        data[f"y_true_{name}"] = gold[:, j].astype(np.int8)
        data[f"y_prob_{name}"] = prob[:, j].astype(np.float32)
        data[f"y_pred_{name}"] = pred[:, j].astype(np.int8)
    pd.DataFrame(data).to_parquet(path, index=False)


def main():
    splits, names = load_data()
    for directory in (
        OUTPUT,
        OUTPUT / "experiments",
        OUTPUT / "validation",
        OUTPUT / "analysis",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    print(
        f"Train: {len(splits['train']['text']):,} | "
        f"Validation: {len(splits['validation']['text']):,} | Labels: {len(names)}"
    )

    records, stage_comparisons, sweeps, winners = [], [], [], []
    best = None

    def consider(stage, ngrams, c, weight):
        nonlocal best
        config = f"ngram_{ngrams[0]}-{ngrams[1]}_C{c:g}_weight_{weight or 'none'}"
        if best is not None and best["config"] == config:
            # Show the incumbent in this stage without training it again.
            stage_comparisons.append(
                {
                    **next(record for record in records if record["config"] == config),
                    "stage": stage,
                }
            )
            return
        model, prob, info, tfidf, logreg = fit_model(splits, ngrams, c, weight)
        chosen, rows = threshold_sweep(
            splits["validation"]["gold"], prob, names, config
        )
        default = next(r for r in rows if r["threshold"] == 0.5)
        record = {
            "stage": stage,
            "config": config,
            **info,
            "default_macro_f1": default["macro_f1"],
            "default_micro_f1": default["micro_f1"],
            "global_threshold": chosen["threshold"],
            **{
                k: v
                for k, v in chosen.items()
                if k
                in (
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "micro_f1",
                    "hamming_loss",
                    "rare_macro_f1",
                )
            },
        }
        records.append(record)
        stage_comparisons.append({"stage": stage, **record})
        sweeps.extend(rows)
        print(
            f"{config}: macro-F1={chosen['macro_f1']:.4f} "
            f"threshold={chosen['threshold']:.3f}, fit={info['fit_seconds']:.1f}s"
        )
        if best is None or chosen["macro_f1"] > best["scores"]["macro_f1"]:
            best = {
                "config": config,
                "model": model,
                "prob": prob,
                "scores": chosen,
                "tfidf": tfidf,
                "logreg": logreg,
            }

    # Sequential, one-parameter-at-a-time search (not a full factorial grid).
    print("\nStage 1: n-grams")
    for ngrams in NGRAMS:
        consider("ngram", ngrams, 1.0, None)
    winners.append({"stage": "ngram", "config": best["config"], **best["scores"]})

    print("\nStage 2: regularization C")
    ngrams = best["tfidf"]["ngram_range"]
    for c in C_VALUES:
        consider("C", ngrams, c, None)
    winners.append({"stage": "C", "config": best["config"], **best["scores"]})

    print("\nStage 3: class weights")
    c = best["logreg"]["C"]
    consider("class_weight", ngrams, c, None)
    consider("class_weight", ngrams, c, "balanced")
    winners.append(
        {"stage": "class_weight", "config": best["config"], **best["scores"]}
    )

    # Stage 4: optimize class-specific thresholds without retraining.
    print("\nStage 4: global vs per-class thresholds")
    gold, prob = splits["validation"]["gold"], best["prob"]
    global_t = float(best["scores"]["threshold"])
    per_class_t = tune_per_label(gold, prob, names, global_t)
    methods = {
        "default_0.50": np.full(len(names), 0.5),
        "global_tuned": np.full(len(names), global_t),
        "per_class_tuned": per_class_t,
    }
    summary, per_label_tables = [], []
    for method, thresholds in methods.items():
        scores, label_scores = evaluate(gold, prob >= thresholds)
        summary.append({"method": method, **scores})
        table = label_table(names, label_scores, method)
        table.insert(2, "threshold", thresholds)
        per_label_tables.append(table)
    metrics = pd.DataFrame(summary)
    # Do not choose a more complicated threshold method on a validation tie.
    use_per_class = metrics.loc[2, "macro_f1"] > metrics.loc[1, "macro_f1"] + 1e-12
    method = "per_class_tuned" if use_per_class else "global_tuned"
    thresholds = methods[method]
    print(
        metrics[["method", "macro_f1", "micro_f1", "hamming_loss"]].to_string(
            index=False
        )
    )
    print(f"Selected: {best['config']} / {method}")

    # Save the final artifacts and all experiment evidence.
    joblib.dump(best["model"], OUTPUT / "model.joblib")
    metadata = {
        "threshold_method": method,
        "global_threshold": global_t,
        "thresholds": dict(zip(names, map(float, thresholds))),
        "label_names": names,
        "zero_division": 0,
        "model_settings": {
            "tfidf": {
                **best["tfidf"],
                "ngram_range": list(best["tfidf"]["ngram_range"]),
            },
            "logreg": best["logreg"],
        },
    }
    (OUTPUT / "thresholds.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    pd.DataFrame(records).to_csv(
        OUTPUT / "experiments" / "configurations.csv", index=False
    )
    pd.DataFrame(stage_comparisons).to_csv(
        OUTPUT / "experiments" / "stage_comparisons.csv", index=False
    )
    pd.DataFrame(sweeps).to_csv(
        OUTPUT / "experiments" / "threshold_sweeps.csv", index=False
    )
    pd.DataFrame(winners).to_csv(
        OUTPUT / "experiments" / "stage_winners.csv", index=False
    )
    global_labels = per_label_tables[1].set_index("emotion")
    tuned_labels = per_label_tables[2].set_index("emotion")
    pd.DataFrame(
        {
            "emotion": names,
            "validation_support": gold.sum(axis=0),
            "global_threshold": global_t,
            "per_class_threshold": per_class_t,
            "global_f1": global_labels.loc[names, "f1"].to_numpy(),
            "per_class_f1": tuned_labels.loc[names, "f1"].to_numpy(),
            "delta_f1": (
                tuned_labels.loc[names, "f1"] - global_labels.loc[names, "f1"]
            ).to_numpy(),
        }
    ).to_csv(OUTPUT / "experiments" / "per_class_thresholds.csv", index=False)
    metrics.to_csv(OUTPUT / "validation" / "metrics.csv", index=False)
    pd.concat(per_label_tables, ignore_index=True).to_csv(
        OUTPUT / "validation" / "per_label_metrics.csv", index=False
    )

    for split, path in (
        ("train", OUTPUT / "analysis" / "train_predictions.parquet"),
        ("validation", OUTPUT / "validation" / "predictions.parquet"),
    ):
        data = splits[split]
        probabilities = (
            prob if split == "validation" else best["model"].predict_proba(data["text"])
        )
        save_predictions(
            path,
            data["id"],
            data["text"],
            data["gold"],
            probabilities,
            probabilities >= thresholds,
            names,
        )

    run_info = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": DATASET,
        "dataset_config": "simplified",
        "split_sizes": {key: len(value["text"]) for key, value in splits.items()},
        "split_fingerprints": {
            key: value["fingerprint"] for key, value in splits.items()
        },
        "sklearn_version": sklearn_version,
        "python_version": platform.python_version(),
        "random_seed": SEED,
        "search": "sequential ngram -> C -> class_weight; then per-class thresholds",
        "threshold_grid": [float(t) for t in THRESHOLDS],
        "selection_metric": "validation macro-F1",
        "zero_division": 0,
        "selected_config": best["config"],
        "selected_threshold_method": method,
        "note": "Validation-selected results; never used the test split. "
        "Per-class threshold tuning can overfit labels with low support.",
    }
    (OUTPUT / "run_info.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8"
    )
    print(f"\nSaved model, thresholds, predictions and report tables under {OUTPUT}/")


if __name__ == "__main__":
    main()
