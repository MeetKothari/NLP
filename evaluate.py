"""Evaluate a saved model and fixed thresholds on validation or held-out test data."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from datasets import load_dataset

from train import DATASET, evaluate, label_table


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_model(model, metadata):
    names = metadata["label_names"]
    thresholds = metadata["thresholds"]
    if len(names) != 28 or len(set(names)) != 28 or set(names) != set(thresholds):
        raise ValueError("Threshold metadata must contain exactly 28 unique labels")
    values = np.array([thresholds[name] for name in names], dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Thresholds must be finite values between 0 and 1")
    if metadata.get("zero_division") != 0:
        raise ValueError("Unsupported zero_division convention; expected 0")
    for step, setting in (("tfidf", "tfidf"), ("clf__estimator", "logreg")):
        params = model.get_params()
        for key, expected in metadata["model_settings"][setting].items():
            actual = params[f"{step}__{key}"]
            if key == "ngram_range":
                expected = tuple(expected)
            if actual != expected:
                raise ValueError(f"Model and threshold metadata disagree on {step}__{key}: {actual!r} vs {expected!r}")
    if not np.array_equal(model.named_steps["clf"].classes_, np.arange(len(names))):
        raise ValueError("Model classifier label indices do not match threshold metadata")
    return names, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--confirm-final-model", action="store_true", help="Required for test: confirm model and thresholds were fixed before evaluation")
    parser.add_argument("--model", type=Path, default=Path("outputs/model.joblib"))
    parser.add_argument("--thresholds", type=Path, default=Path("outputs/thresholds.json"))
    parser.add_argument("--revision", help="Optional pinned Hugging Face dataset revision")
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/evaluation/<split>")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing evaluation output files")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_model:
        parser.error("test evaluation requires --confirm-final-model after the model and thresholds are fixed")
    output = args.output_dir or Path("outputs/evaluation") / args.split
    paths = [output / name for name in ("metrics.csv", "per_label_metrics.csv", "predictions.parquet", "run_info.json")]
    if not args.overwrite and any(path.exists() for path in paths):
        parser.error("output files already exist; choose --output-dir or explicitly use --overwrite")
    if not args.model.is_file() or not args.thresholds.is_file():
        parser.error("model or thresholds file is missing; generate or obtain the matching saved artifacts first")

    metadata = json.loads(args.thresholds.read_text(encoding="utf-8"))
    # Only load joblib files from a trusted source; deserialization can execute code.
    model = joblib.load(args.model)
    names, thresholds = check_model(model, metadata)
    ds = load_dataset(DATASET, "simplified", split=args.split, revision=args.revision)
    if list(ds.features["labels"].feature.names) != names:
        raise ValueError("Dataset label order does not match saved model metadata")
    gold = np.zeros((len(ds), len(names)), dtype=bool)
    for i, label_ids in enumerate(ds["labels"]):
        gold[i, label_ids] = True
    probabilities = np.asarray(model.predict_proba(list(ds["text"])))
    if probabilities.shape != gold.shape or not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Model returned invalid probabilities or an unexpected shape")
    predictions = probabilities >= thresholds
    scores, label_scores = evaluate(gold, predictions)
    method = metadata["threshold_method"]
    per_label = label_table(names, label_scores, method)
    per_label.insert(2, "threshold", thresholds)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"method": method, **scores}]).to_csv(paths[0], index=False)
    per_label.to_csv(paths[1], index=False)
    data = {"id": list(ds["id"])}
    for i, name in enumerate(names):
        data[f"y_true_{name}"] = gold[:, i].astype(np.int8)
        data[f"y_prob_{name}"] = probabilities[:, i]
        data[f"y_pred_{name}"] = predictions[:, i].astype(np.int8)
    pd.DataFrame(data).to_parquet(paths[2], index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    info = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "dataset": DATASET, "dataset_config": "simplified", "dataset_revision_requested": args.revision, "split": args.split, "split_size": len(ds), "split_fingerprint": getattr(ds, "_fingerprint", None), "method": method, "zero_division": 0, "model_sha256": sha256(args.model), "thresholds_sha256": sha256(args.thresholds), "code_commit": commit, "python_version": platform.python_version(), "sklearn_version": sklearn.__version__, "note": "Dataset fingerprint identifies the loaded split; verify exact IDs and protocol against the published benchmark."}
    paths[3].write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"{args.split} macro F1: {scores['macro_f1']:.4f}; wrote results to {output}")


if __name__ == "__main__":
    main()
