"""Evaluate the validation-selected transformer once on the held-out test split."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from metrics import evaluate, label_table
from train_transformer import DATASET, OUT, predict, prepare

BASELINE = Path(__file__).resolve().parent / "baseline"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm-fixed", action="store_true", help="Confirm no further model selection will use the test set")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    if not args.confirm_fixed:
        p.error("--confirm-fixed is required")
    run = OUT / "run"
    output = run / "test"
    if output.exists():
        p.error("Test output already exists; preserve it before a separate run")
    selection = json.loads((run / "selection.json").read_text())
    info = json.loads((run / "run_info.json").read_text())
    if info.get("smoke"):
        raise ValueError("A smoke run cannot be used for final test evaluation")
    names = selection["label_names"]
    test = load_dataset(DATASET, "simplified", split="test")
    if list(test.features["labels"].feature.names) != names:
        raise ValueError("Test label order differs from training")
    thresholds = np.array([selection["thresholds"][name] for name in names])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(run / "model", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(run / "model", local_files_only=True).to(device)
    loader = DataLoader(prepare(test, tokenizer, names), batch_size=args.batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"))
    prob, gold = predict(model, loader, device)
    scores, class_scores = evaluate(gold, prob >= thresholds)
    baseline = pd.read_csv(BASELINE / "metrics.csv").iloc[0]
    published = pd.read_csv(BASELINE / "published_comparison.csv").set_index("metric")
    baseline_labels = pd.read_csv(BASELINE / "per_label_metrics.csv")
    baseline_labels = baseline_labels[baseline_labels["method"] == "per_class_tuned"]
    if baseline_labels["emotion"].duplicated().any() or set(baseline_labels["emotion"]) != set(names):
        raise ValueError("Baseline test metrics must contain each of the 28 labels exactly once")
    baseline_labels = baseline_labels.set_index("emotion").loc[names]
    if not np.array_equal(baseline_labels["support"].to_numpy(), class_scores["support"]):
        raise ValueError("Baseline and transformer test supports differ; check dataset splits")
    output.mkdir(parents=True)
    pd.DataFrame([{"method":"per_class_tuned",**scores}]).to_csv(output / "metrics.csv",index=False)
    table = label_table(names, class_scores, "per_class_tuned")
    table.insert(2,"threshold",thresholds)
    table.to_csv(output / "per_label_metrics.csv",index=False)
    comparison = pd.DataFrame([{"metric":key,"tfidf_logistic_regression":baseline[key],"distilbert":scores[key],"difference_transformer_minus_baseline":scores[key]-baseline[key]} for key in ("macro_precision","macro_recall","macro_f1","micro_f1","hamming_loss")])
    comparison.to_csv(output / "comparison_vs_tfidf.csv",index=False)
    comparison["published_bert_reference"] = [published.loc[key,"published_bert"] for key in comparison["metric"]]
    comparison.to_csv(output / "comparison_three_models.csv",index=False)
    pd.DataFrame({"emotion":names,"test_support":class_scores["support"],"tfidf_f1":baseline_labels["f1"].to_numpy(),"distilbert_precision":class_scores["precision"],"distilbert_recall":class_scores["recall"],"distilbert_f1":class_scores["f1"],"difference_f1_transformer_minus_baseline":class_scores["f1"]-baseline_labels["f1"].to_numpy()}).to_csv(output / "per_label_comparison_vs_tfidf.csv",index=False)
    categories = ["macro_precision","macro_recall","macro_f1","micro_f1"]
    positions = np.arange(len(categories))
    fig, ax = plt.subplots(figsize=(9,5),layout="constrained")
    ax.bar(positions-.19,[baseline[key] for key in categories],.38,label="TF-IDF + logistic regression")
    ax.bar(positions+.19,[scores[key] for key in categories],.38,label="DistilBERT")
    ax.set_xticks(positions,["Macro precision","Macro recall","Macro F1","Micro F1"],rotation=12,ha="right")
    ax.set_ylim(0,1)
    ax.set_ylabel("Test score")
    ax.set_title("Exploratory comparison on GoEmotions test split")
    ax.legend()
    fig.savefig(output / "comparison_vs_tfidf.png",dpi=200)
    plt.close(fig)
    metadata = {"timestamp_utc":datetime.now(timezone.utc).isoformat(),"split":"test","split_size":len(test),"split_fingerprint":test._fingerprint,"selected_epoch":selection["epoch"],"thresholds":"per-class, selected on validation","comparison":"exploratory: test results were already known when this experiment was designed","note":"DistilBERT is a separate transformer and is not a reproduction of the published BERT model."}
    (output / "run_info.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(pd.read_csv(output / "comparison_vs_tfidf.csv").to_string(index=False))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
