"""Inspect transformer training errors and rare-class validation results."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from metrics import evaluate, label_table
from train_transformer import DATASET, OUT, predict, prepare


def main():
    run = OUT / "run"
    output = run / "analysis"
    if output.exists():
        raise FileExistsError(f"{output} already exists; preserve it before a new analysis")
    selected = json.loads((run / "selection.json").read_text())
    names = selected["label_names"]
    thresholds = np.array([selected["thresholds"][name] for name in names])
    train, validation = load_dataset(DATASET, "simplified", split=["train", "validation"])
    if list(train.features["labels"].feature.names) != names or list(validation.features["labels"].feature.names) != names:
        raise ValueError("Label order differs from the saved model")
    tokenizer = AutoTokenizer.from_pretrained(run / "model", local_files_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(run / "model", local_files_only=True).to(device)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    def run_split(ds):
        loader = DataLoader(prepare(ds, tokenizer, names), batch_size=32, shuffle=False, collate_fn=collator)
        return predict(model, loader, device)

    train_prob, train_gold = run_split(train)
    val_prob, val_gold = run_split(validation)
    train_pred = train_prob >= thresholds
    clipped = np.clip(train_prob, 1e-7, 1 - 1e-7)
    losses = -(train_gold * np.log(clipped) + (~train_gold) * np.log(1 - clipped)).mean(axis=1)
    pairs = Counter()
    for actual in train_gold:
        pairs.update(combinations(sorted(names[i] for i in np.flatnonzero(actual)), 2))
    output.mkdir(parents=True)
    pd.DataFrame([{"emotion_1": a, "emotion_2": b, "training_cooccurrences": count} for (a,b), count in pairs.most_common()]).to_csv(output / "gold_label_overlap.csv", index=False)
    rows = []
    for i in np.argsort(-losses)[:100]:
        rows.append({"id":train[int(i)]["id"],"text":train[int(i)]["text"],"mean_binary_cross_entropy":float(losses[i]),"gold_labels":", ".join(names[j] for j in np.flatnonzero(train_gold[i])),"predicted_labels":", ".join(names[j] for j in np.flatnonzero(train_pred[i]))})
    pd.DataFrame(rows).to_csv(output / "high_loss_examples.csv", index=False)
    _, per_label = evaluate(val_gold, val_prob >= thresholds)
    table = label_table(names, per_label, "validation_selected_thresholds")
    table["training_support"] = train_gold.sum(axis=0)
    table["threshold"] = thresholds
    table.sort_values("training_support").to_csv(output / "validation_per_label_by_training_support.csv", index=False)
    print(f"Saved overlap counts, 100 high-loss training examples, and rare-label validation metrics to {output}")
    print("High-loss examples contain Reddit comment text and IDs; consider privacy before sharing them.")
    print("Validation scores selected the model and thresholds, so they are exploratory. Test was not used for this analysis.")


if __name__ == "__main__":
    main()
