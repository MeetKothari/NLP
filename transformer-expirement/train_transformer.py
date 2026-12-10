"""Exploratory DistilBERT fine-tuning; test set is never used for selection."""

import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

from metrics import evaluate, label_table, tune_per_label

DATASET = "google-research-datasets/go_emotions"
MODEL = "distilbert/distilbert-base-cased"
REVISION = "6ea81172465e8b0ad3fddeed32b986cdcdcffcf0"
OUT = Path(__file__).resolve().parent / "outputs"


def prepare(ds, tokenizer, labels):
    def encode(batch):
        encoded = tokenizer(batch["text"], truncation=True, max_length=128)
        target = np.zeros((len(batch["labels"]), len(labels)), dtype=np.float32)
        for i, indices in enumerate(batch["labels"]):
            target[i, indices] = 1
        encoded["labels"] = target.tolist()
        return encoded
    return ds.map(encode, batched=True, remove_columns=ds.column_names)


def predict(model, loader, device):
    model.eval()
    probs, gold = [], []
    with torch.no_grad():
        for batch in loader:
            target = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            probs.append(torch.sigmoid(logits).cpu().numpy())
            gold.append(target.numpy())
    return np.concatenate(probs), np.concatenate(gold).astype(bool)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--smoke", action="store_true", help="Use a small train/validation subset and do not evaluate the test split")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("epochs and batch size must be positive")
    target = OUT / ("smoke" if args.smoke else "run")
    if target.exists():
        p.error(f"{target} exists; preserve it or move it before starting a new run")
    target.mkdir(parents=True)
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type != "mps":
        raise RuntimeError("Apple GPU unavailable; run outside the sandbox or explicitly configure another device")
    train, valid = load_dataset(DATASET, "simplified", split=["train", "validation"])
    fingerprints = {"train": train._fingerprint, "validation": valid._fingerprint}
    labels = list(train.features["labels"].feature.names)
    if labels != list(valid.features["labels"].feature.names) or len(labels) != 28:
        raise ValueError("Unexpected GoEmotions label mapping")
    if args.smoke:
        train, valid = train.select(range(64)), valid.select(range(64))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, num_labels=28, problem_type="multi_label_classification").to(device)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = DataLoader(prepare(train, tokenizer, labels), batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(prepare(valid, tokenizer, labels), batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total * 0.1), num_training_steps=total)
    best, history = -1.0, []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            batch["labels"] = batch["labels"].float()
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(output.loss.detach().cpu())
            if step % 100 == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} loss={total_loss/step:.4f} elapsed={time.monotonic()-started:.0f}s", flush=True)
        probs, gold = predict(model, val_loader, device)
        thresholds = tune_per_label(gold, probs, labels, 0.3)
        scores, _ = evaluate(gold, probs >= thresholds)
        history.append({"epoch": epoch, "training_loss": total_loss/len(train_loader), **scores})
        print(f"epoch={epoch} validation macro-F1={scores['macro_f1']:.4f} elapsed={time.monotonic()-started:.0f}s", flush=True)
        if scores["macro_f1"] > best:
            best = scores["macro_f1"]
            model.save_pretrained(target / "model")
            tokenizer.save_pretrained(target / "model")
            (target / "selection.json").write_text(json.dumps({"epoch":epoch,"label_names":labels,"thresholds":dict(zip(labels,map(float,thresholds))),"validation_scores":scores},indent=2)+"\n")
        pd.DataFrame(history).to_csv(target / "validation_history.csv", index=False)
    info = {"timestamp_utc":datetime.now(timezone.utc).isoformat(),"model":MODEL,"model_revision":REVISION,"dataset":DATASET,"dataset_config":"simplified","dataset_revision":None,"split_fingerprints":fingerprints,"seed":seed,"epochs":args.epochs,"batch_size":args.batch_size,"learning_rate":args.learning_rate,"max_length":128,"device":str(device),"python":platform.python_version(),"torch":torch.__version__,"smoke":args.smoke,"note":"Test was previously inspected during the baseline study; any later comparison is exploratory. Thresholds and epoch are selected using validation only."}
    (target / "run_info.json").write_text(json.dumps(info,indent=2)+"\n")
    print(f"Saved validation-selected model and metadata to {target}; no test scoring performed.",flush=True)


if __name__ == "__main__":
    main()
