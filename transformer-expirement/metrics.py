"""Multilabel metrics and threshold tuning used by the GoEmotions baseline."""

import numpy as np
import pandas as pd

THRESHOLDS = np.r_[0, 0.001, 0.002, 0.005, np.arange(1, 100) / 100, 1.0]


def evaluate(gold, pred):
    gold, pred = np.asarray(gold, bool), np.asarray(pred, bool)
    tp = np.sum(gold & pred, axis=0)
    fp = np.sum(~gold & pred, axis=0)
    fn = np.sum(gold & ~pred, axis=0)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp), float), where=tp + fp > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(tp), float), where=tp + fn > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp), float), where=2 * tp + fp + fn > 0)
    total_tp, total_fp, total_fn = tp.sum(), fp.sum(), fn.sum()
    micro_denom = 2 * total_tp + total_fp + total_fn
    overall = {"macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()), "micro_f1": float(2 * total_tp / micro_denom) if micro_denom else 0.0, "hamming_loss": float((total_fp + total_fn) / gold.size)}
    labels = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
    return overall, labels


def label_table(names, values, method):
    return pd.DataFrame({"method": method, "emotion": names, **values})


def tune_per_label(gold, prob, names, global_threshold):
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
            if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and abs(t - global_threshold) < abs(best_t - global_threshold)):
                best_t, best_f1 = float(t), f1
        selected.append(best_t)
    return np.array(selected)
