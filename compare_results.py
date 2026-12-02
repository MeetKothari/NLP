"""Compare saved metrics with published BERT scores; does not run evaluation."""

import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METRICS = ("macro_precision", "macro_recall", "macro_f1", "micro_f1", "hamming_loss")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Invalid or duplicate headers in {path}")
        return list(reader)


def number(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Missing or invalid {name}: {value!r}") from None
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be between 0 and 1: {value!r}")
    return result


def unique_by(rows, key, name):
    result = {}
    for row in rows:
        value = row.get(key, "")
        if not value or value in result:
            raise ValueError(f"Missing or duplicate {key} in {name}: {value!r}")
        result[value] = row
    return result


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--method", default="per_class_tuned")
    parser.add_argument("--metrics", type=Path, help="Overall metrics CSV (same schema as outputs/validation/metrics.csv)")
    parser.add_argument("--per-label", type=Path, help="Per-label metrics CSV (same schema as outputs/validation/per_label_metrics.csv)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "comparison")
    args = parser.parse_args()
    if args.split == "test" and (args.metrics is None or args.per_label is None):
        parser.error("test comparisons require both --metrics and --per-label")
    metrics_path = args.metrics or ROOT / "outputs/validation/metrics.csv"
    labels_path = args.per_label or ROOT / "outputs/validation/per_label_metrics.csv"

    try:
        overall_rows = [r for r in read_csv(metrics_path) if r.get("method") == args.method]
        if len(overall_rows) != 1:
            raise ValueError(f"Expected exactly one overall row for method {args.method!r}")
        overall = overall_rows[0]
        label_rows = [r for r in read_csv(labels_path) if r.get("method") == args.method]
        labels = unique_by(label_rows, "emotion", str(labels_path))
        benchmarks = unique_by(read_csv(ROOT / "goemotions_per_label_comparison.csv"), "emotion", "per-label benchmark")
        if set(labels) != set(benchmarks) or len(labels) != 28:
            raise ValueError(f"Expected the same 28 labels; missing: {sorted(set(benchmarks) - set(labels))}; extra: {sorted(set(labels) - set(benchmarks))}")
        overall_benchmark = unique_by(read_csv(ROOT / "goemotions_overall_comparison.csv"), "metric", "overall benchmark")
        if set(overall_benchmark) != set(METRICS):
            raise ValueError("Overall benchmark does not contain the expected metrics")

        common = {"our_split": args.split, "our_method": args.method, "published_split": "test"}
        out_overall = []
        for metric in METRICS:
            ours = number(overall.get(metric), metric)
            benchmark = overall_benchmark[metric]
            published = benchmark["published_bert"]
            difference = ours - number(published, f"published {metric}") if published else ""
            out_overall.append({**common, "metric": metric, "published_bert": published, "our_score": ours, "difference_ours_minus_bert": difference, "source": benchmark["source"]})

        out_labels = []
        for emotion, benchmark in benchmarks.items():
            row = labels[emotion]
            try:
                support = int(row.get("support", ""))
            except ValueError:
                raise ValueError(f"Invalid support for {emotion}") from None
            if support < 0:
                raise ValueError(f"Negative support for {emotion}")
            scores = {key: number(row.get(key), f"{emotion} {key}") for key in ("precision", "recall", "f1")}
            f1 = number(benchmark["published_bert_f1"], f"published {emotion} f1")
            out_labels.append({**common, "emotion": emotion, "published_bert_precision": benchmark["published_bert_precision"], "published_bert_recall": benchmark["published_bert_recall"], "published_bert_f1": f1, "our_support": support, "our_precision": scores["precision"], "our_recall": scores["recall"], "our_f1": scores["f1"], "difference_f1_ours_minus_bert": scores["f1"] - f1})

        args.output_dir.mkdir(parents=True, exist_ok=True)
        overall_path = args.output_dir / f"{args.split}_overall.csv"
        label_path = args.output_dir / f"{args.split}_per_label.csv"
        inputs = {p.resolve() for p in (metrics_path, labels_path, ROOT / "goemotions_overall_comparison.csv", ROOT / "goemotions_per_label_comparison.csv")}
        if overall_path.resolve() in inputs or label_path.resolve() in inputs:
            raise ValueError("Output paths must not overwrite input files")
        write_csv(overall_path, list(out_overall[0]), out_overall)
        write_csv(label_path, list(out_labels[0]), out_labels)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Wrote {overall_path} and {label_path}")
    if args.split == "validation":
        print("Preliminary only: validation-selected scores are compared with published test scores.")
    else:
        print("Check test IDs and evaluation protocol before claiming a controlled comparison.")


if __name__ == "__main__":
    main()
