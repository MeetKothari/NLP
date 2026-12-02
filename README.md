# Reddit Emotion Classification

This is our COMP 4420/5420 project at UMass Lowell. We're using TF-IDF and one-vs-rest logistic regression to classify emotions in Reddit comments. A comment can have more than one label, so this is a multi-label problem with 27 emotions plus neutral. We want to see how an interpretable model compares with the BERT baseline from [GoEmotions](https://aclanthology.org/2020.acl-main.372/) and which emotions are hardest to identify.

## Where we are

`train.py` trains and tunes the model using the simplified GoEmotions training and validation splits. It compares unigram, bigram, and trigram representations, then tunes the logistic regression C value and class weighting. It compares a default threshold, a validation-tuned global threshold, and per-label thresholds. The test split is not loaded by this script.

The saved run selected unigrams, C = 3, no class weighting, and per-label thresholds. Its validation macro F1 is **0.4772**, compared with **0.4493** using the tuned global threshold and **0.2993** at the default 0.5 threshold. These are validation scores used for model selection, not final test results. Per-label thresholds can overfit rare classes. The full metrics and run settings are in `outputs/validation/metrics.csv` and `outputs/run_info.json`.

`evaluate.py` and `analyze.py` currently contain descriptions only; held-out test evaluation and the professor-feedback analysis still need to be implemented. The comparison CSVs have published scores but do not yet contain our final test scores.

## Running the project

From the repository root, set up a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

Training downloads the [simplified GoEmotions dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions) and writes to `outputs/`. It runs several model configurations and can take time. Running it again overwrites its generated output files, including the tracked CSV and JSON results. The dependencies are not pinned; the saved run records its Python and scikit-learn versions in `outputs/run_info.json`.

To regenerate the tuning figure after training, install Matplotlib separately (it is not currently in `requirements.txt`) and run:

```bash
pip install matplotlib
python plot_staged_tuning.py
```

This reads the experiment and validation CSVs and writes `outputs/figures/staged_tuning.pdf` and `.png`. It summarizes tuning, not the final comparison with BERT.

## What's in the repo

- `train.py` — training, staged model selection, threshold tuning, and validation outputs.
- `plot_staged_tuning.py` — creates the four-panel tuning figure.
- `compare_results.py` — joins our saved metrics with the published BERT scores.
- `evaluate.py` and `analyze.py` — placeholders for test evaluation and error analysis.
- `requirements.txt` — training dependencies; `.gitignore` excludes environments, model files, and Parquet predictions.
- `prof-feedback.md` — feedback about class overlap and rare emotions.
- `goemotions_overall_comparison.csv` and `goemotions_per_label_comparison.csv` — published BERT reference scores and space for our test results.
- `outputs/experiments/` — configuration scores, stage comparisons and winners, threshold sweeps, and per-class threshold results.
- `outputs/validation/` — aggregate and per-label validation metrics. Training also generates a local `predictions.parquet` here.
- `outputs/thresholds.json` and `outputs/run_info.json` — selected thresholds and settings, split fingerprints, and run metadata.
- `outputs/figures/` — the saved tuning figure in PDF and PNG formats.
- `outputs/comparison/` — generated overall and per-label comparisons, labeled by split and method.

Training also generates `outputs/model.joblib` and `outputs/analysis/train_predictions.parquet`. Those files and the validation Parquet file are ignored by Git, so they must be generated locally. The Parquet files contain comment IDs and text, plus `y_true_<emotion>`, `y_prob_<emotion>`, and `y_pred_<emotion>` columns.

## Updating the comparison

To compare the existing validation results with the published BERT test scores, run `python compare_results.py` from the repo root. This writes `outputs/comparison/validation_overall.csv` and `validation_per_label.csv`, using the `per_class_tuned` method by default. These are preliminary: we selected the model and thresholds on validation, while BERT's scores are from test. Pass `--method global_tuned` or `--method default_0.50` to compare another validation method. The same split's output files are overwritten on each run.

After test evaluation is implemented, provide its results explicitly (the script does not evaluate the model):

```bash
python compare_results.py --split test --metrics outputs/test/metrics.csv --per-label outputs/test/per_label_metrics.csv --method per_class_tuned
```

The paths above are examples; use the actual test output paths. Both inputs must use the same column names as their counterparts in `outputs/validation/`, including `method`, and the per-label file must contain all 28 labels. The script writes separate `test_overall.csv` and `test_per_label.csv` files and calculates differences as our score minus the published score. It does not verify that supplied files actually came from the test split, so check their provenance. Use `--output-dir` to choose another destination.

Once test evaluation is implemented and the final model is fixed, evaluate on the held-out test split. Our primary metric is macro F1 across all 28 labels, including neutral. Also report micro F1, macro precision and recall, Hamming loss, and per-label precision, recall, F1, and support. The training code uses `zero_division=0`.

Enter test scores as decimals from 0 to 1 in the `our_` columns of the two comparison CSVs. Support is the number of test comments with the true label. Leave missing values blank; zero is an actual score. In Excel or Google Sheets, calculate overall differences with `=IF(OR(B2="",C2=""),"",C2-B2)` in D2 and per-label F1 differences with `=IF(OR(D2="",H2=""),"",H2-D2)` in I2, then fill down. Record the dataset revision and test IDs, settings, thresholds, zero-division convention, test count, date, and code commit with the results. CSVs do not retain charts or formatting.

The BERT macro and per-label scores come from Table 4 of [Demszky et al. (2020)](https://aclanthology.org/2020.acl-main.372.pdf). The micro F1 of 0.51 is attributed to the original baseline by [Alvarez-Gonzalez et al. (2021), Table 2](https://aclanthology.org/2021.findings-emnlp.219.pdf). Published scores are rounded. Before describing the comparison as controlled 1:1, check the dataset version, test IDs, label handling, thresholds, and evaluation code against the paper. There is no published Hamming loss in our CSV; lower is better for Hamming loss, while higher is better for the other metrics.

For the report, we can use a grouped bar chart for comparable overall scores and a per-label heatmap or sorted horizontal dot plot for F1. Include test support so rare classes are visible, and leave missing scores blank. A confusion analysis needs predictions and gold labels, not just summary scores. We also plan to inspect high-loss training examples for overlapping labels and look more closely at rare emotions, as suggested in `prof-feedback.md`.
