# Reddit Emotion Classification

This is our COMP 4420/5420 project at UMass Lowell. We're using TF-IDF and one-vs-rest logistic regression to classify emotions in Reddit comments. A comment can have more than one label, so this is a multi-label problem with 27 emotions plus neutral. We want to see how an interpretable model compares with the BERT baseline from [GoEmotions](https://aclanthology.org/2020.acl-main.372/) and which emotions are hardest to identify.

After the presentation, we also fine-tuned DistilBERT and investigated label overlap and rare classes in response to class feedback. This is a separate exploratory follow-up; the original baseline test results were already known. See [the transformer experiment](transformer-expirement/README.md) for its trained model, results, setup, and limitations.

For the required deliverables and remaining packaging steps, see the [submission checklist](SUBMISSION_CHECKLIST.md).

## Where we are

`train.py` trains and tunes the model using the simplified GoEmotions training and validation splits. It compares unigram, bigram, and trigram representations, then tunes the logistic regression C value and class weighting. It compares a default threshold, a validation-tuned global threshold, and per-label thresholds. The test split is not loaded by this script.

The saved run selected unigrams, C = 3, no class weighting, and per-label thresholds. Its validation macro F1 is **0.4772**, compared with **0.4493** using the tuned global threshold and **0.2993** at the default 0.5 threshold. These are validation scores used for model selection, not final test results. Per-label thresholds can overfit rare classes. The full metrics and run settings are in `outputs/validation/metrics.csv` and `outputs/run_info.json`.

The held-out test evaluation is complete. Our regenerated model achieved macro F1 **0.4423**, compared with the paper's rounded BERT score of **0.46**; macro precision was **0.4473**, macro recall **0.4846**, and micro F1 **0.5168**. The comparison is a published benchmark, with thresholding and rounding differences noted below. The test results and run details are in `outputs/evaluation/test/`, and the filled comparisons are in `outputs/comparison/` and the two root comparison CSVs.

The original saved model was not in Git, so we retrained the selected unigram, C=3, unweighted model on the training split and used the committed per-label thresholds. This is a regenerated model, not the original model artifact; its validation macro F1 matched the saved run within 0.00004. Joshua added professor-feedback analysis in `analyze.py`.

## Running the project

From the repository root, set up a Python environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

Training downloads the [simplified GoEmotions dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions) and writes to `outputs/`. It runs several model configurations and can take time. Running it again overwrites its generated output files, including the tracked CSV and JSON results. The dependencies are not pinned; the saved run records its Python and scikit-learn versions in `outputs/run_info.json`.

To regenerate the tuning figure after training, run:

```bash
python plot_staged_tuning.py
```

This reads the experiment and validation CSVs and writes `outputs/figures/staged_tuning.pdf` and `.png`. It summarizes tuning, not the final comparison with BERT.

## What's in the repo

- `train.py` — training, staged model selection, threshold tuning, and validation outputs.
- `plot_staged_tuning.py` — creates the four-panel tuning figure.
- `compare_results.py` — joins our saved metrics with the published BERT scores.
- `evaluate.py` — evaluates the saved model with fixed thresholds; `test_evaluation.py` checks the evaluator using synthetic data.
- `plot_comparison.py` — plots aggregate and per-label comparisons.
- `analyze.py` — professor-feedback analysis of class overlap and rare emotions.
- `requirements.txt` — training dependencies; `.gitignore` excludes environments, model files, and Parquet predictions.
- `prof-feedback.md` — feedback about class overlap and rare emotions.
- `RESULTS_AND_INSIGHTS.md` — presentation-ready draft and notes explaining the test comparison and validation findings.
- `transformer-expirement/` — follow-up transformer code, trained checkpoint, validation and test metrics, comparison chart, and feedback analysis.
- `goemotions_overall_comparison.csv` and `goemotions_per_label_comparison.csv` — published BERT reference scores and our held-out test results.
- `outputs/experiments/` — configuration scores, stage comparisons and winners, threshold sweeps, and per-class threshold results.
- `outputs/validation/` — aggregate and per-label validation metrics. Training also generates a local `predictions.parquet` here.
- `outputs/thresholds.json` and `outputs/run_info.json` — selected thresholds and settings, split fingerprints, and run metadata.
- `outputs/figures/` — the saved tuning figure in PDF and PNG formats.
- `outputs/comparison/` — generated overall and per-label comparisons, labeled by split and method.
- `outputs/evaluation/test/` — final aggregate and per-label metrics and run metadata; test predictions are generated locally and ignored by Git.

Training also generates `outputs/model.joblib` and `outputs/analysis/train_predictions.parquet`. Those files and the validation Parquet file are ignored by Git, so they must be generated locally. The Parquet files contain comment IDs and text, plus `y_true_<emotion>`, `y_prob_<emotion>`, and `y_pred_<emotion>` columns.

## Evaluating the saved model

Run training locally to generate `outputs/model.joblib`, or obtain the exact trusted model and matching `thresholds.json` from the training run. Joblib can execute code when loaded, so use only trusted files. The evaluator checks model settings and label order, but those checks cannot prove two artifacts came from the same run. Confirm their provenance with the training teammate. To exercise the workflow on validation first:

```bash
python evaluate.py --split validation
```

This writes `outputs/evaluation/validation/metrics.csv`, `per_label_metrics.csv`, `predictions.parquet` (IDs, labels, probabilities and predictions), and `run_info.json` (split fingerprint, model and threshold hashes, and environment details). Existing outputs are protected unless `--overwrite` is explicitly passed. Use `--model`, `--thresholds`, `--revision`, or `--output-dir` to select different inputs or a pinned dataset revision. The fingerprint does not by itself verify that IDs or gold labels match the original paper.

The test has already been run. For a future evaluation after the team fixes a new model and thresholds, the commands are:

```bash
python evaluate.py --split test --confirm-final-model
python compare_results.py --split test --metrics outputs/evaluation/test/metrics.csv --per-label outputs/evaluation/test/per_label_metrics.csv --method per_class_tuned
python plot_comparison.py --split test
```

Use the method recorded in the test `run_info.json` if it differs from `per_class_tuned`. Do not tune based on test results. To check the evaluator without touching the dataset, run `python -m unittest test_evaluation`.

## Updating the comparison

To compare the existing validation results with the published BERT test scores, run `python compare_results.py` from the repo root. This writes `outputs/comparison/validation_overall.csv` and `validation_per_label.csv`, using the `per_class_tuned` method by default. These are preliminary: we selected the model and thresholds on validation, while BERT's scores are from test. Pass `--method global_tuned` or `--method default_0.50` to compare another validation method. The same split's output files are overwritten on each run.

After test evaluation, provide its results explicitly (the comparison script does not evaluate the model):

```bash
python compare_results.py --split test --metrics outputs/evaluation/test/metrics.csv --per-label outputs/evaluation/test/per_label_metrics.csv --method per_class_tuned
```

The paths above are examples; use the actual test output paths. Both inputs must use the same column names as their counterparts in `outputs/validation/`, including `method`, and the per-label file must contain all 28 labels. The script writes separate `test_overall.csv` and `test_per_label.csv` files and calculates differences as our score minus the published score. It does not verify that supplied files actually came from the test split, so check their provenance. Use `--output-dir` to choose another destination.

Our primary metric is macro F1 across all 28 labels, including neutral. We also report micro F1, macro precision and recall, Hamming loss, and per-label precision, recall, F1, and support. The evaluation uses `zero_division=0`.

Enter test scores as decimals from 0 to 1 in the `our_` columns of the two comparison CSVs. Support is the number of test comments with the true label. Leave missing values blank; zero is an actual score. In Excel or Google Sheets, calculate overall differences with `=IF(OR(B2="",C2=""),"",C2-B2)` in D2 and per-label F1 differences with `=IF(OR(D2="",H2=""),"",H2-D2)` in I2, then fill down. Record the dataset revision and test IDs, settings, thresholds, zero-division convention, test count, date, and code commit with the results. CSVs do not retain charts or formatting.

The BERT macro and per-label scores come from Table 4 of [Demszky et al. (2020)](https://aclanthology.org/2020.acl-main.372.pdf). The micro F1 of 0.51 is attributed to the original baseline by [Alvarez-Gonzalez et al. (2021), Table 2](https://aclanthology.org/2021.findings-emnlp.219.pdf). Published scores are rounded. Before describing the comparison as controlled 1:1, check the dataset version, test IDs, label handling, thresholds, and evaluation code against the paper. There is no published Hamming loss in our CSV; lower is better for Hamming loss, while higher is better for the other metrics.

Run `python plot_comparison.py` to create preliminary validation comparison charts, or use `--split test` after generating the test comparison. The overall chart uses grouped bars; the per-label dot plot includes support counts. Validation plots explicitly say they compare validation with published test results. A confusion analysis needs predictions and gold labels, not just summary scores. The completed follow-up inspection of high-loss training examples, gold-label overlap, and rare emotions is in `transformer-expirement/outputs/run/analysis/`.

The [original data documentation](https://github.com/google-research/google-research/tree/master/goemotions) lists 43,410 train, 5,426 validation, and 5,427 test examples, matching the simplified split sizes. On December 2, 2026, we compared the Hugging Face simplified test data with the original [`test.tsv`](https://github.com/google-research/google-research/blob/master/goemotions/data/test.tsv): all 5,427 unique IDs and their label-ID sets matched. The Hugging Face test fingerprint was `cf9ffff2b11c9227`. This checked data alignment without scoring the test set; verify it again if the dataset changes. The [paper](https://aclanthology.org/2020.acl-main.372.pdf) describes filtering labels with only one annotator and evaluating test after finalizing the model. The [released BERT code](https://github.com/google-research/google-research/blob/master/goemotions/bert_classifier.py) defaults to a 0.3 evaluation threshold for per-label precision and recall; we have not confirmed the exact settings used for Table 4. Our per-label thresholds are tuned on validation, so the thresholding protocols differ. Check the original run settings and metric implementation before claiming an exact replication.
