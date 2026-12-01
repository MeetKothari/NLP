# Reddit Emotion Classification

This is our COMP 4420/5420 project at UMass Lowell. We want to see how well a simple, interpretable model can identify emotions in Reddit comments. A comment can express more than one emotion, so we're treating this as a multi-label classification problem with 27 emotions plus neutral.

Our plan is to train a one-vs-rest logistic regression model using TF-IDF features and compare it with the BERT baseline from [GoEmotions](https://aclanthology.org/2020.acl-main.372/). We also want to look closely at which emotions the model struggles with, especially the less common ones.

Right now this repo has our comparison templates and presentation feedback. We haven't added the model, dataset, or our results yet.

## What's here

- `goemotions_overall_comparison.csv` — the published aggregate scores, with space for our results.
- `goemotions_per_label_comparison.csv` — precision, recall, and F1 for each of the 28 labels, with space for our scores and test support.
- `prof-feedback.md` — feedback from our presentation about class overlap and rare classes.

The published per-label and macro scores come from Table 4 of [Demszky et al. (2020)](https://aclanthology.org/2020.acl-main.372.pdf). The micro F1 of 0.51 comes from [Alvarez-Gonzalez et al. (2021), Table 2](https://aclanthology.org/2021.findings-emnlp.219.pdf), which attributes it to the original BERT baseline. The published numbers are rounded to two decimal places.

## How we're evaluating

We'll use the simplified [GoEmotions dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions) and its train, validation, and test splits. We'll train on the training split, tune the model and classification thresholds on validation, and use the held-out test split for final results.

Our main metric is macro F1 across all 28 labels, including neutral. We'll also report micro F1, macro precision and recall, Hamming loss, and per-label precision, recall, F1, and support. We'll record how we handle zero-division cases.

The published BERT scores give us a reference point. Before calling this a controlled 1:1 comparison, we need to check the dataset version, test IDs, label handling, thresholds, and evaluation code against the paper. Differences from the published scores are approximate because those scores are rounded. We don't have a published Hamming loss in the CSV; lower is better for that metric, while higher is better for the others.

## Updating the results

1. After running the final test evaluation, enter our scores as decimals between 0 and 1 in the `our_` columns of both CSVs. Per-label `our_support` is the number of test comments with that true label. Leave missing values blank — zero means an actual score of zero.
2. In Excel or Google Sheets, import the overall CSV. Enter `=IF(OR(B2="",C2=""),"",C2-B2)` in D2 and fill it down. Hamming loss stays blank because there's no published value in the file.
3. Import the per-label CSV. Enter `=IF(OR(D2="",H2=""),"",H2-D2)` in I2 and fill it down. A negative difference means our F1 is lower than the published result.
4. Save the completed CSVs and record the dataset revision and test IDs, model and TF-IDF settings, validation threshold method, zero-division convention, test sample count, evaluation date, and code commit with the results. Keep full precision in our scores and round for display.

CSV files don't retain charts or spreadsheet formatting, so save a spreadsheet copy if we want to keep those. If we calculate differences in code instead, use our score minus the published score and leave the result blank when either value is missing.

## Ideas for presenting results

For the overall comparison, a grouped bar chart should work well: one bar for BERT and one for our model for each of macro F1, micro F1, macro precision, and macro recall. Use a 0–1 axis and show Hamming loss separately.

For the per-label results, we could use a heatmap with one row per emotion and columns for BERT and our model, using a fixed 0–1 color scale. A sorted horizontal dot plot would also make differences easy to see. Either way, we should include test support so readers can see which classes are rare, and leave missing scores blank. These summary scores don't contain the predictions and gold labels needed for a confusion analysis.

We also got feedback to inspect high-loss training examples for overlapping labels and take a closer look at low-prevalence classes. We'll keep that exploratory work separate from the final held-out test evaluation.

## Project structure

```text
NLP/
├── README.md                               # Project overview and workflow
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Excludes environments and large generated files
├── train.py                                # Training, hyperparameter and threshold tuning
├── analyze.py                              # Professor-feedback analysis (to implement)
├── evaluate.py                             # Held-out test evaluation (to implement)
├── prof-feedback.md                        # Feedback: class overlap and rare emotions
├── goemotions_overall_comparison.csv       # Published BERT vs. our aggregate test scores
├── goemotions_per_label_comparison.csv     # Published BERT vs. our per-label test scores
└── outputs/                                # Generated by python train.py
    ├── model.joblib                        # Selected fitted TF-IDF + OvR model
    ├── thresholds.json                     # Selected per-emotion thresholds and model settings
    ├── run_info.json                       # Dataset, split fingerprints and run metadata
    ├── experiments/
    │   ├── configurations.csv              # Scores and settings for trained configurations
    │   ├── stage_comparisons.csv            # Candidates compared at each tuning stage
    │   ├── stage_winners.csv                # Winner after each tuning stage
    │   ├── threshold_sweeps.csv             # Global-threshold sweep for each model
    │   └── per_class_thresholds.csv         # Global vs. per-label thresholds and F1
    ├── validation/
    │   ├── metrics.csv                     # Default, global and per-label threshold scores
    │   ├── per_label_metrics.csv           # Precision, recall, F1 and counts by emotion
    │   └── predictions.parquet             # Validation gold labels, scores and predictions
    └── analysis/
        └── train_predictions.parquet        # Training predictions for error/overlap analysis                            # Generated artifacts, summaries, and figures
```

**Files Generated by `train.py`**

**Main files**

- `model.joblib`: Final trained TF-IDF + Logistic Regression model.
- `thresholds.json`: Optimized thresholds for all 28 emotions.
- `run_info.json`: Training configuration, dataset information, and reproducibility details.

**experiments/**: Hyperparameter tuning history, including n-gram comparisons, C values, class weights, threshold sweeps, and selected configurations.

**validation/**: Overall and per-emotion validation metrics, plus validation predictions.

**analysis/**: Training predictions for error analysis and investigating class overlap.

**Parquet file structure:**

- `id`, `text`: Comment identifier and text.
- `y_true_<emotion>`: Actual label (0/1).
- `y_prob_<emotion>`: Predicted probability.
- `y_pred_<emotion>`: Final prediction (0/1).

Test data remains untouched.
