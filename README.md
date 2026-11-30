# Emotion Classification of Reddit Comments

This COMP 4420/5420 project at UMass Lowell studies multi-label emotion classification on Reddit comments. The planned model uses TF-IDF features and one-vs-rest logistic regression to predict 27 emotions and neutral. It will be compared with the published BERT-base results in [Demszky et al., GoEmotions (2020)](https://aclanthology.org/2020.acl-main.372/), with particular attention to hard-to-identify and rare emotions.

The repository currently contains comparison templates and presentation feedback. It does not yet contain the model, data, or measured project results.

## Repository files

- `goemotions_overall_comparison.csv` — published aggregate scores and empty columns for project scores and differences.
- `goemotions_per_label_comparison.csv` — published precision, recall, and F1 for all 28 labels, with empty columns for project results and test support.
- `prof-feedback.md` — presentation feedback on class overlap and analysis of low-prevalence classes.

The published per-label scores and macro scores are from Table 4 of [Demszky et al.](https://aclanthology.org/2020.acl-main.372.pdf). The reported micro F1 of 0.51 is attributed to that baseline by [Park et al. (2021), Table 2](https://aclanthology.org/2021.findings-emnlp.219.pdf); it is not in the original Table 4. Published values are rounded to two decimals.

## Evaluation plan

Use the [GoEmotions dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions) simplified train, validation, and test splits, retaining all 28 labels. Train on the training split, select model settings and classification thresholds on validation data, and reserve the test split for final evaluation. Report macro F1 as the primary metric, alongside micro F1, macro precision and recall, Hamming loss, and per-label precision, recall, F1, and support. Macro averages should include all 28 labels, including neutral. Record the zero-division convention.

The published BERT scores are a reference benchmark. Before claiming a controlled 1:1 comparison, verify the dataset version, test IDs, label handling, thresholding, and evaluation code against the paper. Differences against rounded published values are approximate. Hamming loss has no published comparison in these files; lower is better for Hamming loss, while higher is better for the other listed metrics.

## How to update results

1. Evaluate the final model on the held-out test split. Enter scores as decimals from 0 to 1 in the `our_` columns of both CSVs. Per-label `our_support` is the count of test comments with that true label. Leave missing values blank; zero is a real result.
2. In Excel or Google Sheets, import the overall CSV and enter `=IF(OR(B2="",C2=""),"",C2-B2)` in D2, then fill down. Hamming loss remains blank because there is no published value.
3. Import the per-label CSV and enter `=IF(OR(D2="",H2=""),"",H2-D2)` in I2, then fill down. Negative differences indicate a lower F1 than the published result.
4. Save the completed CSVs and record the dataset revision and test IDs, model and TF-IDF settings, validation threshold method, zero-division convention, test sample count, evaluation date, and code commit alongside the results. Keep full precision in the project scores; round only for display.

CSV files do not preserve charts or spreadsheet formatting. Save a spreadsheet copy to retain those. If using a script, compute the difference columns as project score minus published score, leaving them blank when either value is missing.

## Suggested visualizations

For the main report, use a grouped bar chart comparing published BERT and the project model for macro F1, micro F1, macro precision, and macro recall. Use a 0–1 y-axis and label each bar. Show Hamming loss separately because there is no published value to compare.

For the error analysis, use a per-label F1 heatmap: one row per emotion and two columns (published BERT and project model), with a fixed 0–1 color scale. Sort rows by project F1 or by support and show the test support beside each label; rare classes can have unstable scores. Alternatively, a sorted horizontal dot plot of the two F1 values makes the size and direction of differences easier to read. Leave missing scores blank rather than coloring them as zero. Do not interpret this two-model heatmap as a confusion matrix: a multilabel confusion analysis requires predictions and gold labels, which the summary CSVs do not contain.

Presentation feedback also suggests inspecting high-loss training examples for overlapping labels and doing a closer analysis of low-prevalence classes. Keep such exploratory analysis separate from the final held-out test evaluation.
