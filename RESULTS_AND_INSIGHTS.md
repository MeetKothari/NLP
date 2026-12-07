# Results and insights: presentation draft

These are suggested slides to add alongside the existing class overlap and rare-class slides. Scores are decimals between 0 and 1. The comparison uses our held-out test results and published BERT test results; the existing rare-class slides use validation results.

## Slide: How we compared

- We trained TF-IDF + one-vs-rest logistic regression on the GoEmotions training split and selected per-label thresholds on validation.
- We evaluated all 28 labels, including neutral, on 5,427 held-out test comments.
- We compared macro F1, macro precision, macro recall, micro F1, and per-emotion scores with the published GoEmotions BERT benchmark.
- Our test IDs and label-ID sets matched the original GoEmotions test release when checked on December 2, 2026.

Speaker note: Macro F1 averages the F1 score for each label equally. Our model was regenerated using the selected settings and saved thresholds because the original model file was unavailable. Its validation macro F1 reproduced the saved result within 0.00004.

## Slide: Overall test results

| Metric | Our TF-IDF + logistic regression | Published BERT |
| --- | ---: | ---: |
| Macro F1 | 0.442 | 0.46 |
| Macro precision | 0.447 | 0.40 |
| Macro recall | 0.485 | 0.63 |
| Micro F1 | 0.517 | 0.51 |

Suggested visual: `outputs/figures/test_overall_comparison.png`.

Takeaway: Our model's macro F1 was about 0.018 lower. It had higher macro precision but lower macro recall than the published BERT results.

Speaker note: Our results have more digits than the published figures, which were rounded to two decimals. The BERT micro F1 is reported by [Alvarez-Gonzalez et al. (2021), Table 2](https://aclanthology.org/2021.findings-emnlp.219.pdf); the other BERT figures are from [Demszky et al. (2020), Table 4](https://aclanthology.org/2020.acl-main.372.pdf). The exact BERT Table 4 threshold setting has not been confirmed, while our per-label thresholds were selected on validation. Treat the result as a comparison to a published benchmark, not an exact replication or proof of statistical significance.

## Slide: What we learned

- Our strongest test F1 was gratitude: **0.912** (352 test examples); our weakest was relief: **0.067** (11 test examples).
- Rare classes can be unstable: grief had only 6 test examples and pride had 16, so their individual scores need caution.
- Our macro recall was lower than BERT's, suggesting our model missed more true emotion labels on average.
- Our teammates' error analysis highlights label overlap, similar emotions, and possible keyword and sarcasm challenges; these examples are exploratory, not a measured error rate.

Suggested visual: `outputs/figures/test_per_label_comparison.png` or the existing class-overlap figure.

Speaker note: The existing rare-class slides report **validation** F1, including relief 0.128. The final test relief F1 is 0.067; label the split whenever using either value. Hamming loss for our test model was 0.0487; the comparison CSV has no published BERT Hamming-loss value.
