# GoEmotions comparison

Enter final test-set scores as decimals from 0 to 1 in the `our_` columns. Leave missing values blank; zero is a real result. Support is the number of test comments with that true label. The per-label benchmark is Demszky et al. (2020), Table 4: https://aclanthology.org/2020.acl-main.372.pdf. Published scores are rounded to two decimals.

In Excel or Google Sheets, after importing each CSV, enter `=IF(OR(B2="",C2=""),"",C2-B2)` in D2 of the overall file and fill down. In the per-label file enter `=IF(OR(D2="",H2=""),"",H2-D2)` in I2 and fill down. CSV files do not preserve spreadsheet formatting or charts; save as a spreadsheet file if you want to keep those. Plot the published and your score columns against metric or emotion. Hamming loss has no published reference here, so its difference stays blank; lower is better for Hamming loss, while higher is better for the other listed metrics.

Use the official simplified train/validation/test splits, the same 28 labels including neutral, and multilabel metrics. Tune model settings and thresholds on validation only, then evaluate once on the held-out test split. Calculate macro metrics as the unweighted mean over all 28 labels, and record your zero-division convention. Verify dataset version, test IDs, label treatment, thresholding, and evaluation code against the paper before describing the comparison as strictly controlled. Published scores are rounded, so differences are approximate. The 0.51 micro F1 is attributed to the original baseline in Park et al. (2021), Table 2: https://aclanthology.org/2021.findings-emnlp.219.pdf; it is not in the original Table 4. Record experiment details below.

- Dataset version and test split/IDs:
- Model and feature settings:
- Validation threshold selection:
- Zero-division convention:
- Test sample count and date:
- Code version or commit:
