# Transformer follow-up

After our presentation, we fine-tuned `distilbert/distilbert-base-cased` on the simplified GoEmotions dataset to follow up on the suggestion to try a transformer. This is a separate experiment from the original TF-IDF and logistic regression model, and is not a reproduction of the GoEmotions paper's BERT-base model.

We trained for two epochs on the 43,410 training comments. We selected the checkpoint and per-label thresholds using validation macro F1, then evaluated on the same 5,427 test comments used for the logistic regression comparison. Each model predicts multiple labels independently.

| Test metric | TF-IDF + logistic regression | DistilBERT |
| --- | ---: | ---: |
| Macro precision | 0.4473 | 0.4917 |
| Macro recall | 0.4846 | 0.5043 |
| Macro F1 | 0.4423 | 0.4747 |
| Micro F1 | 0.5168 | 0.5802 |
| Hamming loss | 0.0487 | 0.0386 |

Higher is better except for Hamming loss. DistilBERT improved F1 on 23 of 28 labels; grief dropped from 0.4444 to 0 on only six test examples. The baseline test results were known before this follow-up was planned, the tuning procedures differed, and we ran one seed. This comparison is exploratory and does not establish statistical significance or the cause of the improvement.

## Files

- `outputs/run/model/` contains the trained checkpoint and tokenizer. The weights are stored in Git LFS; install Git LFS and run `git lfs pull` after cloning. A GitHub source ZIP may contain an LFS pointer instead of the actual weights: check that `model.safetensors` is approximately 251 MiB before submitting it.
- `outputs/run/selection.json`, `run_info.json`, and `validation_history.csv` record the selected epoch, thresholds, training settings, and validation results.
- `outputs/run/test/` contains aggregate and per-label test metrics, comparisons with logistic regression and published BERT, and a comparison chart. Published BERT scores are rounded and its exact threshold settings are unconfirmed.
- `outputs/run/analysis/` contains gold-label co-occurrence counts, the 100 highest-loss training examples with gold and predicted labels, and validation metrics ordered by training support. The example file includes original Reddit text and IDs; review it before redistributing. Co-occurrence counts are not confusion counts or proof of annotation errors. Training loss is not test performance, and rare-label validation metrics were used during selection.
- `baseline/` holds the saved baseline and published reference metrics used for the comparisons.

## Running the experiment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r transformer-expirement/requirements-transformer.txt
python transformer-expirement/train_transformer.py --epochs 2
python transformer-expirement/analyze_transformer.py
python transformer-expirement/evaluate_transformer.py --confirm-fixed
```

Training requires an Apple Silicon GPU with MPS, as well as access to the dataset and pretrained model. The evaluation and analysis scripts can use CPU if MPS is unavailable. Training refuses to overwrite `outputs/run/`; analysis and evaluation likewise refuse to overwrite their output folders. Preserve or move the existing results before running these commands. Training again produces a new model and will not necessarily reproduce the published numbers exactly. Keep test results out of model selection.
