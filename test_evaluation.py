import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

import evaluate


class FakeDataset:
    def __init__(self, names):
        self.features = {"labels": SimpleNamespace(feature=SimpleNamespace(names=names))}
        self._fingerprint = "fixture"
        self.data = {"id": ["a", "b", "c", "d"], "text": ["happy good", "sad bad", "happy joy", "sad grief"], "labels": [[0, 1], [2], [0], [1, 2]]}

    def __len__(self):
        return len(self.data["id"])

    def __getitem__(self, key):
        return self.data[key]


class EvaluationTest(unittest.TestCase):
    def test_evaluation_and_guard(self):
        names = [f"label_{i}" for i in range(28)]
        dataset = FakeDataset(names)
        gold = np.zeros((4, 28), dtype=bool)
        for i, indices in enumerate(dataset["labels"]):
            gold[i, indices] = True
        model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", OneVsRestClassifier(LogisticRegression(C=1.0)))])
        model.fit(dataset["text"], gold)
        metadata = {"label_names": names, "thresholds": dict.fromkeys(names, 0.5), "threshold_method": "per_class_tuned", "zero_division": 0, "model_settings": {"tfidf": {"ngram_range": [1, 1]}, "logreg": {"C": 1.0}}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path, thresholds_path = root / "model.joblib", root / "thresholds.json"
            joblib.dump(model, model_path)
            thresholds_path.write_text(json.dumps(metadata))
            arguments = ["evaluate.py", "--model", str(model_path), "--thresholds", str(thresholds_path), "--output-dir", str(root / "out")]
            with patch.object(sys, "argv", arguments), patch.object(evaluate, "load_dataset", return_value=dataset):
                evaluate.main()
            actual = pd.read_csv(root / "out/metrics.csv").iloc[0]
            expected = f1_score(gold, model.predict_proba(dataset["text"]) >= 0.5, average="macro", zero_division=0)
            self.assertAlmostEqual(actual["macro_f1"], expected)
            self.assertEqual(len(pd.read_csv(root / "out/per_label_metrics.csv")), 28)
            self.assertEqual(pd.read_parquet(root / "out/predictions.parquet").shape[0], 4)
            self.assertEqual(json.loads((root / "out/run_info.json").read_text())["split"], "validation")
            with patch.object(sys, "argv", arguments), patch.object(evaluate, "load_dataset") as load:
                with self.assertRaises(SystemExit):
                    evaluate.main()
                load.assert_not_called()
            with patch.object(sys, "argv", arguments + ["--split", "test"]), patch.object(evaluate, "load_dataset") as load:
                with self.assertRaises(SystemExit):
                    evaluate.main()
                load.assert_not_called()
            metadata["model_settings"]["logreg"]["C"] = 3.0
            with self.assertRaisesRegex(ValueError, "disagree"):
                evaluate.check_model(model, metadata)


if __name__ == "__main__":
    unittest.main()
