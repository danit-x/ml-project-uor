"""Smoke-test the report generator without loading the raw dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matplotlib.pyplot as plt
import pandas as pd

from src.models import tree
from tree_figures import save_figures


class TreeReportTest(unittest.TestCase):
    def test_three_readable_figures_and_no_open_windows(self):
        X = pd.DataFrame({"URLLength": [10, 11, 40, 50], "digits": [0, 1, 0, 1]})
        model = tree.train(X, [0, 0, 1, 1])
        before = plt.get_fignums()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "figures"
            save_figures(model, X.iloc[[0, 2]], [0, 1], directory)
            for name in ("confusion_matrix", "top_levels", "feature_importance"):
                pixels = plt.imread(directory / f"dt_{name}.png")
                self.assertGreater(pixels.max(), pixels.min())
        self.assertEqual(before, plt.get_fignums())
