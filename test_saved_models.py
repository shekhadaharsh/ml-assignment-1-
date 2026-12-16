"""Verify the four released models and the standalone export workflow."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import FreightModel
from predict import MODELS, load_model, predict_frame
from test_solution import example_loads
from train import export_models


class TestSavedModels(unittest.TestCase):
    def test_released_models_on_one_load(self):
        rows = pd.DataFrame([{
            "load_id": "example", "pickup": "Lexington", "delivery": "Fort Wayne",
            "equipment": "Dry Van", "distance": 360, "weight": 32000, "date": "2025-12-01",
        }])
        with threadpool_limits(limits=1):
            for name in MODELS:
                with self.subTest(model=name):
                    out = predict_frame(load_model(name), rows)
                    self.assertEqual(list(out), ["load_id", "predicted_rate"])
                    self.assertEqual(out.load_id.iloc[0], "example")
                    value = out.predicted_rate.iloc[0]
                    self.assertTrue(np.isfinite(value) and value > 0)
                    if name == "robust_ridge":
                        self.assertEqual(value, 837.77)

    def test_export_and_reload(self):
        rows = example_loads()
        loads = rows.drop(columns="posted_rate").iloc[:10]
        with tempfile.TemporaryDirectory() as folder, threadpool_limits(limits=1):
            directory = Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                export_models(rows, directory)
            expected = FreightModel().fit(rows)
            for name in MODELS:
                saved = load_model(name, directory)
                pred = saved.predict(loads)
                self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
                if name in ("ordinary_ridge", "robust_ridge"):
                    reference = expected.predict(loads, ordinary=(name == "ordinary_ridge"))
                    np.testing.assert_array_equal(pred, reference)
            (directory / "robust_ridge.pkl").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_model("robust_ridge", directory)


if __name__ == "__main__":
    unittest.main()
