"""Small deterministic checks. No assessment data is required."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate import metrics, windows
from model import FreightModel, lane_key
from run import fill_template


def example_loads():
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({"date": pd.date_range("2025-01-01", "2025-10-31")})
    n = len(rows)
    rows["load_id"] = [f"id-{i}" for i in range(n)]
    rows["pickup"] = np.where(rows.index % 2 == 0, "A", "B")
    rows["delivery"] = np.where(rows.pickup == "A", "B", "A")
    for side in ["pickup", "delivery"]:
        rows[side + "_lat"] = rows[side].map({"A": 35.0, "B": 39.0})
        rows[side + "_lon"] = rows[side].map({"A": -84.0, "B": -91.0})
    rows["equipment"] = "Van"
    rows["weight"] = rng.integers(8000, 44001, n)
    rows["distance"] = rng.uniform(100, 2000, n)
    rows["posted_rate"] = rows.distance * 1.8 + 150
    rows["market_index"] = 1 + rows.date.dt.dayofweek / 100
    return rows


class TestFreight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = example_loads()
        with threadpool_limits(limits=1):
            cls.model = FreightModel().fit(cls.df)

    def test_split_boundaries(self):
        splits = list(windows(self.df))
        self.assertEqual([len(test) for _, test in splits], [61, 62, 61])
        for train, test in splits:
            self.assertLess(train.date.max(), test.date.min())
            self.assertTrue(set(train.load_id).isdisjoint(test.load_id))

    def test_template_order_and_missing_ids(self):
        sample = self.df.iloc[:2]
        template = pd.DataFrame({"load_id": ["id-1", "id-0"], "predicted_rate": np.nan})
        result = fill_template(template, sample, [22.348, 71.0])
        self.assertEqual(result.predicted_rate.tolist(), [71.0, 22.35])
        with self.assertRaises(ValueError):
            fill_template(template.iloc[:1], sample, [1, 2])
        with self.assertRaises(ValueError):
            fill_template(template.assign(load_id="id-1"), sample, [1, 2])
        for bad in [np.nan, np.inf, -1, 0]:
            with self.assertRaises(ValueError):
                fill_template(template, sample, [1, bad])

    def test_prediction_ignores_target_id_and_quote(self):
        loads = self.df.iloc[:4]
        changed = loads.assign(posted_rate=1, load_id="ignored", quote_signal=999)
        np.testing.assert_allclose(self.model.predict(loads), self.model.predict(changed))
        np.testing.assert_allclose(self.model.predict(loads),
                                   self.model.predict(loads.drop(columns="posted_rate")))

    def test_chart_lookup_and_independent_predictions(self):
        loads = self.df.iloc[:10]
        chart = loads[["pickup", "delivery", "date", "equipment", "weight", "distance"]]
        pred = self.model.predict(chart)
        np.testing.assert_allclose(pred, self.model.predict(loads))
        np.testing.assert_allclose(pred[:1], self.model.predict(chart.iloc[:1]))

    def test_weight_cleaning(self):
        features = self.model.features
        x = self.df.iloc[:3].assign(weight=[-26000, 26000, np.nan])
        self.assertEqual(features.prepare(x).pounds.tolist(),
                         [26000, 26000, self.df.weight.median()])

    def test_new_city_and_directed_lane(self):
        sample = self.df.iloc[:2].copy()
        self.assertEqual(lane_key(sample).nunique(), 2)
        sample["pickup"] = "C"
        sample["pickup_lat"] = 32.0
        sample["pickup_lon"] = -95.0
        pred = self.model.predict(sample)
        self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
        with self.assertRaises(ValueError):
            self.model.predict(sample.drop(columns="pickup_lat"))

    def test_metrics_include_large_errors(self):
        result = metrics([100, 200, 300], [100, 200, 600])
        self.assertEqual(result["mae"], 100)
        self.assertEqual(result["median_ae"], 0)
        self.assertEqual(result["wape_pct"], 50)


if __name__ == "__main__":
    unittest.main()
