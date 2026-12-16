"""Forward tests, comparison models and a geographic generalization check."""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import BoostedTrees, EquipmentMedian, FreightModel, lane_key


def metrics(actual, predicted):
    y = np.asarray(actual, dtype=float)
    absolute = np.abs(y - np.asarray(predicted))
    return {
        "n": len(y),
        "mae": absolute.mean(),
        "median_ae": np.median(absolute),
        "rmse": np.sqrt(np.mean(absolute ** 2)),
        "wape_pct": 100 * absolute.sum() / y.sum(),
        "within_5pct": 100 * np.mean(absolute <= 0.05 * y),
    }


def windows(development):
    for month in (5, 7, 9):
        cutoff = pd.Timestamp(2025, month, 1)
        end = cutoff + pd.DateOffset(months=2)
        train = development[development.date < cutoff]
        valid = development[(development.date >= cutoff) & (development.date < end)]
        if valid.empty or train.empty or train.date.max() >= valid.date.min():
            raise ValueError(f"Invalid chronological split at {cutoff}")
        yield train, valid


def evaluate(data):
    records, slices = [], []
    for train, valid in windows(data):
        print(f"Testing {valid.date.min().date()} to {valid.date.max().date()}", flush=True)
        model = FreightModel().fit(train)
        prices = {
            "equipment_median": EquipmentMedian().fit(train).predict(valid),
            "boosted_trees": BoostedTrees().fit(train).predict(valid),
            "ordinary_ridge": model.predict(valid, ordinary=True),
            "robust_ridge": model.predict(valid),
        }
        for name, prediction in prices.items():
            records.append({
                "train_n": len(train), "train_end": train.date.max().date(),
                "test_start": valid.date.min().date(), "test_end": valid.date.max().date(),
                "model": name, **metrics(valid.posted_rate, prediction),
            })

        if valid.date.min().month == 9:
            pred = prices["robust_ridge"]
            # Diagnostic only. No training or test rows are removed.
            rpm = valid.posted_rate / valid.distance
            groups = {
                "outside_1_to_4_per_mile": ~rpm.between(1.0, 4.0),
                **{key: valid.equipment.eq(key) for key in sorted(valid.equipment.unique())},
                "September": valid.date.dt.month == 9,
                "October": valid.date.dt.month == 10,
                "missing_weight": valid.weight.isna(),
                "negative_weight": valid.weight.lt(0),
                "missing_index": valid.market_index.isna(),
                "unseen_lane": ~lane_key(valid).isin(lane_key(train)),
            }
            for group, mask in groups.items():
                if mask.any():
                    slices.append({"group": group, **metrics(valid.posted_rate[mask], pred[mask])})

            # Deliberately remove both directions for every eighth city, sorted by name.
            cities = sorted(set(train.pickup) | set(train.delivery))[::8]

            def touches_city(frame):
                return frame.pickup.isin(cities) | frame.delivery.isin(cities)

            cold_train = train[~touches_city(train)]
            cold_test = valid[touches_city(valid)]
            cold = FreightModel().fit(cold_train)
            slices.append({"group": "withheld_cities",
                           **metrics(cold_test.posted_rate, cold.predict(cold_test))})
            print(f"City stress test: {', '.join(cities)}. Training rows: {len(cold_train):,}")
    return pd.DataFrame(records), pd.DataFrame(slices)
