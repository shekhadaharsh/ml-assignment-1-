"""Refit and serialize all four approaches from the labeled CSV alone."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from model import BoostedTrees, EquipmentMedian, FreightModel
from run import read_input


def export_models(train, directory):
    if train.empty or train.date.isna().any():
        raise ValueError("Expected labeled training rows with valid dates")
    values = train[["posted_rate", "distance"]].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Training prices and distances must be positive and finite")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "rows": len(train),
        "first_date": str(train.date.min().date()),
        "last_date": str(train.date.max().date()),
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
        },
        "sha256": {},
    }
    estimators = {
        "equipment_median": EquipmentMedian(),
        "boosted_trees": BoostedTrees(),
        "ordinary_ridge": FreightModel(robust=False),
        "robust_ridge": FreightModel(),
    }
    sample = train.drop(columns="posted_rate").iloc[:128]
    for name, estimator in estimators.items():
        estimator.fit(train)
        payload = pickle.dumps(estimator, protocol=5)
        original = estimator.predict(sample)
        restored = pickle.loads(payload).predict(sample)
        np.testing.assert_array_equal(original, restored)
        filename = f"{name}.pkl"
        (directory / filename).write_bytes(payload)
        manifest["sha256"][filename] = hashlib.sha256(payload).hexdigest()
        print(f"Saved {filename} ({len(payload):,} bytes)", flush=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    train = read_input(args.data, "train_test.csv")
    train["date"] = pd.to_datetime(train.date, format="%Y-%m-%d", errors="raise")
    export_models(train, args.output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
