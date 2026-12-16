"""Predict total freight rates from a trusted local pickle, without fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


MODELS = ("equipment_median", "boosted_trees", "ordinary_ridge", "robust_ridge")
MODEL_DIR = Path(__file__).resolve().parent / "models"


def load_model(name="robust_ridge", directory=MODEL_DIR):
    """Load only trusted files. A checksum detects corruption, not malicious input."""
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    filename = f"{name}.pkl"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    payload = (directory / filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"][filename]:
        raise ValueError(f"Checksum mismatch for {filename}")
    return pickle.loads(payload)


def predict_frame(model, frame):
    """Accept a standard load CSV or the fixed December template."""
    rows = frame.copy()
    rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d", errors="raise")
    if rows.date.isna().any() or not np.isfinite(rows.distance).all() or (rows.distance <= 0).any():
        raise ValueError("A valid date and positive finite distance are required")
    rates = np.round(model.predict(rows), 2)
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("Invalid prediction")
    if "load_id" in rows:
        if rows.load_id.isna().any() or rows.load_id.duplicated().any():
            raise ValueError("Each load must have a unique ID")
        return rows[["load_id"]].assign(predicted_rate=rates)
    return rows.assign(predicted_rate=rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="robust_ridge")
    parser.add_argument("--input", type=Path, default=Path("data/validation.csv"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("output") / f"{args.model}_predictions.csv"
    if output.resolve() == args.input.resolve() or output.suffix.lower() != ".csv":
        parser.error("Choose a separate CSV for the output")
    result = predict_frame(load_model(args.model), pd.read_csv(args.input))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, date_format="%Y-%m-%d", float_format="%.2f")
    print(f"{args.model} wrote {len(result):,} predictions to {output}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
