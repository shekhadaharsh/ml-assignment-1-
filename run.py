"""Run the freight assessment from the extracted input files."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate import evaluate
from model import FreightModel, lane_key


def read_input(folder, name):
    """Support both the README names and the supplied hyphenated files."""
    candidates = [folder / n for n in dict.fromkeys([name, name.replace("_", "-")])]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Provide exactly one version of {name} in {folder}")
    return pd.read_csv(matches[0])


def check_ids(frame, name):
    if frame.load_id.isna().any() or frame.load_id.duplicated().any():
        raise ValueError(f"{name} IDs must be present and unique")


def load_data(folder):
    train = read_input(folder, "train_test.csv")
    final = read_input(folder, "validation.csv")
    template = read_input(folder, "validation_predictions_template.csv")
    chart = read_input(folder, "december_chart_inputs.csv")
    if (len(train), len(final), len(chart)) != (48000, 12000, 31):
        raise ValueError("Expected 48,000 training, 12,000 final and 31 chart rows")
    if "posted_rate" in final or set(train.load_id) & set(final.load_id):
        raise ValueError("Final loads must be unlabeled and separate from training")
    for name, frame in [("train", train), ("final", final), ("chart", chart)]:
        frame["date"] = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
        required = ["date", "pickup", "delivery", "distance", "equipment"]
        if frame[required].isna().any().any():
            raise ValueError(f"Missing required value in {name}")
        if not np.isfinite(frame.distance).all() or (frame.distance <= 0).any():
            raise ValueError(f"Invalid distance in {name}")
        if name != "chart":
            check_ids(frame, name)
            coords = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
            if not np.isfinite(frame[coords]).all().all():
                raise ValueError(f"Invalid coordinates in {name}")
            if np.isinf(frame[["weight", "market_index"]]).any().any():
                raise ValueError(f"Infinite input in {name}")
    if not np.isfinite(train.posted_rate).all() or (train.posted_rate <= 0).any():
        raise ValueError("Training prices must be finite and positive")
    if train.date.max() >= final.date.min():
        raise ValueError("Final dates must follow the training period")
    if chart.columns.tolist() != [
        "pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"
    ]:
        raise ValueError("The December schema changed")
    return train, final, template, chart


def fill_template(template, final, predicted):
    check_ids(template, "template")
    check_ids(final, "final")
    if template.columns.tolist() != ["load_id", "predicted_rate"]:
        raise ValueError("Unexpected prediction template")
    if set(template.load_id) != set(final.load_id):
        raise ValueError("Template and final IDs do not match")
    values = pd.Series(np.asarray(predicted), index=final.load_id)
    rates = template.load_id.map(values).round(2)
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("Incomplete, non-finite or non-positive predictions")
    return template.assign(predicted_rate=rates)


def diagnostics(train, final, output):
    quality = []
    for name, frame in [("development", train), ("final", final)]:
        quality.append({
            "data": name, "rows": len(frame), "unique_ids": frame.load_id.nunique(),
            "first_date": frame.date.min().date(), "last_date": frame.date.max().date(),
            "missing_weight": frame.weight.isna().sum(), "negative_weight": frame.weight.lt(0).sum(),
            "missing_market": frame.market_index.isna().sum(),
            "distinct_lanes": lane_key(frame).nunique(),
            "duplicate_rows_excluding_id": frame.drop(columns="load_id").duplicated().sum(),
        })
    audit = pd.DataFrame(quality)
    audit.to_csv(output / "data_quality.csv", index=False)
    print(audit.to_string(index=False))
    known = set(train.pickup) | set(train.delivery)
    new = (set(final.pickup) | set(final.delivery)) - known
    print("New cities:", ", ".join(sorted(new)))
    print("Loads involving a new city:", (final.pickup.isin(new) | final.delivery.isin(new)).sum())
    print("Loads on a new directed lane:", (~lane_key(final).isin(lane_key(train))).sum())
    rpm = train.posted_rate / train.distance
    print("Median dollars/mile by equipment:", rpm.groupby(train.equipment).median().round(3).to_dict())
    print("Median dollars/mile below 300 and at least 1500 miles:",
          round(rpm[train.distance < 300].median(), 3), round(rpm[train.distance >= 1500].median(), 3))
    monthly = []
    for month, block in train.groupby(train.date.dt.month):
        monthly.append({
            "month": month,
            "quote_vs_rpm_spearman": block.quote_signal.corr(rpm.loc[block.index], method="spearman"),
        })
    pd.DataFrame(monthly).to_csv(output / "quote_diagnostic.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--skip-evaluation", action="store_true", help="Only fit and predict")
    args = parser.parse_args()
    if args.data.resolve() == args.output.resolve():
        parser.error("Keep the output folder separate from the original inputs")
    train, final, template, chart = load_data(args.data)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    diagnostics(train, final, out)
    if not args.skip_evaluation:
        comparisons, slices = evaluate(train)
        comparisons.to_csv(out / "backtests.csv", index=False)
        slices.to_csv(out / "subgroups.csv", index=False)
        print(comparisons.round(3).to_string(index=False))

    model = FreightModel().fit(train)
    filled = fill_template(template, final, model.predict(final))
    filled.to_csv(out / "validation_predictions.csv", index=False, float_format="%.2f")
    chart["predicted_rate"] = np.round(model.predict(chart), 2)
    chart.to_csv(out / "december_chart_inputs.csv", index=False, date_format="%Y-%m-%d",
                 float_format="%.2f")
    print(f"Wrote {len(filled):,} load predictions and {len(chart)} December predictions to {out}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
