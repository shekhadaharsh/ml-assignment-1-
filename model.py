"""Predict a positive total price by modelling log dollars per mile."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer


def lane_key(rows):
    """An A-to-B load and a B-to-A load can have different costs."""
    return rows["pickup"].str.cat(rows["delivery"], sep=" → ")


def log_rpm(rows):
    return np.log(rows["posted_rate"].to_numpy() / rows["distance"].to_numpy())


class LoadInputs:
    """All lookup tables and fitted transforms belong to one training window."""

    def fit(self, train):
        self.start = train.date.min()
        self.weight = train.weight.abs().replace(0, np.nan).median()
        # A fallback for future missing index values, including the chart.
        recent = train[train.date > train.date.max() - pd.Timedelta(days=28)]
        self.by_weekday = recent.groupby(recent.date.dt.dayofweek).market_index.median()
        self.market = train.market_index.median()
        self.locations = {}
        for side in ("pickup", "delivery"):
            coords = [side + "_lat", side + "_lon"]
            self.locations[side] = train.groupby(side)[coords].median()

        self.equipment = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.equipment.fit(train[["equipment"]])
        return self

    def prepare(self, rows):
        # Only use features available at prediction time. Never use ID or quote.
        out = rows[["pickup", "delivery", "equipment"]].copy()
        date = rows.date.dt
        out["weekday"] = date.dayofweek
        out["years"] = (rows.date - self.start).dt.days / 365.0
        out["quarter_ramp"] = (date.month % 3 == 0) * (date.day - 1) / (date.days_in_month - 1)
        out["log_miles"] = np.log(rows.distance)
        # Negative weights have plausible magnitudes. Assume a sign error.
        out["pounds"] = rows.weight.abs().replace(0, np.nan).fillna(self.weight)
        market = rows.reindex(columns=["market_index"])["market_index"]
        out["index"] = market.fillna(out.weekday.map(self.by_weekday)).fillna(self.market)
        out["lane"] = lane_key(rows)
        for side, locations in self.locations.items():
            for col in locations:
                # The 31 chart rows omit coordinates. Use the training city lookup.
                out[col] = rows[col] if col in rows else rows[side].map(locations[col])
                if out[col].isna().any():
                    raise ValueError(f"Cannot resolve {col} for an unknown city")
        return out


class LoadFeatures(LoadInputs):
    """Add the spline, route and location terms used by both ridge fits."""

    def fit(self, train):
        super().fit(train)
        clean = self.prepare(train)
        self.curves = SplineTransformer(n_knots=10, degree=3, extrapolation="constant")
        self.curves.fit(clean[["log_miles", "pounds"]])
        self.geo = PolynomialFeatures(degree=4, include_bias=False).fit(np.zeros((1, 2)))
        self.weekdays = OneHotEncoder(handle_unknown="ignore").fit(clean[["weekday"]])
        self.cities = OneHotEncoder(handle_unknown="ignore").fit(clean[["pickup", "delivery"]])
        self.lanes = OneHotEncoder(handle_unknown="ignore").fit(clean[["lane"]])
        return self

    def transform(self, rows):
        x = self.prepare(rows)
        eq = self.equipment.transform(x[["equipment"]])
        # Under a common ridge penalty, smaller scales shrink a feature more.
        # Limit extrapolation of a trend estimated from less than one year.
        pieces = [
            self.curves.transform(x[["log_miles", "pounds"]]),
            eq,
            self.weekdays.transform(x[["weekday"]]),
            (x[["index"]].to_numpy() - 1.0),
            0.1 * x[["years"]].to_numpy(),
            eq * x[["quarter_ramp"]].to_numpy(),
            0.1 * self.cities.transform(x[["pickup", "delivery"]]),
            0.3 * self.lanes.transform(x[["lane"]]),
        ]
        # Smooth regional effects are also defined for never-seen cities.
        for side in ("pickup", "delivery"):
            xy = x[[side + "_lat", side + "_lon"]].to_numpy()
            scaled = (xy - [36.0, -92.0]) / [9.0, 26.0]
            pieces.append(0.25 * self.geo.transform(scaled))
        return sparse.hstack(pieces, format="csr")


class FreightModel:
    """Sparse ridge with iterative Huber weights for unusual log prices."""

    def __init__(self, *, robust=True):
        self.robust = robust

    def fit(self, train):
        self.features = LoadFeatures().fit(train)
        x = self.features.transform(train)
        y = log_rpm(train)
        self.regressor = Ridge(alpha=0.2, solver="lsqr", tol=1e-6)
        weights = np.ones(len(y))
        for step in range(5 if self.robust else 1):
            self.regressor.fit(x, y, sample_weight=weights)
            if step == 0:
                # Keep the ordinary ridge fit for a like-for-like comparison.
                self.initial_coef = self.regressor.coef_.copy()
                self.initial_intercept = self.regressor.intercept_
            residual = np.abs(y - self.regressor.predict(x))
            weights = 0.025 / np.maximum(residual, 0.025)
        return self

    def predict(self, rows, *, ordinary=False):
        x = self.features.transform(rows)
        if ordinary:
            fitted = x @ self.initial_coef + self.initial_intercept
        else:
            fitted = self.regressor.predict(x)
        rate = np.exp(fitted) * rows.distance.to_numpy()
        if not np.isfinite(rate).all() or (rate <= 0).any():
            raise ValueError("Expected finite positive total rates")
        return rate


class EquipmentMedian:
    """Charge the training median dollars per mile for each equipment type."""

    def fit(self, train):
        rpm = train.posted_rate / train.distance
        self.rates = rpm.groupby(train.equipment).median().to_dict()
        self.fallback = float(rpm.median())
        return self

    def predict(self, rows):
        rpm = rows.equipment.map(self.rates).fillna(self.fallback)
        return (rpm * rows.distance).to_numpy()


class BoostedTrees:
    """Histogram gradient boosting on continuous inputs and equipment indicators."""

    def _matrix(self, rows):
        x = self.features.prepare(rows)
        eq = self.features.equipment.transform(x[["equipment"]])
        return np.column_stack([x.drop(columns=["pickup", "delivery", "equipment", "lane"]), eq])

    def fit(self, train):
        self.features = LoadInputs().fit(train)
        self.regressor = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=160, max_leaf_nodes=24,
            learning_rate=0.08, early_stopping=False, random_state=42,
        )
        self.regressor.fit(self._matrix(train), log_rpm(train))
        return self

    def predict(self, rows):
        return rows.distance.to_numpy() * np.exp(self.regressor.predict(self._matrix(rows)))
