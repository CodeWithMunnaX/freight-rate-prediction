"""Ridge regression on log(rate per mile), with an effect for each city."""

import numpy as np
import pandas as pd

from . import features

# Wrong labels are 2-5x too high or too low. Nothing lies between them and the
# normal rates, so the exact limit does not matter.
BAD_LABEL = np.log(1.8)
NEIGHBOURS = 5


class LabelCheck:
    """Flags rates per mile that are far from what loads of similar distance pay."""

    def fit(self, loads):
        rate = np.log(loads["posted_rate"] / loads["distance"])
        self.edges = np.quantile(loads["distance"], np.linspace(0, 1, 41))[1:-1]
        self.typical = rate.groupby(np.digitize(loads["distance"], self.edges)).median()
        return self

    def is_bad(self, loads):
        rate = np.log(loads["posted_rate"] / loads["distance"])
        typical = self.typical.loc[np.digitize(loads["distance"], self.edges)].to_numpy()
        return (rate - typical).abs() > BAD_LABEL


class RateModel:
    def __init__(self, market, ridge=0.01):
        self.market, self.ridge = market, ridge

    def fit(self, loads):
        self.check = LabelCheck().fit(loads)
        bad = self.check.is_bad(loads)
        self.dropped = int(bad.sum())
        loads = loads[~bad]

        self.typical_weight = loads["weight"].median()
        self.places = loads.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
        X = features.build(loads, self.market, self.typical_weight)
        A = np.column_stack([X, self._cities(loads)])
        y = np.log(loads["posted_rate"] / loads["distance"])
        weights = np.linalg.solve(A.T @ A + self.ridge * np.eye(A.shape[1]), A.T @ y)
        self.weights = pd.Series(weights[: X.shape[1]], index=X.columns)
        self.city_effect = pd.Series(weights[X.shape[1] :], index=self.places.index)
        return self

    def predict(self, loads):
        X = features.build(loads, self.market, self.typical_weight)
        log_rate = X @ self.weights
        for side in ("pickup", "delivery"):
            log_rate += self._effect(loads, side)
        return np.exp(log_rate) * loads["distance"]

    def _cities(self, loads):
        """One column per city: 1 if the load starts or ends there.

        Fitted separately, pickup and delivery effects came out the same
        (correlation 0.99), so each city gets one effect for both.
        """
        return sum(
            (loads[side].to_numpy()[:, None] == self.places.index.to_numpy()).astype(float)
            for side in ("pickup", "delivery")
        )

    def _effect(self, loads, side):
        """The city's effect. A city never seen in training gets its nearest neighbours' average."""
        effect = loads[side].map(self.city_effect)
        for city in loads.loc[effect.isna(), side].unique():
            here = loads[side] == city
            row = loads[here].iloc[0]
            north = self.places["pickup_lat"] - row[f"{side}_lat"]
            east = (self.places["pickup_lon"] - row[f"{side}_lon"]) * np.cos(np.radians(row[f"{side}_lat"]))
            nearest = np.hypot(north, east).nsmallest(NEIGHBOURS).index
            effect[here] = self.city_effect[nearest].mean()
        return effect
