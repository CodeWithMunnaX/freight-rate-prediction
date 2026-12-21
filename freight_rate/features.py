"""Model inputs.

quote_signal is left out on purpose: it leaks the answer. In January, February,
March, June and September it is the rate per mile itself (within about 1%), in
April, May, July and October it moves the opposite way, and in August, November
and December it carries no information. A model that uses it looks excellent on
most months and fails on the ones we have to predict.
"""

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
QUARTER_END_DAYS = 30
DISTANCE_KNOTS = np.log([200, 350, 500, 750, 1000, 1400, 2000, 2700])


def build(loads, market, typical_weight):
    unknown = set(loads["equipment"]) - set(EQUIPMENT)
    if unknown:
        raise ValueError(f"Unknown equipment: {sorted(unknown)}")
    index = loads["date"].map(market)
    if index.isna().any():
        raise ValueError("No market index for some dates")

    log_distance = np.log(loads["distance"])
    weight = loads["weight"].fillna(typical_weight) / 10_000
    days_left = (loads["date"] + pd.offsets.QuarterEnd(0) - loads["date"]).dt.days
    X = {
        "log_distance": log_distance,
        "weight": weight,
        "weight_squared": weight**2,
        "log_market": np.log(index),
        "years": (loads["date"] - pd.Timestamp("2025-01-01")).dt.days / 365,
        # Rises from 0 to 1 over the last 30 days of each quarter.
        "quarter_end": (1 - days_left / QUARTER_END_DAYS).clip(lower=0),
    }
    for i, knot in enumerate(DISTANCE_KNOTS):  # Rate per mile bends with distance.
        X[f"distance_bend_{i}"] = (log_distance - knot).clip(lower=0)
    for name in EQUIPMENT:
        X[name] = (loads["equipment"] == name).astype(float)
        if name != EQUIPMENT[0]:
            X[f"{name} x weight"] = X[name] * weight
            X[f"{name} x distance"] = X[name] * log_distance
    return pd.DataFrame(X, index=loads.index)
