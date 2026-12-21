"""Validate the model, train it on all labelled loads and write the predictions.

    python run.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate import data
from freight_rate.model import RateModel


def scores(actual, predicted):
    error = predicted - actual
    return {
        "mae": round(float(error.abs().mean()), 2),
        "mape_pct": round(float((error.abs() / actual).mean() * 100), 2),
        "rmse": round(float(np.sqrt((error**2).mean())), 2),
    }


def lane_baseline(train, test):
    """Median rate per mile of the lane and equipment, or of the equipment for a new lane."""
    lane = ["pickup", "delivery", "equipment"]
    per_mile = (train["posted_rate"] / train["distance"]).rename("lane_rate")
    by_lane = per_mile.groupby([train[c] for c in lane]).median()
    by_equipment = per_mile.groupby(train["equipment"]).median()
    rate = test[lane].join(by_lane, on=lane)["lane_rate"]
    return rate.fillna(test["equipment"].map(by_equipment)) * test["distance"]


def evaluate(loads, market, start, end):
    """Train on the loads before `start` and test on [start, end), as in real use."""
    train = loads[loads["date"] < start]
    test = loads[(loads["date"] >= start) & (loads["date"] < end)]
    fitted = RateModel(market).fit(train)
    good = test[~fitted.check.is_bad(test)]
    return {
        "test": f"{test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}",
        "train_loads": len(train),
        "test_loads": len(good),
        "wrong_test_labels": len(test) - len(good),
        "model": scores(good["posted_rate"], fitted.predict(good)),
        "lane_baseline": scores(good["posted_rate"], lane_baseline(train, good)),
        "model_with_wrong_labels_kept": scores(test["posted_rate"], fitted.predict(test)),
    }


def new_city_check(loads, market):
    """Hide 8 random cities from training, then predict the September-October loads that use them."""
    cities = np.random.default_rng(0).choice(sorted(loads["pickup"].unique()), 8, replace=False)
    uses = loads["pickup"].isin(cities) | loads["delivery"].isin(cities)
    late = loads["date"] >= "2025-09-01"
    fitted = RateModel(market).fit(loads[~late & ~uses])
    test = loads[late & uses]
    test = test[~fitted.check.is_bad(test)]
    return {"loads": len(test), **scores(test["posted_rate"], fitted.predict(test))}


def main():
    labelled = data.clean(data.read("train_test.csv"))
    to_predict = data.clean(data.read("validation.csv"))
    market = data.daily_market(labelled, to_predict)

    results = {
        "holdout": evaluate(labelled, market, "2025-09-01", "2025-11-01"),
        "by_month": [
            evaluate(labelled, market, start, start + pd.offsets.MonthBegin(1))
            for start in pd.date_range("2025-05-01", "2025-10-01", freq="MS")
        ],
        "new_cities": new_city_check(labelled, market),
    }
    results["average_month_mape_pct"] = round(
        float(np.mean([fold["model"]["mape_pct"] for fold in results["by_month"]])), 2
    )

    final = RateModel(market).fit(labelled)
    results["final_model"] = {
        "loads": len(labelled) - final.dropped,
        "dropped_labels": final.dropped,
        "weights": final.weights.round(4).to_dict(),
    }

    rates = final.predict(to_predict).set_axis(to_predict["load_id"])
    predictions = pd.read_csv(data.DATA / "validation_predictions_template.csv")
    predictions["predicted_rate"] = predictions["load_id"].map(rates).round(2)
    predictions.to_csv("validation_predictions.csv", index=False)

    december = data.read("december_chart_inputs.csv")
    december["predicted_rate"] = final.predict(december).round(2)
    december.to_csv(data.DATA / "december_chart_inputs.csv", index=False, date_format="%Y-%m-%d")

    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(results, indent=2))
    for fold in [results["holdout"], *results["by_month"]]:
        print(fold["test"], "model", fold["model"], "lane baseline", fold["lane_baseline"])
    print("average month MAPE", results["average_month_mape_pct"], "| new cities", results["new_cities"])
    print("dropped labels", final.dropped)


if __name__ == "__main__":
    main()
