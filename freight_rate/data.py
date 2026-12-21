"""Loading and cleaning the load data."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def read(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean(loads):
    """Negative weights look normal apart from the sign, so the sign is treated as a typo."""
    return loads.assign(weight=loads["weight"].abs())


def daily_market(*frames):
    """The average market_index of each day, over every load we have.

    The index moves by day; the differences between loads on one day are small.
    The average also covers loads with no index and the December chart, which
    has none. No rates are used, so the validation loads can be included.
    """
    return pd.concat(frames).groupby("date")["market_index"].mean()
