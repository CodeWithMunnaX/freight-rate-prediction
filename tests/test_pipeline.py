import numpy as np
import pandas as pd
import pytest

from freight_rate import data
from freight_rate.model import LabelCheck, RateModel

CITIES = pd.DataFrame({"lat": np.linspace(30, 45, 8), "lon": np.linspace(-120, -70, 8)}, index=list("ABCDEFGH"))


@pytest.fixture
def loads():
    rng = np.random.default_rng(0)
    n = 3000
    pickup, delivery = rng.choice(CITIES.index, n), rng.choice(CITIES.index, n)
    frame = pd.DataFrame(
        {
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": CITIES["lat"][pickup].to_numpy(),
            "pickup_lon": CITIES["lon"][pickup].to_numpy(),
            "delivery_lat": CITIES["lat"][delivery].to_numpy(),
            "delivery_lon": CITIES["lon"][delivery].to_numpy(),
            "distance": rng.uniform(100, 3000, n),
            "equipment": rng.choice(["Dry Van", "Flatbed", "Reefer"], n),
            "weight": rng.uniform(10_000, 45_000, n),
            "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D"),
        }
    )
    frame["market_index"] = 1 + 0.2 * np.sin(frame["date"].dt.dayofyear / 5)
    frame["quote_signal"] = rng.normal(2, 0.2, n)
    frame["posted_rate"] = 2 * frame["distance"] * frame["market_index"] ** 0.2
    return frame


def test_negative_weight_is_a_typo_and_missing_weight_stays_missing():
    weight = data.clean(pd.DataFrame({"weight": [-20_000.0, np.nan]}))["weight"]
    assert weight[0] == 20_000 and np.isnan(weight[1])


def test_wrong_labels_are_found_even_on_short_loads(loads):
    shortest = loads["distance"].idxmin()
    loads.loc[[shortest, 20], "posted_rate"] *= [4, 0.25]
    bad = LabelCheck().fit(loads).is_bad(loads)
    assert set(loads.index[bad]) == {shortest, 20}


def test_learns_a_simple_market(loads):
    fitted = RateModel(data.daily_market(loads)).fit(loads)
    assert np.allclose(fitted.predict(loads), loads["posted_rate"], rtol=0.01)


def test_quote_signal_is_never_used(loads):
    fitted = RateModel(data.daily_market(loads)).fit(loads)
    changed = loads.assign(quote_signal=99.0)
    assert fitted.predict(changed).equals(fitted.predict(loads))


def test_new_city_uses_its_neighbours(loads):
    fitted = RateModel(data.daily_market(loads)).fit(loads)
    fitted.city_effect[:] = [0, 0, 0, 1, 1, 1, 1, 1]
    new = loads.head(1).assign(pickup="Newtown", pickup_lat=45.0, pickup_lon=-70.0)
    known = new.assign(pickup="H")
    assert np.isclose(fitted.predict(new).iloc[0], fitted.predict(known).iloc[0])


def test_unknown_equipment_or_date_is_an_error(loads):
    fitted = RateModel(data.daily_market(loads)).fit(loads)
    with pytest.raises(ValueError, match="equipment"):
        fitted.predict(loads.assign(equipment="Boat"))
    with pytest.raises(ValueError, match="market"):
        fitted.predict(loads.assign(date=pd.Timestamp("2030-01-01")))
