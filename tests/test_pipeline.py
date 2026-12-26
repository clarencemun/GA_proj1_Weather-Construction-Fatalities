import numpy as np
import pandas as pd
import pytest

from wxfatal import casecrossover as cc
from wxfatal import fatalities, weather


def test_referent_days_share_month_and_weekday():
    case = pd.Timestamp("2022-06-15")  # a Wednesday
    referents = cc.referent_days(case)
    assert list(referents.day) == [1, 8, 22, 29]
    assert set(referents.dayofweek) == {case.dayofweek}
    assert case not in referents


def test_build_strata_drops_incidents_without_case_day_weather():
    days = pd.date_range("2022-06-01", "2022-06-30")
    daily = pd.DataFrame({"tmax_c": 30.0}, index=days)
    daily.loc["2022-06-15", "tmax_c"] = np.nan
    strata = cc.build_strata(["2022-06-15", "2022-06-16"], daily, "tmax_c")
    assert strata["stratum"].nunique() == 1
    assert strata["case"].sum() == 1
    assert len(strata) == 5  # 16 June plus four other Thursdays


def test_fit_recovers_a_strong_simulated_effect():
    rng = np.random.default_rng(0)
    days = pd.date_range("2015-01-01", "2022-12-31")
    daily = pd.DataFrame({"tmax_c": rng.normal(31, 1.5, len(days))}, index=days)
    # One case day per month, drawn with a true odds ratio of 2 per degree.
    cases = []
    for _, month in daily.groupby(daily.index.to_period("M")):
        weights = 2.0 ** (month["tmax_c"] - month["tmax_c"].mean())
        cases.append(rng.choice(month.index, p=weights / weights.sum()))
    result = cc.fit(cc.build_strata(cases, daily, "tmax_c"), "tmax_c")
    assert result["ci_low"] < 2 < result["ci_high"]
    assert result["p_value"] < 0.001


def test_monthly_deaths_keeps_zero_months():
    incidents = pd.DataFrame(
        {"date": pd.to_datetime(["2021-02-03", "2021-02-20", "2021-04-01"]), "fatalities": [1, 2, 1]}
    )
    deaths = fatalities.monthly_deaths(incidents, "2021-01-01", "2021-04-30")
    assert deaths.tolist() == [0, 3, 0, 1]


def test_gsod_cleaning_converts_units_and_flags_missing(tmp_path):
    raw = pd.DataFrame(
        {
            "DATE": ["2021-01-01", "2021-01-03"],
            "TEMP": [86.0, 9999.9],
            "MAX": [95.0, 9999.9],
            "MIN": [77.0, 9999.9],
            "DEWP": [75.2, 9999.9],
            "PRCP": [1.0, 99.99],
        }
    )
    path = tmp_path / "gsod.csv"
    raw.to_csv(path, index=False)
    daily = weather.clean_gsod([path], "2021-01-01", "2021-01-03")
    assert daily.loc["2021-01-01", "tmax_c"] == pytest.approx(35.0)
    assert daily.loc["2021-01-01", "rain_mm"] == pytest.approx(25.4)
    assert daily.loc["2021-01-01", "rain_day"] == 1
    assert daily.loc["2021-01-02"].isna().all()  # day absent from the file
    assert daily.loc["2021-01-03"].isna().all()  # sentinel values
