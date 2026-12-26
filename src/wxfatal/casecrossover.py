"""Time-stratified case-crossover analysis.

Each fatal incident is compared with itself: the weather on the day it
happened (the case day) against the weather on the other days in the same
calendar month that fall on the same weekday (referent days). Anything that
is constant within a month and weekday (season, COVID-19 restrictions, the
size of the workforce, weekday work patterns) cancels out by design.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.discrete.conditional_models import ConditionalLogit


def referent_days(case_day: pd.Timestamp) -> pd.DatetimeIndex:
    """Other days in the same month and on the same weekday as ``case_day``."""
    month = pd.date_range(case_day.replace(day=1), case_day + pd.offsets.MonthEnd(0), freq="D")
    return month[(month.dayofweek == case_day.dayofweek) & (month != case_day)]


def build_strata(incident_dates, daily: pd.DataFrame, exposure: str) -> pd.DataFrame:
    """Long table with one stratum per incident: the case day plus its referents.

    Days with a missing exposure are dropped; a stratum is kept only if the
    case day and at least one referent day remain.
    """
    rows = []
    for stratum, case_day in enumerate(pd.to_datetime(list(incident_dates))):
        days = [case_day, *referent_days(case_day)]
        values = daily[exposure].reindex(days)
        if pd.isna(values.iloc[0]) or values.iloc[1:].notna().sum() == 0:
            continue
        for day, value in values.dropna().items():
            rows.append((stratum, day, int(day == case_day), value))
    return pd.DataFrame(rows, columns=["stratum", "date", "case", exposure])


def fit(strata: pd.DataFrame, exposure: str, per: float = 1.0) -> dict:
    """Conditional logistic regression: odds ratio per ``per`` units of exposure."""
    model = ConditionalLogit(
        strata["case"], strata[[exposure]] / per, groups=strata["stratum"]
    ).fit(disp=False)
    low, high = model.conf_int().iloc[0]
    return {
        "exposure": exposure,
        "per": per,
        "incidents": int(strata["case"].sum()),
        "odds_ratio": float(np.exp(model.params.iloc[0])),
        "ci_low": float(np.exp(low)),
        "ci_high": float(np.exp(high)),
        "p_value": float(model.pvalues.iloc[0]),
    }


def case_minus_referent(strata: pd.DataFrame, exposure: str) -> pd.Series:
    """Per incident: exposure on the case day minus the mean over its referent days."""
    case = strata[strata["case"] == 1].set_index("stratum")[exposure]
    referent = strata[strata["case"] == 0].groupby("stratum")[exposure].mean()
    return (case - referent).rename("difference")


def simulate_power(
    strata: pd.DataFrame,
    exposure: str,
    odds_ratios,
    per: float = 1.0,
    n_sim: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Chance of detecting a true effect of a given size with these strata.

    Keeps the observed weather in every stratum and redraws which day is the
    case day, with probability proportional to ``odds_ratio ** (exposure / per)``.
    """
    rng = np.random.default_rng(seed)
    groups = [g[exposure].to_numpy() / per for _, g in strata.groupby("stratum")]
    stratum_ids = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    x = np.concatenate(groups)
    out = []
    for odds_ratio in odds_ratios:
        beta = np.log(odds_ratio)
        detected = 0
        for _ in range(n_sim):
            y = np.zeros(len(x))
            start = 0
            for g in groups:
                weights = np.exp(beta * (g - g.mean()))
                y[start + rng.choice(len(g), p=weights / weights.sum())] = 1
                start += len(g)
            result = ConditionalLogit(y, x[:, None], groups=stratum_ids).fit(disp=False)
            detected += result.pvalues[0] < alpha
        out.append({"true_odds_ratio": odds_ratio, "power": detected / n_sim})
    return pd.DataFrame(out)
