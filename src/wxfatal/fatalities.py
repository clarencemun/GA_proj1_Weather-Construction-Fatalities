"""Workplace fatal incidents transcribed from the Ministry of Manpower's published list."""
from __future__ import annotations

import pandas as pd

from .paths import FATALITIES_CSV


def load_incidents(path=FATALITIES_CSV) -> pd.DataFrame:
    """One row per fatal incident: date, number of deaths, industry."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%y")
    df["industry"] = df["industry"].str.strip()
    return df.sort_values("date").reset_index(drop=True)[["date", "fatalities", "industry"]]


def monthly_deaths(incidents: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Deaths per calendar month, with zero-death months kept as zeros."""
    months = pd.date_range(start, end, freq="MS", name="month")
    counts = incidents.set_index("date")["fatalities"].resample("MS").sum()
    return counts.reindex(months, fill_value=0).rename("deaths")
