"""Daily weather at Changi from NOAA's Global Surface Summary of the Day (GSOD)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import RAW, REFERENCE

GSOD_URL = "https://noaa-gsod-pds.s3.amazonaws.com/{year}/{station}.csv"
CHANGI_STATION = "48698099999"
RAIN_DAY_MM = 0.2  # Meteorological Service Singapore's definition of a rain day


def fetch_gsod(years, raw_dir: Path = RAW, station: str = CHANGI_STATION) -> list[Path]:
    """Download one GSOD file per year, skipping years already on disk."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in years:
        path = raw_dir / f"gsod_changi_{year}.csv"
        if not path.exists():
            urllib.request.urlretrieve(GSOD_URL.format(year=year, station=station), path)
        paths.append(path)
    return paths


def vapour_pressure_hpa(dewpoint_c):
    """Actual vapour pressure from dew point (Magnus formula)."""
    return 6.112 * np.exp(17.62 * dewpoint_c / (243.12 + dewpoint_c))


def estimated_wbgt_c(temp_c, dewpoint_c):
    """Approximate shade WBGT (Australian Bureau of Meteorology formula).

    Uses only temperature and humidity, so it ignores sun and wind. It is a
    rough stand-in for measured WBGT, not a replacement for it.
    """
    return 0.567 * temp_c + 0.393 * vapour_pressure_hpa(dewpoint_c) + 3.94


def clean_gsod(paths, start: str, end: str) -> pd.DataFrame:
    """Combine GSOD files into one row per calendar day in metric units.

    Days absent from GSOD are kept as rows of NaN so gaps stay visible.
    """
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw["date"] = pd.to_datetime(raw["DATE"])
    raw = raw.set_index("date").sort_index()

    def fahrenheit(col):
        values = pd.to_numeric(raw[col], errors="coerce")
        return (values.where(values < 9999) - 32) / 1.8

    out = pd.DataFrame(index=raw.index)
    out["tmean_c"] = fahrenheit("TEMP")
    out["tmax_c"] = fahrenheit("MAX")
    out["tmin_c"] = fahrenheit("MIN")
    out["dewpoint_c"] = fahrenheit("DEWP")
    prcp = pd.to_numeric(raw["PRCP"], errors="coerce")
    out["rain_mm"] = prcp.where(prcp < 99) * 25.4
    out["rain_day"] = (out["rain_mm"] >= RAIN_DAY_MM).astype(float).where(out["rain_mm"].notna())
    out["wbgt_est_c"] = estimated_wbgt_c(out["tmax_c"], out["dewpoint_c"])

    full = pd.date_range(start, end, freq="D", name="date")
    return out.reindex(full).round(2)


def load_mss_monthly(reference_dir: Path = REFERENCE) -> pd.DataFrame:
    """Official monthly figures from data.gov.sg, used only to cross-check GSOD."""
    files = {
        "rain_mm": "mss_monthly_rainfall_total.csv",
        "rain_days": "mss_monthly_rainfall_number_of_rain_days.csv",
        "tmean_c": "mss_monthly_surface_air_temperature_mean.csv",
    }
    frames = []
    for name, filename in files.items():
        df = pd.read_csv(reference_dir / filename)
        df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
        frames.append(df.set_index("month").iloc[:, 0].rename(name))
    return pd.concat(frames, axis=1)


def monthly_from_daily(daily: pd.DataFrame) -> pd.DataFrame:
    grouped = daily.resample("MS")
    return pd.DataFrame(
        {
            "tmax_c": grouped["tmax_c"].mean(),
            "tmean_c": grouped["tmean_c"].mean(),
            "wbgt_est_c": grouped["wbgt_est_c"].mean(),
            "rain_mm": grouped["rain_mm"].sum(min_count=1),
            "rain_days": grouped["rain_day"].sum(min_count=1),
            "days_observed": grouped["tmax_c"].count(),
            "days_in_month": grouped["tmax_c"].size(),
        }
    ).rename_axis("month")
