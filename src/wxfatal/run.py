"""Build every dataset, result table and figure: ``python -m wxfatal.run``."""
from __future__ import annotations

import pandas as pd

from . import casecrossover as cc
from . import fatalities, monthly, plots, weather
from .paths import FIGURES, PROCESSED, RESULTS, STUDY_END, STUDY_START

# exposure column -> (units per odds ratio, label)
DAILY_EXPOSURES = {
    "tmax_c": (1, "Daily maximum temperature\n(per 1 °C)"),
    "tmax_3day_c": (1, "3-day mean maximum temperature\n(per 1 °C)"),
    "wbgt_est_c": (1, "Estimated WBGT\n(per 1 °C)"),
    "rain_day": (1, "Rain day\n(vs dry day)"),
}
PRIMARY = "tmax_c"
MONTHLY_EXPOSURES = {"tmax_c": 1, "rain_days": 5}
POWER_ODDS_RATIOS = (1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0)


def load_data():
    """Daily weather and fatal incidents for the study window."""
    start, end = pd.Timestamp(STUDY_START), pd.Timestamp(STUDY_END)
    paths = weather.fetch_gsod(range(start.year, end.year + 1))
    daily = weather.clean_gsod(paths, STUDY_START, STUDY_END)
    # Mean of the day's maximum and the two days before it.
    daily["tmax_3day_c"] = daily["tmax_c"].rolling(3, min_periods=3).mean().round(2)
    incidents = fatalities.load_incidents()
    incidents = incidents[incidents["date"].between(start, end)].reset_index(drop=True)
    return daily, incidents


def groups(incidents: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "Construction": incidents[incidents["industry"] == "Construction"],
        "All industries": incidents,
    }


def casecrossover_results(daily, incidents) -> pd.DataFrame:
    rows = []
    for group, sub in groups(incidents).items():
        for exposure, (per, _) in DAILY_EXPOSURES.items():
            strata = cc.build_strata(sub["date"], daily, exposure)
            rows.append({"group": group, **cc.fit(strata, exposure, per)})
    return pd.DataFrame(rows)


def monthly_table(daily, incidents) -> pd.DataFrame:
    construction = groups(incidents)["Construction"]
    deaths = fatalities.monthly_deaths(construction, STUDY_START, STUDY_END)
    return weather.monthly_from_daily(daily).join(deaths)


def monthly_results(table) -> pd.DataFrame:
    return pd.DataFrame([monthly.fit_poisson(table, e, per) for e, per in MONTHLY_EXPOSURES.items()])


def power_results(daily, incidents, n_sim: int = 500) -> pd.DataFrame:
    frames = []
    for group, sub in groups(incidents).items():
        strata = cc.build_strata(sub["date"], daily, PRIMARY)
        power = cc.simulate_power(strata, PRIMARY, POWER_ODDS_RATIOS, n_sim=n_sim)
        power.insert(0, "group", f"{group} ({strata['case'].sum()} incidents)")
        frames.append(power)
    return pd.concat(frames, ignore_index=True)


def temperature_differences(daily, incidents) -> dict[str, pd.Series]:
    return {
        group: cc.case_minus_referent(cc.build_strata(sub["date"], daily, PRIMARY), PRIMARY)
        for group, sub in groups(incidents).items()
    }


def main():
    for folder in (PROCESSED, FIGURES, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
    daily, incidents = load_data()
    table = monthly_table(daily, incidents)
    cc_results = casecrossover_results(daily, incidents)
    power = power_results(daily, incidents)

    daily.to_csv(PROCESSED / "daily_weather_changi.csv")
    incidents.to_csv(PROCESSED / "fatal_incidents.csv", index=False)
    table.round(2).to_csv(PROCESSED / "monthly_construction.csv")
    cc_results.round(3).to_csv(RESULTS / "casecrossover.csv", index=False)
    monthly_results(table).round(3).to_csv(RESULTS / "monthly_poisson.csv", index=False)
    power.to_csv(RESULTS / "power.csv", index=False)

    labels = {e: label for e, (_, label) in DAILY_EXPOSURES.items()}
    figures = {
        "monthly_overview": plots.monthly_overview(table),
        "case_vs_referent_temperature": plots.case_referent_differences(temperature_differences(daily, incidents)),
        "odds_ratios": plots.forest(cc_results, labels),
        "power": plots.power_curves(power),
    }
    for name, fig in figures.items():
        fig.savefig(FIGURES / f"{name}.png")
    print(cc_results.round(2).to_string(index=False))
    print(monthly_results(table).round(2).to_string(index=False))
    print(power.to_string(index=False))


if __name__ == "__main__":
    main()
