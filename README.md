# Are workplace deaths in Singapore more likely on hotter or wetter days?

**No link can be shown with the available data.** Across 93 fatal workplace incidents between January 2021 and June 2023 (33 in construction), the weather on the day of the incident was no hotter or wetter than on comparable days in the same month. The sample is small: a large effect is unlikely, but a modest one cannot be ruled out.

![Odds ratios for a fatal incident by weather measure](reports/figures/odds_ratios.png)

Every confidence interval includes 1 (no effect). The full walk-through is in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Background

Heat stress is a recognised hazard for outdoor workers, and Singapore is getting hotter. This project asks whether that shows up in the record of workplace deaths.

It began in 2024 as a General Assembly Data Science Immersive project that correlated monthly weather with monthly construction deaths. This version replaces that analysis. The original notebook and slides are kept in [`archive/`](archive/).

## Findings

| Question | Result |
|---|---|
| Were construction incident days hotter than comparable days? | No. Odds ratio 0.82 per 1 °C of daily maximum (95% CI 0.61 to 1.12) |
| Same question, all industries | No. Odds ratio 0.95 per 1 °C (95% CI 0.80 to 1.12) |
| Were incidents more likely on rain days? | No. Construction 1.04 (0.43 to 2.49); all industries 1.25 (0.76 to 2.07) |
| Did hotter months have more construction deaths? | Possibly. Rate ratio 1.43 per 1 °C (95% CI 0.93 to 2.21), not statistically significant |
| How big an effect could have been detected? | About 1.3 per 1 °C for all industries, and about 1.8 for construction alone, at 80% power |

The monthly pattern does not survive the day-level comparison, which points to differences between months (seasons, COVID-19 restrictions, the Heightened Safety Period) and not to the weather on the day.

## Method

**Main analysis: time-stratified case-crossover.** Each incident is compared with itself. The weather on the incident day is compared with the weather on the other days in the same calendar month that fall on the same weekday. Anything constant within that month and weekday cancels out by design, including season, pandemic restrictions and the size of the workforce. Odds ratios come from conditional logistic regression.

**Secondary analysis: monthly Poisson regression** of construction deaths on monthly weather, with zero-death months included.

**Power simulation.** The observed weather is kept, a true effect of known size is planted, and the share of simulations in which the model detects it is recorded.

### What was wrong with the original analysis

- Months with no deaths were dropped by a merge, so correlations used only the 22 months that had a death. Restoring the 8 zero months moves the temperature correlation from 0.08 to 0.36.
- No uncertainty was reported. None of the correlations was distinguishable from chance.
- Monthly averages were compared although the date of every death was known.
- Nothing accounted for the pandemic, construction activity or the Heightened Safety Period.

## Data

| File | Source | Contents |
|---|---|---|
| `data/raw/mom_workplace_fatalities_2021_2023H1.csv` | Ministry of Manpower, list of workplace fatalities (transcribed by hand) | One row per fatal incident: date, deaths, industry |
| `data/raw/gsod_changi_*.csv` | [NOAA Global Surface Summary of the Day](https://registry.opendata.aws/noaa-gsod/), station 48698099999 (Changi) | Daily temperature, dew point, rainfall |
| `data/reference/mss_monthly_*.csv` | Meteorological Service Singapore via [data.gov.sg](https://data.gov.sg) | Official monthly figures, used only to cross-check GSOD |
| `data/processed/` | Built by the pipeline | Cleaned daily weather, incidents and the monthly table |

Daily weather variables (`data/processed/daily_weather_changi.csv`):

| Column | Unit | Description |
|---|---|---|
| `tmax_c`, `tmean_c`, `tmin_c` | °C | Daily maximum, mean and minimum air temperature |
| `dewpoint_c` | °C | Daily mean dew point |
| `rain_mm` | mm | Daily rainfall |
| `rain_day` | 0 or 1 | 1 if rainfall was at least 0.2 mm |
| `wbgt_est_c` | °C | Approximate wet-bulb globe temperature from `tmax_c` and `dewpoint_c`; ignores sun and wind |
| `tmax_3day_c` | °C | Mean of `tmax_c` over the day and the two days before |

The fatalities file reconciles with MOM's [WSH National Statistics](https://www.mom.gov.sg/workplace-safety-and-health/wsh-reports-and-statistics) reports for the two full years it covers: 37 deaths in 2021 and 46 in 2022, of which 13 and 14 were in construction.

MOM no longer publishes the incident-level list at its original address, so the file cannot currently be extended or re-checked row by row from that source.

## Limitations

- **Few events.** 34 construction deaths in 30 months. Effects of the size reported in the wider literature (around 1% more injuries per 1 °C) are far too small to see here.
- **Deaths only.** Injuries and near-misses are much more numerous and more plausibly heat-related, but are not in this data.
- **No cause of death.** Falls and struck-by incidents dominate construction fatalities. The MOM incident descriptions were not transcribed, and the list is no longer online.
- **One station, daily values.** Changi stands in for the whole island, and the hour of the incident is unknown.
- **Estimated heat stress.** WBGT is approximated; measured WBGT was not published for this period.
- **Rainfall amounts from GSOD are unreliable** in a few months, so rain is analysed only as rain day versus dry day.

## Reproduce

```bash
pip install -e ".[dev]"
```

```bash
python -m wxfatal.run
```

```bash
pytest
```

`python -m wxfatal.run` rebuilds `data/processed/`, `reports/results/` and `reports/figures/`. Weather files already in `data/raw/` are reused; missing years are downloaded from NOAA.

## Layout

```
src/wxfatal/     data loading, models, plots, pipeline entry point
notebooks/       analysis.ipynb, the narrated analysis
reports/         figures and result tables
data/            raw, reference and processed data
tests/           unit tests for the data handling and the model
archive/         the original 2024 notebook and slides
```
