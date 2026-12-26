"""Static figures for the report."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
HSP_START, HSP_END = pd.Timestamp("2022-09-01"), pd.Timestamp("2023-05-31")

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def monthly_overview(table: pd.DataFrame):
    """Construction deaths and mean daily maximum temperature by month."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1], "hspace": 0.3}
    )
    mid = table.index + pd.Timedelta(days=14)
    top.bar(mid, table["deaths"], width=22, color=BLUE)
    zero_months = int((table["deaths"] == 0).sum())
    top.set_title(
        f"Construction workplace deaths per month ({int(table['deaths'].sum())} deaths in "
        f"{len(table)} months; {zero_months} months had none)"
    )
    top.set_yticks(range(0, int(table["deaths"].max()) + 1))
    top.grid(axis="x", visible=False)
    bottom.plot(mid, table["tmax_c"], color=ORANGE, linewidth=2, marker="o", markersize=4)
    bottom.set_title("Mean daily maximum temperature at Changi (°C)")
    bottom.grid(axis="x", visible=False)
    for ax in (top, bottom):
        ax.axvspan(HSP_START, HSP_END, color="#000000", alpha=0.05, linewidth=0)
    top.text(
        HSP_START + (HSP_END - HSP_START) / 2, top.get_ylim()[1] * 0.97, "Heightened Safety Period",
        ha="center", va="top", color=MUTED, fontsize=9,
    )
    bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    return fig


def case_referent_differences(differences: dict[str, pd.Series], unit: str = "°C"):
    """One dot per incident: case-day value minus the mean of its referent days."""
    fig, ax = plt.subplots(figsize=(9, 1.3 + 1.1 * len(differences)))
    rng = np.random.default_rng(1)
    for row, ((label, diff), colour) in enumerate(zip(differences.items(), (BLUE, ORANGE))):
        jitter = rng.uniform(-0.22, 0.22, len(diff))
        ax.scatter(diff, row + jitter, s=42, color=colour, alpha=0.75, edgecolor="white", linewidth=1)
        mean = diff.mean()
        half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
        ax.errorbar(mean, row - 0.4, xerr=half, color=TEXT, marker="D", markersize=6, capsize=3, linewidth=1.5)
        ax.text(
            mean + half + 0.15, row - 0.4, f"mean {mean:+.2f} {unit} (95% CI {mean - half:+.2f} to {mean + half:+.2f})",
            va="center", fontsize=9, color=TEXT,
        )
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(differences)))
    ax.set_yticklabels([f"{k}\n(n = {len(v)})" for k, v in differences.items()], color=TEXT)
    ax.set_ylim(len(differences) - 0.5, -0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Maximum temperature on the incident day minus its comparison days ({unit})")
    ax.set_title("Fatal incidents did not fall on unusually hot days")
    return fig


def forest(results: pd.DataFrame, labels: dict[str, str]):
    """Odds ratios with 95% confidence intervals, by exposure and group."""
    exposures = list(labels)
    groups = list(results["group"].unique())
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(exposures)))
    offsets = np.linspace(-0.16, 0.16, len(groups))
    for offset, group, colour in zip(offsets, groups, (BLUE, ORANGE)):
        sub = results[results["group"] == group].set_index("exposure").loc[exposures]
        y = np.arange(len(exposures)) + offset
        ax.errorbar(
            sub["odds_ratio"], y,
            xerr=[sub["odds_ratio"] - sub["ci_low"], sub["ci_high"] - sub["odds_ratio"]],
            fmt="o", color=colour, markersize=7, linewidth=2, capsize=0, label=group,
        )
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ticks = [0.5, 0.67, 1, 1.5, 2, 2.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(exposures)))
    ax.set_yticklabels([labels[e] for e in exposures], color=TEXT)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Odds ratio for a fatal incident (95% CI, log scale).  Right of 1 = more likely")
    ax.set_title("Same-day weather and the odds of a fatal incident")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return fig


def power_curves(power: pd.DataFrame):
    """Chance of detecting a true effect, by effect size and group."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    series = zip(power.groupby("group", sort=False), (BLUE, ORANGE), (-7, 7))
    for (group, sub), colour, dy in series:
        ax.plot(sub["true_odds_ratio"], sub["power"] * 100, color=colour, linewidth=2, marker="o", markersize=5, clip_on=False)
        last = sub.iloc[-1]
        ax.annotate(
            group, (last["true_odds_ratio"], last["power"] * 100), xytext=(8, dy),
            textcoords="offset points", va="center", color=TEXT, annotation_clip=False,
        )
    ax.axhline(80, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(power["true_odds_ratio"].min(), 82, "80% power, the usual target", color=MUTED, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlim(power["true_odds_ratio"].min() - 0.03, power["true_odds_ratio"].max() + 0.03)
    ax.set_xlabel("True odds ratio per 1 °C hotter daily maximum")
    ax.set_ylabel("Chance of detecting it (%)")
    ax.set_title("How big an effect could this data have detected?")
    return fig
