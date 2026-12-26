"""Monthly Poisson regression: the corrected version of the original analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_poisson(table: pd.DataFrame, exposure: str, per: float = 1.0) -> dict:
    """Rate ratio for monthly deaths per ``per`` units of a monthly weather measure."""
    x = sm.add_constant((table[[exposure]] - table[exposure].mean()) / per)
    model = sm.GLM(
        table["deaths"],
        x,
        family=sm.families.Poisson(),
        offset=np.log(table["days_in_month"]),
    ).fit()
    low, high = model.conf_int().loc[exposure]
    return {
        "exposure": exposure,
        "per": per,
        "months": len(table),
        "deaths": int(table["deaths"].sum()),
        "rate_ratio": float(np.exp(model.params[exposure])),
        "ci_low": float(np.exp(low)),
        "ci_high": float(np.exp(high)),
        "p_value": float(model.pvalues[exposure]),
        "dispersion": float(model.pearson_chi2 / model.df_resid),
    }
