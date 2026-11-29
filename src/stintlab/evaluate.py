"""Out-of-sample check: does the degradation model actually predict future laps?

For every long stint we fit on the first ``train_frac`` of its clean laps and forecast the
rest. A model that only describes the past is not useful on the pit wall, so it is compared
against two naive baselines a strategist could use without any modelling:

* ``flat_mean``  - future laps equal the training-lap mean
* ``last_3``     - future laps equal the mean of the last three training laps
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def holdout_eval(
    clean: pd.DataFrame,
    y_col: str = "fuel_corrected_s",
    train_frac: float = 0.6,
    min_laps: int = 12,
) -> pd.DataFrame:
    rows = []
    for (drv, stint), s in clean[clean["is_clean"]].groupby(["driver", "stint"]):
        s = s.dropna(subset=[y_col]).sort_values("tyre_life")
        if len(s) < min_laps:
            continue
        cut = round(len(s) * train_frac)
        tr, te = s.iloc[:cut], s.iloc[cut:]
        x_tr = tr["tyre_life"].astype(float).to_numpy()
        x_te = te["tyre_life"].astype(float).to_numpy()
        y_tr, y_te = tr[y_col].to_numpy(), te[y_col].to_numpy()
        slope, intercept, *_ = stats.theilslopes(y_tr, x_tr)
        preds = {
            "degradation_model": intercept + slope * x_te,
            "flat_mean": np.full_like(y_te, y_tr.mean()),
            "last_3": np.full_like(y_te, y_tr[-3:].mean()),
        }
        for model, p in preds.items():
            rows.append(
                {
                    "driver": drv,
                    "stint": int(stint),
                    "compound": s["compound"].iloc[0],
                    "model": model,
                    "n_test": len(te),
                    "mae_s": float(np.mean(np.abs(p - y_te))),
                    "bias_s": float(np.mean(p - y_te)),
                }
            )
    return pd.DataFrame(rows)


def summarize_eval(ev: pd.DataFrame) -> pd.DataFrame:
    """Lap-weighted MAE per model, plus how often each model wins a stint."""
    if ev.empty:
        return pd.DataFrame(columns=["model", "mae_s", "bias_s", "stints_won", "n_stints"])
    w = ev.assign(abs_err=ev["mae_s"] * ev["n_test"], err=ev["bias_s"] * ev["n_test"])
    agg = w.groupby("model").agg(
        abs_err=("abs_err", "sum"), err=("err", "sum"), n=("n_test", "sum")
    )
    best = ev.loc[ev.groupby(["driver", "stint"])["mae_s"].idxmin(), "model"].value_counts()
    out = pd.DataFrame(
        {
            "mae_s": agg["abs_err"] / agg["n"],
            "bias_s": agg["err"] / agg["n"],
            "stints_won": best.reindex(agg.index).fillna(0).astype(int),
            "n_stints": ev.groupby("model").size(),
        }
    )
    return out.sort_values("mae_s").rename_axis("model").reset_index()
