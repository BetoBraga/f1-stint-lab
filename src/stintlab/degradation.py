"""Tyre degradation models.

Two complementary views:

* ``fit_stints`` - one robust line per (driver, stint): fuel-corrected lap time vs tyre age.
  Theil-Sen is used because it tolerates the traffic/mistake laps that survive cleaning and
  gives a slope confidence interval without distributional assumptions.
* ``fit_race_model`` - one pooled linear model for the whole race:

      t_ij = alpha_stint(i) + beta_compound(i) * age_ij + gamma * (track_temp_ij - mean) + e_ij

  The per-stint intercepts absorb car, driver and engine-mode differences, so the compound
  slopes ``beta`` are comparable across the field. Standard errors are cluster-robust by
  stint because laps within one stint are not independent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

MIN_STINT_LAPS = 6
# Cluster-robust errors need several clusters; with fewer stints a compound slope is
# reported but flagged unreliable and left out of headlines and charts.
MIN_STINTS_PER_COMPOUND = 3


@dataclass(frozen=True)
class StintFit:
    driver: str
    team: str
    stint: int
    compound: str
    n_laps: int
    first_lap: int
    last_lap: int
    age_start: int
    age_end: int
    deg_s_per_lap: float
    ci_low: float
    ci_high: float
    base_pace_s: float  # fuel-corrected lap time extrapolated to a new tyre (age 0)
    resid_std_s: float
    r2: float


def fit_stint(stint: pd.DataFrame, y_col: str = "fuel_corrected_s") -> StintFit | None:
    s = stint.dropna(subset=[y_col, "tyre_life"])
    if len(s) < MIN_STINT_LAPS or s["tyre_life"].nunique() < 3:
        return None
    x = s["tyre_life"].astype(float).to_numpy()
    y = s[y_col].to_numpy()
    slope, intercept, lo, hi = stats.theilslopes(y, x, alpha=0.95)
    resid = y - (intercept + slope * x)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0
    return StintFit(
        driver=str(s["driver"].iloc[0]),
        team=str(s["team"].iloc[0]),
        stint=int(s["stint"].iloc[0]),
        compound=str(s["compound"].iloc[0]),
        n_laps=len(s),
        first_lap=int(s["lap"].min()),
        last_lap=int(s["lap"].max()),
        age_start=int(np.min(x)),
        age_end=int(np.max(x)),
        deg_s_per_lap=float(slope),
        ci_low=float(lo),
        ci_high=float(hi),
        base_pace_s=float(intercept),
        resid_std_s=float(np.std(resid, ddof=1)),
        r2=r2,
    )


def fit_stints(clean: pd.DataFrame, y_col: str = "fuel_corrected_s") -> pd.DataFrame:
    fits = []
    for _, stint in clean[clean["is_clean"]].groupby(["driver", "stint"], sort=True):
        f = fit_stint(stint, y_col)
        if f is not None:
            fits.append(asdict(f))
    cols = list(StintFit.__dataclass_fields__)
    return pd.DataFrame(fits, columns=cols)


@dataclass(frozen=True)
class RaceModel:
    compound_deg: pd.DataFrame  # compound, deg_s_per_lap, se, ci_*, n_laps, n_stints, reliable
    temp_coef_s_per_c: float
    temp_coef_se: float
    resid_std_s: float
    n_laps: int
    n_stints: int

    def summary(self) -> dict[str, object]:
        return {
            "compound_deg": self.compound_deg.to_dict("records"),
            "temp_coef_s_per_c": self.temp_coef_s_per_c,
            "temp_coef_se": self.temp_coef_se,
            "resid_std_s": self.resid_std_s,
            "n_laps": self.n_laps,
            "n_stints": self.n_stints,
        }


def fit_race_model(
    clean: pd.DataFrame,
    y_col: str = "fuel_corrected_s",
    min_stint_laps: int = MIN_STINT_LAPS,
    use_temperature: bool = True,
) -> RaceModel:
    d = clean[clean["is_clean"]].dropna(subset=[y_col, "tyre_life"]).copy()
    d["stint_id"] = d["driver"].astype(str) + "#" + d["stint"].astype(str)
    sizes = d.groupby("stint_id")["lap"].transform("size")
    d = d[sizes >= min_stint_laps].reset_index(drop=True)
    if d.empty:
        raise ValueError("no stints long enough to fit the race model")

    stint_ids = pd.Categorical(d["stint_id"])
    compounds = sorted(d["compound"].unique())
    n, k_s = len(d), len(stint_ids.categories)

    blocks = [np.eye(k_s)[stint_ids.codes]]  # stint fixed effects
    age = d["tyre_life"].astype(float).to_numpy()
    for c in compounds:
        blocks.append(((d["compound"] == c).to_numpy() * age)[:, None])
    temp = d["track_temp_c"].astype(float)
    has_temp = use_temperature and temp.notna().all() and temp.std() > 0.1
    if has_temp:
        blocks.append((temp - temp.mean()).to_numpy()[:, None])
    x = np.hstack(blocks)
    y = d[y_col].to_numpy()

    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    cov = _cluster_robust_cov(x, resid, stint_ids.codes)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))

    rows = []
    z = stats.norm.ppf(0.975)
    for i, c in enumerate(compounds):
        j = k_s + i
        mask = d["compound"] == c
        rows.append(
            {
                "compound": c,
                "deg_s_per_lap": float(beta[j]),
                "se": float(se[j]),
                "ci_low": float(beta[j] - z * se[j]),
                "ci_high": float(beta[j] + z * se[j]),
                "n_laps": int(mask.sum()),
                "n_stints": int(d.loc[mask, "stint_id"].nunique()),
                "reliable": bool(d.loc[mask, "stint_id"].nunique() >= MIN_STINTS_PER_COMPOUND),
            }
        )
    temp_coef = float(beta[-1]) if has_temp else float("nan")
    temp_se = float(se[-1]) if has_temp else float("nan")
    dof = max(n - x.shape[1], 1)
    return RaceModel(
        compound_deg=pd.DataFrame(rows),
        temp_coef_s_per_c=temp_coef,
        temp_coef_se=temp_se,
        resid_std_s=float(np.sqrt(np.sum(resid**2) / dof)),
        n_laps=n,
        n_stints=k_s,
    )


def _cluster_robust_cov(x: np.ndarray, resid: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """CR1 sandwich estimator: (X'X)^-1 (sum_g X_g' u_g u_g' X_g) (X'X)^-1 with small-sample fix."""
    n, k = x.shape
    bread = np.linalg.pinv(x.T @ x)
    meat = np.zeros((k, k))
    groups = np.unique(clusters)
    for g in groups:
        idx = clusters == g
        score = x[idx].T @ resid[idx]
        meat += np.outer(score, score)
    g_count = len(groups)
    factor = (g_count / max(g_count - 1, 1)) * ((n - 1) / max(n - k, 1))
    return factor * bread @ meat @ bread
