"""Turn raw timing laps into representative 'green-flag, clean-air-ish' laps.

Every excluded lap keeps a human-readable ``exclude_reason`` so the filtering is auditable
(and testable) instead of being a silent ``dropna``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from stintlab.schema import DRY_COMPOUNDS

GREEN = "1"
MIN_SPREAD_S = 0.05


@dataclass(frozen=True)
class CleaningConfig:
    drop_first_lap: bool = True
    robust_z_threshold: float = 3.5
    max_ratio_to_stint_median: float = 1.07  # the classic 107% rule, applied per stint
    dry_only: bool = True


def _is_green(status: object) -> bool:
    # TrackStatus lists every status seen during the lap, e.g. "1", "12", "2671".
    if status is None or (isinstance(status, float) and np.isnan(status)) or status is pd.NA:
        return True
    return set(str(status)) <= {GREEN}


def _robust_outliers(stint: pd.DataFrame, threshold: float) -> pd.Series:
    """Flag laps far from a robust linear trend (Theil-Sen) within one stint.

    Fitting a trend first matters: on a degrading tyre the last laps are legitimately slower
    than the first ones, and a plain median filter would wrongly discard them.
    """
    flags = pd.Series(False, index=stint.index)
    ok = stint["lap_time_s"].notna()
    if ok.sum() < 5:
        return flags
    x = stint.loc[ok, "tyre_life"].astype(float).to_numpy()
    y = stint.loc[ok, "lap_time_s"].to_numpy()
    if np.ptp(x) == 0:
        resid = y - np.median(y)
    else:
        slope, intercept, *_ = stats.theilslopes(y, x)
        resid = y - (intercept + slope * x)
    # Floor the spread: a perfectly consistent stint would otherwise flag a 0.01 s wobble.
    mad = max(float(stats.median_abs_deviation(resid, scale="normal")), MIN_SPREAD_S)
    z = np.abs(resid - np.median(resid)) / mad
    flags.loc[ok] = z > threshold
    return flags


def clean_laps(laps: pd.DataFrame, config: CleaningConfig | None = None) -> pd.DataFrame:
    """Return a copy of ``laps`` with ``exclude_reason`` (first failing rule) and ``is_clean``."""
    cfg = config or CleaningConfig()
    df = laps.copy()
    reason = pd.Series(pd.NA, index=df.index, dtype="string")

    def mark(mask: pd.Series, why: str) -> None:
        nonlocal reason
        reason = reason.mask(mask.fillna(False).astype(bool) & reason.isna(), why)

    mark(df["lap_time_s"].isna(), "no_lap_time")
    if cfg.drop_first_lap:
        mark(df["lap"] == 1, "first_lap")
    mark(df["pit_in"], "pit_in_lap")
    mark(df["pit_out"], "pit_out_lap")
    mark(~df["track_status"].map(_is_green).astype(bool), "not_green_flag")
    mark(df["deleted"], "deleted")
    if cfg.dry_only:
        mark(~df["compound"].isin(DRY_COMPOUNDS), "not_dry_compound")
        mark(df["rainfall"], "rainfall")
    mark(df["stint"].isna() | df["tyre_life"].isna(), "missing_tyre_info")

    # Pace filters only make sense on laps that survived the rules above.
    candidates = df[reason.isna()]
    for _, stint in candidates.groupby(["driver", "stint"]):
        med = stint["lap_time_s"].median()
        mark(
            stint["lap_time_s"].reindex(df.index) > cfg.max_ratio_to_stint_median * med,
            "slow_vs_stint",
        )
    candidates = df[reason.isna()]
    for _, stint in candidates.groupby(["driver", "stint"]):
        out = _robust_outliers(stint, cfg.robust_z_threshold)
        mark(out.reindex(df.index, fill_value=False), "robust_outlier")

    df["exclude_reason"] = reason
    df["is_clean"] = reason.isna()
    return df


def cleaning_report(cleaned: pd.DataFrame) -> pd.DataFrame:
    """How many laps each rule removed."""
    counts = cleaned["exclude_reason"].fillna("kept").value_counts()
    return counts.rename_axis("reason").reset_index(name="laps")
