"""Detect the 'tyre cliff': the point where degradation suddenly accelerates.

For each long stint we compare two models of fuel-corrected lap time vs tyre age:

    linear:  t = a + b * age
    hinge:   t = a + b * age + c * max(0, age - k)     (continuous, breakpoint k)

The breakpoint k is found by grid search. A cliff is reported only when the hinge model wins
clearly on BIC *and* the slope increase ``c`` is practically meaningful, so normal noise
does not produce false alarms.

A slope change is not always a cliff. When lap times *improve* before the breakpoint the
tyre was still coming up to temperature (common on the hard compound), so that shape is
labelled ``warm_up`` rather than ``cliff``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CliffResult:
    driver: str
    stint: int
    compound: str
    pattern: str  # "linear" | "cliff" | "warm_up"
    has_cliff: bool
    cliff_age: int | None
    slope_before: float
    slope_after: float | None
    delta_bic: float


def _sse(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    return float(r @ r), beta


def _bic(sse: float, n: int, k: int) -> float:
    return n * np.log(max(sse, 1e-12) / n) + k * np.log(n)


WARM_UP_SLOPE = -0.02  # s/lap; faster-and-faster laps before the break => warm-up phase


def detect_cliff(
    age: np.ndarray,
    t: np.ndarray,
    min_segment: int = 4,
    min_bic_gain: float = 6.0,
    min_slope_increase: float = 0.08,
) -> tuple[bool, int | None, float, float | None, float]:
    age = np.asarray(age, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(age)
    ones = np.ones(n)
    sse_lin, beta_lin = _sse(np.column_stack([ones, age]), t)
    bic_lin = _bic(sse_lin, n, 2)

    best: tuple[float, float, np.ndarray] | None = None
    uniq = np.unique(age)
    for k in uniq[min_segment - 1 : len(uniq) - min_segment]:
        hinge = np.maximum(0.0, age - k)
        sse_h, beta_h = _sse(np.column_stack([ones, age, hinge]), t)
        if best is None or sse_h < best[0]:
            best = (sse_h, float(k), beta_h)
    if best is None:
        return False, None, float(beta_lin[1]), None, 0.0

    sse_h, k, beta_h = best
    # +1 parameter for the slope change, +1 for the searched breakpoint
    gain = bic_lin - _bic(sse_h, n, 4)
    has = bool(gain >= min_bic_gain and beta_h[2] >= min_slope_increase)
    if not has:
        return False, None, float(beta_lin[1]), None, float(gain)
    return True, int(k), float(beta_h[1]), float(beta_h[1] + beta_h[2]), float(gain)


def find_cliffs(
    clean: pd.DataFrame, y_col: str = "fuel_corrected_s", min_laps: int = 12
) -> pd.DataFrame:
    rows = []
    for (drv, stint), s in clean[clean["is_clean"]].groupby(["driver", "stint"]):
        s = s.dropna(subset=[y_col, "tyre_life"])
        if len(s) < min_laps:
            continue
        has, k, b0, b1, gain = detect_cliff(s["tyre_life"].to_numpy(), s[y_col].to_numpy())
        pattern = "linear" if not has else ("warm_up" if b0 < WARM_UP_SLOPE else "cliff")
        rows.append(
            asdict(
                CliffResult(
                    str(drv),
                    int(stint),
                    str(s["compound"].iloc[0]),
                    pattern,
                    pattern == "cliff",
                    k,
                    b0,
                    b1,
                    gain,
                )
            )
        )
    return pd.DataFrame(rows, columns=list(CliffResult.__dataclass_fields__))
