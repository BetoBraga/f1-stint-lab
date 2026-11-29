"""Lap-vs-lap telemetry comparison on a common distance grid.

Telemetry samples arrive at irregular timestamps (~4-5 Hz car data), so two laps never share
sample points. Both laps are re-sampled onto the same distance grid; the time delta at every
metre then tells where one driver gains or loses against the other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def resample_by_distance(tel: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    t = tel.sort_values("distance_m").drop_duplicates("distance_m")
    d = t["distance_m"].to_numpy()
    out = {"distance_m": grid}
    for col in ("time_s", "speed_kph", "throttle_pct", "rpm", "gear"):
        if col in t:
            out[col] = np.interp(grid, d, t[col].astype(float).to_numpy())
    if "brake" in t:
        out["brake"] = np.interp(grid, d, t["brake"].astype(float).to_numpy()) > 0.5
    return pd.DataFrame(out)


@dataclass(frozen=True)
class LapComparison:
    trace: pd.DataFrame  # distance_m, speed_a, speed_b, delta_s (positive => B slower)
    minisectors: pd.DataFrame  # sector, start_m, end_m, faster, gain_s
    lap_delta_s: float


def compare_laps(
    tel_a: pd.DataFrame, tel_b: pd.DataFrame, step_m: float = 5.0, n_minisectors: int = 25
) -> LapComparison:
    end = min(tel_a["distance_m"].max(), tel_b["distance_m"].max())
    grid = np.arange(0.0, end, step_m)
    a = resample_by_distance(tel_a, grid)
    b = resample_by_distance(tel_b, grid)
    ta = a["time_s"] - a["time_s"].iloc[0]
    tb = b["time_s"] - b["time_s"].iloc[0]
    trace = pd.DataFrame(
        {
            "distance_m": grid,
            "speed_a": a["speed_kph"],
            "speed_b": b["speed_kph"],
            "throttle_a": a.get("throttle_pct"),
            "throttle_b": b.get("throttle_pct"),
            "delta_s": tb - ta,
        }
    )
    edges = np.linspace(0, len(grid) - 1, n_minisectors + 1).astype(int)
    rows = []
    for i in range(n_minisectors):
        lo, hi = edges[i], edges[i + 1]
        gain = float(trace["delta_s"].iloc[hi] - trace["delta_s"].iloc[lo])
        rows.append(
            {
                "sector": i + 1,
                "start_m": float(grid[lo]),
                "end_m": float(grid[hi]),
                "faster": "A" if gain > 0 else "B",
                "gain_s": abs(gain),
            }
        )
    return LapComparison(trace, pd.DataFrame(rows), float(trace["delta_s"].iloc[-1]))
