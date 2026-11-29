"""Fuel-mass correction.

A car gets lighter (and faster) as it burns fuel, which hides tyre degradation: raw lap
times can stay flat while the tyre is actually losing grip. We remove the fuel effect with
the standard first-order model used in public strategy analysis:

    penalty(lap) = sensitivity_s_per_kg * fuel_remaining_kg(lap)
    fuel_remaining_kg(lap) = start_fuel_kg * (1 - (lap - 1) / race_laps)

Within a single stint fuel burn and tyre age move in lock-step, so the fuel effect can't be
estimated from the data itself without strong extra assumptions; it is therefore an explicit,
documented parameter (and the sensitivity analysis in the README shows how much it matters).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FuelModel:
    start_fuel_kg: float = 100.0  # 2022+ cap is 110 kg; cars rarely start brim-full
    sensitivity_s_per_kg: float = 0.03

    def penalty_s(self, lap: pd.Series, race_laps: int) -> pd.Series:
        remaining = self.start_fuel_kg * (1 - (lap.astype(float) - 1) / race_laps)
        return self.sensitivity_s_per_kg * remaining.clip(lower=0)

    def seconds_per_lap(self, race_laps: int) -> float:
        return self.sensitivity_s_per_kg * self.start_fuel_kg / race_laps


def add_fuel_corrected(laps: pd.DataFrame, fuel: FuelModel | None = None) -> pd.DataFrame:
    """Add ``fuel_corrected_s``: the lap time the car would do with an empty tank."""
    model = fuel or FuelModel()
    race_laps = int(laps["lap"].max())
    out = laps.copy()
    out["fuel_corrected_s"] = out["lap_time_s"] - model.penalty_s(out["lap"], race_laps)
    return out
