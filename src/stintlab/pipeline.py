"""End-to-end analysis of one session: fetch -> clean -> fuel-correct -> model -> evaluate."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from stintlab.cleaning import CleaningConfig, clean_laps, cleaning_report
from stintlab.cliff import find_cliffs
from stintlab.degradation import RaceModel, fit_race_model, fit_stints
from stintlab.evaluate import holdout_eval, summarize_eval
from stintlab.fuel import FuelModel, add_fuel_corrected
from stintlab.schema import SessionKey
from stintlab.sources.base import LapSource


@dataclass
class SessionAnalysis:
    key: SessionKey
    laps: pd.DataFrame
    cleaning: pd.DataFrame
    stints: pd.DataFrame
    race_model: RaceModel
    cliffs: pd.DataFrame
    evaluation: pd.DataFrame
    fuel: FuelModel = field(default_factory=FuelModel)

    def headline(self) -> dict[str, object]:
        race_laps = int(self.laps["lap"].max())
        deg = self.race_model.compound_deg
        cd = deg[deg["reliable"]].set_index("compound")["deg_s_per_lap"].round(3)
        return {
            "session": f"{self.key.year} {self.key.event} {self.key.session}",
            "laps_total": len(self.laps),
            "laps_clean": int(self.laps["is_clean"].sum()),
            "stints_modelled": len(self.stints),
            "deg_s_per_lap_by_compound": cd.to_dict(),
            "track_temp_effect_s_per_c": round(self.race_model.temp_coef_s_per_c, 4),
            "fuel_effect_s_per_lap": round(self.fuel.seconds_per_lap(race_laps), 4),
            "cliffs_detected": int(self.cliffs["has_cliff"].sum()) if len(self.cliffs) else 0,
        }


def analyze_laps(
    key: SessionKey,
    laps: pd.DataFrame,
    fuel: FuelModel | None = None,
    cleaning: CleaningConfig | None = None,
) -> SessionAnalysis:
    fuel = fuel or FuelModel()
    cleaned = add_fuel_corrected(clean_laps(laps, cleaning), fuel)
    return SessionAnalysis(
        key=key,
        laps=cleaned,
        cleaning=cleaning_report(cleaned),
        stints=fit_stints(cleaned),
        race_model=fit_race_model(cleaned),
        cliffs=find_cliffs(cleaned),
        evaluation=summarize_eval(holdout_eval(cleaned)),
        fuel=fuel,
    )


def analyze_session(
    source: LapSource, key: SessionKey, fuel: FuelModel | None = None
) -> SessionAnalysis:
    return analyze_laps(key, source.load_laps(key), fuel)
