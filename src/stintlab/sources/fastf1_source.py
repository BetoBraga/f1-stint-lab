"""Adapter for the FastF1 library (``pip install stintlab[fastf1]``).

FastF1 talks to the official F1 live timing archive directly. Use it where that host is
reachable; the TracingInsights mirror is the default because it is a plain static file host.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from stintlab.schema import SessionKey, conform


def _seconds(series: pd.Series) -> pd.Series:
    return pd.to_timedelta(series).dt.total_seconds()


class FastF1Source:
    name = "fastf1"

    def __init__(self, cache_dir: str = ".cache/fastf1") -> None:
        import fastf1  # imported lazily: optional dependency

        fastf1.Cache.enable_cache(cache_dir)
        self._ff1 = fastf1
        self._sessions: dict[SessionKey, Any] = {}

    def _session(self, key: SessionKey) -> Any:
        if key not in self._sessions:
            ses = self._ff1.get_session(key.year, key.event, key.session)
            ses.load(laps=True, telemetry=True, weather=True, messages=False)
            self._sessions[key] = ses
        return self._sessions[key]

    def load_laps(self, key: SessionKey) -> pd.DataFrame:
        ses = self._session(key)
        return self.from_fastf1_laps(pd.DataFrame(ses.laps), ses.weather_data, key)

    @staticmethod
    def from_fastf1_laps(
        laps: pd.DataFrame, weather: pd.DataFrame | None, key: SessionKey
    ) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "year": key.year,
                "event": key.event,
                "session": key.session,
                "driver": laps["Driver"],
                "team": laps["Team"],
                "lap": laps["LapNumber"].astype("int64"),
                "lap_time_s": _seconds(laps["LapTime"]),
                "s1_s": _seconds(laps["Sector1Time"]),
                "s2_s": _seconds(laps["Sector2Time"]),
                "s3_s": _seconds(laps["Sector3Time"]),
                "compound": laps["Compound"].fillna("UNKNOWN"),
                "stint": laps["Stint"].round().astype("Int64"),
                "tyre_life": laps["TyreLife"].round().astype("Int64"),
                "fresh_tyre": laps["FreshTyre"].fillna(False).astype(bool),
                "pit_in": laps["PitInTime"].notna(),
                "pit_out": laps["PitOutTime"].notna(),
                "track_status": laps["TrackStatus"].astype("string"),
                "deleted": laps["Deleted"].fillna(False).astype(bool),
                "position": laps["Position"].round().astype("Int64"),
                "session_time_s": _seconds(laps["Time"]),
                "track_temp_c": np.nan,
                "air_temp_c": np.nan,
                "rainfall": False,
            }
        )
        if weather is not None and len(weather):
            w = pd.DataFrame(
                {
                    "session_time_s": _seconds(weather["Time"]),
                    "track_temp_c": weather["TrackTemp"].astype(float),
                    "air_temp_c": weather["AirTemp"].astype(float),
                    "rainfall": weather["Rainfall"].astype(bool),
                }
            ).sort_values("session_time_s")
            base = df.drop(columns=["track_temp_c", "air_temp_c", "rainfall"])
            order = base["session_time_s"].fillna(0).argsort()
            joined = pd.merge_asof(
                base.iloc[order].assign(_t=lambda d: d["session_time_s"].fillna(0)),
                w.rename(columns={"session_time_s": "_t"}),
                on="_t",
                direction="backward",
            ).drop(columns="_t")
            joined["rainfall"] = joined["rainfall"].fillna(False).astype(bool)
            df = joined
        return conform(df)

    def load_telemetry(self, key: SessionKey, driver: str, lap: int) -> pd.DataFrame:
        ses = self._session(key)
        row = ses.laps.pick_drivers(driver).pick_laps(lap).iloc[0]
        tel = row.get_car_data().add_distance()
        return pd.DataFrame(
            {
                "time_s": _seconds(tel["Time"]),
                "distance_m": tel["Distance"].astype(float),
                "speed_kph": tel["Speed"].astype(float),
                "throttle_pct": tel["Throttle"].astype(float),
                "brake": tel["Brake"].astype(bool),
                "gear": tel["nGear"].astype(float),
                "rpm": tel["RPM"].astype(float),
            }
        )
