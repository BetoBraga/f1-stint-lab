from __future__ import annotations

from typing import Protocol

import pandas as pd

from stintlab.schema import SessionKey


class LapSource(Protocol):
    """Anything that can produce canonical lap and telemetry tables for a session."""

    name: str

    def load_laps(self, key: SessionKey) -> pd.DataFrame:
        """All laps of all drivers, conformed to ``stintlab.schema.LAP_COLUMNS``."""
        ...

    def load_telemetry(self, key: SessionKey, driver: str, lap: int) -> pd.DataFrame:
        """Car telemetry for one lap with at least ``distance_m``, ``speed_kph``, ``time_s``,
        ``throttle_pct``, ``brake``, ``gear``."""
        ...
