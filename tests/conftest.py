from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import respx

from stintlab.cache import DiskCache
from stintlab.schema import SessionKey, conform
from stintlab.sources.tracinginsights import TracingInsightsSource

FIXTURES = Path(__file__).parent / "fixtures"
KEY = SessionKey(2024, "Bahrain Grand Prix", "Race")
BASE = "https://raw.githubusercontent.com/TracingInsights/2024/main/Bahrain%20Grand%20Prix/Race"


@pytest.fixture
def mocked_mirror():
    """Serve the recorded 2024 Bahrain fixtures instead of hitting the network.

    SAR is listed in drivers.json but has no laptimes fixture -> 404, which exercises the
    'listed but did not race' path.
    """
    with respx.mock(assert_all_called=False) as router:
        router.get(f"{BASE}/drivers.json").mock(
            return_value=httpx.Response(
                200, json=json.loads((FIXTURES / "drivers.json").read_text())
            )
        )
        for f in FIXTURES.glob("*_laptimes.json"):
            drv = f.name.split("_")[0]
            router.get(f"{BASE}/{drv}/laptimes.json").mock(
                return_value=httpx.Response(200, json=json.loads(f.read_text()))
            )
        for f in FIXTURES.glob("*_tel.json"):
            drv, lap, _ = f.name.split("_")
            router.get(f"{BASE}/{drv}/{lap}_tel.json").mock(
                return_value=httpx.Response(200, json=json.loads(f.read_text()))
            )
        router.get(url__startswith="https://raw.githubusercontent.com/").mock(
            return_value=httpx.Response(404)
        )
        yield router


@pytest.fixture
def source(tmp_path, mocked_mirror) -> TracingInsightsSource:
    return TracingInsightsSource(cache=DiskCache(tmp_path / "cache"), retries=1)


@pytest.fixture
def real_laps(source) -> pd.DataFrame:
    return source.load_laps(KEY)


def make_synthetic_race(
    deg: dict[str, float],
    seed: int = 0,
    n_drivers: int = 8,
    race_laps: int = 50,
    noise: float = 0.12,
    fuel_s_per_lap: float = 0.06,
) -> pd.DataFrame:
    """A race with *known* degradation rates, to check the models recover them.

    Each driver runs two stints (first compound list item, then second) with a pit stop at a
    random lap; lap time = driver pace + compound offset + deg * age + fuel load + noise.
    """
    rng = np.random.default_rng(seed)
    compounds = list(deg)
    offset = {"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8}
    rows = []
    for i in range(n_drivers):
        drv = f"D{i:02d}"
        pace = 90 + rng.normal(0, 0.4)
        pit = int(rng.integers(18, 30))
        order = compounds if i % 2 == 0 else compounds[::-1]
        for lap in range(1, race_laps + 1):
            stint = 1 if lap <= pit else 2
            comp = order[stint - 1]
            age = lap if stint == 1 else lap - pit
            fuel = fuel_s_per_lap * (race_laps - lap)
            t = pace + offset[comp] + deg[comp] * age + fuel + rng.normal(0, noise)
            rows.append(
                {
                    "year": 2099,
                    "event": "Synthetic GP",
                    "session": "Race",
                    "driver": drv,
                    "team": "T",
                    "lap": lap,
                    "lap_time_s": t,
                    "s1_s": np.nan,
                    "s2_s": np.nan,
                    "s3_s": np.nan,
                    "compound": comp,
                    "stint": stint,
                    "tyre_life": age,
                    "fresh_tyre": True,
                    "pit_in": lap == pit,
                    "pit_out": lap == pit + 1,
                    "track_status": "1",
                    "deleted": False,
                    "position": 1,
                    "session_time_s": lap * 90.0,
                    "track_temp_c": 30.0,
                    "air_temp_c": 25.0,
                    "rainfall": False,
                }
            )
    return conform(pd.DataFrame(rows))
