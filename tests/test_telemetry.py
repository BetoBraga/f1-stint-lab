import numpy as np
import pandas as pd
import pytest

from stintlab.telemetry import compare_laps


def _lap(speed_kph: float, length_m: float = 5000.0) -> pd.DataFrame:
    d = np.linspace(0, length_m, 400)
    return pd.DataFrame(
        {
            "distance_m": d,
            "time_s": d / (speed_kph / 3.6),
            "speed_kph": speed_kph,
            "throttle_pct": 100.0,
        }
    )


def test_constant_speed_delta_matches_physics():
    cmp = compare_laps(_lap(200), _lap(180))
    expected = 4995 / (180 / 3.6) - 4995 / (200 / 3.6)
    assert cmp.lap_delta_s == pytest.approx(expected, rel=0.01)
    assert (cmp.minisectors["faster"] == "A").all()


def test_identical_laps_have_zero_delta():
    cmp = compare_laps(_lap(200), _lap(200))
    assert cmp.trace["delta_s"].abs().max() == pytest.approx(0, abs=1e-9)


def test_real_lap_comparison(source):
    from tests.conftest import KEY

    cmp = compare_laps(source.load_telemetry(KEY, "VER", 39), source.load_telemetry(KEY, "LEC", 36))
    # official timing gap was 1.48 s; telemetry integration should be in the same ballpark
    assert 0.8 < cmp.lap_delta_s < 2.0
    assert len(cmp.minisectors) == 25
