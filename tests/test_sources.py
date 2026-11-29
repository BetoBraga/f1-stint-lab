import httpx
import pytest
import respx

from stintlab.cache import DiskCache
from stintlab.schema import LAP_COLUMNS, SessionKey
from stintlab.sources.tracinginsights import DataNotFoundError, TracingInsightsSource
from tests.conftest import BASE, KEY


def test_loads_canonical_schema(real_laps):
    assert list(real_laps.columns) == list(LAP_COLUMNS)
    assert set(real_laps["driver"]) == {"VER", "LEC"}  # SAR 404 is skipped
    ver = real_laps[real_laps["driver"] == "VER"]
    assert ver["lap"].tolist() == list(range(1, 58))
    assert ver.loc[ver["lap"] == 2, "lap_time_s"].item() == pytest.approx(96.296)


def test_none_strings_become_missing(real_laps):
    lap1 = real_laps[(real_laps["driver"] == "VER") & (real_laps["lap"] == 1)].iloc[0]
    assert lap1["s1_s"] != lap1["s1_s"]  # NaN: sector 1 has no time on the standing start
    assert not lap1["pit_in"] and not lap1["pit_out"]


def test_pit_flags_and_stints(real_laps):
    ver = real_laps[real_laps["driver"] == "VER"]
    assert ver["stint"].max() == 3
    assert ver["pit_in"].sum() == 2
    assert ver["pit_out"].sum() == 2
    # the out-lap is the first lap of the new stint
    out_laps = ver[ver["pit_out"]]
    assert (out_laps["stint"] > 1).all()


def test_cache_avoids_second_request(tmp_path, mocked_mirror):
    src = TracingInsightsSource(cache=DiskCache(tmp_path), retries=1)
    src.load_laps(KEY)
    calls = mocked_mirror.calls.call_count
    src.load_laps(KEY)
    assert mocked_mirror.calls.call_count == calls


def test_missing_session_raises(tmp_path):
    with respx.mock() as router:
        router.get(url__startswith="https://raw.githubusercontent.com").mock(
            return_value=httpx.Response(404)
        )
        src = TracingInsightsSource(cache=DiskCache(tmp_path), retries=1)
        with pytest.raises(DataNotFoundError):
            src.load_laps(SessionKey(2024, "Atlantis Grand Prix"))


def test_retries_transient_errors(tmp_path, monkeypatch):
    monkeypatch.setattr("stintlab.sources.tracinginsights.time.sleep", lambda _s: None)
    with respx.mock() as router:
        route = router.get(f"{BASE}/drivers.json").mock(
            side_effect=[httpx.Response(503), httpx.Response(200, json={"drivers": []})]
        )
        src = TracingInsightsSource(cache=DiskCache(tmp_path), retries=3)
        assert src.drivers(KEY) == []
        assert route.call_count == 2


def test_telemetry_parsing(source):
    tel = source.load_telemetry(KEY, "VER", 39)
    assert {"time_s", "distance_m", "speed_kph", "throttle_pct", "brake"} <= set(tel.columns)
    assert tel["distance_m"].is_monotonic_increasing
    assert 5000 < tel["distance_m"].max() < 5600  # Sakhir is 5.412 km
    assert tel["speed_kph"].max() > 280
