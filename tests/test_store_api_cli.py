import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from stintlab.pipeline import analyze_laps
from stintlab.store import AnalysisStore
from tests.conftest import KEY


def test_store_is_idempotent(tmp_path, real_laps):
    a = analyze_laps(KEY, real_laps)
    store = AnalysisStore(tmp_path / "x.duckdb")
    store.save(a)
    store.save(a)
    n = store.query("SELECT count(*) AS n FROM stint_fits").iloc[0]["n"]
    assert n == len(a.stints)
    deg = store.query("SELECT compound, deg_s_per_lap FROM compound_deg WHERE year = 2024")
    assert set(deg["compound"]) == {"SOFT", "HARD"}
    store.close()


@pytest.fixture
def client(source):
    from stintlab import api

    api.set_source(source)
    return TestClient(api.app)


def test_api_summary(client):
    r = client.get("/sessions/2024/Bahrain Grand Prix/Race/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["laps_total"] == 114
    assert {c["compound"] for c in body["race_model"]["compound_deg"]} == {"SOFT", "HARD"}


def test_api_stints_filter_and_404(client):
    r = client.get("/sessions/2024/Bahrain Grand Prix/Race/stints", params={"driver": "ver"})
    assert r.status_code == 200 and {s["driver"] for s in r.json()} == {"VER"}
    assert client.get("/sessions/2024/Nowhere/Race/summary").status_code == 404


def test_api_compare(client):
    r = client.get(
        "/sessions/2024/Bahrain Grand Prix/Race/compare",
        params={"a": "VER", "lap_a": 39, "b": "LEC", "lap_b": 36},
    )
    assert r.status_code == 200
    assert len(r.json()["minisectors"]) == 25


def test_cli_analyze_and_compare(tmp_path, source, monkeypatch):
    from stintlab import cli

    monkeypatch.setattr(cli, "_source", lambda _name: source)
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "analyze",
            "2024",
            "Bahrain Grand Prix",
            "--out",
            str(tmp_path),
            "--db",
            str(tmp_path / "a.duckdb"),
        ],
    )
    assert res.exit_code == 0, res.output
    out = tmp_path / KEY.slug
    for f in ("summary.json", "degradation.png", "compound_degradation.png", "stint_fits.csv"):
        assert (out / f).exists()
    res = runner.invoke(
        cli.app, ["compare", "2024", "Bahrain Grand Prix", "VER", "LEC", "--out", str(tmp_path)]
    )
    assert res.exit_code == 0, res.output
    assert "VER" in res.output


def test_cli_season(tmp_path, source, monkeypatch):
    from stintlab import cli

    monkeypatch.setattr(cli, "_source", lambda _name: source)
    res = CliRunner().invoke(
        cli.app,
        [
            "season",
            "2024",
            "Bahrain Grand Prix",
            "--out",
            str(tmp_path),
            "--db",
            str(tmp_path / "s.duckdb"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "season_2024_degradation.png").exists()
