"""Small read-only HTTP API over the analysis pipeline (``stintlab serve``).

Results for a finished session are deterministic, so they are memoised in-process; the raw
timing payloads are additionally cached on disk by the source.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from stintlab import __version__
from stintlab.pipeline import SessionAnalysis, analyze_session
from stintlab.schema import SessionKey
from stintlab.sources import TracingInsightsSource
from stintlab.sources.base import LapSource
from stintlab.sources.tracinginsights import DataNotFoundError
from stintlab.telemetry import compare_laps

app = FastAPI(
    title="stintlab",
    version=__version__,
    description="Tyre degradation and lap comparison for F1 sessions.",
)
_source: LapSource = TracingInsightsSource()


def set_source(source: LapSource) -> None:
    """Swap the data source (used by tests)."""
    global _source
    _source = source
    _analysis.cache_clear()


def _jsonable(records: list[dict[Any, Any]]) -> list[dict[str, Any]]:
    def fix(v: Any) -> Any:
        if isinstance(v, float) and math.isnan(v):
            return None
        return v.item() if hasattr(v, "item") else v

    return [{str(k): fix(v) for k, v in r.items()} for r in records]


@lru_cache(maxsize=32)
def _analysis(year: int, event: str, session: str) -> SessionAnalysis:
    return analyze_session(_source, SessionKey(year, event, session))


def _get(year: int, event: str, session: str) -> SessionAnalysis:
    try:
        return _analysis(year, event, session)
    except DataNotFoundError as exc:
        raise HTTPException(404, f"no data for {year} {event} {session}") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/sessions/{year}/{event}/{session}/summary")
def summary(year: int, event: str, session: str) -> dict[str, Any]:
    a = _get(year, event, session)
    return {
        **a.headline(),
        "race_model": _jsonable([a.race_model.summary()])[0]
        | {"compound_deg": _jsonable(a.race_model.compound_deg.to_dict("records"))},
    }


@app.get("/sessions/{year}/{event}/{session}/stints")
def stints(
    year: int,
    event: str,
    session: str,
    driver: str | None = Query(None, description="filter by driver code"),
) -> list[dict[str, Any]]:
    df = _get(year, event, session).stints
    if driver:
        df = df[df["driver"] == driver.upper()]
    return _jsonable(df.to_dict("records"))


@app.get("/sessions/{year}/{event}/{session}/cliffs")
def cliffs(year: int, event: str, session: str) -> list[dict[str, Any]]:
    return _jsonable(_get(year, event, session).cliffs.to_dict("records"))


@app.get("/sessions/{year}/{event}/{session}/compare")
def compare(
    year: int, event: str, session: str, a: str, lap_a: int, b: str, lap_b: int
) -> dict[str, Any]:
    key = SessionKey(year, event, session)
    try:
        cmp = compare_laps(
            _source.load_telemetry(key, a.upper(), lap_a),
            _source.load_telemetry(key, b.upper(), lap_b),
        )
    except DataNotFoundError as exc:
        raise HTTPException(404, "telemetry not found") from exc
    return {
        "lap_delta_s": cmp.lap_delta_s,
        "minisectors": _jsonable(cmp.minisectors.to_dict("records")),
    }
