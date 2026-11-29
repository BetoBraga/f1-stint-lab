"""Command line interface: ``stintlab --help``."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from stintlab.fuel import FuelModel
from stintlab.pipeline import analyze_session
from stintlab.schema import SessionKey
from stintlab.sources import TracingInsightsSource
from stintlab.sources.base import LapSource

app = typer.Typer(add_completion=False, help="F1 tyre degradation and lap comparison analytics.")


def _source(name: str) -> LapSource:
    if name == "tracinginsights":
        return TracingInsightsSource()
    if name == "fastf1":
        from stintlab.sources.fastf1_source import FastF1Source

        return FastF1Source()
    raise typer.BadParameter(f"unknown source {name!r}")


def fastest_clean_lap(laps: pd.DataFrame, driver: str) -> int:
    d = laps[
        (laps["driver"] == driver)
        & laps["lap_time_s"].notna()
        & ~laps["pit_in"]
        & ~laps["pit_out"]
        & ~laps["deleted"]
    ]
    if d.empty:
        raise typer.BadParameter(f"no valid laps for {driver}")
    return int(d.loc[d["lap_time_s"].idxmin(), "lap"])


@app.command()
def analyze(
    year: int,
    event: str = typer.Argument(..., help='e.g. "Bahrain Grand Prix"'),
    session: str = "Race",
    source: str = typer.Option("tracinginsights", help="tracinginsights | fastf1"),
    out: Path = typer.Option(Path("reports"), help="output directory"),
    drivers: str = typer.Option("", help="comma separated drivers to plot (default: top 3)"),
    start_fuel_kg: float = 100.0,
    fuel_sensitivity: float = typer.Option(0.03, help="seconds per kg of fuel"),
    db: Path | None = typer.Option(None, help="also persist results to this DuckDB file"),
) -> None:
    """Clean, fuel-correct and model tyre degradation for one session."""
    from stintlab.plots import plot_compound_summary, plot_degradation, plot_holdout

    key = SessionKey(year, event, session)
    a = analyze_session(_source(source), key, FuelModel(start_fuel_kg, fuel_sensitivity))
    target = out / key.slug
    target.mkdir(parents=True, exist_ok=True)

    a.stints.to_csv(target / "stint_fits.csv", index=False)
    a.race_model.compound_deg.to_csv(target / "compound_degradation.csv", index=False)
    a.cliffs.to_csv(target / "cliffs.csv", index=False)
    a.evaluation.to_csv(target / "holdout_eval.csv", index=False)
    a.cleaning.to_csv(target / "cleaning_report.csv", index=False)
    (target / "summary.json").write_text(json.dumps(a.headline(), indent=2))

    if drivers:
        picks = [d.strip().upper() for d in drivers.split(",")]
    else:
        final = a.laps.sort_values("lap").groupby("driver").tail(1)
        picks = final.dropna(subset=["position"]).sort_values("position")["driver"].head(3).tolist()
    plot_degradation(a, picks, target / "degradation.png")
    plot_compound_summary(a, target / "compound_degradation.png")
    plot_holdout(
        a.evaluation,
        target / "holdout_eval.png",
        title=f"Forecasting the last 40% of each stint, {year} {event}",
    )

    if db is not None:
        from stintlab.store import AnalysisStore

        store = AnalysisStore(db)
        store.save(a)
        store.close()

    typer.echo(json.dumps(a.headline(), indent=2))
    typer.echo(f"\nwrote {target}/")


@app.command()
def compare(
    year: int,
    event: str,
    driver_a: str,
    driver_b: str,
    session: str = "Race",
    lap_a: int | None = typer.Option(None, help="default: driver's fastest valid lap"),
    lap_b: int | None = typer.Option(None, help="default: driver's fastest valid lap"),
    source: str = "tracinginsights",
    out: Path = Path("reports"),
) -> None:
    """Compare two laps on a common distance grid (speed traces + time delta)."""
    from stintlab.plots import plot_lap_comparison
    from stintlab.telemetry import compare_laps

    key = SessionKey(year, event, session)
    src = _source(source)
    laps = src.load_laps(key)
    a, b = driver_a.upper(), driver_b.upper()
    la = lap_a or fastest_clean_lap(laps, a)
    lb = lap_b or fastest_clean_lap(laps, b)
    cmp = compare_laps(src.load_telemetry(key, a, la), src.load_telemetry(key, b, lb))
    target = out / key.slug
    target.mkdir(parents=True, exist_ok=True)
    name = f"compare_{a}{la}_{b}{lb}"
    cmp.minisectors.to_csv(target / f"{name}_minisectors.csv", index=False)
    plot_lap_comparison(
        cmp,
        f"{a} L{la}",
        f"{b} L{lb}",
        target / f"{name}.png",
        title=f"{a} lap {la} vs {b} lap {lb}, {year} {event} {session}",
    )
    won = (cmp.minisectors["faster"] == "A").sum()
    typer.echo(
        f"{b} L{lb} finishes {cmp.lap_delta_s:+.3f}s vs {a} L{la} "
        f"(on telemetry distance); {a} faster in {won}/{len(cmp.minisectors)} minisectors"
    )
    typer.echo(f"wrote {target / name}.png")


@app.command()
def season(
    year: int,
    events: list[str] = typer.Argument(..., help="event names, in calendar order"),
    source: str = "tracinginsights",
    out: Path = Path("reports"),
    db: Path = Path("reports/season.duckdb"),
) -> None:
    """Analyse several races, store them in DuckDB and chart degradation across the season."""
    from stintlab.plots import plot_season
    from stintlab.store import AnalysisStore

    src = _source(source)
    store = AnalysisStore(db)
    for ev in events:
        typer.echo(f"analysing {year} {ev} ...")
        store.save(analyze_session(src, SessionKey(year, ev, "Race")))
    order = {ev: i for i, ev in enumerate(events)}
    deg = store.query("SELECT * FROM compound_deg WHERE year = ? AND session = 'Race'", [year])
    store.close()
    deg = deg[deg["event"].isin(order)].assign(event_order=lambda d: d["event"].map(order))
    out.mkdir(parents=True, exist_ok=True)
    deg.drop(columns="event_order").to_csv(out / f"season_{year}_compound_deg.csv", index=False)
    path = plot_season(
        deg,
        out / f"season_{year}_degradation.png",
        title=f"Tyre degradation by compound, {year} races",
    )
    typer.echo(f"wrote {path}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API (requires the ``api`` extra)."""
    import uvicorn

    uvicorn.run("stintlab.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
