"""Persist analyses in DuckDB so many sessions can be queried together with SQL.

Example::

    SELECT year, event, compound, avg(deg_s_per_lap)
    FROM stint_fits GROUP BY ALL ORDER BY year, event;
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from stintlab.pipeline import SessionAnalysis

TABLES = ("laps", "stint_fits", "compound_deg", "cliffs")


class AnalysisStore:
    def __init__(self, path: str | Path = "stintlab.duckdb") -> None:
        self.con = duckdb.connect(str(path))

    def _replace(self, table: str, df: pd.DataFrame, analysis: SessionAnalysis) -> None:
        k = analysis.key
        tagged = df.assign(year=k.year, event=k.event, session=k.session)
        self.con.register("_incoming", tagged)
        exists = self.con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]
        ).fetchone()
        if exists is None or exists[0] == 0:
            self.con.execute(f"CREATE TABLE {table} AS SELECT * FROM _incoming")
        else:
            self.con.execute(
                f"DELETE FROM {table} WHERE year = ? AND event = ? AND session = ?",
                [k.year, k.event, k.session],
            )
            self.con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _incoming")
        self.con.unregister("_incoming")

    def save(self, analysis: SessionAnalysis) -> None:
        """Idempotent: re-saving a session replaces its rows instead of duplicating them."""
        laps = analysis.laps.drop(columns=["year", "event", "session"])
        self._replace("laps", laps, analysis)
        self._replace("stint_fits", analysis.stints, analysis)
        self._replace("compound_deg", analysis.race_model.compound_deg, analysis)
        self._replace("cliffs", analysis.cliffs, analysis)

    def query(self, sql: str, params: list[object] | None = None) -> pd.DataFrame:
        return self.con.execute(sql, params or []).df()

    def close(self) -> None:
        self.con.close()
