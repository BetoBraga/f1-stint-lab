"""Canonical lap table shared by every data source.

Each source adapter (TracingInsights mirror, FastF1, ...) converts its own format into
this schema, so cleaning and modelling code never depends on where the data came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# column name -> pandas dtype
LAP_COLUMNS: dict[str, str] = {
    "year": "int64",
    "event": "string",
    "session": "string",
    "driver": "string",
    "team": "string",
    "lap": "int64",
    "lap_time_s": "float64",
    "s1_s": "float64",
    "s2_s": "float64",
    "s3_s": "float64",
    "compound": "string",
    "stint": "Int64",
    "tyre_life": "Int64",
    "fresh_tyre": "boolean",
    "pit_in": "boolean",
    "pit_out": "boolean",
    "track_status": "string",
    "deleted": "boolean",
    "position": "Int64",
    "session_time_s": "float64",
    "track_temp_c": "float64",
    "air_temp_c": "float64",
    "rainfall": "boolean",
}


class SchemaError(ValueError):
    """Raised when a frame does not satisfy the canonical lap schema."""


@dataclass(frozen=True)
class SessionKey:
    """Identifies one timed session, e.g. 2024 Bahrain Grand Prix, Race."""

    year: int
    event: str
    session: str = "Race"

    @property
    def slug(self) -> str:
        return f"{self.year}_{self.event}_{self.session}".lower().replace(" ", "-")


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with exactly the canonical columns, in order, with canonical dtypes."""
    missing = [c for c in LAP_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    out = df[list(LAP_COLUMNS)].copy()
    for col, dtype in LAP_COLUMNS.items():
        try:
            out[col] = out[col].astype(dtype)
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"column {col!r} cannot be cast to {dtype}: {exc}") from exc
    validate(out)
    return out.sort_values(["driver", "lap"], ignore_index=True)


def validate(df: pd.DataFrame) -> None:
    """Cheap invariants that catch broken adapters early."""
    if df.duplicated(["driver", "lap"]).any():
        dupes = df.loc[df.duplicated(["driver", "lap"], keep=False), ["driver", "lap"]]
        raise SchemaError(f"duplicate (driver, lap) rows: {dupes.head().to_dict('records')}")
    if (df["lap"] < 1).any():
        raise SchemaError("lap numbers must start at 1")
    times = df["lap_time_s"].dropna()
    if ((times <= 0) | (times > 600)).any():
        raise SchemaError("lap_time_s outside (0, 600] seconds")
