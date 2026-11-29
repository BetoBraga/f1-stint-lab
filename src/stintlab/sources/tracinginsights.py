"""Adapter for the TracingInsights public mirror of F1 live timing data.

The mirror (https://github.com/TracingInsights) publishes one repository per season with
``{Event}/{Session}/{DRIVER}/laptimes.json`` and ``{lap}_tel.json`` files, produced from the
official live timing feed via FastF1. Values are column-oriented JSON arrays and missing
values are encoded as the string ``"None"``.
"""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd

from stintlab.cache import DiskCache
from stintlab.schema import SessionKey, conform

BASE_URL = "https://raw.githubusercontent.com/TracingInsights/{year}/main"


class DataNotFoundError(LookupError):
    pass


def _clean(values: list[Any]) -> list[Any]:
    return [None if v in ("None", "", "nan", "NaT") else v for v in values]


class TracingInsightsSource:
    name = "tracinginsights"

    def __init__(
        self,
        cache: DiskCache | None = None,
        client: httpx.Client | None = None,
        retries: int = 3,
    ) -> None:
        self.cache = cache or DiskCache()
        self.client = client or httpx.Client(timeout=30.0, follow_redirects=True)
        self.retries = retries
        self._missing: set[str] = set()

    # -- transport ---------------------------------------------------------------------------
    def _url(self, key: SessionKey, *parts: str) -> str:
        path = "/".join(quote(p) for p in (key.event, key.session, *parts))
        return f"{BASE_URL.format(year=key.year)}/{path}"

    def _get_json(self, url: str) -> Any:
        if url in self._missing:
            raise DataNotFoundError(url)
        cached = self.cache.get(url)
        if cached is not None:
            return cached
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.client.get(url)
                if resp.status_code == 404:
                    # Remember 404s in memory only: a session that is not published yet
                    # (e.g. a race this weekend) must be retried by the next process.
                    self._missing.add(url)
                    raise DataNotFoundError(url)
                resp.raise_for_status()
                payload = resp.json()
                self.cache.set(url, payload)
                return payload
            except DataNotFoundError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                time.sleep(0.5 * 2**attempt)
        raise RuntimeError(f"failed to fetch {url}") from last_exc

    # -- public API --------------------------------------------------------------------------
    def drivers(self, key: SessionKey) -> list[str]:
        payload = self._get_json(self._url(key, "drivers.json"))
        return [d["driver"] for d in payload["drivers"]]

    def load_laps(self, key: SessionKey) -> pd.DataFrame:
        frames = []
        for drv in self.drivers(key):
            try:
                raw = self._get_json(self._url(key, drv, "laptimes.json"))
            except DataNotFoundError:
                continue  # driver listed but did not take part (e.g. DNS)
            frames.append(self.parse_laptimes(raw, key))
        if not frames:
            raise DataNotFoundError(f"no lap data for {key}")
        return conform(pd.concat(frames, ignore_index=True))

    @staticmethod
    def parse_laptimes(raw: dict[str, list[Any]], key: SessionKey) -> pd.DataFrame:
        cols = {k: _clean(v) for k, v in raw.items()}
        n = len(cols["lap"])

        def num(name: str) -> pd.Series:
            return pd.to_numeric(pd.Series(cols.get(name, [None] * n)), errors="coerce")

        def flag(name: str) -> pd.Series:
            return pd.Series(cols.get(name, [False] * n)).fillna(False).astype(bool)

        df = pd.DataFrame(
            {
                "year": key.year,
                "event": key.event,
                "session": key.session,
                "driver": cols["drv"],
                "team": cols.get("team", [None] * n),
                "lap": num("lap").astype("int64"),
                "lap_time_s": num("time"),
                "s1_s": num("s1"),
                "s2_s": num("s2"),
                "s3_s": num("s3"),
                "compound": pd.Series(cols.get("compound", [None] * n)).fillna("UNKNOWN"),
                "stint": num("stint").round().astype("Int64"),
                "tyre_life": num("life").round().astype("Int64"),
                "fresh_tyre": flag("fresh"),
                "pit_in": num("pin").notna(),
                "pit_out": num("pout").notna(),
                "track_status": pd.Series(cols.get("status", [None] * n)).astype("string"),
                "deleted": flag("del"),
                "position": num("pos").round().astype("Int64"),
                "session_time_s": num("sesT"),
                "track_temp_c": num("wTT"),
                "air_temp_c": num("wAT"),
                "rainfall": flag("wR"),
            }
        )
        return df

    def load_telemetry(self, key: SessionKey, driver: str, lap: int) -> pd.DataFrame:
        raw = self._get_json(self._url(key, driver, f"{lap}_tel.json"))
        return self.parse_telemetry(raw)

    @staticmethod
    def parse_telemetry(raw: dict[str, Any]) -> pd.DataFrame:
        tel = raw["tel"]
        df = pd.DataFrame(
            {
                "time_s": pd.to_numeric(pd.Series(_clean(tel["time"])), errors="coerce"),
                "distance_m": pd.to_numeric(pd.Series(_clean(tel["distance"])), errors="coerce"),
                "speed_kph": pd.to_numeric(pd.Series(_clean(tel["speed"])), errors="coerce"),
                "throttle_pct": pd.to_numeric(pd.Series(_clean(tel["throttle"])), errors="coerce"),
                "brake": pd.Series(_clean(tel["brake"])).fillna(0).astype(float) > 0,
                "gear": pd.to_numeric(pd.Series(_clean(tel["gear"])), errors="coerce"),
                "rpm": pd.to_numeric(pd.Series(_clean(tel["rpm"])), errors="coerce"),
                "x": pd.to_numeric(pd.Series(_clean(tel.get("x", []))), errors="coerce"),
                "y": pd.to_numeric(pd.Series(_clean(tel.get("y", []))), errors="coerce"),
            }
        )
        df = df.dropna(subset=["time_s", "distance_m", "speed_kph"])
        df["distance_m"] = np.maximum.accumulate(df["distance_m"].clip(lower=0).to_numpy())
        return df.reset_index(drop=True)
