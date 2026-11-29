"""Data source adapters. Each returns frames in the canonical schema (see ``stintlab.schema``)."""

from stintlab.sources.base import LapSource
from stintlab.sources.tracinginsights import TracingInsightsSource

__all__ = ["LapSource", "TracingInsightsSource"]
