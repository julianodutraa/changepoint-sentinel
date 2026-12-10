"""changepoint-sentinel: Bayesian online changepoint detection for autocorrelated telemetry."""

from __future__ import annotations

from .detectors import (
    alarms_from_score,
    bocpd_ar_score,
    bocpd_iid_score,
    cusum_alarms,
    long_run_sd_factor,
    robust_standardise,
    zscore_score,
)
from .generate import Series, make_series
from .ingest import IngestError, Metric, load_metric
from .regime import AlarmCard, describe, fit_ar1

__version__ = "0.2.0"

__all__ = [
    "AlarmCard",
    "IngestError",
    "Metric",
    "Series",
    "alarms_from_score",
    "bocpd_ar_score",
    "bocpd_iid_score",
    "cusum_alarms",
    "describe",
    "fit_ar1",
    "load_metric",
    "long_run_sd_factor",
    "make_series",
    "robust_standardise",
    "zscore_score",
]
