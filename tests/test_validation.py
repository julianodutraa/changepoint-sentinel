"""Validation and regression tests for the generator and the detectors.

The validation cases are all "silent wrong answer" bugs: a configuration that
used to hang, or an input that used to turn a detector off while the report
still said the series was clean.
"""

import hashlib

import numpy as np
import pytest

from sentinel.demo import run as demo_run
from sentinel.detectors import (
    alarms_from_score,
    bocpd_ar_score,
    bocpd_iid_score,
    cusum_alarms,
    long_run_sd_factor,
    robust_standardise,
    zscore_score,
)
from sentinel.generate import make_series


def gaussian_ar(phi, n, seed):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, np.sqrt(1 - phi**2), n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


# --- generator -----------------------------------------------------------


def test_generator_refuses_a_layout_the_window_cannot_hold():
    """Three changes 250 apart do not fit between t=400 and t=449.

    This used to resample forever: the caller's process hung with no output.
    """
    with pytest.raises(ValueError, match="cannot place 3 changepoint"):
        make_series(1, 0.5, n=600, warmup=300, n_changes=3)


def test_generator_error_says_what_to_change():
    with pytest.raises(ValueError) as info:
        make_series(1, 0.5, n=600, warmup=300, n_changes=3)
    message = str(info.value)
    assert "Increase n, lower min_gap or use fewer changes" in message
    assert "t=400" in message and "t=449" in message


def test_generator_still_places_changes_it_can_fit():
    s = make_series(3, 0.5, n=1200, warmup=300, n_changes=3)
    assert len(s.changepoints) == 3
    assert min(np.diff(s.changepoints)) >= 250


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"phi": 1.0}, "phi must be in"),
        ({"phi": -0.1}, "phi must be in"),
        ({"df": 2.0}, "df must be greater than 2"),
        ({"warmup": -1}, "warmup must be in"),
        ({"warmup": 1500}, "warmup must be in"),
        ({"n_changes": -1}, "n_changes must not be negative"),
        ({"min_gap": 0}, "min_gap must be at least 1"),
        ({"n": 2}, "n must be at least 3"),
    ],
)
def test_generator_rejects_impossible_parameters(kwargs, expected):
    with pytest.raises(ValueError, match=expected):
        make_series(1, **{"phi": 0.5, **kwargs})


def test_generator_stream_is_unchanged_for_a_valid_configuration():
    """The generated digits must not move with the new validation.

    Pinned from the commit before this change: the same seed, the same bytes,
    so every published number stays reproducible.
    """
    a = make_series(11, 0.8)
    assert a.changepoints == [592, 935, 1256]
    assert hashlib.sha256(np.ascontiguousarray(a.y).tobytes()).hexdigest().startswith(
        "491aa0e35cf348328e3fd83843b9162f"
    )


# --- front door validation ----------------------------------------------


def test_standardise_rejects_non_finite_values():
    y = np.random.default_rng(0).normal(size=500)
    y[150] = np.nan
    with pytest.raises(ValueError, match="non-finite value.*index 150"):
        robust_standardise(y, 300)


def test_cusum_refuses_a_nan_that_used_to_silence_it():
    """One NaN in the baseline scaled every point by NaN, so nothing fired.

    Measured on this fixture: the clean series reports alarms at 803, 972 and
    1108, the same series with a single NaN at t=150 reported none at all.
    """
    rng = np.random.default_rng(0)
    y = rng.normal(size=1500)
    y[800:] += 3.0
    assert cusum_alarms(y, h=8.0, start=300) == [803, 972, 1108]
    broken = y.copy()
    broken[150] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        cusum_alarms(broken, h=8.0, start=300)


def test_bocpd_refuses_a_nan_point():
    y = np.random.default_rng(2).normal(size=800)
    y[500] = np.nan
    for scorer in (bocpd_iid_score, bocpd_ar_score):
        with pytest.raises(ValueError, match="non-finite"):
            scorer(y)


def test_standardise_rejects_a_constant_warmup():
    with pytest.raises(ValueError, match="are constant"):
        robust_standardise(np.full(500, 3.0), 300)


def test_standardise_falls_back_to_the_standard_deviation_for_a_quantised_metric():
    """A metric rounded to integers has MAD 0 over the warmup but is not flat."""
    q = np.round(np.random.default_rng(3).normal(10.0, 1.0, 600))
    z = robust_standardise(q, 300)
    assert np.all(np.isfinite(z))
    assert float(np.std(z[:300])) > 0.5


def test_standardise_validates_the_warmup():
    y = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError, match="warmup must be between 1 and 100"):
        robust_standardise(y, 0)
    with pytest.raises(ValueError, match="warmup must be between 1 and 100"):
        robust_standardise(y, 101)


def test_zscore_rejects_a_window_it_cannot_measure_variance_in():
    y = np.random.default_rng(1).normal(size=200)
    with pytest.raises(ValueError, match="window must be at least 2"):
        zscore_score(y, window=0)
    with pytest.raises(ValueError, match="window must be at least 2"):
        zscore_score(y, window=1)
    with pytest.raises(ValueError, match="persist must be at least 1"):
        zscore_score(y, window=60, persist=0)


def test_alarms_from_score_rejects_a_nan_score():
    with pytest.raises(ValueError, match="non-finite value.*index 1"):
        alarms_from_score(np.array([0.0, np.nan, 1.0]), 0.5, start=0)
    # A NaN before start is not looked at, which is what the detectors do.
    assert alarms_from_score(np.array([np.nan, 0.0, 1.0]), 0.5, start=1) == [2]


def test_bocpd_rejects_settings_that_would_fail_mid_run():
    y = np.random.default_rng(0).normal(size=100)
    with pytest.raises(ValueError, match="hazard must be inside"):
        bocpd_iid_score(y, hazard=1.0)
    with pytest.raises(ValueError, match="hazard must be inside"):
        bocpd_ar_score(y, hazard=0.0)
    with pytest.raises(ValueError, match="window must be between 0 and r_max"):
        bocpd_ar_score(y, window=500, r_max=400)
    with pytest.raises(ValueError, match="r_max must be at least 1"):
        bocpd_iid_score(y, r_max=0)


def test_cusum_rejects_settings_that_would_silently_do_nothing():
    y = np.random.default_rng(0).normal(size=500)
    with pytest.raises(ValueError, match="positive finite threshold"):
        cusum_alarms(y, h=0.0, start=300)
    with pytest.raises(ValueError, match="positive finite threshold"):
        cusum_alarms(y, h=float("nan"), start=300)
    with pytest.raises(ValueError, match="start must be between"):
        cusum_alarms(y, h=5.0, start=0)


def test_long_run_sd_factor_of_a_flat_window_is_one():
    assert long_run_sd_factor(np.full(100, 2.0)) == 1.0


# --- regression pin on the published demo output -------------------------


def test_demo_output_is_byte_identical():
    """The demo text is published in the README, so it is pinned here."""
    expected = {
        (30800001, 0.8): "0fe61f221a5f507151e2e1211fb588b91896f08c5296daf6995c19e0288243b2",
        (7, 0.0): "3b512bfe19308a59ab1c26029cb37f4756ad26e21f4cb46eb67f876f759111d9",
    }
    for (seed, phi), digest in expected.items():
        assert hashlib.sha256(demo_run(seed, phi).encode()).hexdigest() == digest
