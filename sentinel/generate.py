"""Synthetic pipeline telemetry with known regime changes.

Each series is an AR(1) process with Student-t innovations, which is a
reasonable stand-in for per-minute stage latency or throughput of a data
pipeline: values are correlated in time and occasionally spiky. Regime
changes are either a mean shift (expressed in units of the stationary
standard deviation, so a "3 sigma" shift means the same thing at every
level of autocorrelation) or a variance increase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Series:
    y: np.ndarray
    phi: float
    changepoints: list[int] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    sizes: list[float] = field(default_factory=list)


#: Placement attempts before the generator gives up. A feasible configuration
#: succeeds in a handful of draws; an infeasible one used to spin forever.
MAX_PLACEMENT_ATTEMPTS = 10_000


def _innovations(rng: np.random.Generator, n: int, df: float) -> np.ndarray:
    # Student-t scaled to unit variance.
    e = rng.standard_t(df, size=n)
    return e * np.sqrt((df - 2.0) / df)


def _check_parameters(n: int, phi: float, warmup: int, n_changes: int, min_gap: int, df: float) -> None:
    if n < 3:
        raise ValueError(f"n must be at least 3, got {n}")
    if not 0.0 <= phi < 1.0:
        raise ValueError(f"phi must be in [0, 1), got {phi}")
    if df <= 2.0:
        raise ValueError(f"df must be greater than 2 (a Student-t needs a finite variance), got {df}")
    if not 0 <= warmup < n:
        raise ValueError(f"warmup must be in [0, {n}), got {warmup}")
    if n_changes < 0:
        raise ValueError(f"n_changes must not be negative, got {n_changes}")
    if min_gap < 1:
        raise ValueError(f"min_gap must be at least 1, got {min_gap}")


def _check_room(n: int, warmup: int, n_changes: int, min_gap: int) -> tuple[int, int]:
    """Bounds the changepoints are drawn from, after proving they can fit.

    Without this the placement loop below resamples forever on a configuration
    that cannot work (for example ``n=600`` with three changes 250 points apart
    after a 300 point warmup), so a caller passing a short series simply hangs.
    """
    lo = warmup + 100
    hi = n - 150
    if n_changes == 0:
        return lo, hi
    last_allowed = hi - 1
    needed = lo + (n_changes - 1) * min_gap
    if hi <= lo or needed > last_allowed:
        width = max(hi - lo, 0)
        raise ValueError(
            f"cannot place {n_changes} changepoint(s) at least {min_gap} points apart between "
            f"t={lo} and t={last_allowed}: that needs a window of "
            f"{needed - lo} points plus one, the series offers {width}. Increase n, lower "
            f"min_gap or use fewer changes"
        )
    return lo, hi


def make_series(
    seed: int,
    phi: float,
    n: int = 1500,
    warmup: int = 300,
    n_changes: int = 3,
    min_gap: int = 250,
    df: float = 5.0,
    null: bool = False,
) -> Series:
    """Generate one series.

    The innovation standard deviation is set so that the stationary
    (marginal) standard deviation is 1 for every phi. Mean shifts of size k
    therefore move the level by k marginal standard deviations.
    """
    rng = np.random.default_rng(seed)
    _check_parameters(n, phi, warmup, n_changes, min_gap, df)
    lo, hi = _check_room(n, warmup, n_changes, min_gap)
    sigma_e = np.sqrt(1.0 - phi**2)
    cps: list[int] = []
    kinds: list[str] = []
    sizes: list[float] = []
    if not null:
        attempts = 0
        while len(cps) < n_changes:
            attempts += 1
            cand = sorted(rng.integers(lo, hi, size=n_changes).tolist())
            gaps = np.diff([lo - min_gap] + cand)
            if np.all(gaps >= min_gap):
                cps = cand
            elif attempts >= MAX_PLACEMENT_ATTEMPTS:  # pragma: no cover - the room check prevents this
                raise RuntimeError(
                    f"could not place {n_changes} changepoints {min_gap} apart in [{lo}, {hi}) "
                    f"after {attempts} attempts"
                )
        for _ in cps:
            if rng.random() < 0.7:
                kinds.append("mean")
                sizes.append(float(rng.choice([1.0, 2.0, 3.0])) * float(rng.choice([-1.0, 1.0])))
            else:
                kinds.append("variance")
                sizes.append(2.5)

    level = np.zeros(n)
    scale = np.ones(n)
    for cp, kind, size in zip(cps, kinds, sizes, strict=True):
        if kind == "mean":
            level[cp:] += size
        else:
            scale[cp:] *= size

    e = _innovations(rng, n, df) * sigma_e * scale
    x = np.zeros(n)
    x[0] = e[0] / sigma_e  # stationary start
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    y = level + x
    return Series(y=y, phi=phi, changepoints=cps, kinds=kinds, sizes=sizes)
