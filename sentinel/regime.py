"""Describe a regime change: an AR(1) fit before and after the alarm.

Shared by the demo and the CLI so both report the same numbers. Nothing here
is used by the scoring code, so a description never changes what fires.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Windows shorter than this are not fitted; the report then says "n/a".
MIN_FIT_POINTS = 20


def fit_ar1(y: np.ndarray) -> tuple[float, float, float]:
    """OLS fit of ``y_t = c + phi * y_{t-1} + e``; returns (level, phi, sigma_e).

    ``level`` is the unconditional mean implied by the fit, ``c / (1 - phi)``.
    """
    y = np.asarray(y, dtype=float)
    x, t = y[:-1], y[1:]
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    c, phi = float(coef[0]), float(coef[1])
    resid = t - X @ coef
    level = c / (1.0 - phi) if abs(1.0 - phi) > 1e-6 else float(np.mean(y))
    return level, phi, float(np.std(resid))


@dataclass(frozen=True)
class AlarmCard:
    """One alarm with the regime it thinks started and the levels around it."""

    index: int
    score: float
    regime_start: int | None
    before: tuple[float, float, float] | None
    after: tuple[float, float, float] | None
    score_name: str = "score"

    def lines(self) -> list[str]:
        head = f"ALARM t={self.index}  {self.score_name}={self.score:.3f}"
        if self.regime_start is not None:
            head += f"  regime start t~{self.regime_start}"
        if self.before is None or self.after is None:
            return [head]
        lp, pp, sp = self.before
        lq, pq, sq = self.after
        return [
            head,
            f"    before: level {lp:+.2f}  phi {pp:.2f}  noise {sp:.2f}",
            f"    after : level {lq:+.2f}  phi {pq:.2f}  noise {sq:.2f}",
        ]


def describe(
    index: int,
    score: float,
    z: np.ndarray,
    regime_start: int | None,
    pre_window: int = 200,
    post_window: int = 100,
    post_end: int | None = None,
    score_name: str = "score",
) -> AlarmCard:
    """Fit the regimes around an alarm on the standardised series.

    The window after the change ends at ``post_end`` when given, otherwise at
    ``split + post_window``. The demo ends it a fixed distance after the alarm
    instead, which is what its published output has always done.

    ``regime_start`` is the run length estimate, which only the BOCPD methods
    provide. Without it (CUSUM, rolling z score) the split point is the alarm
    itself, so the card still shows the level and noise either side.
    """
    before = after = None
    split = regime_start if regime_start is not None else index
    pre = z[max(0, split - pre_window) : split]
    stop = post_end if post_end is not None else split + post_window
    post = z[split : min(len(z), stop)]
    if len(pre) > MIN_FIT_POINTS:
        before = fit_ar1(pre)
    if len(post) > MIN_FIT_POINTS:
        after = fit_ar1(post)
    return AlarmCard(
        index=index,
        score=score,
        regime_start=regime_start,
        before=before,
        after=after,
        score_name=score_name,
    )
