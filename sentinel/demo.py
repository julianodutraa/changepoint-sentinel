"""End to end demo on one autocorrelated series.

Usage: python -m sentinel.demo [--seed N] [--phi 0.8]

Runs the AR(1)-aware BOCPD with the threshold calibrated once on i.i.d.
data and prints an alarm card for every alarm: when it fired, when the
model thinks the regime started (MAP run length), and the AR(1) regime
estimated before and after. The true changepoints are printed alongside so
the output can be checked by eye.
"""

from __future__ import annotations

import argparse

from .detectors import alarms_from_score, bocpd_ar_score, robust_standardise
from .generate import make_series
from .regime import describe, fit_ar1

NAIVE_THRESHOLD = 0.9  # calibrated on phi = 0 null data by eval/run_eval.py
WARMUP = 300

__all__ = ["NAIVE_THRESHOLD", "WARMUP", "fit_ar1", "main", "run"]


def run(seed: int, phi: float) -> str:
    s = make_series(seed, phi)
    z = robust_standardise(s.y, WARMUP)
    score, r_map = bocpd_ar_score(z, return_map=True)
    alarms = alarms_from_score(score, NAIVE_THRESHOLD, start=WARMUP)
    lines = [f"series seed={seed} phi={phi} length={len(z)}"]
    for cp, kind, size in zip(s.changepoints, s.kinds, s.sizes, strict=True):
        desc = f"mean {size:+.0f} sd" if kind == "mean" else f"variance x{size}"
        lines.append(f"  true change at t={cp}: {desc}")
    for a in alarms:
        start = a - int(r_map[a])
        card = describe(
            a,
            float(score[a]),
            z,
            start,
            post_end=min(len(z), a + 100),
            score_name="P(run<=60)",
        )
        lines.append("\n".join(card.lines()))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=30_800_001)
    ap.add_argument("--phi", type=float, default=0.8)
    a = ap.parse_args()
    print(run(a.seed, a.phi))


if __name__ == "__main__":
    main()
