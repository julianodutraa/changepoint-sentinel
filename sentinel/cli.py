"""Command line entry point.

``sentinel detect`` runs one detector over a real metric and reports alarms;
``sentinel demo`` runs the bundled synthetic series. The library functions stay
the API for benchmarks; this is the path an operator uses on a series they
exported from their own platform.

Default thresholds are the ones ``eval/run_eval.py`` calibrates on changepoint
free i.i.d. data at one false alarm per 1000 monitored points (see
``eval/results.json``), so they are the same numbers the README quotes. They are
calibrated for a 300 point warmup and a 60 point run length window.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import demo as demo_module
from .detectors import (
    alarms_from_score,
    bocpd_ar_score,
    bocpd_iid_score,
    cusum_alarms,
    robust_standardise,
    zscore_score,
)
from .ingest import FORMATS, IngestError, load_metric
from .regime import AlarmCard, describe

#: Method name -> calibrated threshold from eval/results.json (naive_columns).
DEFAULT_THRESHOLDS: dict[str, float] = {
    "bocpd-ar": 0.9,
    "bocpd-iid": 0.9,
    "zscore": 1.75,
    "cusum": 7.0,
    "cusum-lrv": 7.0,
}

#: Methods whose score is a probability, so the threshold must be inside (0, 1).
PROBABILITY_METHODS = frozenset({"bocpd-ar", "bocpd-iid"})

DEFAULT_WARMUP = 300
DEFAULT_REFRACTORY = 100
MIN_MONITORED_POINTS = 10


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _non_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value


def _threshold(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from exc
    if not np.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be finite, got {text}")
    return value


def score_and_alarms(
    values: np.ndarray,
    method: str,
    threshold: float,
    warmup: int,
    refractory: int,
) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray | None]:
    """Standardise, score and threshold one series.

    Returns ``(standardised series, alarm indices, MAP run lengths, scores)``.
    The run length stream is only meaningful for the BOCPD methods and is all
    zeros otherwise. ``scores`` is ``None`` for the CUSUM detectors, whose
    stateless thresholding has no score to report, so the caller reports the
    threshold they crossed instead of scoring the series a second time.
    """
    z = robust_standardise(values, warmup)
    r_map = np.zeros(len(z), dtype=int)
    scores: np.ndarray | None
    if method == "zscore":
        scores = zscore_score(z)
        hits = alarms_from_score(scores, threshold, start=warmup, refractory=refractory)
    elif method == "cusum":
        hits = cusum_alarms(z, threshold, start=warmup, refractory=refractory)
        scores = None
    elif method == "cusum-lrv":
        hits = cusum_alarms(
            z, threshold, start=warmup, refractory=refractory, autocorr_correction=True
        )
        scores = None
    elif method == "bocpd-iid":
        scores = bocpd_iid_score(z)
        hits = alarms_from_score(scores, threshold, start=warmup, refractory=refractory)
    elif method == "bocpd-ar":
        scores, r_map = bocpd_ar_score(z, return_map=True)
        hits = alarms_from_score(scores, threshold, start=warmup, refractory=refractory)
    else:  # pragma: no cover - argparse restricts the choices
        raise ValueError(f"unknown method {method!r}")
    return z, hits, r_map, scores


def run_detect(args: argparse.Namespace) -> int:
    try:
        metric = load_metric(args.metric, column=args.column, fmt=args.format, delimiter=args.delimiter)
    except IngestError as exc:
        print(f"sentinel: {exc}", file=sys.stderr)
        return 2

    n = len(metric)
    if args.warmup < 2:
        print("sentinel: --warmup must be at least 2 points", file=sys.stderr)
        return 2
    if n <= args.warmup:
        print(
            f"sentinel: {metric.source} has {n} points, which is not longer than the "
            f"{args.warmup} point warmup; pass --warmup < {n}",
            file=sys.stderr,
        )
        return 2
    if n - args.warmup < MIN_MONITORED_POINTS:
        print(
            f"sentinel: only {n - args.warmup} point(s) left to monitor after the warmup, "
            f"at least {MIN_MONITORED_POINTS} are needed",
            file=sys.stderr,
        )
        return 2
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLDS[args.method]
    if args.method in PROBABILITY_METHODS and not 0.0 < threshold < 1.0:
        print(
            f"sentinel: --threshold for {args.method} is a probability and must be inside (0, 1), "
            f"got {threshold}",
            file=sys.stderr,
        )
        return 2

    try:
        z, hits, r_map, scores = score_and_alarms(
            metric.values, args.method, threshold, args.warmup, args.refractory
        )
    except ValueError as exc:
        print(f"sentinel: {exc}", file=sys.stderr)
        return 2

    cards: list[AlarmCard] = []
    for index in hits:
        start = index - int(r_map[index]) if args.method == "bocpd-ar" else None
        if scores is None:
            cards.append(describe(index, threshold, z, start, score_name="h"))
        else:
            label = "P(run<=60)" if args.method.startswith("bocpd") else "|z|"
            cards.append(describe(index, float(scores[index]), z, start, score_name=label))

    if args.json:
        payload = {
            "method": args.method,
            "threshold": threshold,
            "warmup": args.warmup,
            "refractory": args.refractory,
            "points": n,
            "monitored_points": n - args.warmup,
            "source": metric.source,
            "field": metric.field,
            "values_sha256": metric.sha256,
            "alarms": [
                {
                    "index": card.index,
                    "regime_start": card.regime_start,
                    "before": None if card.before is None else dict(zip(("level", "phi", "noise"), card.before, strict=True)),
                    "after": None if card.after is None else dict(zip(("level", "phi", "noise"), card.after, strict=True)),
                }
                for card in cards
            ],
        }
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.out:
            try:
                Path(args.out).write_text(text + "\n", encoding="utf-8")
            except OSError as exc:
                print(f"sentinel: cannot write {args.out}: {exc.strerror or exc}", file=sys.stderr)
                return 2
            print(f"wrote {len(cards)} alarm(s) to {args.out}", file=sys.stderr)
        else:
            print(text)
    else:
        print(
            f"{metric.source} field={metric.field or 'n/a'} points={n} warmup={args.warmup} "
            f"method={args.method} threshold={threshold:g}"
        )
        if not cards:
            print(f"no alarm among the {n - args.warmup} monitored points")
        for card in cards:
            for line in card.lines():
                print(line)

    if args.fail_on_alarm and cards:
        return 1
    return 0


def _add_detect(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "detect",
        help="run one detector over a metric you exported (CSV, JSON, JSONL or one value per line)",
        description="Run one detector over a real series and report every alarm.",
    )
    p.add_argument("metric", help="file with the series, or - for stdin")
    p.add_argument("--column", help="CSV header name or 0 based column index; JSON key")
    p.add_argument("--format", default="auto", choices=FORMATS, help="input format (default: from the suffix)")
    p.add_argument("--delimiter", help="CSV delimiter (default: sniffed as , or tab)")
    p.add_argument("--warmup", type=_positive, default=DEFAULT_WARMUP,
                   help=f"changepoint free points used for standardisation (default {DEFAULT_WARMUP})")
    p.add_argument("--method", default="bocpd-ar", choices=sorted(DEFAULT_THRESHOLDS),
                   help="detector (default bocpd-ar)")
    p.add_argument("--threshold", type=_threshold, default=None,
                   help="alarm threshold (default: the value calibrated on i.i.d. data for the method)")
    p.add_argument("--refractory", type=_non_negative, default=DEFAULT_REFRACTORY,
                   help=f"points ignored after an alarm (default {DEFAULT_REFRACTORY})")
    p.add_argument("--json", action="store_true", help="emit a JSON report instead of text")
    p.add_argument("--out", help="with --json, write the report here instead of stdout")
    p.add_argument("--fail-on-alarm", action="store_true",
                   help="exit 1 when an alarm fired, for cron and CI use")
    p.set_defaults(func=run_detect)


def _add_demo(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("demo", help="alarm cards on one synthetic autocorrelated series")
    p.add_argument("--seed", type=int, default=30_800_001)
    p.add_argument("--phi", type=float, default=0.8)
    p.add_argument("--json", action="store_true", help="emit the cards as JSON")

    def _run(args: argparse.Namespace) -> int:
        if args.json:
            from .generate import make_series

            s = make_series(args.seed, args.phi)
            z = robust_standardise(s.y, 300)
            score, r_map = bocpd_ar_score(z, return_map=True)
            hits = alarms_from_score(score, demo_module.NAIVE_THRESHOLD, start=300)
            print(
                json.dumps(
                    {
                        "seed": args.seed,
                        "phi": args.phi,
                        "changepoints": s.changepoints,
                        "kinds": s.kinds,
                        "sizes": s.sizes,
                        "alarms": [
                            {"index": a, "regime_start": a - int(r_map[a]), "score": round(float(score[a]), 4)}
                            for a in hits
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        print(demo_module.run(args.seed, args.phi))
        return 0

    p.set_defaults(func=_run)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sentinel",
        description="Online regime change detection for autocorrelated telemetry.",
    )
    sub = ap.add_subparsers(dest="command", required=False)
    _add_detect(sub)
    _add_demo(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "func", None) is None:
        if sys.stdin.isatty():
            ap.print_help()
            return 0
        print("sentinel: no command given and stdin is not a terminal", file=sys.stderr)
        ap.print_usage(sys.stderr)
        return 2
    try:
        return int(args.func(args))
    except BrokenPipeError:
        # `sentinel detect big.csv | head` closes the pipe; redirect the
        # remaining writes to /dev/null so the interpreter does not die in
        # teardown with "Exception ignored in: <_io.TextIOWrapper>".
        import os

        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except IngestError as exc:
        print(f"sentinel: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
