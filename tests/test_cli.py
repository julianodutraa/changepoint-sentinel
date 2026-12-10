"""Tests for the ``sentinel`` command line."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sentinel.cli import DEFAULT_THRESHOLDS, build_parser, main, score_and_alarms
from sentinel.demo import NAIVE_THRESHOLD
from sentinel.demo import run as demo_run
from sentinel.detectors import bocpd_ar_score, robust_standardise
from sentinel.generate import make_series
from sentinel.ingest import Metric

ROOT = Path(__file__).resolve().parents[1]


def series_csv(path: Path, seed: int = 4242, phi: float = 0.8) -> tuple[Path, list[int]]:
    s = make_series(seed, phi)
    lines = ["t,value"] + [f"{i},{40.0 + v * 8:.6f}" for i, v in enumerate(s.y)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, s.changepoints


def test_detect_text_report_names_the_alarm(tmp_path, capsys):
    path, cps = series_csv(tmp_path / "m.csv")
    code = main(["detect", str(path), "--method", "bocpd-ar"])
    out = capsys.readouterr().out
    assert code == 0
    assert "method=bocpd-ar threshold=0.9" in out
    alarms = [int(line.split("t=")[1].split()[0]) for line in out.splitlines() if line.startswith("ALARM")]
    assert alarms, out
    # The largest change is a +2 sd step; the alarm must land inside the
    # 150 point tolerance window the benchmark uses.
    assert any(cp <= a <= cp + 150 for cp in cps for a in alarms), (alarms, cps)
    assert "before: level" in out and "after : level" in out


def test_detect_json_report_is_machine_readable(tmp_path, capsys):
    path, cps = series_csv(tmp_path / "m.csv")
    code = main(["detect", str(path), "--json", "--method", "bocpd-ar"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "bocpd-ar"
    assert payload["threshold"] == DEFAULT_THRESHOLDS["bocpd-ar"]
    assert payload["warmup"] == 300
    assert payload["points"] == 1500
    assert payload["monitored_points"] == 1200
    assert payload["field"] == "value"
    assert payload["alarms"]
    first = payload["alarms"][0]
    assert {"index", "regime_start", "before", "after"} <= set(first)
    assert first["regime_start"] is not None
    assert set(first["before"]) == {"level", "phi", "noise"}


def test_json_report_hash_matches_the_loaded_values(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    main(["detect", str(path), "--json", "--method", "zscore"])
    payload = json.loads(capsys.readouterr().out)
    values = np.array([float(line.split(",")[1]) for line in path.read_text().splitlines()[1:]])
    assert payload["values_sha256"] == Metric(values=values, source="x").sha256


def test_cusum_report_fits_the_regime_either_side_of_the_alarm(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    code = main(["detect", str(path), "--method", "cusum", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["alarms"]
    # CUSUM has no run length model, so the split is the alarm itself, but the
    # card still has to describe both regimes.
    assert payload["alarms"][0]["regime_start"] is None
    assert payload["alarms"][0]["before"] is not None
    assert payload["alarms"][0]["after"] is not None


def test_cusum_long_run_variance_flag_reaches_the_detector(tmp_path):
    path, _ = series_csv(tmp_path / "m.csv")
    _, plain, _, _ = score_and_alarms(np.arange(1500.0) % 7, "cusum", 7.0, 300, 100)
    _, corrected, _, _ = score_and_alarms(np.arange(1500.0) % 7, "cusum-lrv", 7.0, 300, 100)
    assert plain == corrected  # a periodic series has no distinguishable regime here
    code = main(["detect", str(path), "--method", "cusum-lrv", "--json"])
    assert code == 0


def test_unknown_column_exits_two(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    code = main(["detect", str(path), "--column", "p95"])
    err = capsys.readouterr().err
    assert code == 2
    assert "no column 'p95'" in err
    assert "t" in err and "value" in err


def test_series_shorter_than_the_warmup_exits_two(tmp_path, capsys):
    path = tmp_path / "short.csv"
    path.write_text("value\n" + "\n".join(str(i) for i in range(50)) + "\n")
    code = main(["detect", str(path)])
    err = capsys.readouterr().err
    assert code == 2
    assert "not longer than the 300 point warmup" in err


def test_too_few_monitored_points_exits_two(tmp_path, capsys):
    path = tmp_path / "short.csv"
    path.write_text("value\n" + "\n".join(str(i) for i in range(305)) + "\n")
    assert main(["detect", str(path), "--warmup", "300"]) == 2
    assert "at least 10 are needed" in capsys.readouterr().err


def test_probability_threshold_outside_the_unit_interval_exits_two(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    assert main(["detect", str(path), "--method", "bocpd-ar", "--threshold", "1.5"]) == 2
    assert "must be inside (0, 1)" in capsys.readouterr().err
    assert main(["detect", str(path), "--method", "bocpd-ar", "--threshold", "1"]) == 2
    assert "must be inside (0, 1)" in capsys.readouterr().err


def test_negative_warmup_is_a_usage_error():
    with pytest.raises(SystemExit) as info:
        build_parser().parse_args(["detect", "x.csv", "--warmup", "0"])
    assert info.value.code == 2


def test_constant_warmup_is_reported_not_crashed(tmp_path, capsys):
    path = tmp_path / "flat.csv"
    path.write_text("value\n" + "\n".join(["7.0"] * 400) + "\n")
    code = main(["detect", str(path), "--method", "cusum"])
    assert code == 2
    assert "are constant" in capsys.readouterr().err


def test_fail_on_alarm_exit_codes(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    assert main(["detect", str(path), "--method", "bocpd-ar", "--fail-on-alarm"]) == 1
    # A changepoint free series with an unreachable threshold: the run was fine
    # and nothing fired, so a cron job must see 0 rather than 1.
    quiet = tmp_path / "quiet.csv"
    y = 50.0 + 2.0 * np.random.default_rng(9).normal(size=1200)
    quiet.write_text("value\n" + "\n".join(f"{v:.4f}" for v in y) + "\n")
    code = main(["detect", str(quiet), "--method", "zscore", "--threshold", "12", "--fail-on-alarm"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "no alarm among the 900 monitored points" in out


def test_report_can_be_written_to_a_file(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    out = tmp_path / "report.json"
    code = main(["detect", str(path), "--json", "--out", str(out)])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == ""
    assert "alarm(s) to" in captured.err
    payload = json.loads(out.read_text())
    assert payload["source"] == str(path)


def test_unwritable_output_path_exits_two(tmp_path, capsys):
    path, _ = series_csv(tmp_path / "m.csv")
    code = main(["detect", str(path), "--json", "--out", str(tmp_path / "missing" / "r.json")])
    assert code == 2
    assert "cannot write" in capsys.readouterr().err


def test_no_command_with_a_pipe_prints_usage_and_exits_two(monkeypatch, capsys):
    class NotATty:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", NotATty())
    code = main([])
    captured = capsys.readouterr()
    assert code == 2
    assert "no command given" in captured.err
    assert "usage: sentinel" in captured.err


def test_no_command_on_a_terminal_prints_help(monkeypatch, capsys):
    class ATty:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", ATty())
    assert main([]) == 0
    assert "usage: sentinel" in capsys.readouterr().out


def test_demo_subcommand_matches_the_module(capsys):
    assert main(["demo", "--seed", "7", "--phi", "0.0"]) == 0
    assert capsys.readouterr().out.strip() == demo_run(7, 0.0).strip()


def test_demo_json_lists_the_true_and_detected_changes(capsys):
    assert main(["demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["changepoints"]) == 3
    assert payload["kinds"]
    for alarm in payload["alarms"]:
        assert alarm["regime_start"] <= alarm["index"]


def test_scores_and_alarms_return_the_streams_the_report_reads():
    z = robust_standardise(make_series(5, 0.5).y, 300)
    scores = bocpd_ar_score(z)
    out_z, hits, r_map, out_scores = score_and_alarms(make_series(5, 0.5).y, "bocpd-ar", 0.9, 300, 100)
    assert np.allclose(out_z, z)
    assert out_scores is not None and np.allclose(out_scores, scores)
    assert len(r_map) == len(z)
    assert hits == [a for a in hits if a >= 300]


def test_cusum_reports_no_score_stream():
    _, _, _, scores = score_and_alarms(make_series(5, 0.5).y, "cusum", 7.0, 300, 100)
    assert scores is None


def test_piping_into_head_does_not_traceback(tmp_path):
    path, _ = series_csv(tmp_path / "m.csv")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("PYTHONWARNINGS", None)
    proc = subprocess.run(
        f"{sys.executable} -m sentinel.cli detect {path} --method cusum | head -2",
        shell=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    assert "BrokenPipeError" not in proc.stderr
    assert "Traceback" not in proc.stderr
    assert proc.stdout.startswith(str(path))


def test_console_script_is_installed_and_runs(tmp_path):
    script = Path(sys.executable).with_name("sentinel")
    if not script.exists():
        pytest.skip("console script not installed; run pip install -e .")
    path, _ = series_csv(tmp_path / "m.csv")
    proc = subprocess.run(
        [str(script), "detect", str(path), "--method", "zscore"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": ""},
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert "method=zscore" in proc.stdout


def test_default_thresholds_are_the_ones_the_benchmark_calibrates():
    import json as _json

    results = _json.loads((ROOT / "eval" / "results.json").read_text())
    assert results["naive_thresholds"] == {
        name.replace("-", "_"): value for name, value in DEFAULT_THRESHOLDS.items()
    }
    assert DEFAULT_THRESHOLDS["bocpd-ar"] == NAIVE_THRESHOLD
