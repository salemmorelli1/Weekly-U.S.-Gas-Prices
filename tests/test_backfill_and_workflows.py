import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import gas_backfill_realized as backfill
import gas_part9_live_attribution as part9


def _ledger_row(**overrides):
    row = {
        "decision_date": "2026-09-09",
        "target_date": "2026-09-14",
        "anchor_week": "2026-09-07",
        "week_date": "2026-09-07",
        "is_live_forecast": 1,
        "protocol_eligible": 1,
        "pred_fusion": 4.0,
        "pred_persistence": 3.9,
        "actual": np.nan,
        "schema_version": "V2_RELEASE_LEDGER",
        "run_utc": "2026-09-09T19:00:00+00:00",
        "pipeline_run_id": "test-run",
        "source_code_sha": "a" * 40,
    }
    row.update(overrides)
    return row


def test_backfill_requires_exact_target_observation(monkeypatch):
    monkeypatch.setattr(backfill, "eastern_now", lambda: pd.Timestamp("2026-09-15T15:00:00-04:00"))
    frame = pd.DataFrame([_ledger_row()])
    wrong_date = pd.Series(
        [4.1], index=pd.DatetimeIndex([pd.Timestamp("2026-09-15")])
    )
    result, matured, newly = backfill.backfill(frame.copy(), wrong_date)
    assert matured == 1 and newly == 0
    assert pd.isna(result.loc[0, "actual"])

    exact = pd.Series(
        [3.9, 4.1],
        index=pd.DatetimeIndex(
            [pd.Timestamp("2026-09-07"), pd.Timestamp("2026-09-14")]
        ),
    )
    result, matured, newly = backfill.backfill(frame.copy(), exact)
    assert matured == 1 and newly == 1
    assert result.loc[0, "actual"] == 4.1
    assert result.loc[0, "actual_date"] == "2026-09-14"


@pytest.mark.parametrize("target,clock,due", [
    ("2026-09-14", "2026-09-14T12:00:00-04:00", False),
    ("2026-09-14", "2026-09-15T13:59:59Z", False),
    ("2026-09-14", "2026-09-15T14:00:00Z", True),
    ("2026-10-12", "2026-10-13T16:00:00-04:00", False),
    ("2026-10-12", "2026-10-14T09:59:59-04:00", False),
    ("2026-10-12", "2026-10-14T10:00:00-04:00", True),
])
def test_backfill_and_attribution_wait_for_target_publication(tmp_path, monkeypatch, target, clock, due):
    anchor = pd.Timestamp(target) - pd.Timedelta(days=7)
    row = _ledger_row(target_date=target, anchor_week=str(anchor.date()), week_date=str(anchor.date()))
    if target == "2026-10-12":
        row.update(decision_date="2026-10-06", run_utc="2026-10-06T15:00:00-04:00")
    prices = pd.Series([4.123], index=[pd.Timestamp(target)])
    clock_time = pd.Timestamp(clock)
    path = tmp_path / "ledger.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    monkeypatch.setattr(backfill, "PREDLOG_PATH", path)
    monkeypatch.setattr(backfill, "eastern_now", lambda: clock_time)
    monkeypatch.setattr(part9, "eastern_now", lambda: clock_time)
    def fetch(*args):
        assert due, "provider requested before the target's EIA release"
        return prices
    monkeypatch.setattr(backfill, "fetch_gas_history_master", fetch)
    assert backfill.main([]) == 0
    assert pd.read_csv(path).actual.notna().item() == due
    # A prematurely supplied value must also be excluded by the independent scorer.
    pd.DataFrame([{**row, "actual": 4.123, "actual_date": target}]).to_csv(path, index=False)
    assert len(part9.load_realized_rows(path)) == int(due)


def test_explicit_lstm_dispatch_installs_the_cpu_runtime_used_in_ci():
    workflows = Path(__file__).resolve().parents[1] / ".github/workflows"
    steps = yaml.safe_load((workflows / "weekly-production.yml").read_text())["jobs"]["forecast"]["steps"]
    install = next(step for step in steps if step["name"] == "Install the requested CPU LSTM runtime")
    assert install["if"] == "steps.release.outputs.run == 'true' && github.event_name == 'workflow_dispatch' && !inputs.skip_lstm"
    command = next(line.strip() for line in install["run"].splitlines() if "pip install" in line)
    assert command in (workflows.parents[1] / "verify_weekly_gas.sh").read_text()
    assert steps.index(install) < next(i for i, step in enumerate(steps) if step["name"] == "Run weekly pipeline")


def test_backfill_excludes_hindsight_rows(monkeypatch):
    monkeypatch.setattr(backfill, "eastern_now", lambda: pd.Timestamp("2026-09-15T15:00:00-04:00"))
    legacy = pd.DataFrame(
        [
            _ledger_row(
                decision_date="2026-09-14",
                target_date="2026-09-14",
            )
        ]
    )
    prices = pd.Series(
        [4.1], index=pd.DatetimeIndex([pd.Timestamp("2026-09-14")])
    )
    result, matured, newly = backfill.backfill(legacy, prices)
    assert matured == 0 and newly == 0 and pd.isna(result.loc[0, "actual"])


def test_part9_cohort_contains_only_eligible_realized_rows(tmp_path):
    path = tmp_path / "prediction_log.csv"
    valid = _ledger_row(actual=4.1, actual_date="2026-09-14")
    legacy = _ledger_row(
        decision_date="2026-09-14",
        actual=4.1,
        actual_date="2026-09-14",
    )
    pd.DataFrame([valid, legacy]).to_csv(path, index=False)
    cohort = part9.load_realized_rows(path)
    assert len(cohort) == 1
    assert cohort.iloc[0]["decision_date"] == "2026-09-09"


def test_attribution_uses_frozen_prices_even_if_cached_direction_is_wrong():
    frame = pd.DataFrame(
        {
            "actual": [4.0, 4.1],
            "pred_fusion": [3.9, 4.2],
            "direction_correct": [1.0, 0.0],
            "pred_persistence": [3.8, 4.0],
        }
    )
    all_time = part9.compute_all_time_metrics(frame)
    rolling = part9.compute_rolling_metrics(frame, (4,))
    assert all_time["dir_acc"] == 1.0
    assert rolling["rolling_4w"]["dir_acc"] == 1.0
    assert all_time["n_realized"] == 2
    assert rolling["rolling_4w"]["n"] == 2
    assert isinstance(rolling["rolling_4w"]["n"], int)


def test_workflow_contracts_are_release_aware_and_fail_fast():
    root = Path(__file__).resolve().parents[1]
    production = (root / ".github/workflows/weekly-production.yml").read_text()
    backfill_text = (root / ".github/workflows/weekly-backfill.yml").read_text()

    assert 'timezone: "America/New_York"' in production
    assert "* * 2" in production and "* * 3" in production
    assert "in_window" not in production
    assert "strategy-option=ours" not in production
    assert "git pull" not in production
    assert "requirements-production-lock.txt" in production
    assert "gas_oof_predictions.csv" in production

    assert 'timezone: "America/New_York"' in backfill_text
    assert "in_window" not in backfill_text
    assert "strategy-option=ours" not in backfill_text
    assert "requirements-backfill-lock.txt" in backfill_text


def test_ci_workflow_runs_compile_lint_and_tests():
    root = Path(__file__).resolve().parents[1]
    ci = (root / ".github/workflows/ci.yml").read_text()
    assert "requirements-ci-lock.txt" in ci
    assert "bash verify_weekly_gas.sh" in ci
    verify = (root / "verify_weekly_gas.sh").read_text()
    assert "py_compile" in verify and "ruff check" in verify and "pytest -q" in verify
    assert "gas_release_manifest.py verify" in verify and "--require-minimal" in verify


def test_pages_is_pinned_and_manifest_only():
    root = Path(__file__).resolve().parents[1]
    pages = (root / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    action_lines = [line.strip() for line in pages.splitlines() if "uses:" in line]

    assert action_lines
    assert all(re.search(r"@[0-9a-f]{40}$", line) for line in action_lines)
    assert "python gas_release_manifest.py verify" in pages
    assert "Staged from artifacts" not in pages
    assert "cp artifacts_part2/gas_forecast_tape.csv" not in pages
