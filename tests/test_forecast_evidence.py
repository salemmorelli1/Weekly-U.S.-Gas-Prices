import json

import duckdb
import numpy as np
import pandas as pd
import pytest

import gas_backfill_realized as backfill
import gas_colab
import gas_part2_forecaster as core
import gas_part2a_lstm_sleeve as lstm
import gas_part9_live_attribution as attribution
from gas_part0_data_infrastructure import GasPriceDuckDB
from gas_time_contract import protocol_eligible_record
from gas_validation import NESTED_PROTOCOL, aligned_oof, eligible_fusion_columns, prequential_fusion


def test_scoring_uses_the_price_at_issue_across_missing_weeks_and_ties():
    actual = np.array([3.3, 2.7, 2.7, 5.0])
    origin = np.array([3.0, 3.0, 2.7, np.nan])
    forecast = np.array([3.2, 2.9, 2.8, 5.0])
    scores = core.compute_metrics(actual, forecast, origin)
    assert scores["dir_acc"] == pytest.approx(2 / 3)
    assert scores["mae"] == pytest.approx(.1)
    baseline = core.naive_baseline_metrics(actual, origin)
    assert baseline["dir_acc"] == pytest.approx(1 / 3)
    assert baseline["rmse"] == pytest.approx(np.sqrt(.06))
    order = [2, 3, 0, 1]
    assert core.compute_metrics(actual[order], forecast[order], origin[order]) == pytest.approx(scores)
    assert np.isnan(core.compute_metrics(actual, forecast)["dir_acc"])
    assert core.compute_metrics(actual[:1], forecast[:1], origin[:1])["dir_acc"] == 1
    with pytest.raises(ValueError):
        core.compute_metrics(actual, forecast, origin[:2])


def test_ensemble_weights_respect_equal_mode_and_zero_errors():
    errors = {"first": 0.0, "second": 0.0, "third": 1.0}
    assert core.ensemble_weights(errors, "val_rmse") == {"first": .5, "second": .5, "third": 0.}
    assert set(core.ensemble_weights(errors, "equal").values()) == {1 / 3}
    with pytest.raises(ValueError):
        core.ensemble_weights(errors, "unknown")


def test_database_upsert_migrates_by_name_and_rolls_back_on_error(tmp_path):
    db = GasPriceDuckDB(tmp_path / "gas.duckdb")
    dates = pd.date_range("2026-01-05", periods=3, freq="W-MON")
    db.upsert(pd.DataFrame({"week_date": dates[:2], "gas_midwest": [3.2, 3.3], "regular": [3., 3.1]}))
    current = pd.DataFrame({"regular": [3.11, 3.22], "week_date": dates[1:],
                            "gas_us_midgrade_conventional": [3.31, 3.42], "crude": [60., 61.]})
    db.upsert(current)
    saved = db.read()
    assert "gas_midwest" not in saved
    assert saved["regular"].tolist() == [3., 3.11, 3.22]
    assert saved["gas_us_midgrade_conventional"].tolist() == [3.2, 3.31, 3.42]
    np.testing.assert_allclose(saved["crude"], [np.nan, 60., 61.], equal_nan=True)
    with pytest.raises(duckdb.Error):
        db.upsert(current.assign(regular=["invalid", "3.25"], extra=1))
    pd.testing.assert_frame_equal(db.read(), saved)
    with pytest.raises(ValueError, match="unique"):
        db.upsert(pd.concat([current, current]))
    pd.testing.assert_frame_equal(db.read(), saved)
    db.upsert(current.drop(columns="crude"))
    assert db.read()["crude"].isna().all()


def test_partial_fred_fills_only_missing_dates_from_eia(monkeypatch, tmp_path):
    dates = pd.date_range("2026-03-02", periods=4, freq="W-MON")
    monkeypatch.setattr(backfill, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(backfill, "fetch_gas_history_fred",
                        lambda *_: pd.Series([3.0, np.nan, 3.3], index=dates[:3]))
    calls = []

    def eia(start, end):
        calls.append((start, end))
        return pd.Series([99.0, 3.1, 99.0], index=dates[:3])

    monkeypatch.setattr(backfill, "fetch_gas_history_eia_api", eia)
    assert backfill.fetch_gas_history_master("2026-03-02", "2026-03-23", dates).tolist() == [3., 3.1, 3.3]
    assert calls == [("2026-03-09", "2026-03-23")]
    backfill.fetch_gas_history_master("2026-03-02", "2026-03-23", dates[[0, 2]])
    assert len(calls) == 1


def _holiday_row(**changes):
    return {
        "schema_version": "V2_RELEASE_LEDGER", "decision_date": "2026-09-09",
        "anchor_week": "2026-09-07", "target_date": "2026-09-14",
        "run_utc": "2026-09-09T14:00:00Z", "is_live_forecast": 1,
        "pipeline_run_id": "00012", "source_code_sha": "c" * 40,
        "pred_fusion": 3.9, "pred_persistence": 3.9, **changes,
    }


@pytest.mark.parametrize(("decision", "issued", "expected"), [
    ("2026-09-08", "2026-09-08T21:00:00Z", False),
    ("2026-09-09", "2026-09-09T13:59:59Z", False),
    ("2026-09-09", "2026-09-09T14:00:00Z", True),
    ("2026-09-09", "2026-09-10T01:00:00Z", True),
])
def test_ledger_honors_the_eia_clock(decision, issued, expected):
    assert protocol_eligible_record(_holiday_row(decision_date=decision, run_utc=issued)) is expected


@pytest.mark.parametrize(("bad_price", "bad_date"), [(-1., "2026-09-14"), (4., "2026-09-07")])
def test_backfill_repairs_only_invalid_outcomes_and_is_idempotent(monkeypatch, bad_price, bad_date):
    monkeypatch.setattr(backfill, "eastern_now", lambda: pd.Timestamp("2026-09-16T15:00:00-04:00"))
    row = _holiday_row(actual=bad_price, actual_date=bad_date)
    prices = pd.Series([4.1], index=pd.to_datetime(["2026-09-14"]))
    first, matured, filled = backfill.backfill(pd.DataFrame([row]), prices)
    assert (matured, filled) == (1, 1)
    assert first.at[0, "actual"] == 4.1 and first.at[0, "actual_date"] == "2026-09-14"
    second, _, filled = backfill.backfill(first.copy(), prices * 2)
    assert filled == 0
    pd.testing.assert_frame_equal(first, second)


def test_candidate_and_published_forecasts_have_separate_paired_denominators():
    frame = pd.DataFrame({"actual": [4., 3., 5., 5.], "pred_candidate": [4.1, 3., np.nan, np.inf],
                          "pred_fusion": [3.5, 3., 4., 4.], "pred_persistence": [3.5, 3., 4., 4.]})
    report = attribution.candidate_comparison(frame)
    assert report["n_paired"] == 2
    assert report["candidate"]["mae"] == pytest.approx(.05)
    assert report["candidate"]["dir_acc"] == 1.
    assert report["persistence"]["mae"] == pytest.approx(.25)
    assert attribution.compute_all_time_metrics(frame)["dir_acc"] == .25
    empty = attribution.candidate_comparison(frame.drop(columns="pred_candidate"))
    assert empty["n_paired"] == 0
    assert np.isnan(empty["candidate"]["rmse"]) and np.isnan(empty["persistence"]["rmse"])


def test_future_outcomes_cannot_choose_past_fusion_members():
    n = 52
    actual = 4 + .1 * np.sin(np.arange(n))
    frame = pd.DataFrame({"actual": actual, "pred_persistence": actual + .6 + .1 * np.cos(np.arange(n)),
                          "pred_part2": actual + .2, "pred_part2b": actual - .05,
                          "fold": np.repeat([1, 2, 3, 4], 13)})
    assert eligible_fusion_columns(frame) == ["pred_part2", "pred_part2b"]
    first = prequential_fusion(frame)
    one = first["fold"].eq(1)
    np.testing.assert_allclose(first.loc[one, "pred_fusion"], frame.loc[one, "pred_part2"])
    assert (abs(first.loc[~one, "pred_fusion"] - frame.loc[~one, "pred_part2"]) > .1).all()
    changed = frame.copy()
    changed.loc[changed["fold"] >= 3, "actual"] = changed.loc[changed["fold"] >= 3, "pred_persistence"]
    assert eligible_fusion_columns(changed) == ["pred_part2"]
    second = prequential_fusion(changed)
    np.testing.assert_allclose(first.loc[first.fold <= 3, "pred_fusion"], second.loc[second.fold <= 3, "pred_fusion"])
    dated = frame.assign(week_date=pd.date_range("2024-01-01", periods=n, freq="W-MON"),
                         fold=np.tile([1, 2, 3, 4], 13))
    assert not aligned_oof(dated, dated)


def test_command_line_bootstrap_never_installs_packages(monkeypatch):
    monkeypatch.setattr(gas_colab, "IN_COLAB", False)
    monkeypatch.setattr(gas_colab.subprocess, "run", lambda *_a, **_k: pytest.fail("Unexpected pip call"))
    gas_colab.initialize(["unavailable-package", "scikit-learn"])


def test_lstm_can_replay_an_earlier_xgb_gate_without_a_current_recommendation(tmp_path, monkeypatch):
    monkeypatch.delenv("GASPRICE_FORCE_LSTM", raising=False)
    monkeypatch.setenv("GASPRICE_PIPELINE_RUN_ID", "this-run")
    path = tmp_path / "gas_part2b_summary.json"
    summary = {"pipeline_run_id": "this-run", "validation_protocol": NESTED_PROTOCOL,
               "xgb_sleeve_recommended": False, "lstm_needed_for_prior_folds": True}
    path.write_text(json.dumps(summary))
    assert lstm.part2b_gate_passed(tmp_path)[0]
    path.write_text(json.dumps({**summary, "pipeline_run_id": "old-run"}))
    assert not lstm.part2b_gate_passed(tmp_path)[0]
