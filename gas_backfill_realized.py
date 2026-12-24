#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gas_backfill_realized.py
=========================
Canonical realized price backfill for the GasPriceForecast stack.

Behavior
--------
- Mounts Google Drive when running in Colab
- Reads the canonical prediction_log.csv from artifacts_part3/
- For each matured row, fetches the released EIA actual for its target Monday
  weekly gas price (GASREGCOVW via FRED or EIA API)
- Computes MAE, MAPE, direction_correct for each backfilled row
- Writes updated prediction_log.csv back in place

Maturity rule
-------------
A prediction matures at the target survey's scheduled EIA publication time.
EIA publishes Monday observations around 10 a.m. Eastern on Tuesday, or on
Wednesday after a government holiday. Rows are scored only on their exact
target date; nearby observations are never substituted.

Usage
-----
  python gas_backfill_realized.py            # normal run
  python gas_backfill_realized.py --dry-run  # audit only, no write
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gas_time_contract import (
    assert_immutable_prediction_inputs, eastern_now, protocol_eligible_record,
    read_prediction_log, write_prediction_log_atomic,
)
from gas_release_schedule import observation_is_released

# ── Colab / environment detection ─────────────────────────────────────────────
_IN_COLAB = "google.colab" in sys.modules
_DRIVE_ROOT = os.environ.get(
    "GASPRICE_ROOT",
    "/content/drive/MyDrive/GasPriceForecast" if _IN_COLAB
    else os.path.join(os.path.expanduser("~"), "GasPriceForecast"),
)


def maybe_mount_drive() -> bool:
    try:
        from google.colab import drive
        mount_root = Path("/content/drive")
        if not (mount_root / "MyDrive").exists():
            drive.mount(str(mount_root), force_remount=False)
        else:
            print("Drive already mounted.")
        return True
    except Exception:
        return False


IN_COLAB = maybe_mount_drive()


def resolve_project_dir() -> Path:
    env_root = os.environ.get("GASPRICE_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    if IN_COLAB:
        return Path("/content/drive/MyDrive/GasPriceForecast")
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd().resolve()


PROJECT_DIR = resolve_project_dir()
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("GASPRICE_ROOT", str(PROJECT_DIR))

PREDLOG_PATH = PROJECT_DIR / "artifacts_part3" / "prediction_log.csv"

# ── API availability ───────────────────────────────────────────────────────────
try:
    from fredapi import Fred
    HAVE_FRED = True
except Exception:
    Fred = None
    HAVE_FRED = False

try:
    import requests
    HAVE_REQUESTS = True
except Exception:
    requests = None
    HAVE_REQUESTS = False

# EIA FRED series for U.S. average regular gas price
from gas_source_contract import (
    EIA_TARGET_SERIES, FRED_TARGET_SERIES, OBSERVATION_CONTRACT, eia_price_records, observed_monday_prices,
)
from gas_time_contract import sha256_file

EIA_FRED_SERIES = FRED_TARGET_SERIES
EIA_API_SERIES = EIA_TARGET_SERIES


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_float(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def _to_date(s) -> Optional[pd.Timestamp]:
    try:
        return pd.to_datetime(s).normalize()
    except Exception:
        return None


# ── Price history fetchers ─────────────────────────────────────────────────────

def fetch_gas_history_fred(start: str, end: str) -> pd.Series:
    """Fetch EIA weekly gas prices via FRED (GASREGCOVW)."""
    if not HAVE_FRED:
        print("[Backfill] fredapi not installed.")
        return pd.Series(dtype=float)

    key = os.environ.get("FRED_API_KEY", "").strip()
    if not key:
        print("[Backfill] FRED_API_KEY not set — cannot fetch via FRED.")
        return pd.Series(dtype=float)

    try:
        fred = Fred(api_key=key)
        raw = fred.get_series(EIA_FRED_SERIES, observation_start=start, observation_end=end)
        raw = observed_monday_prices(raw)
        print(f"[Backfill] FRED: {len(raw)} weekly gas price obs "
              f"({raw.index.min().date()} -> {raw.index.max().date()})")
        return raw
    except Exception as e:
        print(f"[Backfill] FRED fetch failed: {e}")
        return pd.Series(dtype=float)


def fetch_gas_history_eia_api(start: str, end: str) -> pd.Series:
    """Fetch EIA weekly gas prices via EIA API v2 (fallback)."""
    if not HAVE_REQUESTS:
        return pd.Series(dtype=float)

    key = os.environ.get("EIA_API_KEY", "").strip()
    if not key:
        print("[Backfill] EIA_API_KEY not set — skipping EIA API fallback.")
        return pd.Series(dtype=float)

    try:
        url = f"https://api.eia.gov/v2/seriesid/{EIA_API_SERIES}"
        params = {
            "api_key": key,
            "start": start,
            "end": end,
            "length": 5000,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
        }
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        rows = data.get("response", {}).get("data", [])
        if not rows:
            return pd.Series(dtype=float)

        return eia_price_records(rows, EIA_API_SERIES)
    except Exception as e:
        print(f"[Backfill] EIA API fetch failed: {e}")
        return pd.Series(dtype=float)


def fetch_gas_history_master(start: str, end: str, target_dates=None) -> pd.Series:
    """Use FRED first, then EIA for missing target Mondays, then verified local history."""
    dates = pd.date_range(start, end, freq="W-MON") if target_dates is None else target_dates
    required = pd.DatetimeIndex(dates)
    authoritative = observed_monday_prices(fetch_gas_history_fred(start, end)).dropna()
    missing = required.difference(authoritative.index)
    if len(missing):
        supplemental = fetch_gas_history_eia_api(
            missing.min().date().isoformat(), missing.max().date().isoformat()
        )
        authoritative = authoritative.combine_first(observed_monday_prices(supplemental).dropna())

    local = pd.Series(dtype=float)
    master_path = PROJECT_DIR / "artifacts_part0" / "gas_weekly_master.parquet"
    # Older masters may contain forward-filled prices. Only a hash-verified
    # exact-observation producer can supply an otherwise unavailable outcome.
    verified_local = False
    if master_path.exists():
        try:
            part0 = json.loads((master_path.parent / "part0_summary.json").read_text(encoding="utf-8"))
            producer = part0
            part0c_path = master_path.parent / "part0c_summary.json"
            if part0c_path.exists():
                part0c = json.loads(part0c_path.read_text(encoding="utf-8"))
                if part0c.get("pipeline_run_id") == part0.get("pipeline_run_id"):
                    producer = part0c
            verified_local = (
                part0.get("price_observation_contract") == OBSERVATION_CONTRACT
                and producer.get("master_parquet_sha256") == sha256_file(master_path)
            )
        except (OSError, ValueError, TypeError):
            pass
    if verified_local:
        try:
            frame = pd.read_parquet(
                master_path, columns=["week_date", "gas_us_avg"]
            )
            frame["week_date"] = pd.to_datetime(
                frame["week_date"], errors="coerce"
            ).dt.normalize()
            local = observed_monday_prices(
                frame.dropna(subset=["week_date", "gas_us_avg"])
                .set_index("week_date")["gas_us_avg"]
                .astype(float)
            )
            lower, upper = pd.to_datetime(start), pd.to_datetime(end)
            local = local[(local.index >= lower) & (local.index <= upper)]
            if not local.empty:
                print(
                    f"[Backfill] Local history: {len(local)} observations "
                    f"({local.index.min().date()} -> {local.index.max().date()})"
                )
        except Exception as exc:
            print(f"[Backfill] Master parquet read failed: {exc}")

    if authoritative.empty:
        return local
    authoritative = authoritative[~authoritative.index.duplicated(keep="last")]
    # Current authoritative values win; local data only supply older history.
    return authoritative.combine_first(local).sort_index()


# ── Backfill logic ─────────────────────────────────────────────────────────────

def _lookup_price(
    price_map: Dict[pd.Timestamp, float], d: pd.Timestamp
) -> Optional[float]:
    """Return only the observation for the exact EIA target Monday."""
    return price_map.get(d.normalize())


def _has_exact_actual(row, target_date: pd.Timestamp) -> bool:
    price = _safe_float(row.get("actual"))
    return np.isfinite(price) and price > 0 and _to_date(row.get("actual_date")) == target_date


def backfill(
    df: pd.DataFrame,
    price_history: pd.Series,
    force: bool = False,
    *,
    as_of: datetime | None = None,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Fill actual realized prices into matured prediction log rows.
    Returns (updated_df, matured_count, newly_backfilled_count).

    Preserve valid existing outcomes unless forced. Score direction from the
    persistence price recorded at issue time, even when intervening weeks are missing.
    """
    as_of = eastern_now() if as_of is None else as_of
    # Build date -> price lookup
    price_map: Dict[pd.Timestamp, float] = {
        idx.normalize(): float(val)
        for idx, val in price_history.items()
        if np.isfinite(float(val)) and float(val) > 0
    }

    matured_count = 0
    newly_backfilled = 0

    # FIX (Audit 2026-08): pandas 2.x refuses to assign a date STRING into an
    # all-NaN float64 column (the dtype 'actual_date' acquires on CSV
    # round-trip when every value is empty). Ensure the columns this loop
    # writes exist with assignment-compatible dtypes up front.
    for col in ("actual", "mae", "rmse", "mape", "direction_correct"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "actual_date" not in df.columns:
        df["actual_date"] = pd.Series([pd.NA] * len(df), dtype=object)
    elif df["actual_date"].dtype != object:
        df["actual_date"] = df["actual_date"].astype(object)

    order = pd.to_datetime(df.get("target_date"), errors="coerce").sort_values().index
    for idx in order:
        row = df.loc[idx]
        target_date = _to_date(row.get("target_date"))
        if not protocol_eligible_record(row):
            print(
                f"[Backfill] Skipping protocol-ineligible row at index {idx}: "
                f"decision={row.get('decision_date')} target={row.get('target_date')}"
            )
            continue
        if not observation_is_released(target_date.date(), as_of):
            continue

        matured_count += 1

        already_done = _has_exact_actual(row, target_date)
        if already_done and not force:
            continue

        realized_price = _lookup_price(price_map, target_date)
        if realized_price is None:
            continue

        df.at[idx, "actual"] = realized_price
        df.at[idx, "actual_date"] = target_date.strftime("%Y-%m-%d")

        # Compute error metrics
        pred_fusion = _safe_float(row.get("pred_fusion", np.nan))
        if np.isfinite(pred_fusion):
            abs_err = abs(realized_price - pred_fusion)
            df.at[idx, "mae"] = round(abs_err, 4)
            df.at[idx, "rmse"] = round(abs_err, 4)   # single-row RMSE = MAE
            if realized_price != 0:
                df.at[idx, "mape"] = round(abs_err / abs(realized_price) * 100, 4)

        # Direction accuracy vs the prior EIA week's realized price
        prior_price = _safe_float(row.get("pred_persistence"))
        if np.isfinite(prior_price) and np.isfinite(pred_fusion):
            true_dir = np.sign(realized_price - prior_price)
            pred_dir = np.sign(pred_fusion - prior_price)
            df.at[idx, "direction_correct"] = float(int(true_dir == pred_dir))

        if not already_done:
            newly_backfilled += 1

    return df, matured_count, newly_backfilled


# ── Audit summary ──────────────────────────────────────────────────────────────

def audit_paths() -> List[Tuple[str, Path, bool]]:
    artifacts = {
        "PREDLOG":         "artifacts_part3/prediction_log.csv",
        "PART3_FUSION":    "artifacts_part3/gas_fusion_tape.parquet",
        "PART2_SUMMARY":   "artifacts_part2/gas_part2_summary.json",
        "PART2B_SUMMARY":  "artifacts_part2b/gas_part2b_summary.json",
        "PART2A_SUMMARY":  "artifacts_part2a/gas_part2a_summary.json",
        "PART9_REPORT":    "artifacts_part9/live_attribution_report.json",
        "MASTER_PARQUET":  "artifacts_part0/gas_weekly_master.parquet",
    }
    rows = []
    for label, rel in artifacts.items():
        path = PROJECT_DIR / rel
        rows.append((label, path, path.exists()))
    return rows


# ── Main ───────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Backfill realized EIA gas prices into prediction log.")
    parser.add_argument("--dry-run", action="store_true", help="Audit only — no file write")
    parser.add_argument("--force", action="store_true", help="Re-backfill already-filled rows")
    args = parser.parse_args(argv)

    print(f"[Backfill] ROOT: {PROJECT_DIR}")
    print(f"[Backfill] IN_COLAB: {IN_COLAB}")
    print(f"[Backfill] Prediction log: {PREDLOG_PATH}")
    print(f"[Backfill] Dry run: {args.dry_run}")
    print()

    print("=== ARTIFACT AUDIT ===")
    for label, path, exists in audit_paths():
        status = "OK" if exists else "MISSING"
        print(f"  {label}: {status} ({path})")
    print()

    if not PREDLOG_PATH.exists():
        print("[Backfill] ERROR: prediction_log.csv not found. Run gas_part3 first.")
        return 1

    df = read_prediction_log(PREDLOG_PATH)
    if df.empty:
        print("[Backfill] WARN: prediction_log.csv is empty.")
        return 0

    print(f"[Backfill] Prediction log: {len(df)} rows")

    # Determine date range to fetch
    if "target_date" not in df.columns:
        print("[Backfill] ERROR: 'target_date' column missing from prediction log.")
        return 1

    as_of = eastern_now()
    needed = set()
    for row in df.to_dict(orient="records"):
        if protocol_eligible_record(row):
            target = _to_date(row["target_date"])
            if observation_is_released(target.date(), as_of) and (args.force or not _has_exact_actual(row, target)):
                needed.add(target)
    if not needed:
        print("[Backfill] No eligible target requires an outcome refresh.")
        return 0

    start_str, end_str = (date.date().isoformat() for date in (min(needed), max(needed)))
    print(f"[Backfill] Fetching {len(needed)} target Mondays from {start_str} to {end_str}...")
    price_history = fetch_gas_history_master(start_str, end_str, sorted(needed))

    if price_history.empty:
        print("[Backfill] WARN: No price history fetched. Check API keys.")
        print("[Backfill] Set FRED_API_KEY or EIA_API_KEY environment variable.")
        return 1

    pending = sorted(needed.difference(price_history.dropna().index))
    if pending:
        print("[Backfill] No exact observation available for: " +
              ", ".join(date.date().isoformat() for date in pending))
    latest_price = pd.Timestamp(price_history.index.max()).date()
    print(f"[Backfill] Latest realized price: ${float(price_history.iloc[-1]):.3f}/gal "
          f"on {latest_price}")

    # Backfill
    df_updated, matured, newly = backfill(df.copy(deep=True), price_history, force=args.force, as_of=as_of)
    assert_immutable_prediction_inputs(df, df_updated)

    # Summary stats
    realized_mask = pd.to_numeric(df_updated.get("actual", pd.Series(dtype=float)),
                                  errors="coerce").notna()
    realized_count = int(realized_mask.sum())

    print()
    print("=== BACKFILL SUMMARY ===")
    print(f"  Total rows in log:     {len(df_updated)}")
    print(f"  Matured rows found:    {matured}")
    print(f"  Newly backfilled:      {newly}")
    print(f"  Total with actuals:    {realized_count}")
    print(f"  Latest price date:     {latest_price}")

    if realized_count > 0:
        actuals = pd.to_numeric(df_updated["actual"], errors="coerce").dropna()
        preds   = pd.to_numeric(df_updated.get("pred_fusion", pd.Series(dtype=float)),
                                 errors="coerce")
        mask = actuals.notna() & preds.notna()
        if mask.sum() >= 2:
            errors = (actuals[mask] - preds[mask]).abs()
            print(f"  Running MAE:           ${errors.mean():.4f}/gal")
            print(f"  Running MAPE:          "
                  f"{(errors / actuals[mask].abs()).mean() * 100:.2f}%")

    if args.dry_run:
        print()
        print("[Backfill] DRY RUN — no file written. Remove --dry-run to apply.")
        return 0

    # Validate the complete serialized result before replacing the canonical log.
    write_prediction_log_atomic(df_updated, PREDLOG_PATH)
    print(f"\n[Backfill] Prediction log written -> {PREDLOG_PATH}")

    print("[Backfill] Round-trip verification passed.")
    print("\n[Backfill] Backfill complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
