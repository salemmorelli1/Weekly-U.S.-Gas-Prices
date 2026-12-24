#!/usr/bin/env python3
"""Stage and verify the small, reviewable dashboard release surface."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from gas_release_schedule import EASTERN, expected_release_at

SCHEMA = "GAS_RELEASE_MANIFEST_V1"

REQUIRED_SOURCES = (
    "artifacts_part0/part0_summary.json",
    "artifacts_part0/part0c_summary.json",
    "artifacts_part1/part1_summary.json",
    "artifacts_part2/gas_part2_summary.json",
    "artifacts_part2/gas_forecast_tape.csv",
    "artifacts_part2/gas_oof_predictions.csv",
    "artifacts_part3/gas_part3_summary.json",
    "artifacts_part3/pipeline_status.json",
    "artifacts_part3/prediction_log.csv",
    "artifacts_part3/gas_fusion_oof.csv",
    "artifacts_part6/gas_regime_meta.json",
    "artifacts_part9/live_attribution_report.json",
    "artifacts_part9/live_attribution_tape.csv",
)

OPTIONAL_SOURCES = (
    "artifacts_part2a/gas_part2a_summary.json",
    "artifacts_part2b/gas_part2b_summary.json",
)


def sha256_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(
            handle,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-standard JSON constant {token} in {path}")
            ),
        )
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _require_equal(label: str, values: list[str]) -> str:
    cleaned = [str(value).strip() if value is not None else "" for value in values]
    if not cleaned[0] or len(set(cleaned)) != 1:
        raise ValueError(f"{label} disagree: {cleaned}")
    return cleaned[0]


def validate_release(root: Path) -> dict[str, str]:
    """Validate run, date, and immutable-ledger agreement before staging."""
    from gas_time_contract import read_prediction_log

    p0 = _load_json(root / "artifacts_part0/part0_summary.json")
    p0c = _load_json(root / "artifacts_part0/part0c_summary.json")
    p1 = _load_json(root / "artifacts_part1/part1_summary.json")
    p2 = _load_json(root / "artifacts_part2/gas_part2_summary.json")
    p3 = _load_json(root / "artifacts_part3/gas_part3_summary.json")
    p6 = _load_json(root / "artifacts_part6/gas_regime_meta.json")
    p9 = _load_json(root / "artifacts_part9/live_attribution_report.json")
    status = _load_json(root / "artifacts_part3/pipeline_status.json")

    run_id = _require_equal(
        "pipeline run IDs",
        [
            p0.get("pipeline_run_id", ""),
            p0c.get("pipeline_run_id", ""),
            p1.get("pipeline_run_id", ""),
            p2.get("pipeline_run_id", ""),
            p3.get("pipeline_run_id", ""),
            p6.get("pipeline_run_id", ""),
            p9.get("pipeline_run_id", ""),
            status.get("pipeline_run_id", ""),
        ],
    )

    latest = p3.get("latest_prediction", {})
    source_date = _require_equal(
        "source observation dates",
        [
            p0.get("freshness", {}).get("latest_week", ""),
            p2.get("forecast_anchor_week", ""),
            latest.get("anchor_week", ""),
            status.get("source_observation_date", ""),
        ],
    )
    target_date = _require_equal(
        "forecast target dates",
        [
            p0.get("freshness", {}).get("forecast_target_week", ""),
            p2.get("forecast_target_week", ""),
            latest.get("target_date", ""),
            status.get("target_date", ""),
        ],
    )

    log_path = root / "artifacts_part3/prediction_log.csv"
    ledger = read_prediction_log(log_path)
    target_rows = ledger.loc[
        ledger["target_date"].astype(str).str.strip().eq(target_date)
    ]
    if len(target_rows) != 1:
        raise ValueError(
            f"immutable ledger must contain one row for {target_date}; found {len(target_rows)}"
        )
    row = target_rows.iloc[0]
    prediction_run_id = _require_equal(
        "published prediction run IDs",
        [
            row.get("pipeline_run_id", ""),
            latest.get("pipeline_run_id", ""),
            status.get("prediction_pipeline_run_id", ""),
        ],
    )
    if str(row.get("anchor_week", "")) != source_date:
        raise ValueError("ledger anchor does not match release source date")
    if int(row.get("protocol_eligible", 0)) != 1:
        raise ValueError("latest ledger row is not protocol eligible")

    return {
        "pipeline_run_id": run_id,
        "prediction_pipeline_run_id": prediction_run_id,
        "source_observation_date": source_date,
        "target_date": target_date,
        "operator_validated": str(bool(p3.get("operator_validated", False))).lower(),
        "publication_mode": str(p3.get("publication_mode", "")),
    }


def stage_release(root: Path) -> Path:
    from gas_time_contract import strict_json_dump

    metadata = validate_release(root)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for relative in REQUIRED_SOURCES:
        source = root / relative
        if not source.is_file():
            raise FileNotFoundError(f"required release file missing: {relative}")
        destination = data_dir / source.name
        shutil.copy2(source, destination)
        staged.append(destination)

    for relative in OPTIONAL_SOURCES:
        source = root / relative
        destination = data_dir / source.name
        if not source.is_file():
            destination.unlink(missing_ok=True)
            continue
        if source.suffix == ".json":
            summary = _load_json(source)
            if str(summary.get("pipeline_run_id", "")) != metadata["pipeline_run_id"]:
                destination.unlink(missing_ok=True)
                continue
        shutil.copy2(source, destination)
        staged.append(destination)

    manifest = {
        "schema_version": SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
        "files": {
            path.name: {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(staged)
        },
    }
    manifest_path = data_dir / "release_manifest.json"
    strict_json_dump(manifest, manifest_path)
    verify_published_release(root)
    return manifest_path


def stage_backfill(root: Path) -> Path:
    """Refresh only realized-evidence files and re-hash the release surface."""
    from gas_time_contract import assert_immutable_prediction_inputs, read_prediction_log, strict_json_dump

    manifest_path = root / "data/release_manifest.json"
    manifest = verify_manifest(root)
    data_dir = manifest_path.parent
    sources = (
        root / "artifacts_part3/prediction_log.csv",
        root / "artifacts_part9/live_attribution_report.json",
        root / "artifacts_part9/live_attribution_tape.csv",
    )
    # Updating realized values must not silently re-sign a rewritten forecast.
    prior = read_prediction_log(data_dir / "prediction_log.csv")
    updated = read_prediction_log(sources[0])
    assert_immutable_prediction_inputs(prior, updated)
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(f"backfill release file missing: {source}")
        shutil.copy2(source, data_dir / source.name)

    report = _load_json(root / "artifacts_part9/live_attribution_report.json")
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["last_backfill_run_id"] = str(report.get("pipeline_run_id", ""))
    files = {
        path.name: {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(data_dir.iterdir())
        if path.is_file() and path.name != manifest_path.name
    }
    manifest["files"] = files
    strict_json_dump(manifest, manifest_path)
    verify_manifest(root)
    return manifest_path


def verify_manifest(root: Path) -> dict[str, Any]:
    manifest_path = root / "data/release_manifest.json"
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA:
        raise ValueError("unsupported release-manifest schema")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("release manifest has no files")
    data_dir = root / "data"
    listed = set(files)
    present = {
        path.name
        for path in data_dir.iterdir()
        if path.name != manifest_path.name
    }
    if listed != present:
        missing = sorted(listed - present)
        unlisted = sorted(present - listed)
        raise ValueError(
            "release manifest file set mismatch: "
            f"missing={missing}, unlisted={unlisted}"
        )
    required = {Path(path).name for path in REQUIRED_SOURCES}
    optional = {Path(path).name for path in OPTIONAL_SOURCES}
    # The first V1 publications predate the addition of fusion fold evidence.
    if "gas_fusion_oof.csv" not in listed and "gas_part3_summary.json" in listed:
        governance = _load_json(data_dir / "gas_part3_summary.json")
        if governance.get("script_version") == "GAS_PART3_V2_IMMUTABLE_LEDGER":
            required.remove("gas_fusion_oof.csv")
    missing, unexpected = required - listed, listed - required - optional
    if missing or unexpected:
        raise ValueError(f"release manifest file set mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for filename, record in files.items():
        if not isinstance(record, dict):
            raise ValueError(f"invalid manifest record: {filename}")
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"manifest file missing: data/{filename}")
        if sha256_file(path) != str(record.get("sha256", "")):
            raise ValueError(f"manifest hash mismatch: data/{filename}")
        if path.stat().st_size != int(record.get("size_bytes", -1)):
            raise ValueError(f"manifest size mismatch: data/{filename}")
        if path.suffix == ".json":
            _load_json(path)
    return manifest


def _verify_issued_forecast(row: dict, latest: dict) -> None:
    for field in ("decision_date", "anchor_week", "pipeline_run_attempt", "source_code_sha", "confidence"):
        _require_equal(field, [row[field], latest[field]])
    issued = datetime.fromisoformat(row["run_utc"])
    anchor = date.fromisoformat(row["anchor_week"])
    decision = date.fromisoformat(row["decision_date"])
    target = date.fromisoformat(row["target_date"])
    if (issued.tzinfo is None or issued < expected_release_at(anchor) or issued.astimezone(EASTERN).date() != decision
            or target != anchor + timedelta(days=7) or decision >= target):
        raise ValueError("issued forecast dates disagree with the EIA release calendar")
    if (row["schema_version"] != "V2_RELEASE_LEDGER" or float(row["protocol_eligible"]) != 1
            or float(row["is_live_forecast"]) != 1 or latest["is_live_forecast"] != 1):
        raise ValueError("published ledger lacks a successful prospective forecast")
    validated = latest["operator_validated"]
    if type(validated) is not bool or float(row["operator_validated"]) != int(validated):
        raise ValueError("issued forecast validation flags disagree")
    for field in ("pred_fusion", "pred_candidate", "pred_persistence"):
        value = float(row[field])
        if not math.isfinite(value) or value <= 0 or latest[field] != value:
            raise ValueError(f"published {field} disagrees with the issued ledger")
    if not validated and latest["pred_fusion"] != latest["pred_persistence"]:
        raise ValueError("unvalidated forecast differs from its issued persistence price")


def verify_published_release(root: Path) -> dict[str, Any]:
    """Verify what the dashboard publishes and what the next writer will read."""
    manifest = verify_manifest(root)
    data = root / "data"
    for name in ("pipeline_status.json", "gas_part3_summary.json", "prediction_log.csv"):
        if sha256_file(root / "artifacts_part3" / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"canonical and published {name} disagree")
    status = _load_json(data / "pipeline_status.json")
    governance = _load_json(data / "gas_part3_summary.json")
    observations = _load_json(data / "part0_summary.json")
    model = _load_json(data / "gas_part2_summary.json")
    latest = governance["latest_prediction"]
    if status["status"] != "SUCCESS":
        raise ValueError("published release status must be SUCCESS")
    _require_equal("published source weeks", [
        manifest["source_observation_date"], status["source_observation_date"], latest["anchor_week"],
        observations["freshness"]["latest_week"], model["forecast_anchor_week"],
    ])
    target = _require_equal("published target weeks", [
        manifest["target_date"], status["target_date"], latest["target_date"],
        observations["freshness"]["forecast_target_week"], model["forecast_target_week"],
    ])
    with (data / "prediction_log.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["target_date"] == target]
    if len(rows) != 1:
        raise ValueError(f"published ledger must contain exactly one row for {target}, found {len(rows)}")
    row = rows[0]
    _verify_issued_forecast(row, latest)
    _require_equal("issued run IDs", [
        manifest["prediction_pipeline_run_id"], status["prediction_pipeline_run_id"], latest["pipeline_run_id"], row["pipeline_run_id"],
    ])
    validated = latest["operator_validated"]
    _require_equal("publication modes", [
        "VALIDATED_CANDIDATE" if validated else "FAIL_CLOSED_PERSISTENCE",
        manifest["publication_mode"], status["publication_mode"], governance["publication_mode"],
        latest["publication_mode"], row["publication_mode"],
    ])
    if (status["operator_validated"] is not validated or governance["operator_validated"] is not validated
            or manifest["operator_validated"] != str(validated).lower()):
        raise ValueError("published forecast validation flags disagree")
    run_id = _require_equal("release run IDs", [
        manifest["pipeline_run_id"], status["pipeline_run_id"], governance["pipeline_run_id"],
        observations["pipeline_run_id"], model["pipeline_run_id"],
    ])
    other_summaries = ["part0c_summary.json", "part1_summary.json", "gas_regime_meta.json"]
    other_summaries.extend(Path(path).name for path in OPTIONAL_SOURCES if Path(path).name in manifest["files"])
    for name in other_summaries:
        _require_equal(f"{name} run IDs", [run_id, _load_json(data / name)["pipeline_run_id"]])
    attribution = _load_json(data / "live_attribution_report.json")
    _require_equal("attribution run IDs", [manifest.get("last_backfill_run_id", run_id), attribution["pipeline_run_id"]])
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage", "backfill", "verify"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.expanduser().resolve()

    if args.command == "stage":
        path = stage_release(root)
        print(f"Release staged and verified: {path}")
    elif args.command == "backfill":
        path = stage_backfill(root)
        print(f"Backfill release staged and verified: {path}")
    else:
        verify_published_release(root)
        print(f"Release manifest verified: {root / 'data/release_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
