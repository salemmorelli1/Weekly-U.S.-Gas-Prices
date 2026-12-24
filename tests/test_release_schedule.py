"""Real holiday/date regressions for the production release preflight."""

import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

import gas_release_schedule as schedule
import gas_release_manifest as release
import gas_run_weekly_prediction as runner

ROOT = Path(__file__).resolve().parents[1]


def workflow_bash():
    """Use Git for Windows Bash, avoiding the unrelated System32 WSL launcher."""
    if os.name == "nt":
        git = shutil.which("git")
        assert git is not None, "Git for Windows is required for workflow verification"
        git_path = Path(git)
        candidates = [git_path.with_name("bash.exe")]
        candidates.extend(parent / "bin/bash.exe" for parent in list(git_path.parents)[:3])
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        raise AssertionError("Could not locate Git for Windows Bash beside git.exe")
    bash = shutil.which("bash")
    assert bash is not None, "Bash is required for workflow verification"
    return bash


@pytest.mark.parametrize(
    "clock",
    [
        "2026-10-13T16:46:00-04:00",  # Actual failed production run.
        "2026-10-14T09:59:00-04:00",  # Holiday release not due yet.
        "2026-10-06T09:59:00-04:00",  # Ordinary Tuesday before publication.
        "2026-10-14T01:00:00+00:00",  # Still the pre-release Tuesday in Eastern.
    ],
)
def test_direct_runner_skips_unpublished_release(clock):
    assert not runner.is_release_day(datetime.fromisoformat(clock))


@pytest.mark.parametrize(
    "clock",
    [
        "2026-10-14T11:30:00-04:00",
        "2026-10-06T11:30:00-04:00",
        "2027-01-26T11:30:00-05:00",  # First ordinary Tuesday beyond the previous schedule.
        "2025-01-21T11:30:00-05:00",  # EIA's explicit Tuesday exception.
    ],
)
def test_direct_runner_accepts_due_release(clock):
    assert runner.is_release_day(datetime.fromisoformat(clock))


@pytest.mark.parametrize(
    ("reference", "release"),
    [
        ("2025-01-20", "2025-01-21"),
        ("2025-02-17", "2025-02-18"),
        ("2025-05-26", "2025-05-28"),
        ("2025-09-01", "2025-09-03"),
        ("2025-10-13", "2025-10-15"),
        ("2025-11-10", "2025-11-12"),
        ("2026-01-19", "2026-01-21"),
        ("2026-02-16", "2026-02-18"),
        ("2026-05-25", "2026-05-27"),
        ("2026-09-07", "2026-09-09"),
        ("2026-10-12", "2026-10-14"),
        ("2027-01-18", "2027-01-20"),
        ("2027-02-15", "2027-02-17"),
        ("2027-05-31", "2027-06-02"),
        ("2027-07-05", "2027-07-07"),
        ("2027-09-06", "2027-09-08"),
        ("2027-10-11", "2027-10-13"),
        ("2028-01-17", "2028-01-19"),
    ],
)
def test_published_eia_exceptions(reference, release):
    expected = schedule.expected_release_at(date.fromisoformat(reference))
    assert expected.date() == date.fromisoformat(release)
    assert expected.hour == 10 and expected.minute == 0


@pytest.mark.parametrize(
    ("clock", "due", "release_at"),
    [
        ("2026-10-14T13:59:59+00:00", False, "2026-10-14T10:00:00-04:00"),
        ("2026-10-14T14:00:00+00:00", True, "2026-10-14T10:00:00-04:00"),
        ("2026-11-03T14:59:59+00:00", False, "2026-11-03T10:00:00-05:00"),
        ("2026-11-03T15:00:00+00:00", True, "2026-11-03T10:00:00-05:00"),
    ],
)
def test_release_clock_uses_eastern_and_dst(clock, due, release_at):
    result = schedule.decide_release_run(now=datetime.fromisoformat(clock))
    assert result.run is due
    assert result.scheduled_release_at_eastern == release_at


@pytest.mark.parametrize("reference", ["2024-12-30", "2028-01-24", "2026-10-13"])
def test_unreviewed_or_non_monday_calendar_is_rejected(reference):
    with pytest.raises(ValueError):
        schedule.expected_release_at(date.fromisoformat(reference))


def test_naive_clock_is_rejected():
    with pytest.raises(ValueError, match="timezone"):
        schedule.decide_release_run(now=datetime(2026, 10, 14, 11, 30))


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="unrecognized"):
        schedule.decide_release_run(
            now=datetime.fromisoformat("2026-10-14T11:30:00-04:00"),
            event_name="schedule",
            schedule_expression="30 11 * * 4",
        )


CURRENT_STATUS = {
    "status": "SUCCESS",
    "source_observation_date": "2026-10-12",
    "target_date": "2026-10-19",
}


@pytest.mark.parametrize(
    ("clock", "cron", "event", "status", "due"),
    [
        ("2026-10-13T16:46:00-04:00", "30 11 * * 2", "schedule", None, False),
        ("2026-10-14T11:30:00-04:00", "30 11 * * 3", "schedule", None, True),
        ("2026-10-14T11:30:00-04:00", "30 11 * * 3", "schedule", CURRENT_STATUS, None),
        ("2026-10-13T16:46:00-04:00", "", "workflow_dispatch", None, False),
        ("2026-10-14T11:30:00-04:00", "", "workflow_dispatch", CURRENT_STATUS, None),
        # Scheduler lateness must not turn a due source week into a silent skip.
        ("2026-10-15T11:30:00-04:00", "30 11 * * 2", "schedule", None, True),
        (
            "2026-10-14T11:30:00-04:00",
            "30 11 * * 3",
            "schedule",
            {**CURRENT_STATUS, "target_date": "2026-10-12"},
            None,
        ),
    ],
)
def test_actual_workflow_preflight_outputs(tmp_path, clock, cron, event, status, due):
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/weekly-production.yml").read_text()
    )
    step = next(
        s for s in workflow["jobs"]["forecast"]["steps"] if s.get("id") == "release"
    )
    command = "python gas_release_schedule.py"
    assert step["run"].count(command) == 1
    if status is not None:
        path = tmp_path / "artifacts_part3/pipeline_status.json"
        path.parent.mkdir()
        path.write_text(json.dumps(status), encoding="utf-8")
    script = step["run"].replace(
        command,
        " ".join(
            [
                shlex.quote(Path(sys.executable).as_posix()),
                shlex.quote((ROOT / "gas_release_schedule.py").as_posix()),
                "--root",
                shlex.quote(tmp_path.as_posix()),
                "--now",
                shlex.quote(clock),
            ]
        ),
    )
    output = tmp_path / "github-outputs"
    env = dict(
        os.environ,
        GITHUB_EVENT_NAME=event,
        SCHEDULE_EXPRESSION=cron,
        GITHUB_OUTPUT=str(output),
    )
    result = subprocess.run(
        [workflow_bash(), "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if due is None:
        # A status-only checkout must neither skip as published nor write over history.
        assert result.returncode == 2 and "release_manifest.json" in result.stderr
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
    decision = json.loads(result.stdout)
    assert decision["run"] is due
    assert decision["reference_week"] == "2026-10-12"
    assert decision["forecast_target_week"] == "2026-10-19"
    assert f"run={'true' if due else 'false'}" in output.read_text().splitlines()


def test_bootstrap_runs_without_site_packages(tmp_path):
    import tzdata

    env = dict(os.environ, PYTHONTZPATH=str(Path(tzdata.__file__).parent / "zoneinfo"))
    env.pop("GITHUB_OUTPUT", None)
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(ROOT / "gas_release_schedule.py"),
            "--root",
            str(tmp_path),
            "--event",
            "schedule",
            "--schedule",
            "30 11 * * 2",
            "--now",
            "2026-10-13T16:46:00-04:00",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["run"] is False


def test_malformed_status_fails_preflight(tmp_path):
    path = tmp_path / "artifacts_part3/pipeline_status.json"
    path.parent.mkdir()
    path.write_text("[]", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "gas_release_schedule.py"),
            "--root",
            str(tmp_path),
            "--now",
            "2026-10-14T11:30:00-04:00",
            "--event",
            "workflow_dispatch",
        ],
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 2
    assert "JSON object" in result.stderr


@pytest.fixture
def published(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    canonical = tmp_path / "artifacts_part3"
    canonical.mkdir()
    for name in ("pipeline_status.json", "gas_part3_summary.json", "prediction_log.csv"):
        shutil.copyfile(ROOT / "artifacts_part3" / name, canonical / name)
    return tmp_path


def test_verified_release_skips_once_and_allows_manual_and_new_week(published, monkeypatch):
    status = json.loads((published / "data/pipeline_status.json").read_text())
    source = date.fromisoformat(status["source_observation_date"])
    target = date.fromisoformat(status["target_date"])
    now = schedule.expected_release_at(source) + timedelta(days=1)
    output, summary = published / "output", published / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    options = ["--root", str(published), "--event", "schedule", "--schedule", "30 11 * * 3"]
    assert schedule.main([*options, "--now", now.isoformat()]) == 0
    assert "run=false" in output.read_text().splitlines()
    assert "already published" in summary.read_text() and str(target) in summary.read_text()
    assert schedule.main(["--root", str(published), "--event", "workflow_dispatch", "--now", now.isoformat()]) == 0
    assert schedule.main([*options, "--now", schedule.expected_release_at(target).isoformat()]) == 0
    assert output.read_text().splitlines().count("run=true") == 2


def test_pages_build_copies_only_a_verified_release(published):
    for name in ("gas_release_manifest.py", "gas_release_schedule.py", "index.html"):
        shutil.copyfile(ROOT / name, published / name)
    workflow = yaml.safe_load((ROOT / ".github/workflows/pages.yml").read_text())
    script = next(step["run"] for step in workflow["jobs"]["build"]["steps"] if step["name"] == "Prepare static site")
    run = [workflow_bash(), "-c", script]
    good = subprocess.run(run, cwd=published, capture_output=True, text=True, timeout=30)
    assert good.returncode == 0, good.stderr
    staged = published / "_site/data"
    assert {p.name: p.read_bytes() for p in staged.iterdir()} == {
        p.name: p.read_bytes() for p in (published / "data").iterdir()
    }
    shutil.rmtree(published / "_site")
    (published / "artifacts_part3/prediction_log.csv").unlink()
    bad = subprocess.run(run, cwd=published, capture_output=True, text=True, timeout=30)
    assert bad.returncode != 0 and not staged.exists()


@pytest.mark.parametrize("damage", ["subset", "divergent", "price", "missing_target", "duplicate_target", "backfill_id"])
def test_incomplete_or_contradictory_evidence_cannot_skip_or_publish(published, monkeypatch, damage):
    data = published / "data"
    canonical = published / "artifacts_part3"
    path = data / "release_manifest.json"
    manifest = json.loads(path.read_text())
    ledger = data / "prediction_log.csv"
    if damage == "subset":
        ledger.unlink()
        del manifest["files"][ledger.name]
    elif damage == "divergent":
        (canonical / ledger.name).write_bytes(ledger.read_bytes() + b"\n")
    elif damage == "backfill_id":
        manifest["last_backfill_run_id"] = "unrelated-run"
    else:
        with ledger.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = reader.fieldnames
        issued = next(row for row in rows if row["target_date"] == manifest["target_date"])
        if damage == "price":
            issued["pred_fusion"] = str(float(issued["pred_fusion"]) + 0.001)
        elif damage == "missing_target":
            rows.remove(issued)
        else:
            rows.append(issued)
        with ledger.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        shutil.copyfile(ledger, canonical / ledger.name)
        manifest["files"][ledger.name] = {"sha256": release.sha256_file(ledger), "size_bytes": ledger.stat().st_size}
    path.write_text(json.dumps(manifest))
    with pytest.raises((OSError, ValueError)):
        release.verify_published_release(published)
    output = published / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    when = schedule.expected_release_at(date.fromisoformat(manifest["source_observation_date"])) + timedelta(days=1)
    assert schedule.main(["--root", str(published), "--event", "schedule", "--schedule", "30 11 * * 3",
                          "--now", when.isoformat()]) == 2
    assert not output.exists()


@pytest.mark.parametrize(
    ("decision", "reference", "fresh", "target"),
    [
        ("2026-10-13", "2026-10-05", False, "2026-10-12"),
        ("2026-10-14", "2026-10-05", False, "2026-10-12"),
        ("2026-10-14", "2026-10-12", True, "2026-10-19"),
    ],
)
def test_part0_still_requires_observed_prospective_source(
    monkeypatch, decision, reference, fresh, target
):
    import pandas as pd
    import gas_part0_data_infrastructure as part0

    monkeypatch.setattr(part0, "eastern_today", lambda: pd.Timestamp(decision))
    frame = pd.DataFrame(
        {"week_date": pd.to_datetime([reference]), "gas_us_avg": [4.157]}
    )
    result = part0.check_freshness(frame, part0.Part0Config(min_history_weeks=1))
    assert result["data_freshness_ok"] is fresh
    assert result["forecast_target_week"] == target
