"""Exercise the published dashboard in a browser using only local evidence."""
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
from threading import Thread

from bs4 import BeautifulSoup
import pytest


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def browser_path():
    configured = os.environ.get("CHROME_BIN")
    if configured:
        return configured
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        path = shutil.which(name)
        if path and (os.name == "nt" or subprocess.run(
            [path, "--version"], capture_output=True, timeout=10
        ).returncode == 0):
            return path
    for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        folder = os.environ.get(variable)
        if folder:
            path = Path(folder) / "Google/Chrome/Application/chrome.exe"
            if path.is_file():
                return str(path)
    pytest.skip("Chrome or Chromium is needed for the dashboard rendering test")


@pytest.mark.parametrize("complete", [True, False], ids=["published", "missing"])
def test_page_displays_staged_metrics_and_exact_target_dates(tmp_path, complete):
    browser = browser_path()
    root = tmp_path / "site"
    data = root / "data"
    data.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "index.html", root / "index.html")
    metrics = {"val_metrics": {"persistence_mae": .12, "persistence_rmse": .20,
                               "persistence_mape": 2.75, "persistence_r2": .81, "ensemble_rmse": .30}}
    latest = {"pred_fusion": 3.4, "pred_persistence": 3.4, "pred_candidate": 3.35,
              "target_date": "2026-03-23"}
    if complete:
        (data / "gas_part2_summary.json").write_text(json.dumps(metrics))
        (data / "gas_part3_summary.json").write_text(json.dumps(
            {"latest_prediction": latest, "operator_validated": False, "publication_mode": "FAIL_CLOSED_PERSISTENCE"}))
    tape = ("week_date,actual,pred_ensemble,pred_persistence,oos_val\n"
            "2026-03-02,3.2,3.1,3,1\n2026-03-16,3.5,3.4,,1\n" if complete else
            "week_date,actual,pred_ensemble,pred_persistence,oos_val\n2026-03-16,,3.4,,1\n")
    (data / "gas_forecast_tape.csv").write_text(tape)
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(root))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/index.html"
            result = subprocess.run([
                browser, "--headless", "--disable-gpu", "--no-sandbox", "--disable-dev-shm-usage",
                "--no-first-run", "--disable-background-networking", "--no-proxy-server",
                f"--user-data-dir={tmp_path / 'profile'}", "--virtual-time-budget=5000",
                "--dump-dom", url,
            ], capture_output=True, timeout=60, check=True)
        finally:
            server.shutdown()
            thread.join()
    document = BeautifulSoup(result.stdout.decode("utf-8"), "html.parser")
    assert document.title and document.title.get_text() == "U.S. Gas Price Forecast Laboratory", (
        document.get_text(" ", strip=True)[:320]
    )
    baseline = [td.get_text() for td in document.select("#validationTable tr:first-child td")]
    if complete:
        assert baseline[1:5] == ["$0.120", "$0.200", "2.75%", "0.810"]
        assert "1.50×" in document.select_one("#validationInterpretation").get_text()
        assert document.select_one("#heroForecast").get_text() == "$3.400"
        status = document.select_one("#fitDataStatus").get_text()
        assert "2026-03-09 → 2026-03-23" in status and "2 paired values" in status
        assert "L" not in document.select_one("#fitChart .persistence-line")["d"]
    else:
        assert baseline[1:5] == ["—"] * 4
        assert document.select_one("#heroForecast").get_text() == "—"
        assert document.select_one("#fitRmse").get_text() == "—"
        assert "0 paired values" in document.select_one("#fitDataStatus").get_text()
