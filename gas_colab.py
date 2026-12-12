"""Notebook-only setup. Command-line runs use the environment supplied by the caller."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules


def initialize(packages: list[str]) -> None:
    if not IN_COLAB:
        return
    if not Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    root = os.environ.setdefault("GASPRICE_ROOT", "/content/drive/MyDrive/GasPriceForecast")
    Path(root).mkdir(parents=True, exist_ok=True)
    for package in packages:
        module = "sklearn" if package == "scikit-learn" else package
        if importlib.util.find_spec(module) is None:
            # Some sleeves are optional. Let their existing availability checks handle failure.
            subprocess.run([sys.executable, "-m", "pip", "install", package, "-q"], check=False)
