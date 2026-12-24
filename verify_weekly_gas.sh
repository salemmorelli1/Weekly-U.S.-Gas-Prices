#!/usr/bin/env bash
# Run from an activated Python 3.12 virtual environment on Windows or Linux.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8

python -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix, "Activate a Python 3.12 virtual environment first."'
python -m pip install --disable-pip-version-check torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install --disable-pip-version-check -r requirements-ci-lock.txt
python -m pip check
python -c 'import torch, xgboost; assert torch.version.cuda is None'
git ls-files -z -- '*.py' | xargs -0 python -m py_compile
python -m ruff check --select E9,F63,F7,F82 .
python -m pytest -q
python gas_release_manifest.py verify

python - <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

with tempfile.TemporaryDirectory(prefix="gas-backfill-") as runtime:
    subprocess.run([sys.executable, "-m", "venv", runtime], check=True)
    python = Path(runtime) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([python, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements-backfill-lock.txt"], check=True)
    subprocess.run([python, "-m", "pip", "check"], check=True)
    subprocess.run([python, "gas_replay_backfill.py", "--require-minimal"], check=True)

for path in sorted(Path(".github/workflows").glob("*.yml")):
    if not isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict):
        raise ValueError(f"Workflow is not a mapping: {path}")
    print(f"Parsed {path}")
PY

git diff --check
git diff --exit-code
git rev-parse HEAD
echo "Weekly gas verification passed."
