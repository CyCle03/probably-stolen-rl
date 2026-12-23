# `probably-stolen-rl` Agent Guide

## Turn-0 Environment & Coordinates
- **Stack:** Python RL project (`.venv` pre-installed in repo root).
- **Key Paths:** `env/`, `train/`, `evaluate/`, `tests/`, `data/`, `docs/`

## Verification Gate
- Run tests from repo root with `PYTHONPATH=.` set:
  - PowerShell: `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe -m pytest -q tests`
  - Bash: `PYTHONPATH=. .venv/bin/pytest -q tests`
