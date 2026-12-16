# probably-stolen-rl

Headless Gymnasium simulator and Reinforcement Learning (`MaskablePPO` + `Optuna`) pipeline to discover the fastest Buyout build (Specialization + Perks) and optimal daily operating strategy for **Probably Stolen**.

## Directory Structure
- `data/`: Game balance JSON files (`items.json`, `specializations.json`, `perks.json`, `events.json`, `config.json`)
- `env/`: Fast headless Gymnasium environment (`probably_stolen_env.py`) with `action_masks()`
- `train/`:
  - `train_ppo.py`: `sb3_contrib.MaskablePPO` daily policy trainer
  - `optimize_build.py`: `Optuna` meta-optimizer over `(specialization, perk_1, perk_2)`
- `evaluate/`: `extract_strategy.py` for generating day-by-day action reports
- `tests/`: Unit tests (`test_env.py`)

## Quick Start

### 1. Run Unit Tests
```powershell
.\.venv\Scripts\pytest.exe -v -s
```

### 2. Train Single Build (`MaskablePPO`)
```powershell
.\.venv\Scripts\python.exe -m train.train_ppo --difficulty "Thin Margins" --specialization rat_wrangler --perks short_sleeper,savings --timesteps 200000
```

### 3. Optimize Starting Build (`Optuna` + `MaskablePPO`)
```powershell
.\.venv\Scripts\python.exe -m train.optimize_build --difficulty "Thin Margins" --n-trials 20 --timesteps 100000
```

### 4. Extract Day-by-Day Strategy Report
```powershell
.\.venv\Scripts\python.exe -m evaluate.extract_strategy --build-json models/best_build.json
```
