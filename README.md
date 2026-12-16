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
.\.venv\Scripts\python.exe -m train.train_ppo --difficulty "Mark Up" --specialization apprentice --perks savings,silver_tongue --timesteps 200000
```

### 3. Optimize Starting Build (`Optuna` + `MaskablePPO`)
```powershell
.\.venv\Scripts\python.exe -m train.optimize_build --difficulty "Mark Up" --n-trials 20 --timesteps 100000
```

### 4. Extract Day-by-Day Strategy & Deep Value Analysis
```powershell
.\.venv\Scripts\python.exe -m evaluate.extract_strategy --build-json models/best_build.json
.\.venv\Scripts\python.exe -m evaluate.analyze_value --results-csv models/build_search_results.csv --episodes-per-build 100 --difficulty "Mark Up"
```

## Documentation
- [SIMULATOR_DESIGN_AND_PARITY.md](file:///c:/Users/yechan/git/probably-stolen-rl/docs/SIMULATOR_DESIGN_AND_PARITY.md): 1일 6단계 흐름, 구현 콘텐츠, 실제 게임 대조표 및 요구 조건
- [VALUE_ANALYSIS_BRIEFING.md](file:///c:/Users/yechan/git/probably-stolen-rl/docs/VALUE_ANALYSIS_BRIEFING.md): `Mark Up` 기준 1,200 에피소드 가치 분석 브리핑 및 실전 적용 가이드
