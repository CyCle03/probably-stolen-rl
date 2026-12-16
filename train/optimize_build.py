from __future__ import annotations

import argparse
import itertools
import json
import os
from typing import List

import optuna
import pandas as pd

from train.train_ppo import train_ppo


def _load_ids(path: str, key: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [entry["id"] for entry in data.get(key, [])]


def _valid_perk_combos(perks_path: str, max_combos: int = 120) -> List[str]:
    with open(perks_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    budget = doc.get("budget", {})
    max_pts = int(budget.get("starting_points", 3))
    max_slots = int(budget.get("starting_slots", 4))
    perks = doc.get("perks", [])
    combos: List[str] = []
    # 2-perk and 3-perk valid combos within 3 pts / 4 slots & no conflicts
    for r in (2, 3):
        for grp in itertools.combinations(perks, r):
            if len(grp) > max_slots:
                continue
            total_cost = sum(int(p.get("cost", 1)) for p in grp)
            if total_cost > max_pts:
                continue
            ids = {p["id"] for p in grp}
            if any(set(p.get("conflicts", [])) & ids for p in grp):
                continue
            combos.append("+".join(p["id"] for p in grp))
            if len(combos) >= max_combos:
                return combos
    return combos or ["short_sleeper+savings"]


def optimize_builds(
    difficulty: str = "Mark Up",
    n_trials: int = 10,
    timesteps_per_trial: int = 30_000,
    n_envs: int = 4,
    eval_episodes: int = 15,
    max_days: int = 100,
    data_dir: str = "data",
    output_dir: str = "models",
    seed: int = 42,
):
    specs = _load_ids(os.path.join(data_dir, "specializations.json"), "specializations")
    perk_pairs = _valid_perk_combos(os.path.join(data_dir, "perks.json"))
    os.makedirs(output_dir, exist_ok=True)

    results = []
    best_score = -1e9
    best_build = None

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_score, best_build
        spec = trial.suggest_categorical("specialization", specs)
        pair_str = trial.suggest_categorical("perk_pair", perk_pairs)
        chosen_perks = [p for p in pair_str.split("+") if p]

        trial_model_path = os.path.join(output_dir, f"trial_{trial.number}_{spec}")
        _, metrics = train_ppo(
            difficulty=difficulty,
            specialization=spec,
            perks=chosen_perks,
            timesteps=timesteps_per_trial,
            n_envs=n_envs,
            max_days=max_days,
            seed=seed + trial.number * 10,
            data_dir=data_dir,
            save_path=trial_model_path,
            eval_episodes=eval_episodes,
            verbose=0,
        )

        # Primary objective: high win rate, secondary: shortest clear day
        win_rate = metrics["win_rate"]
        clear_day = metrics["mean_clear_day"]
        score = win_rate * 1000.0 - clear_day * 5.0 + metrics["mean_reward"] * 0.01

        row = {
            "trial": trial.number,
            "specialization": spec,
            "perks": ",".join(chosen_perks),
            "win_rate": win_rate,
            "mean_clear_day": clear_day,
            "min_clear_day": metrics["min_clear_day"],
            "mean_reward": metrics["mean_reward"],
            "score": score,
            "model_path": trial_model_path,
        }
        results.append(row)

        if score > best_score:
            best_score = score
            best_build = row
            with open(os.path.join(output_dir, "best_build.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "difficulty": difficulty,
                        "specialization": spec,
                        "perks": chosen_perks,
                        "metrics": metrics,
                        "score": score,
                        "model_path": trial_model_path,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    df = pd.DataFrame(results).sort_values(by="score", ascending=False)
    csv_path = os.path.join(output_dir, "build_search_results.csv")
    df.to_csv(csv_path, index=False)

    print("\n=== Build Optimization Leaderboard ===")
    print(df[["trial", "specialization", "perks", "win_rate", "mean_clear_day", "mean_reward", "score"]].to_string(index=False))
    print(f"\nBest build saved to {os.path.join(output_dir, 'best_build.json')}")
    return df, best_build


def main():
    parser = argparse.ArgumentParser(description="Optimize starting build (Specialization + Perks) using Optuna + MaskablePPO")
    parser.add_argument("--difficulty", type=str, default="Mark Up")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=30_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--max-days", type=int, default=150)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    optimize_builds(
        difficulty=args.difficulty,
        n_trials=args.n_trials,
        timesteps_per_trial=args.timesteps,
        n_envs=args.n_envs,
        eval_episodes=args.eval_episodes,
        max_days=args.max_days,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
