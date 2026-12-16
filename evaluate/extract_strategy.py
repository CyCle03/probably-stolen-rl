from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

import pandas as pd
from sb3_contrib import MaskablePPO

from env.probably_stolen_env import ProbablyStolenEnv


def extract_strategy(
    model_path: str,
    difficulty: str,
    specialization: str,
    perks: List[str],
    data_dir: str = "data",
    max_days: int = 150,
    n_episodes: int = 5,
    report_path: Optional[str] = "outputs/strategy_report.csv",
) -> None:
    model = MaskablePPO.load(model_path)
    env = ProbablyStolenEnv(
        difficulty=difficulty,
        specialization=specialization,
        perks=perks,
        data_dir=data_dir,
        max_days=max_days,
    )

    best_trace = None
    best_key = (-1, -1e9)  # (win_flag, -day or net_worth)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=2000 + ep)
        done = False
        trace = []
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            day_before = env.day
            phase_before = env.phase
            obs, reward, terminated, truncated, info = env.step(int(action))
            trace.append(
                {
                    "day": day_before,
                    "phase": phase_before,
                    "action": info["action_name"],
                    "cash": round(info["cash"], 1),
                    "net_worth": round(info["net_worth"], 1),
                    "suspicion": round(info["suspicion"], 1),
                    "event": info.get("last_event") or "",
                    "reward": round(float(reward), 2),
                }
            )
            done = terminated or truncated

        key = (1 if info["win"] else 0, -info["day"] if info["win"] else info["net_worth"])
        if key > best_key:
            best_key = key
            best_trace = (trace, info)

    trace, final_info = best_trace
    df = pd.DataFrame(trace)
    print(f"\n=== Strategy Report ({specialization} | perks={perks} | diff={difficulty}) ===")
    print(
        f"Outcome: {'WIN' if final_info['win'] else 'LOSS'} ({final_info['termination_reason']}) "
        f"| Day {final_info['day']} | Buyout: {final_info['buyout_method']} | Cash: {final_info['cash']:.1f}"
    )
    print(df.head(40).to_string(index=False))
    if len(df) > 40:
        print(f"... ({len(df) - 40} more steps; tail below)")
        print(df.tail(15).to_string(index=False))

    if report_path:
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        df.to_csv(report_path, index=False)
        print(f"\nFull step-by-step log saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract day-by-day strategy from trained MaskablePPO model")
    parser.add_argument("--build-json", type=str, default=None, help="Path to best_build.json from optimize_build.py")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--difficulty", type=str, default="Thin Margins")
    parser.add_argument("--specialization", type=str, default="rat_wrangler")
    parser.add_argument("--perks", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--max-days", type=int, default=150)
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument("--report-path", type=str, default="outputs/strategy_report.csv")
    args = parser.parse_args()

    if args.build_json and os.path.exists(args.build_json):
        with open(args.build_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model_path = args.model or cfg["model_path"]
        difficulty = cfg.get("difficulty", args.difficulty)
        specialization = cfg.get("specialization", args.specialization)
        perks = cfg.get("perks", [])
    else:
        model_path = args.model or "models/ppo_probably_stolen"
        difficulty = args.difficulty
        specialization = args.specialization
        perks = [p.strip() for p in args.perks.split(",") if p.strip()]

    extract_strategy(
        model_path=model_path,
        difficulty=difficulty,
        specialization=specialization,
        perks=perks,
        data_dir=args.data_dir,
        max_days=args.max_days,
        n_episodes=args.n_episodes,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
