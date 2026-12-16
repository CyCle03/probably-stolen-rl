from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional, Tuple

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env.probably_stolen_env import ProbablyStolenEnv


def mask_fn(env) -> np.ndarray:
    return env.unwrapped.action_masks()


def make_masked_env(
    difficulty: str,
    specialization: str,
    perks: List[str],
    data_dir: str = "data",
    max_days: int = 150,
    seed: Optional[int] = None,
):
    def _init():
        env = ProbablyStolenEnv(
            difficulty=difficulty,
            specialization=specialization,
            perks=perks,
            data_dir=data_dir,
            max_days=max_days,
            seed=seed,
        )
        env = Monitor(env)
        env = ActionMasker(env, mask_fn)
        return env

    return _init


def evaluate_policy(
    model: MaskablePPO,
    difficulty: str,
    specialization: str,
    perks: List[str],
    data_dir: str = "data",
    max_days: int = 150,
    n_episodes: int = 20,
    seed_offset: int = 1000,
) -> dict:
    env = ProbablyStolenEnv(
        difficulty=difficulty,
        specialization=specialization,
        perks=perks,
        data_dir=data_dir,
        max_days=max_days,
    )
    wins = 0
    clear_days: List[int] = []
    rewards: List[float] = []
    final_cash_list: List[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        ep_reward = 0.0
        info = {}
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += float(reward)
            done = terminated or truncated
        rewards.append(ep_reward)
        final_cash_list.append(float(info.get("cash", 0.0)))
        if info.get("win"):
            wins += 1
            clear_days.append(int(info.get("day", max_days)))

    win_rate = wins / max(1, n_episodes)
    mean_clear_day = float(np.mean(clear_days)) if clear_days else float(max_days)
    return {
        "win_rate": win_rate,
        "wins": wins,
        "n_episodes": n_episodes,
        "mean_clear_day": mean_clear_day,
        "min_clear_day": int(min(clear_days)) if clear_days else None,
        "mean_reward": float(np.mean(rewards)),
        "mean_final_cash": float(np.mean(final_cash_list)),
    }


def train_ppo(
    difficulty: str = "Thin Margins",
    specialization: str = "rat_wrangler",
    perks: Optional[List[str]] = None,
    timesteps: int = 100_000,
    n_envs: int = 4,
    max_days: int = 150,
    seed: int = 42,
    data_dir: str = "data",
    save_path: str = "models/ppo_probably_stolen",
    eval_episodes: int = 20,
    verbose: int = 1,
) -> Tuple[MaskablePPO, dict]:
    perks = list(perks) if perks else []
    vec_env = DummyVecEnv(
        [
            make_masked_env(
                difficulty=difficulty,
                specialization=specialization,
                perks=perks,
                data_dir=data_dir,
                max_days=max_days,
                seed=seed + i,
            )
            for i in range(n_envs)
        ]
    )
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        learning_rate=5e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.02,
        seed=seed,
        verbose=verbose,
    )
    model.learn(total_timesteps=timesteps)

    metrics = evaluate_policy(
        model=model,
        difficulty=difficulty,
        specialization=specialization,
        perks=perks,
        data_dir=data_dir,
        max_days=max_days,
        n_episodes=eval_episodes,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        model.save(save_path)
        meta = {
            "difficulty": difficulty,
            "specialization": specialization,
            "perks": perks,
            "timesteps": timesteps,
            "max_days": max_days,
            "metrics": metrics,
        }
        with open(f"{save_path}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    vec_env.close()
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description="Train MaskablePPO on Probably Stolen")
    parser.add_argument("--difficulty", type=str, default="Thin Margins")
    parser.add_argument("--specialization", type=str, default="rat_wrangler")
    parser.add_argument("--perks", type=str, default="short_sleeper,savings", help="Comma-separated perk IDs")
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--max-days", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--save-path", type=str, default="models/ppo_probably_stolen")
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    perk_list = [p.strip() for p in args.perks.split(",") if p.strip()]
    _, metrics = train_ppo(
        difficulty=args.difficulty,
        specialization=args.specialization,
        perks=perk_list,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        max_days=args.max_days,
        seed=args.seed,
        data_dir=args.data_dir,
        save_path=args.save_path,
        eval_episodes=args.eval_episodes,
        verbose=1,
    )
    print("\n=== Evaluation Metrics ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
