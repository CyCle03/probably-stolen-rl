import time
import numpy as np
import pytest

from env.probably_stolen_env import ProbablyStolenEnv


def test_random_1000_episodes_speed_and_safety():
    env = ProbablyStolenEnv(difficulty="Thin Margins", specialization="rat_wrangler", perks=["short_sleeper", "savings"], seed=42)
    rng = np.random.default_rng(42)

    t0 = time.perf_counter()
    wins = 0
    total_steps = 0

    for ep in range(1000):
        obs, info = env.reset(seed=ep)
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        done = False
        ep_steps = 0
        while not done:
            mask = env.action_masks()
            assert mask.dtype == bool
            assert mask.shape == (env.action_space.n,)
            assert mask.any(), f"Empty action mask on ep={ep}, day={env.day}, phase={env.phase}"
            valid_actions = np.flatnonzero(mask)
            action = int(rng.choice(valid_actions))
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward)
            assert np.all(np.isfinite(obs))
            done = terminated or truncated
            ep_steps += 1
            total_steps += 1
            assert ep_steps < 2000, "Episode did not terminate within step bound"
        if info["win"]:
            wins += 1

    elapsed = time.perf_counter() - t0
    print(f"\n1000 random episodes: {total_steps} steps in {elapsed:.2f}s ({total_steps/elapsed:.0f} steps/s), wins={wins}")
    assert elapsed < 30.0


def test_all_difficulties_and_specializations():
    for diff in ["Mark Up", "Thin Margins", "Red Ink"]:
        for spec in ["rat_wrangler", "apprentice", "water_merchant", "fence", "scavenger"]:
            env = ProbablyStolenEnv(difficulty=diff, specialization=spec, perks=["vigilant", "diplomatic"], seed=1)
            obs, info = env.reset()
            assert obs.shape == env.observation_space.shape
            mask = env.action_masks()
            assert mask.any()


def test_buyout_cash_and_mortgage_mechanics():
    env = ProbablyStolenEnv(difficulty="Thin Margins", specialization="apprentice", seed=7)
    env.reset(seed=7)
    # Force Sunday on day 7 with enough cash for cash buyout
    env.day = 7
    env.phase = 3
    env.cash = 13000.0
    mask = env.action_masks()
    assert mask[env.ACTION_SUNDAY_BUYOUT]
    _, reward, terminated, _, info = env.step(env.ACTION_SUNDAY_BUYOUT)
    assert terminated
    assert info["win"] is True
    assert info["buyout_method"] == "cash"
    assert reward == pytest.approx(1000.0 + (100 - 7) * 10.0)

    # Test mortgage buyout completion
    env.reset(seed=8)
    env.day = 7
    env.phase = 3
    env.cash = 5000.0
    mask = env.action_masks()
    assert mask[env.ACTION_SUNDAY_MORTGAGE]
    env.step(env.ACTION_SUNDAY_MORTGAGE)
    assert env.mortgage_active is True

    # Simulate 12th week payment
    env.day = 84
    env.phase = 3
    env.mortgage_weeks_paid = 11
    env.cash = 2000.0
    env.rent_due = 350.0
    _, reward, terminated, _, info = env.step(env.ACTION_SUNDAY_PAY_RENT)
    assert terminated
    assert info["win"] is True
    assert info["buyout_method"] == "mortgage"
    assert reward == pytest.approx(1000.0 + (100 - 84) * 10.0)


def test_record_metrics_enabled():
    env = ProbablyStolenEnv(
        difficulty="Thin Margins",
        specialization="water_merchant",
        perks=["short_sleeper", "savings"],
        record_metrics=True,
        seed=123,
    )
    rng = np.random.default_rng(123)
    obs, _ = env.reset(seed=123)
    done = False
    info = {}
    while not done:
        mask = env.action_masks()
        action = int(rng.choice(np.flatnonzero(mask)))
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert "episode_metrics" in info
    em = info["episode_metrics"]
    assert em["specialization"] == "water_merchant"
    assert "equipment_records" in em
    assert "night_action_ratios" in em
    assert "event_records" in em
