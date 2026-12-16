import numpy as np
import pytest

from env.probably_stolen_env import (
    PHASE_DAYTIME,
    PHASE_MORNING,
    PHASE_NIGHT,
    PHASE_SUNDAY,
    ProbablyStolenEnv,
)


def _heuristic_action(env: ProbablyStolenEnv) -> int:
    masks = env.action_masks()

    if env.phase == PHASE_MORNING:
        # Priority 1: Core high-ROI equipment if we have cash reserve
        reserve = 220.0 if (env.day % 7) >= 5 else 80.0
        for eid in ("water_purifier", "security_camera", "cleaning_robot"):
            if eid in env.equip_index:
                act = env.ACTION_BUY_EQUIP_START + env.equip_index[eid]
                if masks[act] and env.cash - env.equipment_costs[env.equip_index[eid]] >= reserve:
                    return act

        # Priority 2: Buy best margin wholesale item while keeping cash buffer for rent
        rent_buffer = env._weekly_rent() * 0.65 if (env.day % 7) >= 4 else 60.0
        best_act = None
        best_score = -1.0
        for i, item in enumerate(env.items):
            if not masks[i]:
                continue
            cost = env._wholesale_unit_cost(i) * 5.0
            if env.cash - cost < rent_buffer:
                continue
            ratio = (float(item["base_retail_price"]) * float(env.item_market_mult[i])) / max(
                1.0, float(item["base_wholesale_price"])
            )
            if ratio > best_score:
                best_score = ratio
                best_act = i
        if best_act is not None:
            return best_act
        return env.ACTION_PROCEED_TO_DAY

    if env.phase == PHASE_DAYTIME:
        if masks[env.ACTION_REPORT_WANTED] and env.active_wanted_npc is not None:
            if env.active_wanted_npc["id"] in ("lou", "leroy", "the_butcher", "li_bei_wen"):
                return env.ACTION_REPORT_WANTED
        if masks[env.ACTION_ACCEPT_RETIRED]:
            return env.ACTION_ACCEPT_RETIRED
        stocked = env.item_qty > 0.5
        if np.any(stocked) and float(np.mean(env.item_market_mult[stocked])) >= 1.15 and masks[env.ACTION_SELL_HIGH]:
            return env.ACTION_SELL_HIGH
        if masks[env.ACTION_SELL_NORMAL]:
            return env.ACTION_SELL_NORMAL
        return int(np.flatnonzero(masks)[0])

    if env.phase == PHASE_NIGHT:
        if env.suspicion >= 28.0 and masks[env.ACTION_NIGHT_DESTROY_EVIDENCE]:
            return env.ACTION_NIGHT_DESTROY_EVIDENCE
        if masks[env.ACTION_NIGHT_WATER]:
            return env.ACTION_NIGHT_WATER
        if masks[env.ACTION_NIGHT_SCAVENGE]:
            return env.ACTION_NIGHT_SCAVENGE
        return env.ACTION_NIGHT_REST

    if env.phase == PHASE_SUNDAY:
        if masks[env.ACTION_SUNDAY_BUYOUT]:
            return env.ACTION_SUNDAY_BUYOUT
        if masks[env.ACTION_SUNDAY_PAY_RENT]:
            return env.ACTION_SUNDAY_PAY_RENT
        return env.ACTION_SUNDAY_DEFAULT

    return int(np.flatnonzero(masks)[0])


def test_1_asset_conservation_and_4_obs_mask_integrity():
    env = ProbablyStolenEnv(difficulty="Thin Margins", specialization="apprentice", perks=["savings"], max_days=100)
    rng = np.random.default_rng(123)

    for ep in range(500):
        obs, _ = env.reset(seed=ep)
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        assert np.all((obs >= 0.0) & (obs <= 1.0))

        done = False
        while not done:
            masks = env.action_masks()
            assert masks.dtype == bool
            assert masks.shape == (env.action_space.n,)
            assert masks.any(), f"Deadlock: no valid actions on ep={ep}, day={env.day}, phase={env.phase}"

            action = int(rng.choice(np.flatnonzero(masks)))
            obs, reward, terminated, truncated, info = env.step(action)

            assert np.isfinite(reward)
            assert np.all(np.isfinite(obs))
            assert np.all((obs >= 0.0) & (obs <= 1.0))

            acc = info["accounting"]
            lhs = acc["assets_after"] - acc["assets_before"]
            rhs = acc["revenue"] - acc["expenses"] - acc["event_loss"] + acc["inventory_value_delta"]
            assert abs(lhs - rhs) < 1e-5, f"Asset conservation violated: lhs={lhs}, rhs={rhs}"

            done = terminated or truncated


def test_2_random_baseline_realism():
    env = ProbablyStolenEnv(difficulty="Thin Margins", specialization="rat_wrangler", max_days=100)
    rng = np.random.default_rng(42)

    days = []
    wins = 0
    for ep in range(1000):
        env.reset(seed=ep)
        done = False
        info = {}
        while not done:
            masks = env.action_masks()
            action = int(rng.choice(np.flatnonzero(masks)))
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        days.append(info["day"])
        if info["win"]:
            wins += 1

    mean_days = float(np.mean(days))
    win_rate = wins / 1000.0
    print(f"\n[Random Baseline 1000 eps] mean_days={mean_days:.2f}, win_rate={win_rate:.3%}")
    assert 7.0 <= mean_days <= 21.0, f"Random survival {mean_days:.2f} outside [7, 21] days"
    assert win_rate < 0.05, f"Random win rate {win_rate:.3%} >= 5% (too easy!)"


def test_3_heuristic_bot_benchmark():
    env = ProbablyStolenEnv(
        difficulty="Thin Margins",
        specialization="apprentice",
        perks=["short_sleeper", "thrifty_tenant"],
        max_days=100,
    )
    clear_days = []
    wins = 0
    for ep in range(500):
        env.reset(seed=1000 + ep)
        done = False
        info = {}
        while not done:
            action = _heuristic_action(env)
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        if info["win"]:
            wins += 1
            clear_days.append(info["day"])

    win_rate = wins / 500.0
    mean_clear = float(np.mean(clear_days)) if clear_days else 100.0
    print(f"\n[Heuristic Bot 500 eps] win_rate={win_rate:.1%}, mean_clear_day={mean_clear:.2f}")
    assert win_rate >= 0.70, f"Heuristic win rate too low: {win_rate:.1%}"
    assert 25.0 <= mean_clear <= 55.0, f"Heuristic mean clear day {mean_clear:.2f} outside [25, 55]"
