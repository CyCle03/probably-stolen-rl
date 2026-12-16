import time
import numpy as np
import pytest

from env.probably_stolen_env import ProbablyStolenEnv


def test_random_1000_episodes_speed_and_safety():
    env = ProbablyStolenEnv(difficulty="Mark Up", specialization="rat_wrangler", perks=["short_sleeper", "savings"], seed=42)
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
    assert (total_steps / elapsed) > 3000.0
    assert elapsed < 60.0


def test_all_difficulties_and_specializations():
    for diff in ["Price Gouge", "Mark Up", "Thin Margins", "Red Ink"]:
        for spec in ["rat_wrangler", "apprentice", "water_merchant", "fence", "scavenger", "chemist", "hydroponic_farmer", "aquafarmer", "gunsmith", "junker", "rock_bottom"]:
            env = ProbablyStolenEnv(difficulty=diff, specialization=spec, perks=["vigilant", "diplomatic"], seed=1)
            obs, info = env.reset()
            assert obs.shape == env.observation_space.shape
            mask = env.action_masks()
            assert mask.any()


def test_buyout_cash_and_mortgage_mechanics():
    env = ProbablyStolenEnv(difficulty="Mark Up", specialization="apprentice", seed=7)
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


def test_joe_wild_and_wanted_npcs():
    env = ProbablyStolenEnv(
        difficulty="Thin Margins",
        specialization="apprentice",
        perks=["model_citizen"],
        record_metrics=True,
        seed=99,
    )
    env.reset(seed=99)
    # Model citizen gives +30 Security rep
    assert env.reputation[env.faction_index["Security"]] == pytest.approx(40.0)

    # Test Joe Wild protection toggle on Day 4 & service on Day 7
    env.day = 4
    env.phase = 0
    mask = env.action_masks()
    assert mask[env.ACTION_JOE_TOGGLE_PROTECTION]
    env.step(env.ACTION_JOE_TOGGLE_PROTECTION)
    assert env.joe_protection_active is True

    env.day = 7
    env.phase = 0
    env.wild_favor = 5.0
    env.cash = 1000.0
    env.suspicion = 40.0
    mask = env.action_masks()
    assert mask[env.ACTION_JOE_SERVICE_START]  # wild_fixer
    env.step(env.ACTION_JOE_SERVICE_START)
    assert env.suspicion < 40.0
    assert env.wild_favor == pytest.approx(3.0)

    # Test Wanted NPC capture with Model Citizen (+50% bounty)
    env.phase = 1
    env.active_wanted_npc = {"id": "lou", "name": "Lou", "bounty": 1500.0, "faction": "Revolution", "rep_penalty": -18.0, "security_rep_gain": 12.0}
    cash_before = env.cash
    mask = env.action_masks()
    assert mask[env.ACTION_REPORT_WANTED]
    env.step(env.ACTION_REPORT_WANTED)
    assert env.cash == pytest.approx(cash_before + 1500.0 * 1.5)
    assert env.phase == 1  # Stays in daytime to finish sales
    assert env.active_wanted_npc is None


def test_advanced_mechanics_jackson_immunity_purity_chem_retired():
    # Chemist cartel protection + Night Watch immunity + Security 100 immunity
    chem_env = ProbablyStolenEnv(specialization="chemist", perks=["night_watch"], seed=10)
    assert chem_env._has_burglary_immunity() is True
    assert chem_env._chem_grade_mult() >= 1.0  # Starts at Starch Grade

    sec_env = ProbablyStolenEnv(specialization="apprentice", seed=11)
    assert sec_env._has_burglary_immunity() is False
    sec_env.reputation[sec_env.faction_index["Security"]] = 100.0
    assert sec_env._has_burglary_immunity() is True

    # Dr. Jackson invest -> max level -> Monday 150% special stock
    sec_env.day = 6
    sec_env.phase = 0
    sec_env.cash = 3000.0
    assert sec_env.action_masks()[sec_env.ACTION_JACKSON_INVEST]
    sec_env.step(sec_env.ACTION_JACKSON_INVEST)
    assert sec_env.jackson_level == 1
    sec_env.step(sec_env.ACTION_JACKSON_INVEST)
    assert sec_env.jackson_level == 2

    sec_env.day = 8  # Monday (8 % 7 == 1)
    sec_env.phase = 2  # Dr. Jackson visit is a Night action
    assert sec_env.action_masks()[sec_env.ACTION_NIGHT_JACKSON_VISIT]
    sec_env.step(sec_env.ACTION_NIGHT_JACKSON_VISIT)

    # Display value >= 350 & Retired NPC
    assert sec_env._display_value() >= 350.0
    sec_env.phase = 1
    sec_env.active_retired_npc = {
        "id": "retired_aquafarmer",
        "item_id": "purified_water",
        "qty": 6,
        "cost_mult": 0.75,
        "rep_faction": "Lower Levels",
        "rep_gain": 3.0,
    }
    assert sec_env.action_masks()[sec_env.ACTION_ACCEPT_RETIRED]
    sec_env.step(sec_env.ACTION_ACCEPT_RETIRED)
    assert sec_env.active_retired_npc is None


def test_breeding_butcher_and_weight_aging():
    # Aquafarmer fish breeding + caviar butcher (in-store daytime action)
    aqua = ProbablyStolenEnv(specialization="aquafarmer", seed=55)
    aqua.fish_population = 5.0
    aqua.phase = 1
    assert aqua.action_masks()[aqua.ACTION_BUTCHER_SURPLUS]
    aqua.step(aqua.ACTION_BUTCHER_SURPLUS)
    assert aqua.item_qty[aqua.item_index["fish_fillet"]] > 4.0
    assert aqua.item_qty[aqua.item_index["caviar_jar"]] > 0.9
    assert aqua.fish_population == pytest.approx(2.0)  # Keeps 2.0 breeding pair

    # Weight growth up to optimal age and aging weight loss after optimal age
    rat = ProbablyStolenEnv(specialization="rat_wrangler", seed=57)
    w0 = rat.rat_avg_weight
    rat._phase_night_events_and_decay()
    assert rat.rat_avg_weight > w0
    rat.rat_avg_age = 10.0
    w_peak = rat.rat_avg_weight
    rat._phase_night_events_and_decay()
    assert rat.rat_avg_weight < w_peak


def test_contraband_case_fines_and_gun_permits():
    env = ProbablyStolenEnv(specialization="apprentice", seed=88)
    env.day = 7
    env.phase = 0
    env.cash = 2000.0
    env.wild_favor = 10.0

    # Gun Permit II requires Security >= 50
    p2_idx = next(i for i, s in enumerate(env.joe_services) if s["id"] == "gun_permit_2")
    p2_act = env.ACTION_JOE_SERVICE_START + p2_idx
    assert not env.action_masks()[p2_act]  # Apprentice starts with Security 10 < 50

    env.reputation[env.faction_index["Security"]] = 55.0
    assert env.action_masks()[p2_act]
    env.step(p2_act)
    assert env.gun_permit_level == 2

    # Tier 1 & Tier 2 firearms are now legal; black_market_tech remains illegal
    stinger = env.items[env.item_index["stinger_smg"]]
    decker = env.items[env.item_index["decker_smg"]]
    bmt = env.items[env.item_index["black_market_tech"]]
    assert env._is_item_illegal_now(stinger) is False
    assert env._is_item_illegal_now(decker) is False
    assert env._is_item_illegal_now(bmt) is True

    # Investigation Case Value < 300 -> Fine & reset
    env.investigation_progress = 100.0
    env.security_case_value = 200.0
    cash_before = env.cash
    rew = env._phase_check_termination()
    assert rew == 0.0
    assert env.terminated is False
    assert env.cash == pytest.approx(cash_before - 200.0)
    assert env.investigation_progress == 0.0

    # Investigation Case Value >= 1500 -> Execution
    env.investigation_progress = 100.0
    env.security_case_value = 1600.0
    rew = env._phase_check_termination()
    assert rew == -1000.0
    assert env.terminated is True
    assert env.termination_reason == "executed"


def test_perk_budget_negative_perks_and_expanded_items():
    # Take two 2-pt positive perks (diplomatic + well_connected = 4 pts) offset by bad_lease (-1 pt) -> total 3 pts, 3 slots
    env = ProbablyStolenEnv(
        specialization="apprentice",
        perks=["diplomatic", "well_connected", "bad_lease", "maimed"],
        seed=77,
    )
    assert len(env.items) == 20
    # well_connected (+15 all rep)
    assert env._rep("Lower Levels") >= 20.0
    # bad_lease (+40 rent)
    assert env.rent_due == pytest.approx(240.0)
    # maimed disables Dumping Ground scavenging
    env.phase = 2
    assert not env.action_masks()[env.ACTION_NIGHT_SCAVENGE]
