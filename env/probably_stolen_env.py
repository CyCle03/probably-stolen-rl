from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

PHASE_MORNING = 0
PHASE_DAYTIME = 1
PHASE_NIGHT = 2
PHASE_SUNDAY = 3

MARGIN_LOW = 0
MARGIN_NORMAL = 1
MARGIN_HIGH = 2

MARGIN_PRICE_MULT = (0.48, 0.80, 1.05)
MARGIN_DEMAND_MULT = (1.30, 1.00, 0.70)

MAX_MORNING_ACTIONS = 4
WHOLESALE_BATCH = 5
BULK_FENCE_PRICE_MULT = 0.25
SHAPING_REWARD_SCALE = 0.02


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class ProbablyStolenEnv(gym.Env):
    """Fast headless Gymnasium simulator for 'Probably Stolen'."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        difficulty: str = "Mark Up",
        specialization: str = "rat_wrangler",
        perks: Optional[List[str]] = None,
        data_dir: str = "data",
        max_days: int = 100,
        exclude_decorative_upgrades: bool = True,
        record_metrics: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.difficulty_name = difficulty
        self.specialization_id = specialization
        self.perk_ids: List[str] = list(perks) if perks else []
        self.max_days = int(max_days)
        self.exclude_decorative_upgrades = bool(exclude_decorative_upgrades)
        self.record_metrics = bool(record_metrics)
        self._np_random = np.random.default_rng(seed)

        self._load_data()
        self._build_action_layout()
        self._build_observation_layout()

        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.obs_size,), dtype=np.float32
        )

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Data loading & modifier aggregation
    # ------------------------------------------------------------------
    def _load_data(self) -> None:
        cfg = _load_json(os.path.join(self.data_dir, "config.json"))
        items_doc = _load_json(os.path.join(self.data_dir, "items.json"))
        specs_doc = _load_json(os.path.join(self.data_dir, "specializations.json"))
        perks_path = os.path.join(self.data_dir, "perks.json")
        events_path = os.path.join(self.data_dir, "events.json")
        perks_doc = _load_json(perks_path) if os.path.exists(perks_path) else {"perks": []}
        events_doc = _load_json(events_path) if os.path.exists(events_path) else {"events": []}

        self.config = cfg
        self.items: List[Dict[str, Any]] = list(items_doc.get("items", []))
        self.n_items = len(self.items)
        self.item_index: Dict[str, int] = {it["id"]: i for i, it in enumerate(self.items)}

        self.factions: List[str] = list(cfg.get("factions", ["Security", "Lower Levels", "Revolution"]))
        self.n_factions = len(self.factions)
        self.faction_index: Dict[str, int] = {f: i for i, f in enumerate(self.factions)}

        # Specialization lookup
        specs = specs_doc.get("specializations", [])
        spec_map = {s["id"]: s for s in specs}
        if self.specialization_id not in spec_map:
            raise ValueError(f"Unknown specialization '{self.specialization_id}'. Available: {list(spec_map.keys())}")
        self.specialization: Dict[str, Any] = spec_map[self.specialization_id]

        # Perks lookup
        perk_map = {p["id"]: p for p in perks_doc.get("perks", [])}
        self.perk_budget = dict(perks_doc.get("budget", {"starting_points": 3, "starting_slots": 4}))
        self.selected_perks: List[Dict[str, Any]] = []
        for pid in self.perk_ids:
            if pid not in perk_map:
                raise ValueError(f"Unknown perk '{pid}'. Available: {list(perk_map.keys())}")
            self.selected_perks.append(perk_map[pid])

        # Aggregate specialization + perk modifiers
        self.mods = self._aggregate_modifiers()

        # Equipment
        self.equipment: List[Dict[str, Any]] = []
        seen_eq = set()
        for eq in cfg.get("equipment", []):
            eid = eq.get("id")
            if not eid or eid in seen_eq:
                continue
            is_dec = bool(eq.get("is_decorative", eq.get("decorative", False)))
            if self.exclude_decorative_upgrades and is_dec:
                continue
            seen_eq.add(eid)
            self.equipment.append(eq)
        for eid in self.specialization.get("starting_equipment", []):
            if eid not in seen_eq:
                self.equipment.append({"id": eid, "name": eid, "cost": 0.0, "effects": {}})
                seen_eq.add(eid)
        self.n_equip = len(self.equipment)
        self.equip_index: Dict[str, int] = {e["id"]: i for i, e in enumerate(self.equipment)}
        self.equipment_costs = np.array([float(e.get("cost", 0.0)) for e in self.equipment], dtype=np.float64)

        # Difficulty
        diffs = cfg.get("difficulties", {})
        if self.difficulty_name not in diffs:
            raise ValueError(f"Unknown difficulty '{self.difficulty_name}'. Available: {list(diffs.keys())}")
        self.diff_cfg: Dict[str, Any] = dict(diffs[self.difficulty_name])

        # Buyout & Mortgage (per difficulty)
        buyout_cfg = cfg.get("buyout", {})
        self.buyout_base = float(self.diff_cfg.get("buyout_base_price", buyout_cfg.get("cash_base_price", 12000.0)))
        self.buyout_escalation_day = int(buyout_cfg.get("cash_escalation_start_day", 50))
        self.buyout_daily_inc = float(self.diff_cfg.get("buyout_daily_increase", buyout_cfg.get("cash_daily_increase", 50.0)))
        self.buyout_cap = self.buyout_base + float(self.diff_cfg.get("buyout_cap_bonus", 5000.0))

        self.mortgage_down_payment = float(self.diff_cfg.get("mortgage_down_payment", buyout_cfg.get("mortgage_down_payment", 2000.0)))
        self.mortgage_min_cash = 2.0 * self.mortgage_down_payment  # PlayerStore.CanBeOfferedMortgage: playerCash >= 2 * GetMortgageDownPayment()
        self.mortgage_weekly_payment = float(self.diff_cfg.get("mortgage_weekly_payment", buyout_cfg.get("mortgage_weekly_payment", 930.0)))
        self.mortgage_total_weeks = int(self.diff_cfg.get("mortgage_total_weeks", buyout_cfg.get("mortgage_total_weeks", 12)))

        self.base_starting_cash = float(cfg.get("base_starting_cash", 600.0))
        self.base_storage_capacity = float(cfg.get("base_storage_capacity", 80.0))
        self.stash_storage_bonus = float(cfg.get("stash_storage_bonus", 40.0))
        self.stolen_heat_decay = float(cfg.get("stolen_heat_decay_per_night", 18.0))
        self.events: List[Dict[str, Any]] = list(events_doc.get("events", []))

        npcs_path = os.path.join(self.data_dir, "npcs.json")
        npcs_doc = _load_json(npcs_path) if os.path.exists(npcs_path) else {}
        self.joe_cfg: Dict[str, Any] = dict(npcs_doc.get("joe_wild", {}))
        self.joe_services: List[Dict[str, Any]] = list(self.joe_cfg.get("services", []))
        self.n_joe_services = len(self.joe_services)
        self.wanted_npcs: List[Dict[str, Any]] = list(npcs_doc.get("wanted_npcs", []))
        self.jackson_cfg: Dict[str, Any] = dict(npcs_doc.get("dr_jackson", {}))
        self.retired_npcs: List[Dict[str, Any]] = list(npcs_doc.get("retired_npcs", []))

        self.water_purity_tiers: List[Dict[str, Any]] = list(cfg.get("water_purity_tiers", []))
        self.chemical_grades: List[Dict[str, Any]] = list(cfg.get("chemical_grades", []))
        self.display_high_value_threshold = float(cfg.get("display_high_value_threshold", 350.0))
        self.high_value_buyer_price_mult = float(cfg.get("high_value_buyer_price_mult", 1.25))
        self.attractiveness_demand_per_tier = float(cfg.get("attractiveness_demand_per_tier", 0.05))
        self.breeding_cfg: Dict[str, Any] = dict(cfg.get("breeding", {}))
        self.investigation_cfg: Dict[str, Any] = dict(cfg.get("investigation", {}))

    def _aggregate_modifiers(self) -> Dict[str, float]:
        mods: Dict[str, float] = {
            "scavenge_yield_mult": 1.0,
            "heat_gain_mult": 1.0,
            "suspicion_gain_mult": 1.0,
            "wholesale_discount": 0.0,
            "retail_price_mult": 1.0,
            "suspicion_decay_bonus": 0.0,
            "water_production_bonus": 0.0,
            "fence_sell_bonus": 1.0,
            "night_yield_mult": 1.0,
            "rest_bonus": 0.0,
            "evidence_destroy_bonus": 0.0,
            "starting_cash_bonus": 0.0,
            "reputation_gain_mult": 1.0,
            "reputation_loss_mult": 1.0,
            "rent_discount": 0.0,
            "starting_security_rep": 0.0,
            "wanted_bounty_mult": 1.0,
            "disable_wanted_npcs": 0.0,
            "cartel_protection": 0.0,
            "chem_grade_bonus": 0.0,
            "night_watch_immunity": 0.0,
            "no_night_sleep_penalty": 0.0,
            "starting_rats": 0.0,
            "starting_fish": 0.0,
            "starting_gun_permit": 0.0,
            "all_rep_bonus": 0.0,
            "starting_rev_bm_penalty": 0.0,
            "starting_rent_bonus": 0.0,
            "wild_cost_mult": 1.0,
            "insurance_perk_mult": 1.0,
            "disable_scavenge": 0.0,
            "attractiveness_penalty": 0.0,
            "daily_customer_bonus": 0.0,
        }
        mult_keys = {
            "scavenge_yield_mult",
            "heat_gain_mult",
            "suspicion_gain_mult",
            "retail_price_mult",
            "fence_sell_bonus",
            "night_yield_mult",
            "reputation_gain_mult",
            "reputation_loss_mult",
            "wanted_bounty_mult",
            "wild_cost_mult",
            "insurance_perk_mult",
        }
        sources = [self.specialization.get("passive_bonuses", {})] + [
            p.get("effects", {}) for p in self.selected_perks
        ]
        for src in sources:
            for k, v in (src or {}).items():
                if not isinstance(v, (int, float)):
                    continue
                if k in mult_keys:
                    mods[k] = mods.get(k, 1.0) * float(v)
                else:
                    mods[k] = mods.get(k, 0.0) + float(v)
        mods["wholesale_discount"] = min(0.50, max(0.0, mods["wholesale_discount"]))
        mods["rent_discount"] = min(0.50, max(0.0, mods["rent_discount"]))
        return mods

    # ------------------------------------------------------------------
    # Action & Observation layouts
    # ------------------------------------------------------------------
    def _build_action_layout(self) -> None:
        layout: List[Tuple[str, str]] = []
        for it in self.items:
            layout.append(("BUY_ITEM", it["id"]))
        for eq in self.equipment:
            layout.append(("BUY_EQUIP", eq["id"]))
        layout.append(("JOE_TOGGLE_PROTECTION", ""))
        for srv in self.joe_services:
            layout.append(("JOE_SERVICE", srv["id"]))
        layout.append(("JACKSON_INVEST", ""))
        layout.append(("PROCEED_TO_DAY", ""))

        layout.append(("SELL_LOW_MARGIN", ""))
        layout.append(("SELL_NORMAL_MARGIN", ""))
        layout.append(("SELL_HIGH_MARGIN", ""))
        layout.append(("BULK_SELL_BEST", ""))
        layout.append(("REPORT_WANTED", ""))
        layout.append(("ACCEPT_RETIRED_NPC", ""))
        layout.append(("BUTCHER_SURPLUS", ""))

        layout.append(("NIGHT_SCAVENGE", ""))
        layout.append(("NIGHT_JACKSON_VISIT", ""))
        layout.append(("NIGHT_REST", ""))

        layout.append(("SUNDAY_PAY_RENT", ""))
        layout.append(("SUNDAY_BUYOUT_CASH", ""))
        layout.append(("SUNDAY_START_MORTGAGE", ""))
        layout.append(("SUNDAY_DEFAULT_BANKRUPT", ""))

        self._action_layout = layout
        self.n_actions = len(layout)

        self.ACTION_BUY_ITEM_START = 0
        self.ACTION_BUY_ITEM_END = self.n_items
        self.ACTION_BUY_EQUIP_START = self.ACTION_BUY_ITEM_END
        self.ACTION_BUY_EQUIP_END = self.ACTION_BUY_EQUIP_START + self.n_equip
        self.ACTION_JOE_TOGGLE_PROTECTION = self.ACTION_BUY_EQUIP_END
        self.ACTION_JOE_SERVICE_START = self.ACTION_JOE_TOGGLE_PROTECTION + 1
        self.ACTION_JOE_SERVICE_END = self.ACTION_JOE_SERVICE_START + self.n_joe_services
        self.ACTION_JACKSON_INVEST = self.ACTION_JOE_SERVICE_END
        self.ACTION_PROCEED_TO_DAY = self.ACTION_JACKSON_INVEST + 1

        self.ACTION_SELL_LOW = self.ACTION_PROCEED_TO_DAY + 1
        self.ACTION_SELL_NORMAL = self.ACTION_SELL_LOW + 1
        self.ACTION_SELL_HIGH = self.ACTION_SELL_LOW + 2
        self.ACTION_BULK_SELL = self.ACTION_SELL_LOW + 3
        self.ACTION_REPORT_WANTED = self.ACTION_SELL_LOW + 4
        self.ACTION_ACCEPT_RETIRED = self.ACTION_SELL_LOW + 5
        self.ACTION_BUTCHER_SURPLUS = self.ACTION_SELL_LOW + 6

        self.ACTION_NIGHT_SCAVENGE = self.ACTION_BUTCHER_SURPLUS + 1
        self.ACTION_NIGHT_JACKSON_VISIT = self.ACTION_NIGHT_SCAVENGE + 1
        self.ACTION_NIGHT_REST = self.ACTION_NIGHT_SCAVENGE + 2

        self.ACTION_SUNDAY_PAY_RENT = self.ACTION_NIGHT_REST + 1
        self.ACTION_SUNDAY_BUYOUT = self.ACTION_SUNDAY_PAY_RENT + 1
        self.ACTION_SUNDAY_MORTGAGE = self.ACTION_SUNDAY_PAY_RENT + 2
        self.ACTION_SUNDAY_DEFAULT = self.ACTION_SUNDAY_PAY_RENT + 3

        assert self.ACTION_SUNDAY_DEFAULT == self.n_actions - 1

    def _build_observation_layout(self) -> None:
        # 32 scalar features + n_factions + n_items * 4 + n_equip
        self.obs_scalar_count = 32
        self.obs_rep_start = self.obs_scalar_count
        self.obs_item_start = self.obs_rep_start + self.n_factions
        self.obs_equip_start = self.obs_item_start + self.n_items * 4
        self.obs_size = self.obs_equip_start + self.n_equip

    def get_action_name(self, action: int) -> str:
        if 0 <= int(action) < self.n_actions:
            kind, arg = self._action_layout[int(action)]
            return f"{kind}:{arg}" if arg else kind
        return "UNKNOWN"

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _reset_state(self) -> None:
        self.day = 1
        self.phase = PHASE_MORNING
        self.morning_actions_used = 0
        self.terminated = False
        self.truncated = False
        self.win = False
        self.termination_reason: Optional[str] = None
        self.buyout_method: Optional[str] = None
        self._last_action_name = "NONE"
        self.last_event_name: Optional[str] = None

        start_cash = (
            self.base_starting_cash
            - float(self.specialization.get("starting_equipment_cost", 0.0))
            + float(self.mods["starting_cash_bonus"])
        )
        self.cash = max(0.0, start_cash)
        self.suspicion = 0.0

        self.reputation = np.zeros(self.n_factions, dtype=np.float64)
        for fac, val in (self.specialization.get("starting_reputation", {}) or {}).items():
            if fac in self.faction_index:
                self.reputation[self.faction_index[fac]] = float(val)
        if "Security" in self.faction_index and self.mods["starting_security_rep"] != 0.0:
            idx = self.faction_index["Security"]
            self.reputation[idx] = float(np.clip(self.reputation[idx] + self.mods["starting_security_rep"], -200.0, 200.0))
        if self.mods["all_rep_bonus"] != 0.0:
            self.reputation = np.clip(self.reputation + float(self.mods["all_rep_bonus"]), -200.0, 200.0)
        if self.mods["starting_rev_bm_penalty"] != 0.0:
            for f in ("Revolution", "Black Market"):
                if f in self.faction_index:
                    idx = self.faction_index[f]
                    self.reputation[idx] = float(np.clip(self.reputation[idx] + float(self.mods["starting_rev_bm_penalty"]), -200.0, 200.0))

        self.joe_protection_active = False
        self.wild_favor = 0.0
        self.buy_referral_days = 0
        self.sell_referral_days = 0
        self.captured_wanted: set[str] = set()
        self.active_wanted_npc: Optional[Dict[str, Any]] = None
        self.active_retired_npc: Optional[Dict[str, Any]] = None
        self.used_joe_services: set[str] = set()
        self.retired_npc_last_visit: Dict[str, int] = {}
        self.jackson_level = 0
        self.investigation_progress = 0.0
        self.security_case_value = 0.0
        self.gun_permit_level = int(self.mods.get("starting_gun_permit", 0.0))
        self.water_purity = 0.985 if "water_purifier" in (self.specialization.get("starting_equipment", []) or []) else 0.96
        self.chem_grade_idx = 4 if self.mods["chem_grade_bonus"] >= 1.0 else 3  # Near Pharma / Street Standard
        self.next_day_customer_penalty = 0
        self.rat_population = float(self.mods["starting_rats"])
        self.rat_avg_weight = 1.0 if self.rat_population > 0 else 0.0
        self.rat_avg_age = 1.0 if self.rat_population > 0 else 0.0
        self.fish_population = float(self.mods["starting_fish"])
        self.fish_avg_weight = 1.0 if self.fish_population > 0 else 0.0
        self.fish_avg_age = 1.0 if self.fish_population > 0 else 0.0
        self.last_step_accounting: Dict[str, float] = {
            "revenue": 0.0,
            "expenses": 0.0,
            "inventory_value_delta": 0.0,
            "event_loss": 0.0,
        }

        self.item_qty = np.zeros(self.n_items, dtype=np.float64)
        self.item_heat = np.zeros(self.n_items, dtype=np.float64)
        self.item_quality = np.ones(self.n_items, dtype=np.float64)
        self.item_market_mult = np.ones(self.n_items, dtype=np.float64)

        for iid, qty in (self.specialization.get("starting_items", {}) or {}).items():
            if iid in self.item_index:
                idx = self.item_index[iid]
                self.item_qty[idx] += float(qty)
                self.item_heat[idx] = float(self.items[idx].get("base_heat", 0.0))

        self.owned_equipment = np.zeros(self.n_equip, dtype=np.float64)
        for eid in self.specialization.get("starting_equipment", []) or []:
            if eid in self.equip_index:
                self.owned_equipment[self.equip_index[eid]] = 1.0

        self.mortgage_active = False
        self.mortgage_weeks_paid = 0
        self.rent_due = self._weekly_rent()
        self._prev_net_worth = self._net_worth()
        self._init_metrics(self._prev_net_worth)

    def _init_metrics(self, starting_nw: float) -> None:
        self._metrics: Dict[str, Any] = {
            "difficulty": self.difficulty_name,
            "specialization": self.specialization_id,
            "perks": list(self.perk_ids),
            "starting_cash": float(self.cash),
            "starting_net_worth": float(starting_nw),
            "week1_end_cash": None,
            "week1_net_worth": None,
            "equipment_records": {
                eq["id"]: {
                    "purchase_day": 0 if self.owned_equipment[i] > 0.5 else None,
                    "purchase_cost": 0.0 if self.owned_equipment[i] > 0.5 else float(self.equipment_costs[i]),
                    "cumulative_net_profit": 0.0,
                    "breakeven_day": 0 if self.owned_equipment[i] > 0.5 else None,
                }
                for i, eq in enumerate(self.equipment)
            },
            "event_records": [],
            "night_action_counts": {
                "NIGHT_SCAVENGE": 0,
                "NIGHT_JACKSON_VISIT": 0,
                "NIGHT_REST": 0,
            },
            "margin_action_counts": {
                "SELL_LOW_MARGIN": 0,
                "SELL_NORMAL_MARGIN": 0,
                "SELL_HIGH_MARGIN": 0,
                "BULK_SELL_BEST": 0,
            },
            "cash_ratios": [],
            "daily_inventory_units": [],
            "total_units_sold": 0.0,
            "max_suspicion": 0.0,
            "min_reputation": {f: float(self.reputation[i]) for i, f in enumerate(self.factions)},
            "active_event_today": None,
            "wanted_bounties_earned": 0.0,
            "wanted_captured_count": 0,
            "joe_services_used": 0,
            "burglaries_prevented": 0,
        }

    def get_episode_metrics(self) -> Dict[str, Any]:
        m = self._metrics
        n_night = max(1, sum(m["night_action_counts"].values()))
        night_ratios = {k: v / n_night for k, v in m["night_action_counts"].items()}
        avg_inv = float(np.mean(m["daily_inventory_units"])) if m["daily_inventory_units"] else 0.0
        inv_turnover = float(m["total_units_sold"]) / max(1.0, avg_inv * max(1, self.day))
        return {
            "difficulty": m["difficulty"],
            "specialization": m["specialization"],
            "perks": m["perks"],
            "starting_cash": m["starting_cash"],
            "starting_net_worth": m["starting_net_worth"],
            "week1_end_cash": m["week1_end_cash"] if m["week1_end_cash"] is not None else float(self.cash),
            "week1_net_worth": m["week1_net_worth"] if m["week1_net_worth"] is not None else float(self._net_worth()),
            "equipment_records": m["equipment_records"],
            "event_records": m["event_records"],
            "night_action_counts": m["night_action_counts"],
            "night_action_ratios": night_ratios,
            "margin_action_counts": m["margin_action_counts"],
            "avg_cash_ratio": float(np.mean(m["cash_ratios"])) if m["cash_ratios"] else 0.0,
            "inventory_turnover": inv_turnover,
            "total_units_sold": float(m["total_units_sold"]),
            "max_suspicion": float(m["max_suspicion"]),
            "min_reputation": m["min_reputation"],
            "final_reputation": {f: float(self.reputation[i]) for i, f in enumerate(self.factions)},
            "win": bool(self.win),
            "buyout_method": self.buyout_method,
            "termination_reason": self.termination_reason,
            "final_day": int(self.day),
            "final_cash": float(self.cash),
            "final_net_worth": float(self._net_worth()),
            "wanted_bounties_earned": float(m["wanted_bounties_earned"]),
            "wanted_captured_count": int(m["wanted_captured_count"]),
            "joe_services_used": int(m["joe_services_used"]),
            "burglaries_prevented": int(m["burglaries_prevented"]),
            "wild_favor_final": float(self.wild_favor),
        }

    def _has_equip(self, equip_id: str) -> bool:
        idx = self.equip_index.get(equip_id)
        return idx is not None and self.owned_equipment[idx] > 0.5

    def _storage_capacity(self) -> float:
        cap = self.base_storage_capacity
        if self._has_equip("hidden_stash"):
            cap += self.stash_storage_bonus
        return cap

    def _total_inventory_units(self) -> float:
        return float(np.sum(self.item_qty))

    def _inventory_cost_value(self) -> float:
        val = 0.0
        for i, item in enumerate(self.items):
            if self.item_qty[i] > 0:
                val += float(self.item_qty[i]) * float(item.get("base_wholesale_price", 10.0))
        return val

    def _is_retired_npc_unlocked(self, npc: Dict[str, Any]) -> bool:
        unl = npc.get("unlock", {}) or {}
        if self.specialization_id in (unl.get("specializations", []) or []):
            return True
        for pid in unl.get("perks", []) or []:
            if pid in self.perk_ids:
                return True
        for eid in unl.get("equipment", []) or []:
            if self._has_equip(eid):
                return True
        for sid in unl.get("joe_services", []) or []:
            if sid in self.used_joe_services:
                return True
        return False

    def _equip_effect(self, key: str, default: float = 0.0, multiplicative: bool = False) -> float:
        val = 1.0 if multiplicative else 0.0
        found = False
        for i, eq in enumerate(self.equipment):
            if self.owned_equipment[i] > 0.5:
                eff = (eq.get("effects", {}) or {}).get(key)
                if eff is not None:
                    found = True
                    if multiplicative:
                        val *= float(eff)
                    else:
                        val += float(eff)
        return val if found else default

    def _weekly_rent(self) -> float:
        week_idx = max(0, (self.day - 1) // 7)
        base = float(self.specialization.get("starting_rent", self.diff_cfg.get("base_weekly_rent", 200.0))) + float(self.mods["starting_rent_bonus"])
        if "weekly_rent_growth_pct" in self.diff_cfg:
            rent = base * ((1.0 + float(self.diff_cfg["weekly_rent_growth_pct"])) ** week_idx)
        else:
            rent = base + week_idx * float(self.diff_cfg.get("weekly_rent_growth", 50.0))
        rent *= 1.0 - float(self.mods["rent_discount"])
        return max(0.0, rent)

    def _sunday_required_payment(self) -> float:
        req = float(self.rent_due)
        if self.mortgage_active:
            req += self.mortgage_weekly_payment
        return req

    def _buyout_price(self) -> float:
        price = self.buyout_base
        if self.day > self.buyout_escalation_day:
            price += (self.day - self.buyout_escalation_day) * self.buyout_daily_inc
        return min(price, self.buyout_cap)

    def _wholesale_unit_cost(self, item_idx: int) -> float:
        base = float(self.items[item_idx].get("base_wholesale_price", 10.0))
        diff_mult = float(self.diff_cfg.get("wholesale_price_mult", 1.0))
        disc = float(self.mods["wholesale_discount"])
        if self.buy_referral_days > 0:
            disc = min(0.55, disc + 0.06)
        return base * diff_mult * (1.0 - disc) * float(self.item_market_mult[item_idx])

    def _has_water_production(self) -> bool:
        return self._has_equip("water_purifier") or self.mods["water_production_bonus"] > 0.0

    def _net_worth(self) -> float:
        val = float(self.cash)
        for i, item in enumerate(self.items):
            if self.item_qty[i] > 0:
                val += float(self.item_qty[i]) * float(item.get("base_wholesale_price", 10.0))
        for i in range(self.n_equip):
            if self.owned_equipment[i] > 0.5:
                val += float(self.equipment_costs[i]) * 0.5
        return val

    def _has_burglary_immunity(self) -> bool:
        if self.mods["cartel_protection"] >= 1.0:
            return True
        if self.mods["night_watch_immunity"] >= 1.0:
            return True
        if "Security" in self.faction_index and self.reputation[self.faction_index["Security"]] >= 100.0:
            return True
        return False

    def _is_item_illegal_now(self, item: Dict[str, Any]) -> bool:
        if not item.get("is_illegal", False):
            return False
        ftier = item.get("firearm_tier")
        if ftier is not None and self.gun_permit_level >= int(ftier):
            return False
        return True

    def _display_value(self) -> float:
        val = 0.0
        for i, item in enumerate(self.items):
            if self.item_qty[i] > 0:
                val += float(self.item_qty[i]) * float(item.get("base_retail_price", 10.0))
        return val

    def _attractiveness_tier(self) -> int:
        return max(0, int(np.sum(self.owned_equipment > 0.5)) + int(self.jackson_level) - int(self.mods["attractiveness_penalty"]))

    def _water_purity_mult(self) -> float:
        mult = 1.0
        for tier in self.water_purity_tiers:
            if self.water_purity >= float(tier.get("min_purity", 0.0)):
                mult = float(tier.get("price_mult", 1.0))
        return mult

    def _chem_grade_mult(self) -> float:
        if not self.chemical_grades:
            return 1.0
        idx = min(len(self.chemical_grades) - 1, max(0, int(self.chem_grade_idx)))
        return float(self.chemical_grades[idx].get("price_mult", 1.0))

    def _jackson_special_cost(self) -> float:
        base_sum = 0.0
        for iid in self.jackson_cfg.get("special_items", []) or []:
            if iid in self.item_index:
                base_sum += float(self.items[self.item_index[iid]].get("base_wholesale_price", 50.0))
        if self.day % 7 == 1 and self.jackson_level >= int(self.jackson_cfg.get("max_level", 2)):
            cost = base_sum * float(self.jackson_cfg.get("monday_price_mult", 1.50))
        else:
            cost = base_sum * float(self.jackson_cfg.get("sunday_discount", 0.85))
        if self._rep("Lower Levels") >= 100.0:  # LL_PILLAR_DISCOUNT
            cost *= 0.85
        return cost

    def _rep(self, faction: str) -> float:
        idx = self.faction_index.get(faction)
        return float(self.reputation[idx]) if idx is not None else 0.0

    def _obs(self) -> np.ndarray:
        obs = np.zeros(self.obs_size, dtype=np.float32)
        obs[0] = min(1.0, self.day / max(1, self.max_days))
        dow = self.day % 7
        obs[1] = dow / 6.0
        obs[2] = 1.0 if dow == 0 else 0.0
        obs[3 + self.phase] = 1.0

        obs[7] = min(1.0, max(0.0, self.cash / 15000.0))
        obs[8] = min(1.0, max(0.0, self._net_worth() / 15000.0))
        obs[9] = min(1.0, max(0.0, self._buyout_price() / self.buyout_cap))
        obs[10] = 1.0 if self.mortgage_active else 0.0
        obs[11] = min(1.0, self.mortgage_weeks_paid / max(1, self.mortgage_total_weeks))
        obs[12] = min(1.0, max(0.0, self._sunday_required_payment() / 2500.0))
        obs[13] = min(1.0, max(0.0, self.suspicion / 100.0))
        obs[14] = min(1.0, max(0.0, self.wild_favor / 20.0))
        obs[15] = 1.0 if self.joe_protection_active else 0.0
        obs[16] = min(1.0, max(0.0, self.buy_referral_days / 7.0))
        obs[17] = min(1.0, max(0.0, self.sell_referral_days / 7.0))
        obs[18] = 1.0 if self.active_wanted_npc is not None else 0.0
        obs[19] = (
            min(1.0, float(self.active_wanted_npc.get("bounty", 0.0)) / 1500.0)
            if self.active_wanted_npc is not None
            else 0.0
        )
        obs[20] = min(1.0, max(0.0, self.investigation_progress / 100.0))
        obs[21] = min(1.0, max(0.0, self.jackson_level / 2.0))
        obs[22] = min(1.0, max(0.0, self.water_purity))
        obs[23] = min(1.0, max(0.0, self.chem_grade_idx / 3.0))
        obs[24] = 1.0 if self._display_value() >= self.display_high_value_threshold else 0.0
        obs[25] = 1.0 if self.active_retired_npc is not None else 0.0
        obs[26] = min(1.0, max(0.0, self.rat_population / max(1.0, float(self.breeding_cfg.get("rat_max_pop", 12.0)))))
        obs[27] = min(1.0, max(0.0, self.fish_population / max(1.0, float(self.breeding_cfg.get("fish_max_pop", 10.0)))))
        obs[28] = min(1.0, max(0.0, self.rat_avg_weight / max(1.0, float(self.breeding_cfg.get("rat_max_weight", 2.2)))))
        obs[29] = min(1.0, max(0.0, self.fish_avg_weight / max(1.0, float(self.breeding_cfg.get("fish_max_weight", 2.6)))))
        obs[30] = min(1.0, max(0.0, self.security_case_value / 1500.0))
        obs[31] = min(1.0, max(0.0, self.gun_permit_level / 3.0))

        for fi in range(self.n_factions):
            obs[self.obs_rep_start + fi] = float(np.clip((self.reputation[fi] + 200.0) / 400.0, 0.0, 1.0))

        cap = max(1.0, self._storage_capacity())
        for i in range(self.n_items):
            o = self.obs_item_start + i * 4
            obs[o + 0] = min(1.0, max(0.0, self.item_qty[i] / cap))
            obs[o + 1] = min(1.0, max(0.0, self.item_heat[i] / 100.0))
            obs[o + 2] = min(1.0, max(0.0, self.item_quality[i]))
            obs[o + 3] = min(1.0, max(0.0, self.item_market_mult[i] / 2.5))

        for i in range(self.n_equip):
            obs[self.obs_equip_start + i] = 1.0 if self.owned_equipment[i] > 0.5 else 0.0

        return np.clip(obs, 0.0, 1.0).astype(np.float32)

    def _info(self, **extra: Any) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "day": int(self.day),
            "phase": int(self.phase),
            "cash": float(self.cash),
            "net_worth": float(self._net_worth()),
            "suspicion": float(self.suspicion),
            "reputation": {f: float(self.reputation[i]) for i, f in enumerate(self.factions)},
            "mortgage_active": bool(self.mortgage_active),
            "mortgage_weeks_paid": int(self.mortgage_weeks_paid),
            "win": bool(self.win),
            "termination_reason": self.termination_reason,
            "buyout_method": self.buyout_method,
            "action_name": self._last_action_name,
            "last_event": self.last_event_name,
        }
        info.update(extra)
        return info

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        else:
            # Fresh entropy each episode during training to prevent seed overfitting
            self._np_random = np.random.default_rng()
        self._reset_state()
        return self._obs(), self._info()

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=bool)
        if self.terminated or self.truncated:
            mask[self.ACTION_PROCEED_TO_DAY] = True
            return mask

        if self.phase == PHASE_MORNING:
            if self.morning_actions_used < MAX_MORNING_ACTIONS:
                cur_units = self._total_inventory_units()
                cap = self._storage_capacity()
                for i, item in enumerate(self.items):
                    if self.day < int(item.get("min_day_available", 1)):
                        continue
                    if cur_units + WHOLESALE_BATCH > cap + 1e-9:
                        continue
                    cost = self._wholesale_unit_cost(i) * WHOLESALE_BATCH
                    if self.cash + 1e-9 >= cost:
                        mask[i] = True
                for ei in range(self.n_equip):
                    if self.owned_equipment[ei] > 0.5:
                        continue
                    if self.cash + 1e-9 >= float(self.equipment_costs[ei]):
                        mask[self.ACTION_BUY_EQUIP_START + ei] = True
                if self.day >= int(self.joe_cfg.get("protection_unlock_day", 4)):
                    if self._rep("Black Market") > -60.0 or self.joe_protection_active:
                        mask[self.ACTION_JOE_TOGGLE_PROTECTION] = True
                if self.day >= int(self.joe_cfg.get("network_unlock_day", 7)):
                    pillar_mult = 0.85 if self._rep("Lower Levels") >= 100.0 else 1.0
                    for si, srv in enumerate(self.joe_services):
                        req_eq = srv.get("requires_equipment")
                        if req_eq and not self._has_equip(req_eq):
                            continue
                        if srv.get("one_time", False) and srv["id"] in self.used_joe_services:
                            continue
                        min_sec = srv.get("min_security_rep")
                        if min_sec is not None and "Security" in self.faction_index:
                            if self.reputation[self.faction_index["Security"]] + 1e-9 < float(min_sec):
                                continue
                        net_mult = float(self.diff_cfg.get("network_upgrade_cost_mult", 1.0)) * pillar_mult * float(self.mods["wild_cost_mult"])
                        if (
                            self.cash + 1e-9 >= float(srv.get("cost_cash", 0.0)) * net_mult
                            and self.wild_favor + 1e-9 >= float(srv.get("cost_favor", 0.0))
                        ):
                            mask[self.ACTION_JOE_SERVICE_START + si] = True
                # Dr. Jackson: invest on Sat/Mon if not maxed; special stock on Sat (85% Sunday discount) or Mon (150% maxed)
                max_lvl = int(self.jackson_cfg.get("max_level", 2))
                invest_costs = self.jackson_cfg.get("invest_costs", [400.0, 800.0])
                if self.jackson_level < max_lvl and (self.day % 7 in (1, 6)):
                    icost = float(invest_costs[self.jackson_level])
                    if self.cash + 1e-9 >= icost:
                        mask[self.ACTION_JACKSON_INVEST] = True
            mask[self.ACTION_PROCEED_TO_DAY] = True

        elif self.phase == PHASE_DAYTIME:
            mask[self.ACTION_SELL_LOW] = True
            mask[self.ACTION_SELL_NORMAL] = True
            mask[self.ACTION_SELL_HIGH] = True
            if np.any(self.item_qty > 0.5):
                mask[self.ACTION_BULK_SELL] = True
            if self.active_wanted_npc is not None:
                mask[self.ACTION_REPORT_WANTED] = True
            if self.active_retired_npc is not None:
                cost = float(self.active_retired_npc.get("qty", 1)) * float(
                    self.items[self.item_index[self.active_retired_npc["item_id"]]].get("base_wholesale_price", 10.0)
                ) * float(self.active_retired_npc.get("cost_mult", 0.75))
                if self.cash + 1e-9 >= cost:
                    mask[self.ACTION_ACCEPT_RETIRED] = True
            if self.rat_population >= 3.0 or self.fish_population >= 3.0:
                mask[self.ACTION_BUTCHER_SURPLUS] = True

        elif self.phase == PHASE_NIGHT:
            if self.mods["disable_scavenge"] < 0.5:
                mask[self.ACTION_NIGHT_SCAVENGE] = True
            max_lvl = int(self.jackson_cfg.get("max_level", 2))
            is_jackson_open = (self.day % 7 != 1) or (self.jackson_level >= max_lvl)
            if self.day >= 6 and is_jackson_open and self.cash + 1e-9 >= self._jackson_special_cost():
                mask[self.ACTION_NIGHT_JACKSON_VISIT] = True
            mask[self.ACTION_NIGHT_REST] = True

        elif self.phase == PHASE_SUNDAY:
            required = self._sunday_required_payment()
            can_pay = self.cash + 1e-9 >= required
            can_buyout = self.cash + 1e-9 >= self._buyout_price()
            if can_pay:
                mask[self.ACTION_SUNDAY_PAY_RENT] = True
            if can_buyout:
                mask[self.ACTION_SUNDAY_BUYOUT] = True
            if (
                not self.mortgage_active
                and self.cash + 1e-9 >= self.mortgage_min_cash
                and self.cash + 1e-9 >= (self.rent_due + self.mortgage_down_payment)
            ):
                mask[self.ACTION_SUNDAY_MORTGAGE] = True
            if not can_pay and not can_buyout:
                mask[self.ACTION_SUNDAY_DEFAULT] = True

        if not mask.any():
            mask[self.ACTION_PROCEED_TO_DAY] = True
        return mask

    def step(self, action: int):
        if self.terminated or self.truncated:
            return self._obs(), 0.0, self.terminated, self.truncated, self._info()

        action = int(action)
        self._last_action_name = self.get_action_name(action)
        reward = 0.0
        day_completed = False
        assets_before = float(self.cash) + self._inventory_cost_value()
        self.last_step_accounting = {
            "revenue": 0.0,
            "expenses": 0.0,
            "inventory_value_delta": 0.0,
            "event_loss": 0.0,
            "assets_before": assets_before,
        }
        inv_before = self._inventory_cost_value()

        if self.phase == PHASE_MORNING:
            self._phase_morning_actions(action)
        elif self.phase == PHASE_DAYTIME:
            if action == self.ACTION_REPORT_WANTED and self.active_wanted_npc is not None:
                self._report_wanted_npc()
            elif action == self.ACTION_ACCEPT_RETIRED and self.active_retired_npc is not None:
                self._accept_retired_npc()
            elif action == self.ACTION_BUTCHER_SURPLUS and (self.rat_population >= 3.0 or self.fish_population >= 3.0):
                self._butcher_surplus_animals()
            else:
                self._phase_daytime_sales(action)
                self.active_wanted_npc = None
                self.active_retired_npc = None
                self.phase = PHASE_NIGHT
        elif self.phase == PHASE_NIGHT:
            self._phase_night_actions(action)
            self._phase_night_events_and_decay()
            reward += self._phase_daily_upkeep_and_sunday()
            day_completed = True
        elif self.phase == PHASE_SUNDAY:
            reward += self._step_sunday(action)
            if not self.terminated:
                reward += self._advance_to_next_day()
                day_completed = True

        if day_completed and not self.terminated and not self.truncated:
            nw = self._net_worth()
            reward += (nw - self._prev_net_worth) * SHAPING_REWARD_SCALE
            self._prev_net_worth = nw

        if not self.terminated and not self.truncated:
            reward += self._phase_check_termination()

        inv_after = self._inventory_cost_value()
        self.last_step_accounting["inventory_value_delta"] = inv_after - inv_before
        self.last_step_accounting["assets_after"] = float(self.cash) + inv_after

        if self.record_metrics and (self.terminated or self.truncated):
            return self._obs(), float(reward), bool(self.terminated), bool(self.truncated), self._info(
                episode_metrics=self.get_episode_metrics(), accounting=self.last_step_accounting
            )
        return self._obs(), float(reward), bool(self.terminated), bool(self.truncated), self._info(
            accounting=self.last_step_accounting
        )

    # ------------------------------------------------------------------
    # Phase handlers
    # ------------------------------------------------------------------
    def _phase_morning_actions(self, action: int) -> None:
        self.morning_actions_used += 1
        if action == self.ACTION_PROCEED_TO_DAY:
            self.phase = PHASE_DAYTIME
            return

        if self.ACTION_BUY_ITEM_START <= action < self.ACTION_BUY_ITEM_END:
            i = action - self.ACTION_BUY_ITEM_START
            if self.day >= int(self.items[i].get("min_day_available", 1)):
                cost = self._wholesale_unit_cost(i) * WHOLESALE_BATCH
                if self.cash + 1e-9 >= cost and self._total_inventory_units() + WHOLESALE_BATCH <= self._storage_capacity() + 1e-9:
                    self.cash -= cost
                    self.last_step_accounting["expenses"] += cost
                    old_q = self.item_qty[i]
                    new_q = old_q + WHOLESALE_BATCH
                    self.item_quality[i] = (old_q * self.item_quality[i] + WHOLESALE_BATCH * 1.0) / max(1e-9, new_q)
                    self.item_qty[i] = new_q
                    base_h = float(self.items[i].get("base_heat", 0.0)) * float(self.mods["heat_gain_mult"])
                    self.item_heat[i] = min(100.0, (old_q * self.item_heat[i] + WHOLESALE_BATCH * base_h) / max(1e-9, new_q))
        elif self.ACTION_BUY_EQUIP_START <= action < self.ACTION_BUY_EQUIP_END:
            ei = action - self.ACTION_BUY_EQUIP_START
            cost = float(self.equipment_costs[ei])
            if self.owned_equipment[ei] < 0.5 and self.cash + 1e-9 >= cost:
                self.cash -= cost
                self.last_step_accounting["expenses"] += cost
                self.owned_equipment[ei] = 1.0
                if self.equipment[ei]["id"] == "aquaculture_tank" and self.fish_population < 2.0:
                    self.fish_population = 2.0
                    self.fish_avg_weight = 1.0
                    self.fish_avg_age = 1.0
                if self.record_metrics:
                    eid = self.equipment[ei]["id"]
                    rec = self._metrics["equipment_records"][eid]
                    rec["purchase_day"] = int(self.day)
                    rec["purchase_cost"] = cost
        elif action == self.ACTION_JOE_TOGGLE_PROTECTION:
            if self.day >= int(self.joe_cfg.get("protection_unlock_day", 4)):
                self.joe_protection_active = not self.joe_protection_active
        elif self.ACTION_JOE_SERVICE_START <= action < self.ACTION_JOE_SERVICE_END:
            si = action - self.ACTION_JOE_SERVICE_START
            srv = self.joe_services[si]
            pillar_mult = 0.85 if self._rep("Lower Levels") >= 100.0 else 1.0
            cost_cash = float(srv.get("cost_cash", 0.0)) * float(self.diff_cfg.get("network_upgrade_cost_mult", 1.0)) * pillar_mult * float(self.mods["wild_cost_mult"])
            cost_favor = float(srv.get("cost_favor", 0.0))
            if (
                self.day >= int(self.joe_cfg.get("network_unlock_day", 7))
                and self.cash + 1e-9 >= cost_cash
                and self.wild_favor + 1e-9 >= cost_favor
            ):
                self.cash -= cost_cash
                self.last_step_accounting["expenses"] += cost_cash
                self.wild_favor -= cost_favor
                self.used_joe_services.add(srv["id"])
                eff = srv.get("effects", {}) or {}
                if "suspicion_reduction" in eff:
                    self.suspicion = max(0.0, self.suspicion - float(eff["suspicion_reduction"]))
                    self.investigation_progress = 0.0
                    self.security_case_value = 0.0
                if "heat_reduction" in eff:
                    self.item_heat = np.maximum(0.0, self.item_heat - float(eff["heat_reduction"]))
                if "set_gun_permit_level" in eff:
                    self.gun_permit_level = max(self.gun_permit_level, int(eff["set_gun_permit_level"]))
                if "wholesale_discount_bonus" in eff:
                    self.buy_referral_days = max(self.buy_referral_days, int(eff.get("duration_days", 7)))
                if "retail_price_bonus" in eff:
                    self.sell_referral_days = max(self.sell_referral_days, int(eff.get("duration_days", 7)))
                for iid, qty in (eff.get("grant_items", {}) or {}).items():
                    if iid in self.item_index:
                        idx = self.item_index[iid]
                        self.item_qty[idx] += float(qty)
                if self.record_metrics:
                    self._metrics["joe_services_used"] += 1
        elif action == self.ACTION_JACKSON_INVEST:
            max_lvl = int(self.jackson_cfg.get("max_level", 2))
            invest_costs = self.jackson_cfg.get("invest_costs", [400.0, 800.0])
            if self.jackson_level < max_lvl:
                icost = float(invest_costs[self.jackson_level])
                if self.cash + 1e-9 >= icost:
                    self.cash -= icost
                    self.last_step_accounting["expenses"] += icost
                    self.jackson_level += 1

        if self.morning_actions_used >= MAX_MORNING_ACTIONS:
            self.phase = PHASE_DAYTIME

    def _report_wanted_npc(self) -> None:
        npc = self.active_wanted_npc
        if npc is None:
            return
        bounty = float(npc.get("bounty", 0.0)) * float(self.mods["wanted_bounty_mult"])
        self.cash += bounty
        self.last_step_accounting["revenue"] += bounty
        self._apply_rep("Security", float(npc.get("security_rep_gain", 5.0)))
        fac = npc.get("faction", "None")
        if fac and fac != "None":
            self._apply_rep(fac, float(npc.get("rep_penalty", -5.0)))
        self.captured_wanted.add(npc["id"])
        self.active_wanted_npc = None
        if self.record_metrics:
            self._metrics["wanted_bounties_earned"] += bounty
            self._metrics["wanted_captured_count"] += 1

    def _accept_retired_npc(self) -> None:
        npc = self.active_retired_npc
        if npc is None:
            return
        iid = npc["item_id"]
        if iid in self.item_index:
            idx = self.item_index[iid]
            qty = float(npc.get("qty", 1.0))
            cost = qty * float(self.items[idx].get("base_wholesale_price", 10.0)) * float(npc.get("cost_mult", 0.75))
            if self.cash + 1e-9 >= cost:
                self.cash -= cost
                self.last_step_accounting["expenses"] += cost
                self.item_qty[idx] += qty
                self.item_quality[idx] = 1.0
                self._apply_rep(npc.get("rep_faction", "Lower Levels"), float(npc.get("rep_gain", 2.5)))
        self.active_retired_npc = None

    def _phase_daytime_sales(self, action: int) -> None:
        if self.record_metrics:
            key = self.get_action_name(action)
            if key in self._metrics["margin_action_counts"]:
                self._metrics["margin_action_counts"][key] += 1
        if action == self.ACTION_BULK_SELL:
            self._bulk_sell()
            return
        if action == self.ACTION_SELL_LOW:
            mode = MARGIN_LOW
        elif action == self.ACTION_SELL_HIGH:
            mode = MARGIN_HIGH
        else:
            mode = MARGIN_NORMAL
        self._sell_with_margin(mode)

    def _sell_with_margin(self, mode: int) -> None:
        price_mult = MARGIN_PRICE_MULT[mode]
        demand_mult = MARGIN_DEMAND_MULT[mode]
        diff_retail = float(self.diff_cfg.get("retail_price_mult", 1.0))
        diff_demand = float(self.diff_cfg.get("customer_demand_mult", 1.0))
        equip_retail = self._equip_effect("retail_price_mult", default=1.0, multiplicative=True)
        if self.sell_referral_days > 0:
            equip_retail *= 1.10
        if self.jackson_level > 0:
            equip_retail *= 1.0 + self.jackson_level * float(self.jackson_cfg.get("investment_retail_bonus_per_level", 0.06))
        # StoreReputationPerk retail/budget bonuses
        if self._rep("Security") >= 80.0:
            equip_retail *= 1.25  # SEC_RELIABLE_VENDOR
        if self._rep("Upper Levels") >= 100.0:
            equip_retail *= 1.25  # UL_TOP_REVIEW
        elif self._rep("Upper Levels") >= 20.0:
            equip_retail *= 1.10  # UL_TIPS
        rep_demand_bonus = (1.0 if self._rep("Lower Levels") >= 20.0 else 0.0) + float(self.mods["daily_customer_bonus"])
        high_value_buyer = self._display_value() >= self.display_high_value_threshold
        attract_mult = 1.0 + self._attractiveness_tier() * self.attractiveness_demand_per_tier + rep_demand_bonus * 0.15
        equip_demand_bonus = self._equip_effect("daily_demand_bonus", default=0.0, multiplicative=False)
        water_retail = self._equip_effect("water_retail_mult", default=1.0, multiplicative=True)

        revenue = 0.0
        suspicion_added = 0.0

        for i, item in enumerate(self.items):
            qty = float(self.item_qty[i])
            if qty <= 1e-6:
                continue

            base_price = float(item.get("base_retail_price", 10.0))
            base_demand = float(item.get("daily_demand", 2.0)) + equip_demand_bonus * 0.25
            market = float(self.item_market_mult[i])
            qual = float(self.item_quality[i])

            unit_price = (
                base_price
                * price_mult
                * market
                * diff_retail
                * float(self.mods["retail_price_mult"])
                * equip_retail
                * (0.65 + 0.35 * qual)
            )
            if item.get("category") == "water":
                unit_price *= water_retail * self._water_purity_mult()
            elif item.get("category") == "contraband":
                unit_price *= self._chem_grade_mult()
            if high_value_buyer and base_price >= 50.0:
                unit_price *= self.high_value_buyer_price_mult

            demand = base_demand * demand_mult * diff_demand * attract_mult * (0.85 + 0.30 * market)
            if self.next_day_customer_penalty > 0:
                demand = max(0.1, demand - 1.0 * self.next_day_customer_penalty)
            demand *= float(self._np_random.uniform(0.80, 1.20))
            sold = min(qty, max(0.0, demand))
            if sold <= 0.0:
                continue

            rev_i = sold * unit_price
            revenue += rev_i
            self.item_qty[i] -= sold

            if self.record_metrics:
                self._metrics["total_units_sold"] += sold
                # Attribute incremental revenue to equipment
                if item.get("category") == "water" and water_retail > 1.0 and self._has_equip("bottle_printer"):
                    self._add_equip_profit("bottle_printer", rev_i * (1.0 - 1.0 / water_retail))
                if equip_retail > 1.0 and self._has_equip("security_camera"):
                    self._add_equip_profit("security_camera", rev_i * (1.0 - 1.0 / equip_retail))
                if self._metrics["active_event_today"] is not None:
                    ev_rec = self._metrics["active_event_today"]
                    if item["id"] in ev_rec["affected_items"]:
                        baseline_price = unit_price / max(0.1, market)
                        ev_rec["excess_profit"] += sold * (unit_price - baseline_price)

            is_illegal_now = self._is_item_illegal_now(item)
            heat_factor = float(self.item_heat[i]) * 0.06
            if is_illegal_now:
                heat_factor *= 1.8
                self.security_case_value += sold * float(item.get("case_value_per_unit", 40.0))
            suspicion_added += sold * heat_factor

            for fac in item.get("factions_liked", []) or []:
                self._apply_rep(fac, 0.25 * sold)
            if is_illegal_now:
                for fac in item.get("factions_disliked", []) or []:
                    self._apply_rep(fac, -0.35 * sold)

        self.cash += revenue
        self.last_step_accounting["revenue"] += revenue
        self.next_day_customer_penalty = 0
        susp_mult = (
            float(self.diff_cfg.get("suspicion_gain_mult", 1.0))
            * float(self.mods["suspicion_gain_mult"])
            * self._equip_effect("suspicion_gain_mult", default=1.0, multiplicative=True)
        )
        self.suspicion = min(100.0, self.suspicion + suspicion_added * susp_mult)

    def _bulk_sell(self) -> None:
        revenue = 0.0
        fence_bonus = float(self.mods["fence_sell_bonus"])
        susp_mult = (
            float(self.diff_cfg.get("suspicion_gain_mult", 1.0))
            * float(self.mods["suspicion_gain_mult"])
            * self._equip_effect("suspicion_gain_mult", default=1.0, multiplicative=True)
        )
        for i, item in enumerate(self.items):
            qty = float(self.item_qty[i])
            if qty <= 1e-6:
                continue
            base_price = float(item.get("base_retail_price", 10.0))
            payout = qty * base_price * BULK_FENCE_PRICE_MULT * float(self.item_market_mult[i]) * fence_bonus
            revenue += payout
            self.item_qty[i] = 0.0
            if self.record_metrics:
                self._metrics["total_units_sold"] += qty
                if self._metrics["active_event_today"] is not None:
                    ev_rec = self._metrics["active_event_today"]
                    if item["id"] in ev_rec["affected_items"]:
                        baseline = qty * base_price * BULK_FENCE_PRICE_MULT * fence_bonus
                        ev_rec["excess_profit"] += payout - baseline
            if self._is_item_illegal_now(item):
                self.suspicion = min(100.0, self.suspicion + 0.35 * qty * susp_mult)
                self.security_case_value += qty * float(item.get("case_value_per_unit", 40.0)) * 0.5
        self.cash += revenue
        self.last_step_accounting["revenue"] += revenue

    def _add_equip_profit(self, equip_id: str, profit: float) -> None:
        rec = self._metrics["equipment_records"].get(equip_id)
        if rec is None:
            return
        rec["cumulative_net_profit"] += float(profit)
        if rec["breakeven_day"] is None and rec["purchase_day"] is not None and rec["purchase_cost"] > 0:
            if rec["cumulative_net_profit"] >= rec["purchase_cost"]:
                rec["breakeven_day"] = int(self.day) - int(rec["purchase_day"])

    def _phase_night_actions(self, action: int) -> None:
        if self.record_metrics:
            key = self.get_action_name(action)
            if key in self._metrics["night_action_counts"]:
                self._metrics["night_action_counts"][key] += 1
        night_mult = float(self.mods["night_yield_mult"])
        susp_mult = (
            float(self.diff_cfg.get("suspicion_gain_mult", 1.0))
            * float(self.mods["suspicion_gain_mult"])
            * self._equip_effect("suspicion_gain_mult", default=1.0, multiplicative=True)
        )

        if action == self.ACTION_NIGHT_SCAVENGE:
            n_rolls = 1
            scav_mult = float(self.mods["scavenge_yield_mult"]) * night_mult
            eligible = [i for i, it in enumerate(self.items) if self.day >= int(it.get("min_day_available", 1))]
            if eligible:
                for _ in range(n_rolls):
                    idx = int(self._np_random.choice(eligible))
                    qty = float(self._np_random.integers(1, 3)) * scav_mult
                    room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                    qty = min(qty, room)
                    if qty <= 0:
                        break
                    self.item_qty[idx] += qty
                    self.item_quality[idx] = max(0.35, min(0.85, self.item_quality[idx] * 0.85 + 0.05))
                    self.item_heat[idx] = min(100.0, self.item_heat[idx] + float(self.items[idx].get("base_heat", 1.0)) * 0.6)
            if self.mods["no_night_sleep_penalty"] < 0.5:
                self.next_day_customer_penalty = 1

        elif action == self.ACTION_NIGHT_JACKSON_VISIT:
            cost = self._jackson_special_cost()
            if self.cash + 1e-9 >= cost:
                self.cash -= cost
                self.last_step_accounting["expenses"] += cost
                for iid in self.jackson_cfg.get("special_items", []) or []:
                    if iid in self.item_index:
                        idx = self.item_index[iid]
                        room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                        if room >= 1.0:
                            self.item_qty[idx] += 1.0
                            self.item_quality[idx] = 1.0
            if self.mods["no_night_sleep_penalty"] < 0.5:
                self.next_day_customer_penalty = 1

        elif action == self.ACTION_NIGHT_REST:
            # Sleeping inside the store ends the night with no next-day customer penalty
            pass

    def _butcher_surplus_animals(self) -> None:
        # In-store daytime butchering (keeps 2.0 breeding pair; meat yield scales with weight)
        if self.rat_population >= 3.0:
            butchered_rats = np.floor(self.rat_population - 2.0)
            w_r = max(0.3, float(self.rat_avg_weight))
            self.rat_population = max(0.0, self.rat_population - butchered_rats)
            self.rat_avg_age = 2.0 if self.rat_population > 0 else 0.0
            if "rat_meat" in self.item_index:
                r_idx = self.item_index["rat_meat"]
                room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                self.item_qty[r_idx] += min(room, butchered_rats * 2.0 * w_r)
            if "scrap_metal" in self.item_index:
                s_idx = self.item_index["scrap_metal"]
                room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                self.item_qty[s_idx] += min(room, butchered_rats * 0.5)
        if self.fish_population >= 3.0:
            had_caviar = self.fish_population >= 4.0
            butchered_fish = np.floor(self.fish_population - 2.0)
            w_f = max(0.4, float(self.fish_avg_weight))
            self.fish_population = max(0.0, self.fish_population - butchered_fish)
            self.fish_avg_age = 2.0 if self.fish_population > 0 else 0.0
            if "fish_fillet" in self.item_index:
                f_idx = self.item_index["fish_fillet"]
                room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                self.item_qty[f_idx] += min(room, butchered_fish * 2.0 * w_f)
            if had_caviar and "caviar_jar" in self.item_index:
                c_idx = self.item_index["caviar_jar"]
                room = max(0.0, self._storage_capacity() - self._total_inventory_units())
                self.item_qty[c_idx] += min(room, 1.0)

    def _step_sunday(self, action: int) -> float:
        required = self._sunday_required_payment()
        buyout_price = self._buyout_price()

        if action == self.ACTION_SUNDAY_BUYOUT and self.cash + 1e-9 >= buyout_price:
            self.cash -= buyout_price
            self.last_step_accounting["expenses"] += buyout_price
            self.win = True
            self.buyout_method = "cash"
            self.termination_reason = "buyout_cash"
            self.terminated = True
            return 1000.0 + (100.0 - float(self.day)) * 10.0

        if (
            action == self.ACTION_SUNDAY_MORTGAGE
            and not self.mortgage_active
            and self.cash + 1e-9 >= self.mortgage_min_cash
            and self.cash + 1e-9 >= (self.rent_due + self.mortgage_down_payment)
        ):
            down_total = self.rent_due + self.mortgage_down_payment
            self.cash -= down_total
            self.last_step_accounting["expenses"] += down_total
            self.mortgage_active = True
            self.mortgage_weeks_paid = 0
            return 0.0

        if action == self.ACTION_SUNDAY_PAY_RENT and self.cash + 1e-9 >= required:
            self.cash -= required
            self.last_step_accounting["expenses"] += required
            if self.mortgage_active:
                self.mortgage_weeks_paid += 1
                if self.mortgage_weeks_paid >= self.mortgage_total_weeks:
                    self.win = True
                    self.buyout_method = "mortgage"
                    self.termination_reason = "buyout_mortgage"
                    self.terminated = True
                    return 1000.0 + (100.0 - float(self.day)) * 10.0
            return 0.0

        # Default / Bankruptcy
        self.terminated = True
        self.termination_reason = "bankrupt"
        return -1000.0

    # ------------------------------------------------------------------
    # Stage 4, 5, 6: Night Events/Decay, Upkeep/Sunday, Termination
    # ------------------------------------------------------------------
    def _phase_night_events_and_decay(self) -> None:
        # Passive water production
        passive_water = self._equip_effect("daily_water_production", default=0.0) + float(
            self.mods["water_production_bonus"]
        )
        if passive_water > 0 and "purified_water" in self.item_index:
            w_idx = self.item_index["purified_water"]
            self.item_qty[w_idx] += passive_water
            if self.record_metrics and self._has_equip("water_purifier"):
                eq_water = self._equip_effect("daily_water_production", default=0.0)
                if eq_water > 0:
                    self._add_equip_profit(
                        "water_purifier", eq_water * float(self.items[w_idx].get("base_wholesale_price", 12.0))
                    )

        # Passive hydroponic harvest & animal breeding
        hydro_prod = self._equip_effect("daily_hydro_production", default=0.0)
        if hydro_prod > 0 and "hydro_produce" in self.item_index:
            h_idx = self.item_index["hydro_produce"]
            room = max(0.0, self._storage_capacity() - self._total_inventory_units())
            added = min(room, hydro_prod)
            self.item_qty[h_idx] += added
            if self.record_metrics and added > 0 and self._has_equip("hydroponic_system"):
                self._add_equip_profit("hydroponic_system", added * float(self.items[h_idx].get("base_wholesale_price", 26.0)))

        if self.rat_population > 0:
            self.rat_avg_age += 1.0
            opt_r = float(self.breeding_cfg.get("rat_optimal_age", 6.0))
            max_age_r = float(self.breeding_cfg.get("rat_max_age", 14.0))
            if self.rat_avg_age <= opt_r:
                self.rat_avg_weight = min(
                    float(self.breeding_cfg.get("rat_max_weight", 2.2)),
                    self.rat_avg_weight + float(self.breeding_cfg.get("rat_growth_per_day", 0.22)),
                )
            else:
                self.rat_avg_weight = max(
                    float(self.breeding_cfg.get("rat_min_weight", 0.4)),
                    self.rat_avg_weight - float(self.breeding_cfg.get("rat_aging_loss_per_day", 0.14)),
                )
            if self.rat_avg_age >= max_age_r and self.rat_population > 2.0:
                self.rat_population = max(2.0, self.rat_population - 0.5)
        if self.rat_population >= 2.0:
            max_r = float(self.breeding_cfg.get("rat_max_pop", 12.0))
            rate_r = float(self.breeding_cfg.get("rat_breed_rate", 0.45))
            self.rat_population = min(max_r, self.rat_population + rate_r)

        if self._has_equip("aquaculture_tank") and self.fish_population > 0:
            self.fish_avg_age += 1.0
            opt_f = float(self.breeding_cfg.get("fish_optimal_age", 7.0))
            max_age_f = float(self.breeding_cfg.get("fish_max_age", 16.0))
            if self.fish_avg_age <= opt_f:
                self.fish_avg_weight = min(
                    float(self.breeding_cfg.get("fish_max_weight", 2.6)),
                    self.fish_avg_weight + float(self.breeding_cfg.get("fish_growth_per_day", 0.25)),
                )
            else:
                self.fish_avg_weight = max(
                    float(self.breeding_cfg.get("fish_min_weight", 0.5)),
                    self.fish_avg_weight - float(self.breeding_cfg.get("fish_aging_loss_per_day", 0.16)),
                )
            if self.fish_avg_age >= max_age_f and self.fish_population > 2.0:
                self.fish_population = max(2.0, self.fish_population - 0.4)
        if self._has_equip("aquaculture_tank") and self.fish_population >= 2.0:
            max_f = float(self.breeding_cfg.get("fish_max_pop", 10.0))
            rate_f = float(self.breeding_cfg.get("fish_breed_rate", 0.35))
            self.fish_population = min(max_f, self.fish_population + rate_f)

        # Nightly Power & Janitorial fees (wikily.gg: Power 5 + 1/10d, Janitorial 3 + 1/10d)
        nightly_service_fee = (5.0 + self.day // 10) + (3.0 + self.day // 10)
        if self.cash + 1e-9 >= nightly_service_fee:
            self.cash -= nightly_service_fee
            self.last_step_accounting["expenses"] += nightly_service_fee
        else:
            paid = float(self.cash)
            self.cash = 0.0
            self.last_step_accounting["expenses"] += paid

        # Passive suspicion decay & security camera rep
        susp_decay = float(self.mods["suspicion_decay_bonus"]) + self._equip_effect("daily_suspicion_decay", default=0.0)
        self.suspicion = max(0.0, self.suspicion - susp_decay)
        sec_rep = self._equip_effect("security_rep_daily", default=0.0)
        if sec_rep != 0.0:
            self._apply_rep("Security", sec_rep)

        # Heat decay (18/night per wiki) & spoilage
        heat_decay = self.stolen_heat_decay + self._equip_effect("heat_decay_bonus", default=0.0)
        self.item_heat = np.maximum(0.0, self.item_heat - heat_decay)
        spoil_red = min(0.9, self._equip_effect("spoilage_reduction", default=0.0))
        for i, item in enumerate(self.items):
            spoil = float(item.get("spoilage_rate", 0.0)) * (1.0 - spoil_red)
            if spoil > 0 and self.item_qty[i] > 0:
                saved_qty = self.item_qty[i] * float(item.get("spoilage_rate", 0.0)) * spoil_red
                if self.record_metrics and saved_qty > 0 and self._has_equip("cleaning_robot"):
                    self._add_equip_profit(
                        "cleaning_robot", saved_qty * float(item.get("base_wholesale_price", 10.0))
                    )
                self.item_qty[i] *= max(0.0, 1.0 - spoil)
                self.item_quality[i] = max(0.2, self.item_quality[i] - spoil * 0.5)

        # Joe Wild nightly protection/insurance (totalWealth / 400 + 3) & burglary roll
        prot_unlock = int(self.joe_cfg.get("protection_unlock_day", 4))
        if self._rep("Black Market") <= -60.0:
            self.joe_protection_active = False  # BM_UNINSURABLE
        if self.joe_protection_active and self.day >= prot_unlock:
            ins_mult = float(self.diff_cfg.get("insurance_mult", 1.0)) * float(self.mods["insurance_perk_mult"])
            if self._rep("Lower Levels") <= -60.0:
                ins_mult *= 2.0  # LL_TARGET
            fee = (self._net_worth() / 400.0 + 3.0) * ins_mult
            if self.cash + 1e-9 >= fee:
                self.cash -= fee
                self.last_step_accounting["expenses"] += fee
                payback = float(self.diff_cfg.get("wild_favor_payback", 0.50))
                self.wild_favor += max(1.0, fee * payback * 0.05)
            else:
                self.joe_protection_active = False

        if self.day >= prot_unlock and not self._has_burglary_immunity():
            burg_prob = float(self.joe_cfg.get("burglary_base_prob", 0.14))
            if self._rep("Security") >= 40.0:
                burg_prob *= 0.84  # SEC_PROTECTION
            if self._rep("Lower Levels") <= -60.0:
                burg_prob *= 1.33  # LL_TARGET
            mit = float(self.joe_cfg.get("burglary_protection_mitigation", 0.85))
            if self._np_random.random() < burg_prob:
                if self.joe_protection_active and self._np_random.random() < mit:
                    if self.record_metrics:
                        self._metrics["burglaries_prevented"] += 1
                else:
                    cash_loss = min(220.0, self.cash * 0.12)
                    self.cash = max(0.0, self.cash - cash_loss)
                    self.last_step_accounting["event_loss"] += cash_loss
                    stocked = np.flatnonzero(self.item_qty >= 1.0)
                    if len(stocked) > 0:
                        vict = int(self._np_random.choice(stocked))
                        self.item_qty[vict] *= 0.80

        if self.buy_referral_days > 0:
            self.buy_referral_days -= 1
        if self.sell_referral_days > 0:
            self.sell_referral_days -= 1

        # Purifier & Chem Grade progression
        if self._has_equip("water_purifier"):
            target_purity = 0.9995 if self._has_equip("bottle_printer") else 0.992
            self.water_purity = min(1.0, max(self.water_purity, target_purity))
        if self.mods["chem_grade_bonus"] >= 1.0 and self._has_equip("hidden_stash"):
            self.chem_grade_idx = 5  # Pharma Grade
        elif self._has_equip("hidden_stash"):
            self.chem_grade_idx = max(self.chem_grade_idx, 4)  # Near Pharma

        # Security Investigation Progress (decays -20/day below 80; Tight Lips 0.5x; Security rep 100 halts)
        sec_rep_val = self._rep("Security")
        tight_lips = 0.5 if self._rep("Lower Levels") >= 80.0 else 1.0
        if sec_rep_val < 100.0:
            if self.suspicion >= 40.0:
                self.investigation_progress = min(100.0, self.investigation_progress + (self.suspicion - 35.0) * 0.25 * tight_lips)
            elif self.investigation_progress < float(self.investigation_cfg.get("decay_threshold", 80.0)):
                decay = float(self.investigation_cfg.get("nightly_decay", 4.0))
                self.investigation_progress = max(0.0, self.investigation_progress - decay)

        if self.record_metrics:
            nw = self._net_worth()
            self._metrics["cash_ratios"].append(float(self.cash) / max(1.0, nw))
            self._metrics["daily_inventory_units"].append(float(np.sum(self.item_qty)))
            self._metrics["max_suspicion"] = max(self._metrics["max_suspicion"], float(self.suspicion))
            for fi, f in enumerate(self.factions):
                self._metrics["min_reputation"][f] = min(
                    self._metrics["min_reputation"][f], float(self.reputation[fi])
                )
            if self.day == 7:
                self._metrics["week1_end_cash"] = float(self.cash)
                self._metrics["week1_net_worth"] = float(nw)

    def _phase_daily_upkeep_and_sunday(self) -> float:
        # Upkeep/rent is settled weekly on Sunday when the Landlord visits as the last customer.
        return self._advance_to_next_day()

    def _advance_to_next_day(self) -> float:
        self.day += 1
        if self.day > self.max_days:
            self.truncated = True
            self.termination_reason = "max_days"
            return -500.0

        self._roll_market_and_events()
        if self.day % 7 == 0:
            self.phase = PHASE_SUNDAY
            self.rent_due = self._weekly_rent()
        else:
            self.phase = PHASE_MORNING
            self.morning_actions_used = 0
        return 0.0

    def _roll_market_and_events(self) -> None:
        self.last_event_name = None
        if self.record_metrics:
            self._metrics["active_event_today"] = None
        for i, item in enumerate(self.items):
            vol = float(item.get("scarcity_volatility", 0.2))
            # Mean-reverting multiplier around 1.0
            drift = 0.5 * (1.0 - self.item_market_mult[i])
            shock = float(self._np_random.normal(0.0, vol * 0.45))
            self.item_market_mult[i] = float(np.clip(self.item_market_mult[i] + drift + shock, 0.55, 2.20))

        # Roll Wanted NPC visit
        self.active_wanted_npc = None
        if self.mods["disable_wanted_npcs"] < 0.5 and self.wanted_npcs:
            candidates = [n for n in self.wanted_npcs if n["id"] not in self.captured_wanted]
            if candidates:
                self._np_random.shuffle(candidates)
                for npc in candidates:
                    if self._np_random.random() < float(npc.get("visit_prob", 0.04)):
                        self.active_wanted_npc = npc
                        break

        # Roll Retired NPC visit (only if unlocked AND weekly cooldown elapsed)
        self.active_retired_npc = None
        if self.retired_npcs:
            unlocked = [
                npc
                for npc in self.retired_npcs
                if self._is_retired_npc_unlocked(npc)
                and (self.day - self.retired_npc_last_visit.get(npc["id"], -999)) >= int(npc.get("weekly_cooldown_days", 7))
            ]
            if unlocked:
                self._np_random.shuffle(unlocked)
                chosen = unlocked[0]
                self.active_retired_npc = chosen
                self.retired_npc_last_visit[chosen["id"]] = int(self.day)

        for ev in self.events:
            if self.day < int(ev.get("min_day", 1)):
                continue
            if self._np_random.random() < float(ev.get("probability", 0.0)):
                self.last_event_name = ev.get("name", ev.get("id"))
                eff = ev.get("effects", {}) or {}
                affected_items = list((eff.get("market_multipliers", {}) or {}).keys())
                for iid, mult in (eff.get("market_multipliers", {}) or {}).items():
                    if iid in self.item_index:
                        self.item_market_mult[self.item_index[iid]] = float(np.clip(mult, 0.45, 2.50))
                if "suspicion_from_hot_inventory" in eff:
                    hot_units = float(np.sum(self.item_qty * (self.item_heat > 5.0)))
                    self.suspicion = min(100.0, self.suspicion + hot_units * float(eff["suspicion_from_hot_inventory"]))
                for fac, delta in (eff.get("reputation_delta", {}) or {}).items():
                    self._apply_rep(fac, float(delta))
                if self.record_metrics:
                    stock_snap = {
                        self.items[self.item_index[iid]]["id"]: float(self.item_qty[self.item_index[iid]])
                        for iid in affected_items
                        if iid in self.item_index
                    }
                    ev_rec = {
                        "day": int(self.day),
                        "event_id": ev.get("id"),
                        "event_name": self.last_event_name,
                        "affected_items": affected_items,
                        "stock_at_event": stock_snap,
                        "excess_profit": 0.0,
                    }
                    self._metrics["event_records"].append(ev_rec)
                    self._metrics["active_event_today"] = ev_rec
                break

    def _apply_rep(self, faction: str, delta: float) -> None:
        if faction not in self.faction_index:
            return
        idx = self.faction_index[faction]
        if delta >= 0:
            adj = delta * float(self.mods["reputation_gain_mult"]) * float(self.diff_cfg.get("reputation_gain_mult", 1.0))
        else:
            adj = delta * float(self.mods["reputation_loss_mult"]) * float(self.diff_cfg.get("reputation_loss_mult", 1.0))
        self.reputation[idx] = float(np.clip(self.reputation[idx] + adj, -200.0, 200.0))

    def _phase_check_termination(self) -> float:
        if self.suspicion >= 100.0:
            self.terminated = True
            self.termination_reason = "arrested"
            return -1000.0
        if self.investigation_progress >= 100.0:
            fine_limit = float(self.investigation_cfg.get("fine_case_limit", 300.0))
            exec_limit = float(self.investigation_cfg.get("execution_case_limit", 1500.0))
            if self.security_case_value < fine_limit:
                fine = max(0.0, float(self.security_case_value))
                if self.cash + 1e-9 >= fine:
                    self.cash -= fine
                    self.last_step_accounting["expenses"] += fine
                    self._apply_rep("Security", float(self.investigation_cfg.get("fine_security_rep_penalty", -10.0)))
                    self.investigation_progress = 0.0
                    self.security_case_value = 0.0
                    self.suspicion = max(0.0, self.suspicion - 30.0)
                else:
                    self.terminated = True
                    self.termination_reason = "arrested_unpaid_fine"
                    return -1000.0
            elif self.security_case_value >= exec_limit:
                self.terminated = True
                self.termination_reason = "executed"
                return -1000.0
            else:
                self.terminated = True
                self.termination_reason = "arrested_investigation"
                return -1000.0
        for fac in ("Security", "Lower Levels", "Revolution"):
            if fac in self.faction_index and self.reputation[self.faction_index[fac]] <= -100.0:
                self.terminated = True
                self.termination_reason = "faction_hostile"
                return -1000.0
        return 0.0

    def render(self) -> None:
        print(
            f"Day {self.day} | Phase {self.phase} | Cash {self.cash:.1f} | "
            f"NW {self._net_worth():.1f} | Susp {self.suspicion:.1f}"
        )
