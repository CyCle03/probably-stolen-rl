from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from evaluate.analyze_value import (
    compare_distributions,
    detect_path_closure_warnings,
    generate_ab_comparison_report,
    generate_report,
)


def _make_episode_log(
    specialization: str,
    perks: List[str],
    win: int,
    final_day: int = 20,
) -> Dict[str, Any]:
    return {
        "specialization": specialization,
        "perks": perks,
        "win": win,
        "final_day": final_day,
        "starting_net_worth": 500.0,
        "week1_net_worth": 2500.0 if win else 600.0,
        "week1_end_cash": 1500.0 if win else 100.0,
        "final_net_worth": 15000.0 if win else 400.0,
        "avg_cash_ratio": 0.6 if win else 0.2,
        "inventory_turnover": 0.5,
        "max_suspicion": 10.0,
        "min_reputation": {"Security": 5.0, "Lower Levels": 5.0, "Revolution": 5.0},
        "event_records": [],
        "margin_action_counts": {"BULK_SELL_BEST": 0, "SELL_LOW_MARGIN": 1, "SELL_HIGH_MARGIN": 2},
        "night_action_ratios": {"NIGHT_SCAVENGE": 0.2, "NIGHT_JACKSON_VISIT": 0.1, "NIGHT_REST": 0.7},
        "equipment_records": {
            "water_purifier": {
                "purchase_day": 3 if win else None,
                "purchase_cost": 250.0,
                "cumulative_net_profit": 500.0 if win else 0.0,
                "breakeven_day": 6 if win else None,
            }
        },
    }


def test_detect_path_closure_risks_filters_zero_win_rate():
    df = pd.DataFrame(
        [
            {"build": "apprentice | savings", "episodes": 10, "win_rate": 0.8, "mean_clear_day": 18.0},
            {"build": "rock_bottom | none", "episodes": 10, "win_rate": 0.0, "mean_clear_day": 45.0},
        ]
    )
    risks = detect_path_closure_warnings(df)
    assert len(risks) == 1
    assert risks[0]["build"] == "rock_bottom | none"
    assert risks[0]["win_rate"] == 0.0
    assert risks[0]["episodes"] == 10

    assert detect_path_closure_warnings(pd.DataFrame()) == []
    assert detect_path_closure_warnings(pd.DataFrame([{"build": "x", "episodes": 1}])) == []


def test_generate_report_warns_on_zero_clear_rate_build(tmp_path: Path):
    logs = [
        _make_episode_log("apprentice", ["savings"], win=1, final_day=18),
        _make_episode_log("apprentice", ["savings"], win=1, final_day=20),
        _make_episode_log("rock_bottom", ["convict"], win=0, final_day=42),
        _make_episode_log("rock_bottom", ["convict"], win=0, final_day=50),
    ]
    report_path = Path(generate_report(logs, output_dir=str(tmp_path)))
    assert report_path.exists()

    content = report_path.read_text(encoding="utf-8")
    assert "경고 — 경로 폐쇄(Path Closure) 위험 신호" in content
    assert "rock_bottom | convict" in content
    assert "클리어율 0.0%" in content
    assert "apprentice | savings" in content
    # Only the 0% build should be listed in the warning bullets
    warning_section = content.split("## 1.")[0]
    assert "rock_bottom | convict" in warning_section
    assert "apprentice | savings" not in warning_section


def test_generate_report_no_warning_when_all_builds_clear(tmp_path: Path):
    logs = [
        _make_episode_log("apprentice", ["savings"], win=1, final_day=18),
        _make_episode_log("apprentice", ["savings"], win=0, final_day=30),
        _make_episode_log("fence", ["vigilant"], win=1, final_day=21),
    ]
    report_path = Path(generate_report(logs, output_dir=str(tmp_path)))
    assert report_path.exists()

    content = report_path.read_text(encoding="utf-8")
    warning_section = content.split("## 1.")[0]
    assert "경고" not in warning_section
    assert "경로 폐쇄" not in warning_section


def test_compare_distributions_separates_axes_and_flags_path_closure_regression(tmp_path: Path):
    baseline = [
        _make_episode_log("apprentice", ["savings"], win=1, final_day=18),
        _make_episode_log("apprentice", ["savings"], win=1, final_day=22),
        _make_episode_log("fence", ["vigilant"], win=1, final_day=24),
        _make_episode_log("fence", ["vigilant"], win=0, final_day=45),
    ]
    candidate = [
        _make_episode_log("apprentice", ["savings"], win=1, final_day=16),
        _make_episode_log("apprentice", ["savings"], win=1, final_day=20),
        _make_episode_log("fence", ["vigilant"], win=0, final_day=50),
        _make_episode_log("fence", ["vigilant"], win=0, final_day=55),
    ]

    df = compare_distributions(baseline, candidate)
    app_row = df[df["build"] == "apprentice | savings"].iloc[0]
    assert app_row["base_win_rate"] == 1.0
    assert app_row["cand_win_rate"] == 1.0
    assert app_row["delta_clear_day"] == -2.0
    assert bool(app_row["path_closure_regression"]) is False

    fence_row = df[df["build"] == "fence | vigilant"].iloc[0]
    assert fence_row["base_win_rate"] == 0.5
    assert fence_row["cand_win_rate"] == 0.0
    assert bool(fence_row["path_closure_regression"]) is True

    report_path = Path(
        generate_ab_comparison_report(
            baseline,
            candidate,
            output_dir=str(tmp_path),
            seed_range_label="seeds 5000..5001",
        )
    )
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "경고 — 경로 폐쇄 회귀 감지" in content
    assert "fence | vigilant" in content
    assert "seeds 5000..5001" in content
