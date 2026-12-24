from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from sklearn.ensemble import RandomForestRegressor

from env.probably_stolen_env import ProbablyStolenEnv


def simulate_build_episodes(
    model_path: Optional[str],
    difficulty: str,
    specialization: str,
    perks: List[str],
    n_episodes: int = 200,
    data_dir: str = "data",
    max_days: int = 150,
    seed_offset: int = 5000,
) -> List[Dict[str, Any]]:
    model = MaskablePPO.load(model_path) if model_path and os.path.exists(f"{model_path}.zip") or (model_path and os.path.exists(model_path)) else None
    env = ProbablyStolenEnv(
        difficulty=difficulty,
        specialization=specialization,
        perks=perks,
        data_dir=data_dir,
        max_days=max_days,
        record_metrics=True,
    )
    rng = np.random.default_rng(seed_offset)
    logs: List[Dict[str, Any]] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        info: Dict[str, Any] = {}
        while not done:
            masks = env.action_masks()
            if model is not None:
                action, _ = model.predict(obs, deterministic=False, action_masks=masks)
                act_int = int(action)
            else:
                act_int = int(rng.choice(np.flatnonzero(masks)))
            obs, _, terminated, truncated, info = env.step(act_int)
            done = terminated or truncated
        em = info.get("episode_metrics") or env.get_episode_metrics()
        logs.append(em)

    return logs


def _build_tier_table(logs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for m in logs:
        build_key = f"{m['specialization']} | {'+'.join(m['perks']) if m['perks'] else 'none'}"
        start_nw = max(1.0, float(m["starting_net_worth"]))
        w1_growth = float(m["week1_net_worth"]) / start_nw
        rows.append(
            {
                "build": build_key,
                "specialization": m["specialization"],
                "perks": ",".join(m["perks"]),
                "win": int(m["win"]),
                "final_day": int(m["final_day"]),
                "week1_growth": w1_growth,
                "final_net_worth": float(m["final_net_worth"]),
            }
        )
    df = pd.DataFrame(rows)
    grouped = []
    for b, g in df.groupby("build"):
        wins_df = g[g["win"] == 1]
        win_rate = float(g["win"].mean())
        mean_clear = float(wins_df["final_day"].mean()) if len(wins_df) > 0 else float(g["final_day"].mean())
        p10_clear = float(np.percentile(wins_df["final_day"], 10)) if len(wins_df) > 0 else float(g["final_day"].min())
        w1_g = float(g["week1_growth"].mean())
        score = win_rate * 100.0 - mean_clear * 0.5
        grouped.append(
            {
                "build": b,
                "episodes": len(g),
                "win_rate": win_rate,
                "mean_clear_day": mean_clear,
                "top10pct_clear_day": p10_clear,
                "week1_capital_growth": w1_g,
                "efficiency_score": score,
            }
        )
    res = pd.DataFrame(grouped).sort_values(by="efficiency_score", ascending=False).reset_index(drop=True)
    # Assign Tiers
    tiers = []
    n = len(res)
    for idx in range(n):
        if idx == 0 or idx < max(1, int(np.ceil(n * 0.2))):
            tiers.append("S")
        elif idx < max(2, int(np.ceil(n * 0.5))):
            tiers.append("A")
        elif idx < max(3, int(np.ceil(n * 0.8))):
            tiers.append("B")
        else:
            tiers.append("C")
    res["tier"] = tiers
    return res


def detect_path_closure_warnings(build_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Return builds/strategies with 0% clear rate as path-closure risk signals."""
    if build_df.empty or "win_rate" not in build_df.columns:
        return []
    zero_df = build_df[build_df["win_rate"] <= 0.0]
    warnings: List[Dict[str, Any]] = []
    for _, row in zero_df.iterrows():
        warnings.append(
            {
                "build": str(row["build"]),
                "episodes": int(row["episodes"]),
                "win_rate": float(row["win_rate"]),
            }
        )
    return warnings


def _equipment_roi_table(logs: List[Dict[str, Any]]) -> pd.DataFrame:
    equip_stats: Dict[str, List[Dict[str, Any]]] = {}
    for m in logs:
        for eid, rec in m["equipment_records"].items():
            equip_stats.setdefault(eid, []).append(
                {
                    "purchased": rec["purchase_day"] is not None,
                    "purchase_day": rec["purchase_day"],
                    "purchase_cost": rec["purchase_cost"],
                    "net_profit": rec["cumulative_net_profit"],
                    "breakeven_day": rec["breakeven_day"],
                    "win": int(m["win"]),
                    "final_day": int(m["final_day"]),
                }
            )
    rows = []
    for eid, items in equip_stats.items():
        edf = pd.DataFrame(items)
        adopted = edf[edf["purchased"]]
        not_adopted = edf[~edf["purchased"]]
        adopt_rate = float(edf["purchased"].mean())
        mean_cost = float(adopted["purchase_cost"].mean()) if len(adopted) > 0 else 0.0
        mean_profit = float(adopted["net_profit"].mean()) if len(adopted) > 0 else 0.0
        roi = (mean_profit / mean_cost) if mean_cost > 0 else 0.0
        be_days = adopted["breakeven_day"].dropna()
        mean_be = float(be_days.mean()) if len(be_days) > 0 else np.nan
        # Clear-day reduction on wins
        w_ad = adopted[adopted["win"] == 1]["final_day"]
        w_no = not_adopted[not_adopted["win"] == 1]["final_day"]
        day_diff = (float(w_no.mean()) - float(w_ad.mean())) if (len(w_ad) > 2 and len(w_no) > 2) else 0.0
        rows.append(
            {
                "equipment": eid,
                "adoption_rate": adopt_rate,
                "mean_purchase_day": float(adopted["purchase_day"].mean()) if len(adopted) > 0 else np.nan,
                "mean_cost": mean_cost,
                "mean_net_profit": mean_profit,
                "roi_ratio": roi,
                "mean_breakeven_days": mean_be,
                "clear_day_reduction": day_diff,
            }
        )
    return pd.DataFrame(rows).sort_values(by="roi_ratio", ascending=False).reset_index(drop=True)


def _event_ev_table(logs: List[Dict[str, Any]]) -> pd.DataFrame:
    ev_rows = []
    for m in logs:
        for ev in m["event_records"]:
            total_stock = sum(ev.get("stock_at_event", {}).values())
            ev_rows.append(
                {
                    "event_id": ev["event_id"],
                    "event_name": ev["event_name"],
                    "excess_profit": float(ev.get("excess_profit", 0.0)),
                    "stock_at_event": float(total_stock),
                    "win": int(m["win"]),
                }
            )
    if not ev_rows:
        return pd.DataFrame(columns=["event_id", "event_name", "occurrences", "mean_excess_profit", "win_pre_stock", "loss_pre_stock"])
    df = pd.DataFrame(ev_rows)
    rows = []
    for eid, g in df.groupby("event_id"):
        wg = g[g["win"] == 1]
        lg = g[g["win"] == 0]
        rows.append(
            {
                "event_id": eid,
                "event_name": g["event_name"].iloc[0],
                "occurrences": len(g),
                "mean_excess_profit": float(g["excess_profit"].mean()),
                "win_pre_stock": float(wg["stock_at_event"].mean()) if len(wg) > 0 else 0.0,
                "loss_pre_stock": float(lg["stock_at_event"].mean()) if len(lg) > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(by="mean_excess_profit", ascending=False).reset_index(drop=True)


def _turning_points_and_ml(logs: List[Dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat_rows = []
    for m in logs:
        n_margin = max(1, sum(m["margin_action_counts"].values()))
        row: Dict[str, Any] = {
            "win": int(m["win"]),
            "final_day": int(m["final_day"]),
            "week1_end_cash": float(m["week1_end_cash"]),
            "week1_net_worth": float(m["week1_net_worth"]),
            "avg_cash_ratio": float(m["avg_cash_ratio"]),
            "inventory_turnover": float(m["inventory_turnover"]),
            "max_suspicion": float(m["max_suspicion"]),
            "min_rep_security": float(m["min_reputation"].get("Security", 0.0)),
            "min_rep_lower": float(m["min_reputation"].get("Lower Levels", 0.0)),
            "min_rep_rev": float(m["min_reputation"].get("Revolution", 0.0)),
            "n_events": len(m["event_records"]),
            "bulk_sell_ratio": m["margin_action_counts"].get("BULK_SELL_BEST", 0) / n_margin,
            "low_margin_ratio": m["margin_action_counts"].get("SELL_LOW_MARGIN", 0) / n_margin,
            "high_margin_ratio": m["margin_action_counts"].get("SELL_HIGH_MARGIN", 0) / n_margin,
        }
        for k, v in m["night_action_ratios"].items():
            row[f"ratio_{k.lower()}"] = float(v)
        for eid, rec in m["equipment_records"].items():
            row[f"bought_{eid}"] = 1.0 if rec["purchase_day"] is not None else 0.0
        feat_rows.append(row)

    df = pd.DataFrame(feat_rows)

    # Turning points Win vs Loss
    win_df = df[df["win"] == 1]
    loss_df = df[df["win"] == 0]
    tp_cols = [
        "week1_end_cash",
        "week1_net_worth",
        "max_suspicion",
        "min_rep_security",
        "inventory_turnover",
        "avg_cash_ratio",
        "ratio_night_scavenge",
        "ratio_night_jackson_visit",
        "ratio_night_rest",
        "bulk_sell_ratio",
    ]
    tp_rows = []
    for c in tp_cols:
        if c not in df.columns:
            continue
        w_val = float(win_df[c].mean()) if len(win_df) > 0 else np.nan
        l_val = float(loss_df[c].mean()) if len(loss_df) > 0 else np.nan
        tp_rows.append({"metric": c, "win_mean": w_val, "loss_mean": l_val, "diff": w_val - l_val if not (np.isnan(w_val) or np.isnan(l_val)) else np.nan})
    tp_df = pd.DataFrame(tp_rows)

    # ML Feature Importance (predicting clear speed on wins, or composite win_score)
    feature_cols = [c for c in df.columns if c not in ("win", "final_day")]
    target_df = win_df if len(win_df) >= 30 else df
    y = -target_df["final_day"].values if len(win_df) >= 30 else (target_df["win"] * 200.0 - target_df["final_day"]).values
    X = target_df[feature_cols].fillna(0.0).values

    rf = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    imp_rows = []
    for i, col in enumerate(feature_cols):
        series = target_df[col].values
        corr = float(np.corrcoef(series, y)[0, 1]) if np.std(series) > 1e-9 and np.std(y) > 1e-9 else 0.0
        imp_rows.append(
            {
                "feature": col,
                "importance": float(rf.feature_importances_[i]),
                "corr_with_fast_clear": corr,
                "direction": "Faster Clear (+)" if corr >= 0 else "Slower Clear (-)",
            }
        )
    imp_df = pd.DataFrame(imp_rows).sort_values(by="importance", ascending=False).head(15).reset_index(drop=True)
    return tp_df, imp_df


def _plot_charts(
    build_df: pd.DataFrame,
    equip_df: pd.DataFrame,
    event_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Probably Stolen RL — Deep Value Analysis", fontsize=14, fontweight="bold")

    # 1. Build Clear Days
    ax = axes[0, 0]
    top_b = build_df.head(8)
    ax.barh(top_b["build"], top_b["mean_clear_day"], color="#4C78A8")
    ax.invert_yaxis()
    ax.set_title("Top Builds: Mean Clear Day (Lower is Better)")
    ax.set_xlabel("Days")

    # 2. Equipment ROI
    ax = axes[0, 1]
    if len(equip_df) > 0:
        ax.barh(equip_df["equipment"], equip_df["roi_ratio"] * 100.0, color="#54A24B")
        ax.invert_yaxis()
    ax.set_title("Equipment ROI (%)")
    ax.set_xlabel("ROI (%)")

    # 3. Event EV
    ax = axes[1, 0]
    if len(event_df) > 0:
        ax.barh(event_df["event_name"], event_df["mean_excess_profit"], color="#F58518")
        ax.invert_yaxis()
    ax.set_title("Event Expected Excess Profit per Occurrence")
    ax.set_xlabel("Credits")

    # 4. Feature Importance
    ax = axes[1, 1]
    top_f = imp_df.head(12)
    colors = ["#54A24B" if d.startswith("Faster") else "#E45756" for d in top_f["direction"]]
    ax.barh(top_f["feature"], top_f["importance"], color=colors)
    ax.invert_yaxis()
    ax.set_title("Top 12 Clear-Speed Drivers (Random Forest)")
    ax.set_xlabel("Importance")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data available._"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append("N/A" if np.isnan(v) else f"{v:.3f}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def generate_report(
    logs: List[Dict[str, Any]],
    output_dir: str = "evaluate/output",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    build_df = _build_tier_table(logs)
    equip_df = _equipment_roi_table(logs)
    event_df = _event_ev_table(logs)
    tp_df, imp_df = _turning_points_and_ml(logs)

    build_df.to_csv(os.path.join(output_dir, "build_tiers.csv"), index=False)
    equip_df.to_csv(os.path.join(output_dir, "equipment_roi.csv"), index=False)
    event_df.to_csv(os.path.join(output_dir, "event_ev.csv"), index=False)
    tp_df.to_csv(os.path.join(output_dir, "turning_points.csv"), index=False)
    imp_df.to_csv(os.path.join(output_dir, "feature_importance.csv"), index=False)

    chart_path = os.path.join(output_dir, "analysis_charts.png")
    _plot_charts(build_df, equip_df, event_df, imp_df, chart_path)

    total_eps = len(logs)
    total_wins = sum(1 for m in logs if m["win"])
    win_rate = total_wins / max(1, total_eps)
    closure_warnings = detect_path_closure_warnings(build_df)

    report_path = os.path.join(output_dir, "report.md")
    lines = [
        "# Probably Stolen RL — 심층 가치 분석 리포트",
        "",
        f"- **총 시뮬레이션 에피소드:** {total_eps:,}회 (클리어 {total_wins:,}회 / 생존율 {win_rate:.1%})",
        f"- **차트:** [analysis_charts.png](file:///{os.path.abspath(chart_path).replace(os.sep, '/')})",
    ]
    if closure_warnings:
        lines.append(
            f"- **경고 — 경로 폐쇄(Path Closure) 위험 신호:** 엔딩 달성률 `0%` 빌드/전략 {len(closure_warnings)}건 감지"
        )
        for w in closure_warnings:
            lines.append(
                f"  - `{w['build']}` (에피소드 {w['episodes']}회, 클리어율 {w['win_rate']:.1%}) — 경로 폐쇄 위험"
            )
    lines.extend([
        "",
        "## 1. 시작 빌드(직업 + 특전) 티어 및 효율 분석",
        _df_to_markdown(build_df),
        "",
        "## 2. 설비 및 모듈 ROI(투자 대비 수익률) 분석",
        _df_to_markdown(equip_df),
        "",
        "## 3. 이벤트(시세 변동/단속)별 기대 가치 및 사전 비축 패턴",
        _df_to_markdown(event_df),
        "",
        "## 4. 핵심 승부처(Turning Point) 및 행동 패턴 비교 (성공 vs 실패)",
        _df_to_markdown(tp_df),
        "",
        "## 5. 머신러닝(Random Forest) 기반 클리어 일수 단축 핵심 변수 Top 15",
        _df_to_markdown(imp_df),
        "",
    ])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path


def compare_distributions(
    baseline_logs: List[Dict[str, Any]],
    candidate_logs: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Compare baseline vs candidate episode distributions across separate axes per build."""
    def _summarize(logs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for m in logs:
            key = f"{m['specialization']} | {'+'.join(m['perks']) if m['perks'] else 'none'}"
            grouped.setdefault(key, []).append(m)
        summary: Dict[str, Dict[str, Any]] = {}
        for key, items in grouped.items():
            wins = [int(x["final_day"]) for x in items if int(x["win"]) == 1]
            win_rate = len(wins) / max(1, len(items))
            summary[key] = {
                "episodes": len(items),
                "win_rate": win_rate,
                "mean_clear_day": float(np.mean(wins)) if wins else float("nan"),
                "p50_clear_day": float(np.percentile(wins, 50)) if wins else float("nan"),
                "p90_clear_day": float(np.percentile(wins, 90)) if wins else float("nan"),
            }
        return summary

    base_map = _summarize(baseline_logs)
    cand_map = _summarize(candidate_logs)
    all_builds = sorted(set(base_map.keys()) | set(cand_map.keys()))

    rows = []
    for build in all_builds:
        b = base_map.get(build, {"episodes": 0, "win_rate": 0.0, "mean_clear_day": float("nan"), "p50_clear_day": float("nan"), "p90_clear_day": float("nan")})
        c = cand_map.get(build, {"episodes": 0, "win_rate": 0.0, "mean_clear_day": float("nan"), "p50_clear_day": float("nan"), "p90_clear_day": float("nan")})
        delta_wr = c["win_rate"] - b["win_rate"]
        delta_clear = (
            c["mean_clear_day"] - b["mean_clear_day"]
            if not (np.isnan(b["mean_clear_day"]) or np.isnan(c["mean_clear_day"]))
            else float("nan")
        )
        closure_reg = (b["episodes"] > 0 and b["win_rate"] > 0.0 and c["episodes"] > 0 and c["win_rate"] <= 0.0)
        rows.append(
            {
                "build": build,
                "base_win_rate": b["win_rate"],
                "cand_win_rate": c["win_rate"],
                "delta_win_rate": delta_wr,
                "base_mean_clear_day": b["mean_clear_day"],
                "cand_mean_clear_day": c["mean_clear_day"],
                "delta_clear_day": delta_clear,
                "base_p50_clear_day": b["p50_clear_day"],
                "cand_p50_clear_day": c["p50_clear_day"],
                "base_p90_clear_day": b["p90_clear_day"],
                "cand_p90_clear_day": c["p90_clear_day"],
                "path_closure_regression": closure_reg,
            }
        )
    return pd.DataFrame(rows)


def generate_ab_comparison_report(
    baseline_logs: List[Dict[str, Any]],
    candidate_logs: List[Dict[str, Any]],
    output_dir: str = "evaluate/output",
    seed_range_label: str = "same-seed",
) -> str:
    """Write a markdown A/B distribution comparison report separating win rate, clear-day distribution, and path closure."""
    os.makedirs(output_dir, exist_ok=True)
    comp_df = compare_distributions(baseline_logs, candidate_logs)
    regressions = comp_df[comp_df["path_closure_regression"]] if not comp_df.empty else comp_df

    report_path = os.path.join(output_dir, "ab_comparison_report.md")
    lines = [
        "# Probably Stolen RL — 동일 시드 분포 비교(A/B) 리포트",
        "",
        f"- **비교 기준:** `{seed_range_label}` (기준선 {len(baseline_logs)}회 vs 후보 {len(candidate_logs)}회)",
    ]
    if not regressions.empty:
        lines.append(
            f"- **경고 — 경로 폐쇄 회귀 감지:** 기준선에서 클리어 가능했으나 후보에서 `0.0%`로 하락한 빌드 {len(regressions)}건"
        )
        for _, row in regressions.iterrows():
            lines.append(
                f"  - `{row['build']}` ({row['base_win_rate']:.1%} → {row['cand_win_rate']:.1%})"
            )
    lines.extend([
        "",
        "## 빌드별 분포 비교 (승률·평균·p50·p90 분리)",
        _df_to_markdown(comp_df),
        "",
    ])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path


def main():
    parser = argparse.ArgumentParser(description="Deep value analysis for Probably Stolen RL simulations")
    parser.add_argument("--results-csv", type=str, default="models/build_search_results.csv")
    parser.add_argument("--episodes-per-build", type=int, default=200)
    parser.add_argument("--difficulty", type=str, default="Mark Up")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="evaluate/output")
    args = parser.parse_args()

    all_logs: List[Dict[str, Any]] = []
    if os.path.exists(args.results_csv):
        res_df = pd.read_csv(args.results_csv)
        for idx, row in res_df.iterrows():
            perks = [p.strip() for p in str(row["perks"]).split(",") if p.strip() and p != "nan"]
            logs = simulate_build_episodes(
                model_path=str(row["model_path"]),
                difficulty=args.difficulty,
                specialization=str(row["specialization"]),
                perks=perks,
                n_episodes=args.episodes_per_build,
                data_dir=args.data_dir,
                seed_offset=5000 + int(idx) * 1000,
            )
            all_logs.extend(logs)
    else:
        # Fallback: simulate default builds with random/untrained policy
        for idx, spec in enumerate(["rat_wrangler", "apprentice", "water_merchant", "fence", "scavenger"]):
            logs = simulate_build_episodes(
                model_path=None,
                difficulty=args.difficulty,
                specialization=spec,
                perks=["short_sleeper", "savings"],
                n_episodes=args.episodes_per_build,
                data_dir=args.data_dir,
                seed_offset=5000 + idx * 1000,
            )
            all_logs.extend(logs)

    report_path = generate_report(all_logs, output_dir=args.output_dir)
    print(f"Deep value analysis report generated at: {report_path}")


if __name__ == "__main__":
    main()
