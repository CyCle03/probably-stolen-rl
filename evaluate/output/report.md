# Probably Stolen RL — 심층 가치 분석 리포트

- **총 시뮬레이션 에피소드:** 1,200회 (클리어 1,198회 / 생존율 99.8%)
- **차트:** [analysis_charts.png](file:///C:/Users/yechan/git/probably-stolen-rl/evaluate/output/analysis_charts.png)

## 1. 시작 빌드(직업 + 특전) 티어 및 효율 분석
| build | episodes | win_rate | mean_clear_day | top10pct_clear_day | week1_capital_growth | efficiency_score | tier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| apprentice | savings+silver_tongue | 100 | 1.000 | 16.030 | 14.000 | 9.085 | 91.985 | S |
| fence | vigilant+bad_lease | 100 | 1.000 | 18.410 | 14.000 | 10.115 | 90.795 | S |
| apprentice | short_sleeper+side_street | 100 | 1.000 | 18.690 | 14.000 | 13.766 | 90.655 | S |
| apprentice | short_sleeper+awful_negotiator | 100 | 1.000 | 19.740 | 14.000 | 13.042 | 90.130 | A |
| water_merchant | wilds_favorite+prime_real_estate | 100 | 1.000 | 20.370 | 20.300 | 14.236 | 89.815 | A |
| hydroponic_farmer | vigilant+model_citizen | 100 | 1.000 | 20.720 | 21.000 | 10.374 | 89.640 | A |
| rat_wrangler | diplomatic+convict | 100 | 1.000 | 21.000 | 21.000 | 11.986 | 89.500 | B |
| rat_wrangler | wilds_favorite+prime_real_estate | 100 | 1.000 | 21.350 | 21.000 | 13.100 | 89.325 | B |
| water_merchant | diplomatic+model_citizen | 100 | 1.000 | 21.350 | 21.000 | 13.701 | 89.325 | B |
| gunsmith | wilds_favorite+known_snitch | 100 | 1.000 | 22.610 | 21.000 | 22.753 | 88.695 | B |
| hydroponic_farmer | vigilant+prime_real_estate | 100 | 0.990 | 21.212 | 21.000 | 10.594 | 88.394 | C |
| aquafarmer | vigilant+awful_negotiator | 100 | 0.990 | 23.051 | 21.000 | 20.708 | 87.475 | C |

## 2. 설비 및 모듈 ROI(투자 대비 수익률) 분석
| equipment | adoption_rate | mean_purchase_day | mean_cost | mean_net_profit | roi_ratio | mean_breakeven_days | clear_day_reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| security_camera | 0.972 | 7.645 | 300.000 | 3387.091 | 11.290 | 2.489 | 0.867 |
| bottle_printer | 1.000 | 3.922 | 280.000 | 881.642 | 3.149 | 6.638 | 0.000 |
| hydroponic_system | 0.969 | 3.433 | 256.690 | 776.023 | 3.023 | 4.730 | 2.449 |
| water_purifier | 0.999 | 2.680 | 266.622 | 753.508 | 2.826 | 5.824 | 0.000 |
| cleaning_robot | 0.792 | 8.792 | 240.000 | 77.399 | 0.322 | 13.786 | -1.518 |
| hidden_stash | 0.978 | 7.173 | 320.187 | 0.000 | 0.000 | 0.000 | -0.187 |
| aquaculture_tank | 0.658 | 8.622 | 296.962 | 0.000 | 0.000 | 0.000 | -2.507 |

## 3. 이벤트(시세 변동/단속)별 기대 가치 및 사전 비축 패턴
| event_id | event_name | occurrences | mean_excess_profit | win_pre_stock | loss_pre_stock |
| --- | --- | --- | --- | --- | --- |
| medical_crisis | Lower Levels Outbreak | 681 | 305.714 | 21.199 | 0.000 |
| revolution_surge | Underground Surge | 1049 | 215.715 | 3.507 | 0.000 |
| water_shortage | Pipe Rupture (Water Scarcity) | 1756 | 202.656 | 16.574 | 0.000 |
| security_sweep | Security Sweep | 1370 | 0.000 | 0.000 | 0.000 |
| supply_glut | Convoy Surplus | 1434 | -11.082 | 0.847 | 0.000 |

## 4. 핵심 승부처(Turning Point) 및 행동 패턴 비교 (성공 vs 실패)
| metric | win_mean | loss_mean | diff |
| --- | --- | --- | --- |
| week1_end_cash | 5761.635 | 91.426 | 5670.209 |
| week1_net_worth | 9157.503 | 980.551 | 8176.952 |
| max_suspicion | 15.436 | 0.359 | 15.077 |
| min_rep_security | 4.117 | 5.000 | -0.883 |
| inventory_turnover | 0.420 | 1.046 | -0.626 |
| avg_cash_ratio | 0.624 | 0.298 | 0.327 |
| ratio_night_scavenge | 0.228 | 0.167 | 0.062 |
| ratio_night_jackson_visit | 0.087 | 0.083 | 0.004 |
| ratio_night_rest | 0.684 | 0.750 | -0.066 |
| bulk_sell_ratio | 0.005 | 0.000 | 0.005 |

## 5. 머신러닝(Random Forest) 기반 클리어 일수 단축 핵심 변수 Top 15
| feature | importance | corr_with_fast_clear | direction |
| --- | --- | --- | --- |
| week1_net_worth | 0.267 | -0.450 | Slower Clear (-) |
| bulk_sell_ratio | 0.114 | -0.224 | Slower Clear (-) |
| bought_aquaculture_tank | 0.104 | -0.353 | Slower Clear (-) |
| week1_end_cash | 0.083 | -0.434 | Slower Clear (-) |
| ratio_night_rest | 0.056 | -0.037 | Slower Clear (-) |
| min_rep_rev | 0.048 | 0.139 | Faster Clear (+) |
| inventory_turnover | 0.048 | 0.101 | Faster Clear (+) |
| min_rep_security | 0.046 | -0.066 | Slower Clear (-) |
| min_rep_lower | 0.043 | -0.102 | Slower Clear (-) |
| n_events | 0.036 | -0.408 | Slower Clear (-) |
| ratio_night_scavenge | 0.035 | 0.061 | Faster Clear (+) |
| low_margin_ratio | 0.028 | -0.130 | Slower Clear (-) |
| high_margin_ratio | 0.024 | 0.013 | Faster Clear (+) |
| max_suspicion | 0.022 | -0.091 | Slower Clear (-) |
| avg_cash_ratio | 0.019 | -0.093 | Slower Clear (-) |
