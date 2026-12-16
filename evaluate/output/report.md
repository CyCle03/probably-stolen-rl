# Probably Stolen RL — 심층 가치 분석 리포트

- **총 시뮬레이션 에피소드:** 1,000회 (클리어 994회 / 생존율 99.4%)
- **차트:** [analysis_charts.png](file:///C:/Users/yechan/git/probably-stolen-rl/evaluate/output/analysis_charts.png)

## 1. 시작 빌드(직업 + 특전) 티어 및 효율 분석
| build | episodes | win_rate | mean_clear_day | top10pct_clear_day | week1_capital_growth | efficiency_score | tier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fence | vigilant+thrifty_tenant | 200 | 1.000 | 21.700 | 21.000 | 6.499 | 89.150 | S |
| apprentice | short_sleeper+thrifty_tenant | 200 | 1.000 | 22.260 | 21.000 | 10.028 | 88.870 | A |
| water_merchant | vigilant+thrifty_tenant | 200 | 1.000 | 22.575 | 21.000 | 10.432 | 88.713 | A |
| apprentice | proficient_scavenger+thrifty_tenant | 200 | 0.995 | 23.216 | 21.000 | 8.978 | 87.892 | B |
| water_merchant | proficient_scavenger+savings | 200 | 0.975 | 23.046 | 21.000 | 7.076 | 85.977 | C |

## 2. 설비 및 모듈 ROI(투자 대비 수익률) 분석
| equipment | adoption_rate | mean_purchase_day | mean_cost | mean_net_profit | roi_ratio | mean_breakeven_days | clear_day_reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| security_camera | 0.938 | 4.644 | 300.000 | 1751.351 | 5.838 | 4.572 | -1.058 |
| water_purifier | 0.998 | 2.041 | 191.743 | 1075.819 | 5.611 | 3.588 | 0.000 |
| bottle_printer | 0.989 | 4.558 | 280.000 | 758.267 | 2.708 | 7.132 | -0.287 |
| cleaning_robot | 0.997 | 4.142 | 240.000 | 38.551 | 0.161 | 19.000 | -1.561 |
| hidden_stash | 0.994 | 3.979 | 279.577 | 0.000 | 0.000 | 0.000 | -1.564 |

## 3. 이벤트(시세 변동/단속)별 기대 가치 및 사전 비축 패턴
| event_id | event_name | occurrences | mean_excess_profit | win_pre_stock | loss_pre_stock |
| --- | --- | --- | --- | --- | --- |
| revolution_surge | Underground Surge | 959 | 398.696 | 8.231 | 5.342 |
| medical_crisis | Lower Levels Outbreak | 638 | 299.005 | 23.267 | 52.485 |
| water_shortage | Pipe Rupture (Water Scarcity) | 1742 | 172.639 | 17.509 | 38.939 |
| security_sweep | Security Sweep | 1251 | 0.000 | 0.000 | 0.000 |
| supply_glut | Convoy Surplus | 1341 | -33.367 | 1.737 | 0.218 |

## 4. 핵심 승부처(Turning Point) 및 행동 패턴 비교 (성공 vs 실패)
| metric | win_mean | loss_mean | diff |
| --- | --- | --- | --- |
| week1_end_cash | 3523.829 | 16839.420 | -13315.591 |
| week1_net_worth | 6402.889 | 19700.669 | -13297.780 |
| max_suspicion | 28.090 | 87.368 | -59.278 |
| min_rep_security | -25.785 | -24.979 | -0.805 |
| inventory_turnover | 0.551 | 0.506 | 0.045 |
| avg_cash_ratio | 0.687 | 0.693 | -0.005 |
| ratio_night_scavenge | 0.467 | 0.532 | -0.065 |
| ratio_night_black_market | 0.157 | 0.117 | 0.040 |
| ratio_night_destroy_evidence | 0.130 | 0.066 | 0.064 |
| bulk_sell_ratio | 0.045 | 0.053 | -0.009 |

## 5. 머신러닝(Random Forest) 기반 클리어 일수 단축 핵심 변수 Top 15
| feature | importance | corr_with_fast_clear | direction |
| --- | --- | --- | --- |
| week1_net_worth | 0.451 | -0.572 | Slower Clear (-) |
| avg_cash_ratio | 0.094 | -0.120 | Slower Clear (-) |
| high_margin_ratio | 0.068 | 0.149 | Faster Clear (+) |
| ratio_night_scavenge | 0.048 | 0.145 | Faster Clear (+) |
| inventory_turnover | 0.043 | 0.174 | Faster Clear (+) |
| week1_end_cash | 0.042 | -0.517 | Slower Clear (-) |
| ratio_night_rest | 0.041 | -0.162 | Slower Clear (-) |
| low_margin_ratio | 0.037 | -0.054 | Slower Clear (-) |
| min_rep_security | 0.036 | 0.086 | Faster Clear (+) |
| ratio_night_destroy_evidence | 0.030 | -0.130 | Slower Clear (-) |
| n_events | 0.023 | -0.333 | Slower Clear (-) |
| ratio_night_black_market | 0.022 | 0.081 | Faster Clear (+) |
| max_suspicion | 0.020 | -0.006 | Slower Clear (-) |
| ratio_night_produce_water | 0.020 | -0.012 | Slower Clear (-) |
| bulk_sell_ratio | 0.019 | -0.008 | Slower Clear (-) |
