# Probably Stolen RL — 1,200 에피소드 가치 분석 브리핑 (`Mark Up` 기준)

> - **시뮬레이터 버전:** `Mark Up` (Normal Mode), 3포인트/4슬롯 퍽 예산제, 20종 아이템, 11종 직업, 5대 세력, 야간 3종(`NIGHT_SCAVENGE`, `NIGHT_JACKSON_VISIT`, `NIGHT_REST`), `Assembly-CSharp.dll` 검증 수치 반영
> - **상세 리포트:** [report.md](file:///c:/Users/yechan/git/probably-stolen-rl/evaluate/output/report.md)
> - **시각화 차트:** [analysis_charts.png](file:///c:/Users/yechan/git/probably-stolen-rl/evaluate/output/analysis_charts.png)

---

## 1. 시작 빌드 티어 분석 (총 1,200회 중 1,198회 클리어 / 생존율 99.8%)

| 티어 | 빌드 (직업 + 퍽) | 승률 | 평균 클리어 일수 | 최단 10% | 1주차 자본 성장 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **S** | `apprentice \| savings+silver_tongue` | 100% | **16.03일** | 14.0일 | 9.09배 |
| **S** | `fence \| vigilant+bad_lease` | 100% | **18.41일** | 14.0일 | 10.12배 |
| **S** | `apprentice \| short_sleeper+side_street` | 100% | **18.69일** | 14.0일 | 13.77배 |
| **A** | `apprentice \| short_sleeper+awful_negotiator` | 100% | **19.74일** | 14.0일 | 13.04배 |
| **A** | `water_merchant \| wilds_favorite+prime_real_estate` | 100% | **20.37일** | 20.3일 | 14.24배 |
| **A** | `hydroponic_farmer \| vigilant+model_citizen` | 100% | **20.72일** | 21.0일 | 10.37배 |
| **B** | `rat_wrangler \| diplomatic+convict` | 100% | **21.00일** | 21.0일 | 11.99배 |
| **B** | `gunsmith \| wilds_favorite+known_snitch` | 100% | **22.61일** | 21.0일 | 22.75배 |
| **C** | `aquafarmer \| vigilant+awful_negotiator` | 99% | **23.05일** | 21.0일 | 20.71배 |

- **인사이트:** 초반 550cr로 출발하는 `apprentice`에 `savings`(+150cr)와 `silver_tongue`(+12% 소매가)를 조합한 빌드가 평균 **16.03일**로 가장 빠른 클리어를 기록했습니다. 네거티브 퍽(`bad_lease`, `side_street`)으로 포인트를 환급받아 `vigilant`·`short_sleeper`를 챙기는 빌드 역시 S티어에 진입했습니다.

---

## 2. 설비 ROI(투자 대비 수익률) 분석

| 설비 | 채택률 | 평균 구매일 | 평균 순수익 | **ROI** | 손익분기 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `security_camera` | 97.2% | 7.6일 | +3,387.1 | **1,129.0%** | 2.5일 |
| `bottle_printer` | 100.0% | 3.9일 | +881.6 | **314.9%** | 6.6일 |
| `hydroponic_system` | 96.9% | 3.4일 | +776.0 | **302.3%** | 4.7일 |
| `water_purifier` | 99.9% | 2.7일 | +753.5 | **282.6%** | 5.8일 |
| `cleaning_robot` | 79.2% | 8.8일 | +77.4 | **32.2%** | 13.8일 |

---

## 3. 이벤트 기대 가치(EV) · 승부처 · AI 행동 패턴

- **이벤트 기대 초과 수익:** `Lower Levels Outbreak`(**+305.7 cr**) > `Underground Surge`(**+215.7 cr**) > `Pipe Rupture`(**+202.7 cr**) > `Convoy Surplus`(**-11.1 cr**)
- **핵심 승부처:**
  - **1주차 말 현금 / 순자산:** 클리어 판 평균 **5,761.6 cr / 9,157.5 cr** vs 실패 판 **91.4 cr / 980.6 cr**
  - **야간 행동 비율:** 취침(`NIGHT_REST`) **68.4%**, 쓰레기장 외출(`NIGHT_SCAVENGE`) **22.8%**, 잭슨 박사 방문(`NIGHT_JACKSON_VISIT`) **8.7%**
- **Random Forest 클리어 속도 핵심 변수 Top 5:**
  1. `week1_net_worth` (중요도 0.267)
  2. `bulk_sell_ratio` (중요도 0.114 — 일괄 장물 처분 비율이 높을수록 클리어 지연)
  3. `bought_aquaculture_tank` (중요도 0.104 — 초기 투자 회수가 느려 최단 클리어에는 불리)
  4. `week1_end_cash` (중요도 0.083)
  5. `ratio_night_rest` (중요도 0.056)

---

## 4. 실제 게임 적용 가이드 & 시뮬레이션 보정(Calibration) 방법

### 실제 플레이 적용 포인트
- **추천 시작 빌드 (`Mark Up` 기준):** 안정형 `Apprentice | Savings + Silver Tongue` (평균 16.03일) 또는 고수익 밀수형 `Fence | Vigilant + Bad Lease` (평균 18.41일)
- **초반 설비 투자 순서:** `Water Purifier`(2~3일 차) → `Hydroponic System`(3일 차) → `Bottle Printer`(4일 차) → `Security Camera`(ROI 1,129%)
- **운영 원칙:** 일괄 장물 처분(`BULK_SELL`) 최소화, 야간 외출은 꼭 필요한 경우만 진행(`NIGHT_REST` ~68%), 1주차 말 현금 5,700+ cr / 순자산 9,000+ cr 확보로 2~3주차 일요일 현금 인수 노리기

### 시뮬레이션 피드백 & 보정 방법
1. **체감 오차 피드백:** 특정 일차의 현금·수요·설비 효율 차이를 공유하면 `data/*.json` 및 수요/가격 계수를 즉시 보정 후 재학습
2. **로컬 세이브(`AppData\LocalLow`) 비교:** 실제 플레이 세이브 JSON과 시뮬레이터 일차별 궤적을 1:1 대조해 오차 제거
3. **바이너리(`Assembly-CSharp.dll`) 추가 매핑:** 특정 기계·흥정·모듈·손님 공식을 지정해 IL 코드에서 정확한 상수 추가 추출
