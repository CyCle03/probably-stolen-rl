# Probably Stolen RL — 시뮬레이터 구조, 콘텐츠 및 실제 게임 대조표

이 문서는 현재 구현된 [probably_stolen_env.py](file:///c:/Users/yechan/git/probably-stolen-rl/env/probably_stolen_env.py) 및 `data/*.json`의 진행 흐름, 콘텐츠, 수치를 정리하여 **실제 게임(*Probably Stolen*)과의 유사도 및 차이점**을 한눈에 점검하기 위한 레퍼런스입니다.

---

## 1. 1일(1턴) 시뮬레이션 진행 흐름 (Order of Operations)

시뮬레이터는 하루를 아래 **6단계 고정 순서**로 처리합니다.

```
[Phase 0: 아침 (Morning)]
  ├─ 도매 매입 (5개 묶음, 창고 용량 80 / 비밀금고 시 120 이내)
  ├─ 설비 구매 (정수기, 병 프린터, 청소 로봇, 비밀 금고, 감시 카메라)
  ├─ 조 와일드 야간 보호 토글 (4일 차 해금) / Wild's Network 서비스 (7일 차 해금)
  ├─ 잭슨 박사 투자 (토/월, 최대 2레벨) / 특가 매입 (토 85%, 최대치 달성 시 월 150%)
  └─ 영업 시작 (PROCEED_TO_DAY, 아침 행동 최대 4회 제한)
        ▼
[Phase 1: 낮 영업 (Daytime)]
  ├─ (방문 시) 현상수배 NPC 신고 (REPORT_WANTED → 현상금 + Security 평판, 해당 세력 평판 하락, 낮 영업 유지)
  ├─ (방문 시) 은퇴한 NPC 거래 (ACCEPT_RETIRED_NPC → 할인 대량 매입 + 세력 평판 상승, 낮 영업 유지)
  └─ 판매 전략 선택:
       • SELL_LOW_MARGIN  (가격 0.75x, 수요 1.30x)
       • SELL_NORMAL_MARGIN (가격 1.00x, 수요 1.00x)
       • SELL_HIGH_MARGIN (가격 1.25x, 수요 0.70x)
       • BULK_SELL_BEST   (재고 일괄 장물 처분 0.35x)
       ※ 진열대 가치 ≥ 350 크레딧 시 고가 구매자 스폰 (고급 품목 가격 1.25x)
       ※ 의심도(Suspicion) 및 세력 평판 실시간 반영 후 전날 야간 피로(-1 수요) 초기화
        ▼
[Phase 2: 야간 행동 (Night)]
  ├─ NIGHT_SCAVENGE (쓰레기장 파밍 — Short Sleeper 미보유 시 다음 날 수요 감소)
  ├─ NIGHT_BLACK_MARKET (암시장 소액 거래 — 의심도 +45, Security 평판 -15, 피로 패널티)
  ├─ NIGHT_DESTROY_EVIDENCE (증거 인멸 — 의심도/열기 감소, 피로 패널티)
  ├─ NIGHT_PRODUCE_WATER (정수 생산 — 정수기/보너스 보유 시, 피로 패널티)
  └─ NIGHT_REST (휴식 — 의심도 -6 회복, 다음 날 피로 패널티 없음)
        ▼
[Stage 4: 야간 이벤트 및 자연 감쇠]
  ├─ 정수기 일일 패시브 생산 및 순도/화학 정제 등급 상승
  ├─ 청소 로봇/비밀 금고 효과(의심도·열기 자연 감소, 부패 경감)
  ├─ 조 와일드 야간 보호 비용 차감 및 Wild's Favor +1 적립
  ├─ 강도(Burglary) 판정 (4일 차 이후, 화학자 카르텔·Security 100·Night Watch 퍽 보유 시 100% 면제)
  └─ 수사 진행도(Investigation Progress) 갱신 (의심도 ≥ 40 시 누적, < 25 시 감소)
        ▼
[Stage 5: 일요일 정산 및 다음 날 전환]
  ├─ 일요일(day % 7 == 0) 진입 시 [Phase 3: Sunday] (집주인 마지막 손님 정산):
  │    • SUNDAY_BUYOUT_CASH (현금 일시불 인수: 50일까지 12,000, 이후 일당 +50 최대 17,000)
  │    • SUNDAY_START_MORTGAGE (현금 ≥ 4,000 시 계약금 2,000 + 임대료 납부 후 모기지 개시)
  │    • SUNDAY_PAY_RENT (주간 임대료 + 모기지 주간 930 납부, 12주 완납 시 승리)
  │    • SUNDAY_DEFAULT_BANKRUPT (납부 불가 시 파산 게임 오버)
  └─ 다음 날 시장 시세 변동, 랜덤 이벤트, 현상수배/은퇴 NPC 방문 롤
        ▼
[Stage 6: 종료 판정]
  └─ 의심도 ≥ 100 / 수사 진행도 ≥ 100 / 세력 평판 ≤ -100 → 즉시 게임 오버 (-1000.0)
     최대 일수(100일) 초과 → 타임아웃 (-500.0)
```

---

## 2. 구현된 콘텐츠 요약

| 카테고리 | 구현 항목 | 데이터 파일 |
| :--- | :--- | :--- |
| **시작 직업 (8종)** | `rat_wrangler`(600cr, 쥐 4마리), `apprentice`(550cr), `water_merchant`(400cr), `fence`(450cr, Sec -30), `scavenger`(550cr), `chemist`(300cr, 카르텔 보호), `hydroponic_farmer`(450cr, 수경재배기), `aquafarmer`(150cr, 양식장·물고기 3마리) | [specializations.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/specializations.json) |
| **시작 퍽 (11종)** | `short_sleeper`, `proficient_scavenger`, `vigilant`, `savings`(+150cr), `diplomatic`, `silver_tongue`, `shady_connections`, `thrifty_tenant`, `model_citizen`, `known_snitch`, `night_watch` | [perks.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/perks.json) |
| **거래 품목 (11종)** | 기존 8종 + `fish_fillet`(생선 필레), `caviar_jar`(캐비어), `hydro_produce`(수경재배 작물) | [items.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/items.json) |
| **설비/업그레이드 (8종)** | 기존 6종 + `aquaculture_tank`(양식 수조), `hydroponic_system`(수경재배기, 일일 작물 생산) | [config.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/config.json) |
| **조 와일드 (Joe Wild)** | 야간 보호(4일 차~), Wild's Favor, `wild_fixer` / `buy_referral` / `sell_referral` / `hypertech_smuggler`(7일 차~) | [npcs.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/npcs.json) |
| **사육·번식·도축** | 쥐(`rat_population` 최대 12) 및 물고기(`fish_population` 최대 10) 야간 번식, 일령(`age`)에 따른 성장(최적 일령까지 무게 증가) 및 노화(최적 일령 초과 시 무게 감소), `NIGHT_BUTCHER` 시 **현재 무게에 비례한 고기 수율** + 부산물(`scrap_metal`, `caviar_jar`) 획득 | [probably_stolen_env.py](file:///c:/Users/yechan/git/probably-stolen-rl/env/probably_stolen_env.py) |
| **현상수배 NPC (9명)** | `Lou`(1,500), `The Butcher`(450), `Li Bei Wen`(400), `James Bailey`(300), `Odin Haraldsson`(300), `Leroy`(300), `John Smith`(125), `Juan`(125), `Arthur Lafleur`(100) | [npcs.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/npcs.json) |
| **은퇴한 NPC (8종)** | `RetiredAquafarmer`, `RetiredChemist`, `RetiredFarmer`, `RetiredGunsmith`, `RetiredJunker`, `RetiredRancher`, `RetiredWaterMerchant`, `RetiredWinemaker` (분야별 해금 + 7일 주기) | [npcs.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/npcs.json) |
| **잭슨 박사 (Dr. Jackson)** | 투자 1~2단계, 토요일 85% 특가, 최대 투자 시 월요일 오픈 및 150% 고급 품목 매입 | [npcs.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/npcs.json) |
| **품질/수사/허가** | 정수 순도 6단계(`Gutterflow`~`Pure Water`), 화학 등급 4단계(`Trash`~`Pharma`), 밀수품 4등급(`low`/`mid`/`high`/`critical`), **사건 가치(`Case Value`) `<300` 벌금 / `300~1499` 체포 / `1500+` 처형**, **총기 허가증 I/II/III(Security 20/50/80+조 와일드 해금 → 순차 합법화)**, 매력도 티어, 진열대 350+ 고가 구매자 | [config.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/config.json) |

---

## 3. 실제 게임 vs 시뮬레이터 대조 체크표 (Parity Check)

| 구분 | 실제 게임 메커니즘 | 현재 시뮬레이터 반영 상태 | 비고 |
| :--- | :--- | :--- | :--- |
| **일치 (High Parity)** | 기본 임대료 200 + 주당 +50, 일요일 집주인 정산 | **반영 완료** (`Thin Margins` 200 / +50) | 평일 유지비 없음 |
| **일치 (High Parity)** | 집 인수(50일까지 12,000 → +50/일 최대 17,000 / 모기지 4,000+ 시 2,000 계약금 + 주 930×12주) | **반영 완료** | 일요일 정산에서 선택 |
| **일치 (High Parity)** | 야간 행동 시 다음 날 손님 -1명 (`Short Sleeper` 면제) | **반영 완료** | 파밍 의심도 없음 |
| **일치 (High Parity)** | 조 와일드 야간 보험 + Wild's Favor + Wild's Network | **반영 완료** | 4일 차 / 7일 차 해금 |
| **일치 (High Parity)** | 현상수배 9명(보상금·평판), 은퇴 NPC 8명(해금+주 1회), 잭슨 박사(월요일 150%) | **반영 완료** | `npcs.json` 분리 |
| **일치 (High Parity)** | 화학자 카르텔·Security 100·Night Watch 도난 면제, 진열대 350+ 고가 구매자 | **반영 완료** | — |
| **추상화 (Abstracted)** | 낮 영업: 개별 손님 1명씩 흥정/품목 선택 | **단순화:** 3단계 마진율 + 일괄 수요 함수로 일일 연산 | RL 속도(초당 6,000스텝) 확보 목적 |
| **추상화 (Abstracted)** | 정수/화학 제작: 용기·필터·블렌더·증발기·모듈 수동 조합 | **단순화:** 설비 보유 여부 + 일수 진행에 따라 순도/등급 자동 상승 | 추후 세분화 가능 |
| **추상화 (Abstracted)** | 아이템 단가 및 도매 품목 수 | **샘플값:** 대표 8개 품목의 현실적 추정 단가 사용 | 실제 추출값으로 `items.json` 교체 가능 |
| **미구현 (Missing)** | *The Junker Update* 신규 요소 (`Recycler`, `Deconstructor`, 탄약 제작, 총기류) | **미구현** | 필요 시 `items.json`/`config.json` 확장 |
| **미구현 (Missing)** | 퍽 포인트/슬롯 예산제(기본 3pt/4슬롯, 네거티브 퍽 포인트 환급) | **미구현** (현재 `Optuna`에서 퍽 2개 조합 탐색) | `perks.json`에 `cost` 추가 시 확장 가능 |
| **미구현 (Missing)** | 세력 5개 전체(`Upper Levels`, `Black Market` 별도 분리) 및 흥정/협박 미니게임 | **단순화:** `Security`, `Lower Levels`, `Revolution` 3대 세력 | `config.json`에서 확장 가능 |
