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
  ├─ (방문 시) 현상수배 NPC 신고 / 은퇴한 NPC 거래 / 가게 내 사육 동물 도축 (`BUTCHER_SURPLUS`)
  └─ 판매 전략 선택:
       • SELL_LOW_MARGIN / SELL_NORMAL_MARGIN / SELL_HIGH_MARGIN / BULK_SELL_BEST
        ▼
[Phase 2: 야간 행동 (Night)]
  ├─ NIGHT_SCAVENGE (쓰레기장 외출 — Short Sleeper 미보유 시 다음 날 손님 -1명)
  ├─ NIGHT_JACKSON_VISIT (잭슨 박사 야간 방문 — 6일 차 이후, 월요일은 최대 투자 시 150% 특가 오픈, Short Sleeper 미보유 시 다음 날 손님 -1명)
  └─ NIGHT_REST (가게 내 취침 — 다음 날 손님 감소 없음, 기계·번식·수사 감쇠는 밤사이 자동 처리)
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
  │    • SUNDAY_BUYOUT_CASH (현금 일시불 인수: Mark Up 기준 50일까지 12,000, 이후 일당 +50 최대 17,000 / 난이도별 차등)
  │    • SUNDAY_START_MORTGAGE (현금 ≥ 4,000 시 계약금 + 임대료 납부 후 모기지 개시 — Mark Up 기준 2,000 + 주 930×12주)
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
| **시작 퍽 (21종)** | **3포인트 / 4슬롯 예산제** 적용 — 긍정 12종(`diplomatic`, `vigilant`, `well_connected`, `short_sleeper`, `savings`, `wilds_favorite`, `model_citizen` 등), 중립 1종(`prime_real_estate`), 네거티브 8종(`awful_negotiator` -3pt, `known_snitch` -2pt, `maimed` -2pt, `public_enemy` -2pt, `bad_lease` -1pt 등) 및 충돌 규칙 | [perks.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/perks.json) |
| **거래 품목 (20종)** | 생활용품(`toilet_paper`, `toothpaste`), 식음료(`rat_meat`, `nutrifruit`, `beer_case`, `canned_food`, `fish_fillet`, `caviar_jar`, `hydro_produce`), 물(`purified_water`), 의료/화학(`bandage`, `dream_dust`, `contraband_meds`), 재료(`scrap_metal`, `electronics_scrap`, `metal_ingot`), 장물/총기(`stolen_jewelry`, `black_market_tech`, `stinger_smg`, `decker_smg`) | [items.json](file:///c:/Users/yechan/git/probably-stolen-rl/data/items.json) |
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
| **일치 (High Parity)** | 기본 임대료 200 + 주당 +5% (`Mark Up`), 일요일 집주인 정산 | **반영 완료** (`PlayerStore.RentIncrease` 검증) | 평일 유지비 없음 |
| **일치 (High Parity)** | 집 인수(50일까지 12,000 → +50/일 최대 17,000 / 모기지 2×계약금 보유 시 2,000 + 주 930×12주) | **반영 완료** (`GetStoreBuyPrice`·`CanBeOfferedMortgage` 검증) | 일요일 정산에서 선택 |
| **일치 (High Parity)** | 야간 행동 = 쓰레기장 외출 / 잭슨 박사 방문(`-1` 손님, `Short Sleeper` 면제) / 취침 | **반영 완료** (가상 야간행동·배급 마켓 제외) | — |
| **일치 (High Parity)** | 조 와일드 야간 보험(`net_worth/400+3`) + Wild's Favor 환급(`0.5x`) + Wild's Network | **반영 완료** (`EndNight` 검증) | 4일 차 / 7일 차 해금 |
| **일치 (High Parity)** | 5대 세력(`Security`·`Lower Levels`·`Upper Levels`·`Black Market`·`Revolution`) & 평판 퍽 | **반영 완료** (`StoreReputationPerk` 반영) | `Lower/Sec/Rev -100` 패배 |
| **일치 (High Parity)** | 장물 열기 야간 `-18/일` 감쇠, 수사 진행도 `<80` 시 `-20/일` 감쇠, `<300` 벌금/`300~1499` 체포/`1500+` 처형 | **반영 완료** | `Security 100` 면제 |
| **일치 (High Parity)** | 현상수배 9명(보상금·평판), 은퇴 NPC 8명(해금+주 1회), 잭슨 박사(야간 방문·월요일 150%) | **반영 완료** | `npcs.json` 분리 |
| **일치 (High Parity)** | 화학자 카르텔·Security 100·Night Watch 도난 면제, 진열대 350+ 고가 구매자 | **반영 완료** | — |
| **일치 (High Parity)** | 총기 허가증 I/II/III (`Security 20/50/80` + 조 와일드 해금 → 순차 합법화) | **반영 완료** | — |
| **추상화 (Abstracted)** | 낮 영업: 개별 손님 1명씩 흥정/품목 선택 | **단순화:** 3단계 마진율 + 일괄 수요 함수로 일일 연산 | RL 속도(초당 ~4,600스텝) 확보 |
| **추상화 (Abstracted)** | 정수/화학 제작: 용기·필터·블렌더·증발기·모듈 수동 조합 | **단순화:** 설비 보유 여부 + 일수 진행에 따라 순도/등급 자동 상승 | — |
| **제외 (Excluded)** | 배급 마켓(Commissary), 수경재배 유전자 조작기, 장식용 비효율 업그레이드 | **요구 조건에 따라 의도적 제외** | 복잡도·효율 고려 |

---

## 4. 사용자 요구 조건 및 검증 기준 체크리스트

- **기준 난이도:** `Mark Up` (Normal Mode) 기본 적용 + 4개 난이도(`Price Gouge`, `Mark Up`, `Thin Margins`, `Red Ink`) 공식 수치 반영
- **야간/낮 행동 경계:** 야간은 `쓰레기장 외출`, `잭슨 박사 방문`, `취침`만 허용 (도축·판매·현상수배·은퇴 NPC는 낮/가게 내 행동)
- **일요일 정산:** 평일 유지비 없이 일요일 집주인 방문 시 주간 임대료·현금 인수·모기지 정산
- **보상 및 무결성:** 1일 6단계 고정 순서, 보상 해킹 차단(역마진 스프레드, `max_days=100`, 0.02 스케일링), 학습/평가 시드 분리
- **자동 검증 (`pytest` 11/11 통과):** 자산 보존 법칙(`< 1e-5`), 관측/마스킹 무결성, 무작위 베이스라인(`8.8%`), 휴리스틱 봇 벤치마크(`99.6%`, 평균 `43.39일`)
