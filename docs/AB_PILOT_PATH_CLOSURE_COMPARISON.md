# `probably-stolen-rl` A/B 비교 및 후속 검증 가이드 (`A 전체` vs `B 코드 + A 테스트`)

> **현재 반영 상태 (2026-12-23):**
> 메인 워킹트리(`c:\Users\yechan\git\probably-stolen-rl`)에는 **`B 코드 + A 테스트` 조합**이 반영되었으며, 실제 의존성 환경(`worktree-a\.venv`) 기준 전체 `pytest` **15건 통과(`157.06s`)**를 확인했습니다. (이전 `47fee7f` 기준 `A 전체` 15건 통과 `151.12s` 대비 동일하게 스텁 부작용 없이 통과)

---

## 1. A 전체 vs B+A 조합 비교

| 비교 항목 | A 전체 (이전 기준선, `47fee7f`) | B 코드 + A 테스트 조합 (현재 반영·검증됨) |
| --- | --- | --- |
| **적용 파일** | `evaluate/analyze_value.py` (A), `tests/test_analyze_value.py` (A) | `evaluate/analyze_value.py` (B), `tests/test_analyze_value.py` (A 기반 심볼·헤더 정합성 + 누락 컬럼 가드 추가) |
| **컬럼 방어 안전성** | `build_df.empty`만 체크 (`"win_rate"` 컬럼 누락 시 `KeyError` 가능) | `build_df.empty or "win_rate" not in build_df.columns` 체크로 스키마 예외 방지 |
| **함수 설계** | 내부 헬퍼 `_detect_path_closure_risks` | 공개 헬퍼 `detect_path_closure_warnings` |
| **리포트 출력 정보** | `클리어율`, `시뮬레이션 횟수`, **`평균 종료일(mean_clear_day)`** 표시 | `에피소드 수`, `클리어율` 중심으로 간결 표시 |
| **테스트 신뢰성** | 스텁 없이 실제 의존성(`torch`, `gymnasium` 등)으로 **15/15 통과** (`151.12s`) | 스텁 없이 실제 의존성 환경(`worktree-a\.venv`)으로 **15/15 통과** (`157.06s`) |

---

## 2. 시간 · 토큰 · 안정성 요약 (1회 A/B 파일럿)

- **시간:**
  - A(기준선): 약 10분 (자체 `.venv` 생성·설치 + `pytest` 15건 `149.96s`)
  - B(파일럿): 1차 `Preflight` 중단 약 1분(5호출/5턴) + 최소 `.venv` 재개 후 약 1분 44초(16호출/10턴, 신규 2건 `3.30s`)
- **토큰:** 직접 계측치 `미확인`. 간접 지표상 B는 총 호출 수(21회 vs 25회)와 실패 로그 누적이 적었고, 환경 이상 시 5회 만에 조기 중단함.
- **안정성:**
  - **환경/구현 안정성:** B가 `Preflight`로 임의 패키지 설치를 차단하고 재개 후 구현 오류 0회를 기록.
  - **테스트 안정성:** B의 `sys.modules` 스텁 fixture가 실제 `torch` 환경에서 재임포트 에러(`ImportError`)를 유발(`13 passed, 1 error`)해, 스텁 없는 A 테스트가 실제 환경에서 더 안정적임.

---

## 3. 추후 `B 코드 + A 테스트` 비교 시 참고할 B 코드 패치

나중에 `B 코드 + A 테스트` 조합을 실험할 때는 B의 `evaluate/analyze_value.py` 변경(`detect_path_closure_warnings`)을 적용한 뒤, A의 `tests/test_analyze_value.py`에서 아래 두 지점만 B에 맞춰 조정하면 됩니다.
1. import 및 호출 심볼: `_detect_path_closure_risks` → `detect_path_closure_warnings`
2. 리포트 경고 헤더 단언: `"경고 (경로 폐쇄 위험 신호)"` → `"경고 — 경로 폐쇄(Path Closure) 위험 신호"`

### B의 `evaluate/analyze_value.py` 핵심 변경
```python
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
```

```python
    if closure_warnings:
        lines.append(
            f"- **경고 — 경로 폐쇄(Path Closure) 위험 신호:** 엔딩 달성률 `0%` 빌드/전략 {len(closure_warnings)}건 감지"
        )
        for w in closure_warnings:
            lines.append(
                f"  - `{w['build']}` (에피소드 {w['episodes']}회, 클리어율 {w['win_rate']:.1%}) — 경로 폐쇄 위험"
            )
```
