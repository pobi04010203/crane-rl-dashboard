# 게임화 + IRL 설계 (현재 구현: Conditional MaxEnt)

크레인 양중 스케줄링을 사람이 직접 풀게 하여, 그 결과로부터 보상 계수를 역추정하는 시스템의 구조 설계 문서.

> ### ⚠️ 현재 구현 노트 (2026-06 기준)
>
> 이 문서는 **원래 Bradley-Terry IRL 설계**로 작성되었으나, 실제 구현은 **Conditional MaxEnt IRL**로 진화했습니다. BT는 K=2 페어 정규화의 특수 경우이고, 현재 구현은 같은 시나리오의 후보 trajectory 풀(K+1개) 위에서 softmax 정규화하는 K-way 일반화입니다.
>
> | 항목 | 옛 설계 (BT) | 현재 구현 (Conditional MaxEnt) |
> |---|---|---|
> | 추정 대상 | 5차원 **scorer** 가중치 | 7차원 **학습 reward 계수** (MAPPO가 그대로 씀) |
> | 입력 단위 | A vs B 페어 라벨 | human play 1개 + 같은 시나리오 휴리스틱 baseline pool |
> | 모듈 위치 | `python_mappo/...` (옛 경로) | `game_irl/...` (현재 경로) |
> | 라벨러 | 4종(human_wins / scorer_label / mixed / explicit) | 1종(conditional_maxent) |
> | explicit preference 라벨링 UI | 결과 화면 "AI와 비교" | **제거됨** (2026-06). DB 테이블·파일은 보존 |
>
> 본문 §0의 BT 선택 이유와 §5의 BT 파이프라인 코드 예시는 **설계 합의의 역사 기록**으로 남겨둡니다. 실제 알고리즘과 산출물 스키마는 `game_irl/irl_from_plays.py`를 기준으로 보세요.

## 구현 산출물 위치 (현재)

| 항목 | 파일 |
|---|---|
| 시나리오 풀 (8개: tutorial 3 / standard 3 / expert 2) | `crane_core/scenarios.py` |
| 세션 매니저 + 디스크/DB 저장 | `game_irl/human_play.py` |
| Conditional MaxEnt IRL (7-dim reward coef 추정) | `game_irl/irl_from_plays.py` |
| auto_reward A/B 비교 분석 | `game_irl/compare_irl_runs.py` |
| 게임 IRL × auto_reward **상호 검증** (권장 워크플로) | `game_irl/cross_validate_irl.py` |
| `--irl-prior` 플래그 (7-dim 계수를 trial 탐색 범위로 주입) | `rl_trainer/auto_reward_opt.py` |
| 백엔드 엔드포인트 (`/api/game/*`) | `app.py` |
| 프론트엔드 탭 "사람 풀이 (게임)" + "데이터 · 연구" | `web/index.html` |
| 누적 plays | `human_plays/<scenario>/<tier>/*.json` 또는 Postgres `plays` |
| 누적 IRL priors + 상호검증/AB 리포트 | `irl_priors/irl_prior_*.json`, `irl_priors/ab_report_*.json` |

---

## 0. 동기와 결정 사항

### 풀고자 하는 문제
`scorer.py`의 5개 카테고리 가중치(completion 25 / makespan 30 / softInterference 25 / jobBalance 10 / timeBalance 10)와 `auto_reward_opt.py`의 7개 학습 보상계수가 현재 휴리스틱으로 정해져 있음. 사람(특히 현직 양중 계획자)이 실제로 어떤 트레이드오프를 선호하는지 데이터로 식별하여, 이 가중치들의 **사전분포(prior)** 또는 **검증 신호**로 사용하고자 함.

### 학습 패러다임: Bradley-Terry (선호 기반)
MaxEnt IRL 대비 다음 이유로 Bradley-Terry 선택:
- `scorer.py`가 이미 5차원 **선형** 가중합 → BT 우도가 convex, sklearn 로지스틱 회귀 한 줄
- `auto_reward_opt.py`가 누적한 다양한 가중치 rollout이 **공짜 비교군**
- multi-agent + discrete combinatorial action 환경에서 MaxEnt의 partition function 근사 비용 비현실적
- 1차 결과까지 1~2일 vs MaxEnt 1~2주

### 2-tier 데이터 구조
- **일반인 트랙**: 대량·튜토리얼·makespan 베이스라인 신호. IRL 학습에는 사용 안 함 (sub-optimal 가정 위반).
- **전문가 트랙**: 양중 계획자/현장 오퍼레이터. nickname + 직무 1줄 자가 신고. IRL 학습 입력.

### 가중합 표시 분리 원칙 (앵커링 방지)
플레이 중에는 **원시 카테고리 카운트만** 노출 (간섭 N건, makespan T초, 부하 편차 %). 제출 후에야 현재 시스템 가중치 기준 점수·등급을 사후 비교로 표시. 그렇지 않으면 사람들이 시스템 가중치를 향해 최적화하여 IRL이 동어반복이 됨.

---

## 1. 프론트엔드 (index.html 신규 탭)

### 위치
기존 6탭 옆에 7번째 탭 `사람 풀이 (게임)` 추가.

### 탭 내부 구조

```
[tier 선택] 일반인 | 전문가
  └ 전문가: nickname + 직무 (자가 신고, 인증 없음)

[시나리오 선택]
  └ 튜토리얼 3종 (제약 학습용)
  └ 표준 N종 (양중 5~10개, 크레인 2~3대)
  └ 도전 N종 (양중 15+, 정격 binding, 제한구역 다수)

[플레이 영역]
  ├ 캔버스: planCanvas 재사용 (편집 OFF, 표시 전용)
  ├ 상단 HUD: 현재 시각 T / 남은 양중 N개 / 진행 중 크레인 상태
  ├ 좌측 패널: 크레인 상태 카드 (idle / setup / lift / move)
  ├ 캔버스 인터랙션:
  │   1. 크레인 클릭 → 선택
  │   2. 후보 양중물 highlight (env.candidate_actions 그대로)
  │   3. 양중물 클릭 → 행동 확정 → 시뮬레이션 1 step 진행
  ├ 원시 카운터 (가중합 금지):
  │   - 간섭 N건
  │   - 진행 makespan T초
  │   - 부하 편차 (양중 개수 std)
  │   - 시간 편차 (busy time std)
  └ 컨트롤: Undo / 다시 시작 / 제출

[제출 후 화면]
  ├ 원시 카테고리 결과 (5개)
  ├ 현재 자동탐색 가중치 기준 사후 점수 + 등급
  ├ AI replay 나란히 보기 (선택 모델)
  └ 동일 시나리오 다시 풀기 / 다음 시나리오
```

### UI 제약 자동 차단
hard interference / 제한구역 진입 / 정격 초과는 `env.candidate_actions`가 이미 걸러내므로 클릭 자체가 불가능. soft interference만 클릭은 되되 시각 경고(노란 외곽선).

---

## 2. 백엔드 (app.py 엔드포인트 추가)

```
GET  /api/game/scenarios
       → tier별 시나리오 메타 목록 (id, name, 난이도, layout 미리보기)

POST /api/game/session/start
       body: {scenario_id, tier, nickname?}
       → {session_id, initial_state, candidate_actions_by_crane}

POST /api/game/session/step
       body: {session_id, crane_id, lift_id}
       → {next_state, candidate_actions_by_crane, raw_counters, done}
       제약 위반 시: 400 + {reason: "interference" | "rated_load" | ...}

POST /api/game/session/undo
       body: {session_id}
       → 1 step 롤백, 새 state 반환

POST /api/game/session/submit
       body: {session_id}
       → 종료 처리, scorer 통과, 디스크 저장, {outcome, scorer_snapshot}

GET  /api/game/leaderboard/<scenario_id>?tier=<>
       → 점수 분포 (옵션, Phase 2)
```

세션 상태: 서버 메모리 `dict[session_id → EnvState]`. 서버 재시작 시 진행 중 세션은 휘발 OK. 제출된 결과만 디스크에 영속.

---

## 3. 신규 파이썬 모듈

```
python_mappo/
  human_play.py        # 세션 매니저 (env wrapping, action 검증, 직렬화)
  scenarios.py         # 고정 시나리오 풀 (layout + capacity_curve + tier 메타)
  irl_from_plays.py    # Bradley-Terry 가중치 추정
```

### 3.1 `human_play.py`
- `class PlaySession`: `CraneSchedulingEnv` 래핑, action history 보관, undo 스택
- `start(scenario_id, tier, nickname) -> session_id`
- `step(session_id, crane_id, lift_id) -> StepResult`
- `undo(session_id)`
- `submit(session_id) -> (outcome, file_path)`
- env의 `candidate_actions`, `step`, `is_terminal`을 그대로 호출 — 시뮬 로직 중복 작성 금지

### 3.2 `scenarios.py`
```python
SCENARIOS = {
    "TUT_01": {"tier": "tutorial", "name": "...", "layout": {...}, "capacity_curve": [...]},
    "STD_01": {"tier": "standard", ...},
    "EXP_01": {"tier": "expert",   ...},
    ...
}
```
- 고정 시드로 재현성 보장
- 일반인용은 정격이 binding 안 하는 단순 시나리오, 전문가용은 정격·제한구역·간섭 트레이드오프 강제

### 3.3 `irl_from_plays.py`
Bradley-Terry 추정기. 자세한 알고리즘은 §5 참조.

---

## 4. 데이터 스키마

### 디스크 레이아웃
```
human_plays/
  <scenario_id>/
    general/
      <YYYYMMDD-HHMMSS>_<nick>.json
    expert/
      <YYYYMMDD-HHMMSS>_<nick>.json
```

### 단일 play 파일 (`*.json`)
```json
{
  "meta": {
    "tier": "expert",
    "scenario_id": "EXP_03",
    "nickname": "kim",
    "role": "양중계획 8년차",
    "ts": "2026-05-30T13:00:00",
    "play_seconds": 142,
    "undo_count": 3
  },
  "layout": { "cranes": [...], "lifts": [...], "restrictedZones": [...],
              "capacity_curve": [...] },
  "actions": [
    {"step": 0, "crane_id": "C1", "lift_id": "L4", "t_sim": 0.0},
    {"step": 1, "crane_id": "C2", "lift_id": "L1", "t_sim": 0.0},
    ...
  ],
  "outcome": {
    "events": [...],
    "makespan": 487.3,
    "done": 8,
    "raw": {
      "completion": 1.0,
      "softInterferenceCount": 3,
      "jobBalanceStd": 0.5,
      "timeBalanceStd": 12.4,
      "makespan_ratio": 0.78
    }
  },
  "scorer_snapshot": {
    "weights": {"completion": 25, "makespan": 30, "softInterference": 25,
                "jobBalance": 10, "timeBalance": 10},
    "category_scores": {"completion": 100, "makespan": 88, ...},
    "total": 82.4,
    "grade": "A"
  }
}
```

`scorer_snapshot`은 **참고용**: IRL은 `outcome.raw`의 원시값을 feature로 사용하며 `scorer_snapshot.weights`를 학습 입력으로 쓰지 않음.

---

## 5. Bradley-Terry IRL 파이프라인

### 5.1 입력
- `human_plays/*/expert/*.json`: 전문가 궤적 (N개)
- `auto_reward_runs/*/trial_*/dashboard_baseline_result.json`: 다양한 가중치로 학습된 AI rollout (M개, 시나리오별)

### 5.2 Feature 정의
```python
def phi(outcome) -> np.ndarray:
    """5차원 feature 벡터, scorer.py의 카테고리와 1:1 대응."""
    return np.array([
        outcome["raw"]["completion"],          # 0~1
        outcome["raw"]["makespan_ratio"],      # 0~1, ideal/actual
        1.0 - outcome["raw"]["softInterferenceCount"] / nL,
        job_balance_metric(outcome),           # 0~1
        time_balance_metric(outcome),          # 0~1
    ])
```
정규화: 모든 차원 [0, 1]. scorer 의 각 카테고리 score를 100으로 나눈 값과 동치.

### 5.3 페어 생성
```
for 시나리오 s in 전문가 plays:
    human_outcomes = [모든 expert play in s]
    ai_outcomes    = [auto_reward_runs의 모든 rollout in s]

    # 비교군 다양성 강제: auto_reward의 가중치 grid 양 극단을 반드시 포함
    ai_sample = stratified_sample(ai_outcomes, by="reward_coef_extremity", k=20)

    for h in human_outcomes:
        for a in ai_sample:
            if scorer.total(h) > scorer.total(a):
                pairs.append((phi(h) - phi(a), label=1))
            elif scorer.total(h) < scorer.total(a):
                pairs.append((phi(a) - phi(h), label=1))
            # 동률은 제외 (정보 없음)
```
주의:
- "전문가 ≻ AI"를 가정하지 않고 **현재 scorer 기준 더 높은 쪽이 이긴 것**으로 라벨링. 이렇게 하면 BT는 "현재 scorer를 가장 잘 재현하는 가중치"를 학습 → **시드용 sanity check**가 됨.
- 진짜 인간 선호를 추출하려면 페어 라벨을 **인간이 직접 매김**: 제출 후 화면에 "이 결과 vs AI 결과 중 어느 쪽이 더 낫나" 한 번 더 물어보는 인터랙션 추가 (Phase 3 후반).

### 5.4 학습
```python
from sklearn.linear_model import LogisticRegression

X = np.stack([dphi for dphi, _ in pairs])   # (P, 5)
y = np.ones(len(pairs))                      # 모두 1 (label은 dphi 방향에 인코딩됨)

# Bradley-Terry는 intercept 없는 로지스틱
clf = LogisticRegression(fit_intercept=False, C=1.0, penalty="l2")
clf.fit(X, y)

w_irl = clf.coef_.flatten()
w_irl = np.clip(w_irl, 0, None)              # 보상 가중치는 음수 안 됨
w_irl = w_irl / w_irl.sum() * 100             # scorer convention (합 100)
```

### 5.5 출력
```
auto_reward_runs/irl_prior_<YYYYMMDD>.json
{
  "method": "bradley_terry_v1",
  "n_human_plays": 47,
  "n_pairs": 894,
  "weights": {
    "completion": 22.3, "makespan": 34.1, "softInterference": 28.7,
    "jobBalance": 7.8, "timeBalance": 7.1
  },
  "confidence": {... bootstrap std ...},
  "generated_at": "2026-05-30T..."
}
```

### 5.6 `auto_reward_opt.py` 연동
- 두 가지 사용처:
  1. **탐색 시작점 (warm start)**: Optuna sampler의 첫 trial 가중치로 `w_irl` 사용
  2. **사전분포 (prior)**: 탐색 공간을 `w_irl ± 2·std`로 좁힘
- 효과 검증: `w_irl` warm start vs 기존 random start의 **N trials 후 최고 점수**, **수렴 epoch 수** 비교

---

## 6. Phase 단계

### Phase 1: 데이터 수집 인프라
- index.html: 새 탭 + 플레이 UI (캔버스 인터랙션 + 원시 카운터)
- app.py: `/api/game/session/*` 엔드포인트
- python_mappo/human_play.py + scenarios.py
- `human_plays/` 디스크 저장 동작 확인
- **출구 조건**: 본인이 5개 시나리오 풀이 + 저장 + 재불러오기 작동

### Phase 2: 일반인 트랙 공개 + 누적
- 튜토리얼 + 표준 시나리오 풀 공개
- leaderboard (점수 분포 시각화)
- 일반인 데이터 100+개 누적, **가중치는 건드리지 않음**
- **출구 조건**: 일반인 plays가 분포로 보임 (UX 정상 작동의 정성 신호)

### Phase 3: 전문가 트랙 + Bradley-Terry
- 전문가 시나리오 풀 추가 (정격·제한구역 binding)
- 양중 계획자 섭외 (5~10명)
- `irl_from_plays.py` 구현 + Bradley-Terry fit
- **출구 조건**: `w_irl` 산출, 부트스트랩 신뢰구간 확인

### Phase 4: prior 주입 효과 검증
- `auto_reward_opt.py`에 `--prior <irl_prior.json>` 옵션 추가
- A/B 실험: warm start (w_irl) vs random start
- 동일 N trials 예산에서 최종 score / 수렴 속도 비교
- **출구 조건**: prior가 통계적으로 유의한 개선을 주는지 결론

### Phase 5 (선택): 명시적 선호 라벨
- 제출 후 화면에 "본인 결과 vs AI 결과 중 어느 쪽이 나은가" 페어 라벨링
- BT 입력을 implicit 라벨 → explicit 라벨로 전환
- 일반인 라벨러도 활용 가능 (라벨링은 sub-optimal 가정이 필요 없음)

---

## 7. 기술적 위험과 완화

| 위험 | 영향 | 완화 |
|---|---|---|
| 전문가 섭외 실패 (N < 5) | IRL 데이터 부족 | 일반인 explicit 라벨링(Phase 5)로 대체 |
| `auto_reward` 비교군이 죄다 비슷 | BT 신호 약함 | 가중치 grid 극단값 강제 포함 |
| Feature 다중공선성 (예: jobBalance ↔ timeBalance) | 가중치 식별 불안정 | L2 정규화, 부트스트랩 신뢰구간 보고 |
| 인간이 makespan만 최적화 (자명 신호) | `w_irl` ≈ [0, 100, 0, 0, 0] | 시나리오 설계에서 makespan만으로는 좋은 점수 안 나오게 (정격 binding, 제한구역 강제) |
| 시뮬-인간 환경 mismatch (사람은 직관 들고 실제는 다른 dynamics) | 학습 가중치가 잘못된 신호 | scenarios.py를 env.py와 동일 dynamics로 — 양쪽 다 server-side 시뮬만 사용 |

---

## 8. 사용법 요약

### 데이터 수집
대시보드 → "사람 풀이 (게임)" 탭 → tier + nickname 입력 → 시나리오 시작 → 각 step마다 크레인-양중 매핑을 클릭으로 결정 → "다음 step 진행" → 모두 끝나면 "제출" (`human_plays/<scenario>/<tier>/...json` 저장).

### IRL 추정
대시보드 동일 탭의 "Bradley-Terry IRL" 섹션:
- labeler `human_wins` (기본): 인간이 휴리스틱 baseline에 이긴다고 가정
- labeler `scorer_label`: 현재 가중치 기준 우열로 라벨 (sanity check)
- labeler `explicit`: explicit preference만 사용 (Phase 5 라벨이 쌓인 후)
- labeler `mixed`: 위 셋의 union

CLI도 동일:
```
python -m python_mappo.irl_from_plays --tier expert --bootstrap 200 --labeler mixed
```

### 두 트랙 상호 검증 (권장 워크플로 — 옵션 2)
두 출력은 다른 공간에 존재:
- 게임 IRL → 5차원 **평가** 카테고리 가중치 (what humans value in a schedule)
- auto_reward → 7차원 **학습 보상** shaping 계수 (how to train an RL agent)

직접 비교 불가. 통합 없이 일치성만 확인:
```
# 1. auto_reward 독립 실행
python -m python_mappo.auto_reward_opt --layout site.json --n-trials 30 \
    --outroot python_mappo/auto_reward_runs/main

# 2. 게임 IRL 독립 산출
python -m python_mappo.irl_from_plays --tier expert --bootstrap 200
    # → irl_priors/irl_prior_<DATE>.json

# 3. 상호 검증: 게임 가중치로 auto_reward trial 재채점
python -m python_mappo.cross_validate_irl \
    --irl-prior irl_priors/irl_prior_<DATE>.json \
    --auto-reward-run python_mappo/auto_reward_runs/main
    # → irl_priors/cross_validate_<DATE>.json
    # → Kendall τ, best-trial agreement, ranking shift
```

대시보드 게임 탭의 **상호 검증** 패널에서도 동일 분석 가능 (IRL prior + auto_reward run 선택 → 실행).

### (옵션 1 — 통합 모드, 권장 X)
하나의 추천 결과만 원하면 `--irl-prior`로 IRL 가중치를 auto_reward의 채점 기준에 주입 + 대비 비교:
```
python -m python_mappo.auto_reward_opt --layout site.json --n-trials 30 \
    --outroot python_mappo/auto_reward_runs/baseline
python -m python_mappo.auto_reward_opt --layout site.json --n-trials 30 \
    --irl-prior irl_priors/irl_prior_<DATE>.json \
    --outroot python_mappo/auto_reward_runs/with_prior
python -m python_mappo.compare_irl_runs \
    --baseline python_mappo/auto_reward_runs/baseline \
    --with-prior python_mappo/auto_reward_runs/with_prior
```
이 모드는 인간 선호를 채점에 강제 주입하므로 자동 탐색의 자유도가 줄어듦. 상호 검증으로 결과 일치성을 확인한 *다음* 이 모드로 강하게 가는 게 안전.

### explicit preference 라벨링
제출 후 결과 화면의 "AI와 비교" 섹션 → "AI 결과 생성" → 나란히 비교 표를 보고 "내 결과가 더 낫다" / "AI가 더 낫다" / "비슷함" 중 선택 → `human_preferences/...json` 저장.

## 9. 식별성 한계 (실제 관측)

Phase 3 sanity-check 실행 결과, 5차원 가중치 중 `completion`은 모든 trajectory가 100% 완료를 달성해 분산이 0이라 **식별되지 않음**(추정 0에 가까움). 다른 차원의 가중치도 비교군의 단조로움(주로 makespan만 달라짐) 때문에 신뢰구간이 넓음.

**완화 경로:**
1. Phase 4 auto_reward 결과가 다양한 가중치 trial을 누적할수록 `auto_reward` baseline 풀의 feature 분산이 커져 식별성 개선
2. Phase 5 explicit preference 라벨이 쌓이면 implicit 가정 없이 직접 신호 사용 가능
3. `EXP_*` 시나리오를 더 추가하면 카테고리 간 변동성이 자연스럽게 확보됨

이는 IRL의 본질적 한계 — 충분한 분산을 가진 비교 데이터 없이 가중치 식별 불가. BT 수학 자체는 `irl_from_plays`의 합성 검증으로 정상 작동 확인 완료 (5차원 진짜 가중치를 95% CI 안에서 회복).

## 10. 비목표 (Out of Scope)

- 인간을 진짜 최적이라고 가정하는 MaxEnt IRL (지금 환경 부적합, §0 참조)
- `auto_reward_opt.py`의 7개 학습 reward coefficient 직접 추정 — 이건 trajectory feature가 아니라 RL 학습 내부 shaping → IRL 직접 적용 불가. 5개 평가 카테고리 → 7개 학습 계수 매핑은 `auto_reward_opt`의 기존 탐색이 담당.
- 실시간 멀티플레이어 / 협동 풀이 — 단일 세션 단일 사용자
- 사용자 인증·DB — Phase 4까지는 파일 시스템 + nickname 자가 신고로 충분
