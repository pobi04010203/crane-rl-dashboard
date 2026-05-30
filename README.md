# Crane RL Dashboard

다중 크레인 작업 스케줄링을 위한 **PyTorch MAPPO 강화학습 엔진**과, 학습·평가·replay를 브라우저에서 다루는 **웹 대시보드**입니다.

- 학습 엔진: `python_mappo/` (PyTorch, MAPPO)
- 대시보드 서버: `app.py` (Python `http.server` 기반)
- 대시보드 UI: `index.html` (단일 페이지)
- 원클릭 실행: `Start.bat` (Windows)

## 빠른 시작 (Windows)

```bat
Start.bat
```

- 백그라운드에서 `app.py`를 띄우고 `http://127.0.0.1:8000`을 자동으로 엽니다.
- 서버 콘솔창은 대시보드를 사용하는 동안 열어둡니다.
- 이미 같은 포트의 대시보드 서버가 떠 있으면 최신 코드가 적용되도록 재시작합니다.

## 빠른 시작 (직접 실행)

```bash
python3 app.py
# 또는
npm run serve
```

브라우저에서 http://127.0.0.1:8000 접속.

## 학습 / 평가

`package.json`에 자주 쓰는 명령을 스크립트로 모아뒀습니다.

| 용도 | 명령 |
| --- | --- |
| 단일 학습 | `npm run train:pytorch-mappo` |
| 평가만 실행 | `npm run eval:pytorch-mappo` |
| 에피소드 수 비교 | `npm run experiment:pytorch-mappo` |
| 반복 검증 | `npm run repeat:pytorch-mappo` |
| 커리큘럼 학습 | `npm run curriculum:pytorch-mappo` |
| 보상 계수 자동 탐색 | `npm run auto-reward` (Optuna 필요: `pip install optuna`) |

자세한 학습 동작·산출물·seed split 규칙은 [`python_mappo/README.md`](python_mappo/README.md) 참고.

## 현재 범위 (Stage-1)

- 3 cranes / 24 lifts
- action = Candidate-K slot
- type-shared actor + centralized critic
- hard interference: 실제 양중 반경 겹침 → 실행 차단
- soft interference: 작업 반경 겹침 → reward shaping
- 평가는 deterministic greedy

`python_mappo/config.yaml`에서 크레인 수, 보상 weight, MAPPO 하이퍼파라미터를 조정합니다.

## 디렉토리

```
app.py                    # 대시보드 HTTP 서버 (학습 job 관리, 결과 조회 API)
index.html                # 대시보드 UI
Start.bat                 # Windows 원클릭 런처
tunnel.js                 # localtunnel로 외부 공유
python_mappo/             # PyTorch MAPPO 학습 엔진
  ├─ train.py / mappo.py  # 학습 루프
  ├─ env.py               # 크레인 스케줄링 환경
  ├─ evaluate.py          # 평가 / validation
  ├─ curriculum.py        # 커리큘럼 학습
  └─ config.yaml          # 환경 + MAPPO 하이퍼파라미터
curriculum_runs/          # 보관된 stage별 모델·평가 결과
```

학습 중 dashboard에서 생성되는 `python_mappo/dashboard_runs/`는 `.gitignore`에 포함되어 있어 저장소에는 올라가지 않습니다.

## 보상 계수 자동 탐색 (auto_reward_opt)

사용자 현장 layout(`site.json`)을 받아 Optuna(TPE)로 7개 reward 계수
(`r_single, r_all, r_same, p_idle, p_inter_soft, p_time, p_move`)를
자동 탐색합니다. 매 trial마다 ① 전체 학습 → ② 학습된 모델로 사용자
현장 스케줄 생성 → ③ `scorer.py`로 채점 → ④ totalScore를 목적값으로
Optuna에 반환합니다.

```bash
# site.json schema: { "cranes": [...], "lifts": [...], "restrictedZones": [...] }
python -m python_mappo.auto_reward_opt \
    --layout site.json \
    --n-trials 30 \
    --episodes 150 \
    --outroot python_mappo/auto_reward_runs
```

산출물:

- `python_mappo/auto_reward_runs/study.db` — Optuna SQLite (중단 시 같은
  명령으로 이어서 학습 가능)
- `python_mappo/auto_reward_runs/trial_NNNN/` — 각 trial의 학습 결과
  + `trial_summary.json`, `site_eval.json`
- `python_mappo/auto_reward_runs/best.json` — 최고 점수 trial의 계수,
  모델 경로, 점수 요약

기본은 사용자 layout을 `anchor_layout`으로 주입해서 학습 시나리오가
사용자 현장 주변에 jitter됩니다(`--no-anchor`로 끄면 기본 합성 분포로
학습하고 채점만 사용자 현장에서 수행).

## 의존성

- Python 3, PyTorch, PyYAML
- Optuna (보상 계수 자동 탐색 시): `pip install optuna`
- Node.js (선택, `npm run` 스크립트와 localtunnel용)
