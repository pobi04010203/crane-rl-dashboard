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

## 게임 모드 공개 배포 (Render 무료 tier)

게임 탭(`사람 풀이 (게임)`)을 일반 사용자에게 공개해 plays + 선호 라벨을 수집하려는 경우, 본 저장소를 그대로 Render에 연결하면 됩니다. 학습/모델 엔드포인트는 외부에 노출되지 않습니다.

1. 본 저장소를 GitHub에 푸시 (이미 푸시되어 있음).
2. https://dashboard.render.com → **New +** → **Blueprint** → GitHub 저장소 선택.
3. Render가 루트의 `render.yaml`을 읽어 service를 자동 프로비저닝합니다 (Python runtime, `requirements.txt`만 설치, `python app.py`로 기동).
4. Deploy가 끝나면 Render가 부여한 `https://crane-rl-dash-game.onrender.com` 같은 URL로 접속 → "사람 풀이 (게임)" 탭이 바로 나옵니다.

### 환경 변수 (Blueprint가 자동 설정)
- `HOST=0.0.0.0`: 외부 바인딩
- `CRANE_PUBLIC_GAME=1`: `/api/game/*` 만 외부 공개. `/api/train/*`, `/api/auto-reward/*`, `/api/plan/run`, `/api/config`, `/api/models/*` 는 여전히 401 (토큰 미설정 + 비-loopback 차단)
- `PYTHONUNBUFFERED=1`: 로그 즉시 flush
- 추가로 본인 토큰을 발급해 관리자 전용 엔드포인트만 본인이 사용하려면 `CRANE_DASHBOARD_TOKEN=<random_secret>` 설정. 그러면 비-게임 엔드포인트는 `X-Crane-Token: <random_secret>` 헤더 있어야 통과.

### 무료 tier 제약
- **15분 idle 후 sleep**: 첫 요청 시 ~30초 깨어나는 동안 대기.
- **750 web hours/month**: 단일 서비스라면 365×24=8760이 안 되므로 한 달 내내 켜진 상태로 두려면 시간이 모자람. idle sleep으로 시간 절약됨.
- **디스크가 ephemeral**: Render 무료 tier는 persistent disk를 지원하지 않음 → 외부 무료 Postgres에 데이터 저장 (아래 참고).

### 영구 저장 — 외부 무료 Postgres 연결 (필수)
plays / preferences가 redeploy·sleep 후에도 살아남도록 외부 DB로 연결. `python_mappo/storage.py`가 `DATABASE_URL` 환경변수 유무로 자동 스위치하므로 코드 변경 없음.

추천 무료 제공자:
| 제공자 | 무료 한도 | 특이사항 |
|---|---|---|
| **Supabase** (https://supabase.com) | 500 MB, 무기한 | 1주 미사용 시 프로젝트 일시 pause (재방문 시 즉시 resume) |
| **Neon** (https://neon.tech) | 3 GB, 무기한 | 5분 미사용 시 compute auto-pause (요청 시 resume) |

설정 단계:
1. 위 둘 중 한 곳에서 가입 후 새 Postgres 프로젝트 생성
2. 프로젝트 대시보드 → Connection String → `Connection pooling` (Supabase) 또는 `Pooled connection` (Neon) 선택 → URL 복사
   - 형식: `postgresql://USER:PASS@HOST:PORT/DB?sslmode=require`
3. Render 서비스의 **Environment** 탭 → **Add Environment Variable** → key `DATABASE_URL`, value 위 URL → **Save Changes** (자동 재배포)
4. 첫 plays 제출 시 `plays`/`preferences` 테이블 자동 생성 (스키마 마이그레이션 불필요)

DB 연결 안 됐을 때의 동작: `DATABASE_URL` 미설정 또는 빈 문자열이면 기존 파일 저장 방식으로 동작 (로컬 개발과 동일). Render 무료 tier에서 미설정 시 휘발 데이터로 동작.

### 의존성 최소화
Render 배포용 `requirements.txt` 는 `pyyaml + numpy` 만. PyTorch는 의도적으로 제외 (700MB+ → 무료 tier 메모리 초과). 즉 외부 배포본에서는 AI 모델 로딩/추론 (`/api/plan/run` 의 mappo policy, auto_reward 학습) 이 동작하지 않습니다 — 본 배포본의 목적은 *게임 데이터 수집 + IRL 분석*에 한정.

### 데이터 회수
플레이가 누적되면 Render dashboard 의 **Shell** 탭에서 `tar czf /tmp/plays.tar.gz human_plays human_preferences irl_priors` 후 다운로드. 또는 SQLite/외부 스토리지 백업 자동화.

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
