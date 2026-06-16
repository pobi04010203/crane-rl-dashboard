# Crane RL Dashboard

다중 크레인 작업 스케줄링을 위한 **Crane Hub + 강화학습 모델 생성 + 게임 기반 IRL** 통합 프로젝트입니다.

- Crane DB / Hub: `crane_db/` (Supabase/Postgres/file 저장 계층)
- 강화학습/보상 탐색: `rl_trainer/` (PyTorch MAPPO, curriculum, auto reward search)
- 게임 기반 IRL: `game_irl/` (human play, Conditional MaxEnt IRL)
- 공통 크레인 엔진: `crane_core/` (환경, scorer, 시나리오)
- 대시보드 서버: `app.py` (Python `http.server` 기반)
- 대시보드 UI: `web/index.html` (단일 페이지)
- 원클릭 실행: `Start.bat` (Windows)

## 빠른 시작 (Windows)

```bat
Start.bat
```

- 백그라운드에서 `app.py`를 띄우고 `http://127.0.0.1:8765`을 자동으로 엽니다.
- 서버 콘솔창은 대시보드를 사용하는 동안 열어둡니다.
- 이미 같은 포트의 대시보드 서버가 떠 있으면 최신 코드가 적용되도록 재시작합니다.

## 빠른 시작 (직접 실행)

```bash
python3 app.py
# 또는
npm run serve
```

브라우저에서 http://127.0.0.1:8765 접속.

기능별 작업공간 URL:

| URL | 작업공간 | 용도 |
| --- | --- | --- |
| `/hub` | Crane Hub | 모델, 플레이, preference, IRL 산출물 관리 |
| `/trainer` | RL Trainer | 강화학습 실행, 보상 계수 자동 탐색, AI 계획 생성 |
| `/game` | Game IRL | 일반 사용자/전문가 크레인 게임 풀이 |

세 URL은 같은 서버와 같은 DB를 공유합니다. 별도 웹사이트 3개가 아니라 하나의 플랫폼 안에서 작업공간만 분리한 구조입니다.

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

자세한 학습 동작·산출물·seed split 규칙은 [`rl_trainer/README.md`](rl_trainer/README.md) 참고.

## 역할별 구조

이 저장소는 기능을 세 시스템으로 나누고, 계산 로직은 공통 패키지로 공유합니다.

| 영역 | 폴더 | 역할 |
| --- | --- | --- |
| Crane DB / Hub | `crane_db/` | 사용자, 시나리오, play, preference, IRL artifact, 모델 메타데이터 저장 계층 |
| RL 모델 생성 | `rl_trainer/` | 수동 보상 계수 학습, MAPPO 학습, curriculum, reward coefficient 자동 탐색 |
| Crane Game IRL | `game_irl/` | 일반 사용자/전문가 게임 풀이 수집, AI 비교 preference, IRL prior 생성 |
| 공통 엔진 | `crane_core/` | 크레인 환경, 정격 하중/제한구역/스코어링/고정 시나리오 |

`python_mappo/`는 과거 경로 호환과 기존 실험 산출물 보관용입니다. 새 소스 코드는 위 4개 패키지를 기준으로 관리합니다.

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
- 또는 `CRANE_ADMIN_EMAILS=you@example.com` 처럼 쉼표로 구분된 이메일 목록을 등록하면, 해당 이메일로 Supabase Auth 로그인한 사용자는 토큰/loopback 없이도 `/api/models/*`, `/api/train/*` 등 관리자 엔드포인트에 접근할 수 있음.

### 무료 tier 제약
- **15분 idle 후 sleep**: 첫 요청 시 ~30초 깨어나는 동안 대기.
- **750 web hours/month**: 단일 서비스라면 365×24=8760이 안 되므로 한 달 내내 켜진 상태로 두려면 시간이 모자람. idle sleep으로 시간 절약됨.
- **디스크가 ephemeral**: Render 무료 tier는 persistent disk를 지원하지 않음 → 외부 무료 Postgres에 데이터 저장 (아래 참고).

### 영구 저장 — Supabase Auth + Supabase Postgres 연결 (필수)
회원가입/로그인은 Supabase Auth로 처리하고, 사용자가 제출한 plays / preferences는 같은 Supabase Postgres에 `user_id`와 함께 저장합니다. Render에 아래 환경변수 3개를 설정해야 운영 배포에서 계정별 저장이 유지됩니다.

추천 무료 제공자:
| 제공자 | 무료 한도 | 특이사항 |
|---|---|---|
| **Supabase** (https://supabase.com) | 500 MB, 무기한 | 1주 미사용 시 프로젝트 일시 pause (재방문 시 즉시 resume) |
| **Neon** (https://neon.tech) | 3 GB, 무기한 | 5분 미사용 시 compute auto-pause (요청 시 resume) |

설정 단계:
1. Supabase에서 새 프로젝트 생성
2. Supabase → **Project Settings → API**에서 `Project URL`을 `SUPABASE_URL`, `anon public` key를 `SUPABASE_ANON_KEY`로 복사
3. Supabase → **Authentication → Providers → Email**에서 Email provider 활성화 + **"Confirm email"** 토글 ON (이메일 인증)
   - ON: 회원가입 시 Supabase가 확인 메일 발송 → 사용자가 링크 클릭 → `?confirmed=1` 으로 우리 앱에 돌아오면 인증 완료 배너가 표시되고 그 뒤 로그인 가능
   - OFF: 회원가입 직후 자동 로그인 (개발용)
4. Supabase → **Authentication → URL Configuration**
   - `Site URL` = 배포 URL (예: `https://crane-rl-dash.onrender.com`)
   - `Redirect URLs`에 `https://crane-rl-dash.onrender.com/*` 추가 — 우리 앱이 signup 시 `?redirect_to=https://.../?confirmed=1` 으로 콜백 URL을 함께 보내는데, allowlist에 없으면 Supabase가 무시하고 Site URL로 떨어뜨립니다
5. Supabase → **Project Settings → Database → Connection string**에서 pooled connection URL 복사
   - 형식: `postgresql://USER:PASS@HOST:PORT/DB?sslmode=require`
6. Render 서비스의 **Environment** 탭 → 아래 추가 → **Save Changes** (자동 재배포)
   - `SUPABASE_URL`
   - `SUPABASE_ANON_KEY`
   - `DATABASE_URL`
   - `PUBLIC_BASE_URL` (선택): 확인 메일에 박힐 콜백 URL의 base. 미설정 시 Render가 자동 주입하는 `RENDER_EXTERNAL_URL`을 사용하고, 그것도 없으면 요청 `Host` 헤더로 폴백합니다. 커스텀 도메인을 쓰면 그 도메인을 명시하세요.

이메일 인증을 켰을 때의 동작 요약:
- 사용자가 가입 폼 제출 → Supabase가 가입 정보를 저장하고 확인 메일 발송 → 응답에 세션 없음 (`needs_email_confirmation: true`) → 우리 UI가 "메일함 확인" 안내 + "확인 메일 다시 보내기" 버튼 표시
- 사용자가 확인 링크 클릭 → Supabase가 토큰 검증 후 `PUBLIC_BASE_URL/?confirmed=1` 으로 리다이렉트 → 우리 앱이 녹색 배너 "이메일 인증이 완료되었습니다"
- 사용자가 로그인 → 정상 진입
- 메일이 안 오거나 만료되면 로그인 시도 시 `email not confirmed` 에러 → 우리 UI가 같은 재발송 버튼을 자동으로 노출 (30초 throttling)

첫 plays / preferences 제출 시 `plays` / `preferences` 테이블이 자동 생성됩니다. 사용자 id는 Supabase Auth의 `auth.users.id`가 저장됩니다.

Supabase Auth 환경변수(`SUPABASE_URL`, `SUPABASE_ANON_KEY`)가 없으면 로컬 개발용 서버 세션 방식으로 동작합니다. `DATABASE_URL`도 없으면 기존 파일 저장 방식으로 동작하므로 Render 무료 tier에서는 redeploy·sleep 후 데이터가 사라질 수 있습니다.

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

`rl_trainer/config.yaml`에서 크레인 수, 보상 weight, MAPPO 하이퍼파라미터를 조정합니다.

## 디렉토리

```
app.py                    # 대시보드 HTTP 서버 (학습 job 관리, 결과 조회 API)
web/index.html            # 대시보드 UI
Start.bat                 # Windows 원클릭 런처
tunnel.js                 # localtunnel로 외부 공유
crane_core/               # 공통 크레인 환경, scorer, 시나리오
crane_db/                 # Crane DB / Supabase / 저장 계층
rl_trainer/               # MAPPO 학습, 평가, curriculum, reward search
game_irl/                 # 게임 세션, play/preference, IRL 분석
python_mappo/             # 기존 경로 호환 wrapper + 과거 산출물
curriculum_runs/          # 보관된 stage별 모델·평가 결과
```

학습 중 dashboard에서 생성되는 새 run은 `rl_trainer/dashboard_runs/`에 저장됩니다. 과거 run은 `python_mappo/dashboard_runs/`에 남아 있으며 모델 목록에서 함께 조회됩니다.

## 보상 계수 자동 탐색 (auto_reward_opt)

사용자 현장 layout(`site.json`)을 받아 Optuna(TPE)로 7개 reward 계수
(`r_single, r_all, r_same, p_idle, p_inter_soft, p_time, p_move`)를
자동 탐색합니다. 매 trial마다 ① 전체 학습 → ② 학습된 모델로 사용자
현장 스케줄 생성 → ③ `scorer.py`로 채점 → ④ totalScore를 목적값으로
Optuna에 반환합니다.

```bash
# site.json schema: { "cranes": [...], "lifts": [...], "restrictedZones": [...] }
python -m rl_trainer.auto_reward_opt \
    --layout rl_trainer/site_example.json \
    --n-trials 30 \
    --episodes 150 \
    --outroot rl_trainer/auto_reward_runs
```

산출물:

- `rl_trainer/auto_reward_runs/study.db` — Optuna SQLite (중단 시 같은
  명령으로 이어서 학습 가능)
- `rl_trainer/auto_reward_runs/trial_NNNN/` — 각 trial의 학습 결과
  + `trial_summary.json`, `site_eval.json`
- `rl_trainer/auto_reward_runs/best.json` — 최고 점수 trial의 계수,
  모델 경로, 점수 요약

기본은 사용자 layout을 `anchor_layout`으로 주입해서 학습 시나리오가
사용자 현장 주변에 jitter됩니다(`--no-anchor`로 끄면 기본 합성 분포로
학습하고 채점만 사용자 현장에서 수행).

## 의존성

- Python 3, PyTorch, PyYAML
- Optuna (보상 계수 자동 탐색 시): `pip install optuna`
- Node.js (선택, `npm run` 스크립트와 localtunnel용)
