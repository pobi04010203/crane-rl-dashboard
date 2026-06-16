"""크레인 RL 발표 PPT v2 — 더 상세하고 쉬운 설명."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

BLUE_DARK  = RGBColor(0x1A, 0x37, 0x6C)
BLUE_MID   = RGBColor(0x23, 0x5A, 0xB5)
BLUE_LIGHT = RGBColor(0xD6, 0xE4, 0xF7)
ORANGE     = RGBColor(0xE8, 0x7D, 0x1E)
GREEN      = RGBColor(0x27, 0xAE, 0x60)
RED        = RGBColor(0xC0, 0x39, 0x2B)
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_DARK  = RGBColor(0x33, 0x33, 0x33)
GRAY_MID   = RGBColor(0x66, 0x66, 0x66)
GRAY_LIGHT = RGBColor(0xF4, 0xF6, 0xF9)
YELLOW_BG  = RGBColor(0xFF, 0xF9, 0xE6)
GREEN_BG   = RGBColor(0xE8, 0xF8, 0xED)
ORANGE_BG  = RGBColor(0xFF, 0xF0, 0xE0)


# ── 헬퍼 ──────────────────────────────────────────────────────
def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, l, t, w, h, fill, line=None, lw=1):
    sh = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    return sh


def tb(slide, text, l, t, w, h, size=14, bold=False,
       color=GRAY_DARK, align=PP_ALIGN.LEFT, wrap=True):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    box.word_wrap = wrap
    tf = box.text_frame; tf.word_wrap = wrap
    p = tf.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = text
    run.font.size = Pt(size); run.font.bold = bold
    run.font.color.rgb = color
    return box


def ml(slide, lines, l, t, w, h, size=13, color=GRAY_DARK,
       bold_idx=None, spacing=5):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    box.word_wrap = True
    tf = box.text_frame; tf.word_wrap = True
    bold_idx = bold_idx or []
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        run = p.add_run(); run.text = line
        run.font.size = Pt(size); run.font.color.rgb = color
        run.font.bold = (i in bold_idx)
    return box


def title_bar(slide, title, sub=None):
    rect(slide, 0, 0, 10, 1.3, BLUE_DARK)
    tb(slide, title, 0.35, 0.12, 9.3, 0.72,
       size=27, bold=True, color=WHITE)
    if sub:
        tb(slide, sub, 0.35, 0.82, 9.3, 0.4,
           size=13, color=BLUE_LIGHT)


def section_label(slide, text, l, t, w, color=BLUE_MID):
    rect(slide, l, t, w, 0.36, color)
    tb(slide, text, l+0.12, t+0.05, w-0.24, 0.28,
       size=12, bold=True, color=WHITE)


def callout(slide, text, l, t, w, h, bg=YELLOW_BG, border=ORANGE, size=13):
    rect(slide, l, t, w, h, bg, border, 2)
    tb(slide, text, l+0.15, t+0.1, w-0.3, h-0.2,
       size=size, color=GRAY_DARK, wrap=True)


def flow_box(slide, text, l, t, w=1.6, h=0.75, fill=BLUE_LIGHT, font=12):
    rect(slide, l, t, w, h, fill, BLUE_MID, 1.5)
    tb(slide, text, l+0.08, t+0.06, w-0.16, h-0.12,
       size=font, bold=True, color=BLUE_DARK, align=PP_ALIGN.CENTER)


def arrow(slide, l, t, size=18):
    tb(slide, "→", l, t, 0.4, 0.4, size=size,
       bold=True, color=BLUE_MID, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(10)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


# ─────────────────────────────────────────────────────────────
# SLIDE 1  표지
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, BLUE_DARK)
rect(s, 0, 3.35, 10, 0.07, ORANGE)

tb(s, "크레인 스케줄링 AI 자동화 시스템",
   0.5, 1.2, 9.0, 1.1,
   size=33, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

tb(s, "Multi-Agent Reinforcement Learning  ·  Inverse RL  ·  Bayesian Optimization",
   0.5, 2.4, 9.0, 0.55,
   size=15, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)

ml(s, [
    "사람의 암묵적 선호를 데이터로 학습하고,",
    "그것을 보상 함수로 변환해 크레인 AI를 자동으로 훈련하는 엔드-투-엔드 파이프라인",
], 1.0, 3.6, 8.0, 0.9,
   size=14, color=GRAY_LIGHT, spacing=4)

tb(s, "2026", 0.5, 6.7, 9.0, 0.45,
   size=12, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)


# ─────────────────────────────────────────────────────────────
# SLIDE 2  문제 정의
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "우리가 만든 것", "크레인 스케줄링, 왜 어려운가?")

section_label(s, "현실의 문제", 0.3, 1.45, 4.3)
ml(s, [
    "• 크레인 3대, 양중(호이스트) 24개 → 배정 순서 경우의 수 수백만",
    "• 현장 관리자가 경험에 의존해 수동 배정",
    "  → 비효율, 크레인 간 간섭 사고 위험",
    "• 현장 레이아웃이 바뀌면 처음부터 다시 고민",
], 0.3, 1.88, 4.3, 2.1, size=13)

section_label(s, "우리의 해결책", 5.2, 1.45, 4.5)
ml(s, [
    "• 사람이 게임으로 플레이한 데이터 수집",
    "• IRL로 '사람이 중요하게 여기는 것' 역추정",
    "• 베이지안 최적화로 보상 함수 자동 설계",
    "• MAPPO 강화학습으로 크레인 AI 훈련",
    "• 대시보드에서 원클릭 실행 및 시각화",
], 5.2, 1.88, 4.5, 2.1, size=13)

rect(s, 0.3, 4.15, 9.4, 0.06, ORANGE)

callout(s,
        "💡  현장 레이아웃(크레인·양중 위치)을 입력하면\n"
        "     AI가 자동으로 최적 작업 순서를 생성하고 시각화합니다.",
        0.3, 4.3, 9.4, 0.9, size=14)

ml(s, [
    "핵심 지표:  makespan(전체 작업 완료 시간) 최소화  ←  낮을수록 좋음",
], 0.3, 5.35, 9.4, 0.45, size=13, color=BLUE_MID, bold_idx=[0])


# ─────────────────────────────────────────────────────────────
# SLIDE 3  전체 워크플로우
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "전체 워크플로우", "4단계 파이프라인 — 각 단계가 다음 단계의 입력이 됨")

labels = ["① 사람 플레이\n데이터 수집", "② IRL\n선호 역추정",
          "③ Optuna\n보상 계수 탐색", "④ MAPPO\n강화학습 + 배포"]
colors = [BLUE_LIGHT, RGBColor(0xD5,0xF5,0xE3),
          ORANGE_BG,  RGBColor(0xF0,0xE6,0xFF)]
for i, (lbl, col) in enumerate(zip(labels, colors)):
    x = 0.3 + i * 2.4
    flow_box(s, lbl, x, 1.8, 2.1, 0.95, fill=col)
    if i < 3:
        arrow(s, x+2.13, 2.1, size=22)

# 각 단계 출력값
outputs = [
    "출력: 궤적 데이터\n(φ 피처 벡터 5차원)",
    "출력: 가중치 w\n(채점 기준 5개)",
    "출력: 보상 계수 7개\n(학습용 신호)",
    "출력: 크레인 AI\n(현장 배포 모델)",
]
for i, out in enumerate(outputs):
    x = 0.3 + i * 2.4
    rect(s, x, 2.82, 2.1, 0.7, GRAY_LIGHT, GRAY_MID, 0.5)
    tb(s, out, x+0.08, 2.88, 1.94, 0.58, size=10, color=GRAY_MID)

# 핵심 연결 설명
section_label(s, "각 단계의 연결 관계", 0.3, 3.7, 9.4)
ml(s, [
    "IRL  →  Optuna     :  IRL이 찾은 '채점 기준(w)'을 Optuna가 목표 함수로 사용",
    "Optuna  →  MAPPO   :  Optuna가 찾은 '보상 계수 7개'로 MAPPO를 학습",
    "MAPPO  →  현장     :  학습된 모델이 실제 현장 레이아웃에서 스케줄 생성",
], 0.3, 4.15, 9.4, 1.1, size=13, bold_idx=[0,1,2])

callout(s,
        "핵심:  IRL은 '뭐가 좋은지 기준'을 만들고 / Optuna는 '그 기준에서 최고점 내는 학습 방법'을 찾고 / MAPPO가 그 방법으로 실제 AI를 훈련",
        0.3, 5.45, 9.4, 0.8, size=12, bg=BLUE_LIGHT, border=BLUE_MID)


# ─────────────────────────────────────────────────────────────
# SLIDE 4  강화학습 기초 + PPO
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "MAPPO — 강화학습이란?", "AI가 스스로 학습하는 원리")

section_label(s, "강화학습 핵심 개념 (당근과 채찍)", 0.3, 1.45, 9.4)
ml(s, [
    "• 에이전트(AI)가 환경과 상호작용하며 보상을 최대화하는 정책을 스스로 학습",
    "• 좋은 행동 → 보상(+)  /  나쁜 행동 → 패널티(−)  →  좋은 행동을 더 자주 선택하도록 학습",
], 0.3, 1.88, 9.4, 0.8, size=13)

# 루프 그림
components = [("상태 관찰\n(크레인 위치,\n남은 양중)", 0.4),
              ("행동 선택\n(다음에 들\n양중 결정)", 2.9),
              ("환경 실행\n(크레인 이동,\n작업 완료)", 5.4),
              ("보상 수령\n(+완료, −간섭\n−유휴)", 7.9)]
for txt, x in components:
    rect(s, x, 2.85, 1.7, 1.0, BLUE_LIGHT, BLUE_MID, 1.5)
    tb(s, txt, x+0.08, 2.92, 1.54, 0.85, size=11,
       color=BLUE_DARK, align=PP_ALIGN.CENTER)
for x in [2.12, 4.62, 7.12]:
    arrow(s, x, 3.2, size=20)

tb(s, "↺  반복 (300 에피소드)", 3.5, 4.05, 3.0, 0.38,
   size=13, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)

section_label(s, "PPO — 왜 안정적인가?", 0.3, 4.6, 4.5)
ml(s, [
    "• 일반 RL: 정책이 한 번에 너무 크게 바뀌면 학습 불안정",
    "• PPO 해결책: 업데이트 보폭을 clip으로 제한",
    "",
    "  ratio = π_new / π_old  (새 정책 / 이전 정책)",
    "  L = min(ratio·A,  clip(ratio, 1-ε, 1+ε)·A)",
    "",
    "  → ratio가 1±ε 범위를 벗어나면 강제로 잘라냄",
    "  → 한 번에 조금씩만 바뀌므로 안정적 수렴",
], 0.3, 5.05, 4.5, 2.1, size=12)

section_label(s, "이 프로젝트에서 PPO 설정", 5.1, 4.6, 4.6)
ml(s, [
    "• clip_eps (ε) = 0.20   — 정책 변화 허용 범위",
    "• gamma (γ) = 0.92      — 미래 보상 할인율",
    "• update_epochs = 4     — 같은 데이터 4번 재활용",
    "• minibatch_size = 256  — 한 번에 256개 경험으로 학습",
    "• actor_lr  = 0.001",
    "• critic_lr = 0.002",
], 5.1, 5.05, 4.6, 2.1, size=12)


# ─────────────────────────────────────────────────────────────
# SLIDE 5  MAPPO 구조
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "MAPPO — 다중 에이전트 구조", "크레인 여러 대를 동시에 학습")

section_label(s, "왜 Multi-Agent인가?", 0.3, 1.45, 9.4)
ml(s, [
    "• 크레인이 3대 → 에이전트 3개가 동시에 행동",
    "• 각 크레인이 독립적으로 행동하면 충돌/간섭 → 전체 상태를 보는 '코치'가 필요",
], 0.3, 1.88, 9.4, 0.65, size=13)

# 구조 그림
for i, cid in enumerate(["크레인 C1", "크레인 C2", "크레인 C3"]):
    x = 0.4 + i * 2.1
    rect(s, x, 2.7, 1.8, 1.1, BLUE_LIGHT, BLUE_MID, 1.5)
    tb(s, f"{cid}\n(Actor)", x+0.08, 2.78, 1.64, 0.45,
       size=12, bold=True, color=BLUE_DARK, align=PP_ALIGN.CENTER)
    tb(s, "다음 양중 선택\n(확률 분포 출력)", x+0.08, 3.22, 1.64, 0.48,
       size=10, color=GRAY_MID, align=PP_ALIGN.CENTER)
    # 화살표 아래로
    tb(s, "↕", x+0.7, 3.85, 0.4, 0.4, size=16, bold=True,
       color=BLUE_MID, align=PP_ALIGN.CENTER)

rect(s, 0.3, 4.3, 5.9, 1.1, ORANGE_BG, ORANGE, 2)
tb(s, "중앙 Critic  (Centralized Critic)",
   0.4, 4.35, 5.7, 0.38, size=13, bold=True, color=ORANGE)
ml(s, [
    "• 모든 크레인의 전체 상태(글로벌 상태)를 입력으로 받음",
    "• 현재 상태의 가치 V(s)를 추정 → Actor 학습 신호 제공",
    "• 추론(배포) 시에는 Critic 불필요, Actor만 사용",
], 0.4, 4.73, 5.7, 0.65, size=12)

section_label(s, "파라미터 공유 & 신경망", 6.4, 2.65, 3.3)
ml(s, [
    "파라미터 공유:",
    "• 크레인 3대가 하나의 Actor 신경망 공유",
    "• 학습 데이터 3배 효과, 일관된 정책",
    "",
    "신경망 구조 (Actor / Critic):",
    "• 입력층 → Linear(128) → Tanh",
    "• Linear(128) → Tanh → 출력",
    "• hidden_dim = 128",
    "",
    "학습:",
    "• 에피소드 300회  ×  60 trial",
], 6.4, 3.08, 3.3, 3.35, size=12)

callout(s,
        "비유:  각 크레인 = 선수 (Actor, 자기 행동 결정)\n"
        "        중앙 Critic = 코치 (전체 경기를 보고 선수에게 피드백)",
        0.3, 5.55, 5.9, 0.78, size=13)


# ─────────────────────────────────────────────────────────────
# SLIDE 6  MAPPO 적용 상세
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "MAPPO — 학습 설계 상세", "상태·행동·보상 정의 및 학습 전략")

section_label(s, "상태(State) / 행동(Action) 정의", 0.3, 1.45, 6.0)
ml(s, [
    "상태:  크레인 위치, 가용 시간, 남은 양중 목록, 후보 K=5개 정보",
    "행동:  후보 5개 중 하나 선택  (불가능한 행동은 -1e9 마스킹으로 자동 제거)",
    "종료:  모든 양중 완료 OR 최대 스텝(220) 도달",
], 0.3, 1.88, 6.0, 0.9, size=13, bold_idx=[0,1,2])

section_label(s, "보상 함수 설계", 6.5, 1.45, 3.2)
reward_items = [
    ("r_single = +10",  "양중 1개 완료 시", GREEN),
    ("r_all    = +100", "전체 완료 시",     GREEN),
    ("r_same   = +3",   "같은 반경 연속",   GREEN),
    ("p_idle   = −0.5", "크레인 유휴",      RED),
    ("p_inter  = −3.0", "크레인 간섭",      RED),
    ("p_time   = −0.1", "시간 초과",        RED),
    ("p_move   = −0.02","이동 패널티",      RED),
]
for i, (val, desc, col) in enumerate(reward_items):
    y = 1.88 + i * 0.38
    tb(s, val, 6.5, y, 1.7, 0.33, size=11, bold=True, color=col)
    tb(s, desc, 8.25, y, 1.4, 0.33, size=11, color=GRAY_MID)

section_label(s, "커리큘럼 학습  (쉬운 것부터 단계적으로)", 0.3, 2.95, 6.0)
levels = [("L1\n2크레인 · 12양중", BLUE_LIGHT),
          ("L2\n3크레인 · 24양중", RGBColor(0xB3,0xD7,0xFF)),
          ("L3\n4크레인 · 36양중", BLUE_MID)]
for i, (lbl, col) in enumerate(levels):
    x = 0.4 + i * 1.95
    flow_box(s, lbl, x, 3.38, 1.7, 0.85, fill=col,
             font=12 if col != BLUE_MID else 11)
    if i < 2:
        arrow(s, x+1.73, 3.68, size=20)

tb(s, "이전 레벨의 학습 결과(체크포인트)를 다음 레벨 초기값으로 사용 → warm-start",
   0.4, 4.3, 5.7, 0.4, size=12, color=GRAY_MID)

section_label(s, "도메인 랜덤화  (현장 변화에 강인하게)", 0.3, 4.85, 6.0)
ml(s, [
    "• 매 에피소드 시작 시:  크레인·양중 위치를 기준점에서 ±5m 랜덤 이동",
    "• 항상 같은 레이아웃으로 학습 → 그 위치만 외움 (과적합)",
    "• ±5m 랜덤 변동으로 학습 → 위치가 조금 달라도 잘 대응 (일반화)",
], 0.3, 5.28, 6.0, 1.0, size=13)

callout(s,
        "검증:  Seen(학습환경) / Validation(미노출 검증) / Unseen(최종 실력 측정)\n"
        "        Unseen makespan이 낮을수록 실전에서 강한 모델",
        6.5, 4.85, 3.2, 1.05, size=12, bg=GREEN_BG, border=GREEN)


# ─────────────────────────────────────────────────────────────
# SLIDE 7  왜 IRL이 필요한가
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "왜 역강화학습(IRL)이 필요한가?", "보상 함수를 손으로 설계하면 생기는 문제")

section_label(s, "문제: 보상 가중치를 어떻게 정할까?", 0.3, 1.45, 9.4)
ml(s, [
    "채점 항목 5개:  completion(완료율)  /  makespan(작업속도)  /  softInterference(간섭)  /  jobBalance  /  timeBalance",
    "가중치 합계 = 100  →  예시:  완료율 25%, makespan 30%, 간섭 25%, 균형 10%+10%",
], 0.3, 1.88, 9.4, 0.75, size=13)

# 문제점 박스
problems = [
    ("❌  설계자 직관에 의존",
     "현장마다 중요도가 다름\n속도 중시 현장 vs 안전 중시 현장"),
    ("❌  정답을 알 수 없음",
     "어떤 가중치가 진짜\n'좋은 스케줄'인지 불명확"),
    ("❌  현장이 바뀌면 다시 설계",
     "크레인 대수, 양중 수가 달라지면\n처음부터 다시 튜닝 필요"),
]
for i, (title, desc) in enumerate(problems):
    x = 0.4 + i * 3.1
    rect(s, x, 2.78, 2.85, 1.35, RGBColor(0xFF,0xEB,0xEB), RED, 1.5)
    tb(s, title, x+0.12, 2.85, 2.6, 0.38, size=12, bold=True, color=RED)
    tb(s, desc, x+0.12, 3.25, 2.6, 0.78, size=12, color=GRAY_DARK)

rect(s, 0.3, 4.28, 9.4, 0.06, ORANGE)

section_label(s, "IRL의 해결책: 사람 행동에서 역추정", 0.3, 4.42, 9.4)
ml(s, [
    "사람이 게임을 플레이한 결과를 보면 '이 사람은 속도를 균형보다 중요하게 여겼구나'를 알 수 있음",
    "",
    "IRL:  전문가(사람)가 암묵적으로 최적화하던 보상 함수를 역으로 추정",
    "       → '사람이 실제로 중요하게 여기는 항목의 비중'을 데이터에서 자동 학습",
], 0.3, 4.85, 9.4, 1.1, size=13, bold_idx=[2,3])

callout(s,
        "비유:  셰프의 요리를 맛보고 '이 사람은 간보다 식감을 더 중요하게 여기는구나'를 역으로 추정\n"
        "        = 레시피(보상 함수)를 직접 보지 않고 결과물(행동)만 보고 역추정",
        0.3, 6.1, 9.4, 0.88, size=13)


# ─────────────────────────────────────────────────────────────
# SLIDE 8  Bradley-Terry IRL 이론
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Bradley-Terry IRL — 이론", "쌍별 비교로 선호 가중치 학습")

section_label(s, "Step 1  피처 추출  φ (파이)", 0.3, 1.45, 9.4)
ml(s, [
    "각 플레이 결과를 5차원 숫자 벡터로 변환  (scorer.py가 계산, 모두 0~1 정규화)",
    "",
    "사람 플레이 A  →  φ_A = [완료율=0.92,  makespan=0.83,  간섭=0.88,  job균형=0.55,  time균형=0.75]",
    "AI 기준선   B  →  φ_B = [완료율=0.92,  makespan=0.68,  간섭=0.92,  job균형=0.70,  time균형=0.60]",
], 0.3, 1.88, 9.4, 1.0, size=12, bold_idx=[2,3])

section_label(s, "Step 2  선호 쌍 생성", 0.3, 3.05, 4.5)
ml(s, [
    "x = φ_사람 − φ_AI",
    "  = [0.00,  +0.15,  −0.04,  −0.15,  +0.15]",
    "",
    "레이블 y = 1  (사람이 이겼다)",
    "",
    "• makespan +0.15 → 사람이 AI보다 빠름",
    "• jobBalance −0.15 → 사람이 AI보다 균형 나쁨",
    "",
    "플레이 10개 × AI기준선 5개 = 50쌍 생성",
], 0.3, 3.48, 4.5, 2.65, size=12)

section_label(s, "Step 3  Bradley-Terry 모델 학습", 5.0, 3.05, 4.7)
ml(s, [
    "목표:  P(A가 B보다 좋음) 최대화",
    "",
    "P = σ(w · x)  =  sigmoid(w · (φ_A − φ_B))",
    "",
    "w = [w_completion, w_makespan, w_inter, w_job, w_time]",
    "       ↑  이게 학습할 보상 가중치",
    "",
    "방법:  로지스틱 회귀 + 뉴턴법 800회 반복",
    "• gradient:  예측 오차 방향",
    "• Hessian:   곡률 보정 → 더 빠른 수렴",
    "",
    "마무리:  w 음수 → 0  /  합계 100 정규화",
], 5.0, 3.48, 4.7, 2.65, size=12)


# ─────────────────────────────────────────────────────────────
# SLIDE 9  IRL 결과 및 다음 단계 연결
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "IRL — 프로젝트 적용 및 결과", "사람 플레이에서 학습한 가중치")

section_label(s, "데이터 수집 흐름", 0.3, 1.45, 4.5)
steps_irl = [
    "① 웹 대시보드에서 사람이 크레인 게임 플레이",
    "② 플레이 결과를 human_plays/ 폴더에 저장",
    "③ scorer.py로 5개 카테고리 점수 계산",
    "④ 0~1 정규화 → φ 벡터",
    "⑤ AI 휴리스틱(nearest, random)과 쌍 비교",
    "⑥ Bradley-Terry 학습 → w 출력",
    "⑦ 부트스트랩 500회 → 95% 신뢰구간 계산",
]
ml(s, steps_irl, 0.3, 1.88, 4.5, 2.7, size=12)

section_label(s, "IRL 출력 결과 예시  (irl_prior.json)", 5.0, 1.45, 4.7)
weights = [
    ("completion",       "완료율",    20, "작업을 얼마나 다 했는가"),
    ("makespan",         "작업 속도", 35, "얼마나 빨리 끝냈는가"),
    ("softInterference", "간섭 최소", 25, "크레인끼리 얼마나 안 겹쳤나"),
    ("jobBalance",       "작업 균형", 11, "크레인별 작업 수 균등"),
    ("timeBalance",      "시간 균형",  9, "크레인별 작업 시간 균등"),
]
y0 = 1.92
for i, (key, kor, val, desc) in enumerate(weights):
    y = y0 + i * 0.5
    col = ORANGE if key == "makespan" else BLUE_MID
    tb(s, f"{kor}", 5.0, y, 1.3, 0.38, size=12, bold=(key=="makespan"), color=col)
    bar_w = val / 100.0 * 2.5
    rect(s, 6.35, y+0.06, bar_w, 0.26, col)
    tb(s, f"{val}%", 6.35+bar_w+0.08, y, 0.5, 0.36, size=12, bold=True, color=col)
    tb(s, desc, 7.3, y, 2.35, 0.36, size=10, color=GRAY_MID)

tb(s, "→  사람은 작업 속도(makespan)를 가장 중요하게 여김",
   5.0, 4.5, 4.7, 0.4, size=12, bold=True, color=ORANGE)

section_label(s, "IRL → Optuna 연결", 0.3, 4.75, 9.4)
callout(s,
        "IRL이 찾은 가중치 w = {makespan: 35, completion: 20, ...}\n"
        "→  Optuna에 전달: '이 기준으로 가장 높은 점수 내는 RL 보상 계수 7개를 찾아라'",
        0.3, 5.18, 9.4, 0.88, size=13, bg=ORANGE_BG, border=ORANGE)

ml(s, [
    "DEFAULT_WEIGHTS(수작업): completion=25, makespan=30, interference=25, jobBalance=10, timeBalance=10",
    "IRL 학습 결과:           completion=20, makespan=35, interference=25, jobBalance=11, timeBalance=9",
    "→  사람은 makespan을 수작업 기준보다 더 중요하게 여김이 데이터로 확인됨",
], 0.3, 6.18, 9.4, 0.88, size=12, bold_idx=[2])


# ─────────────────────────────────────────────────────────────
# SLIDE 10  Optuna 이론
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Optuna 베이지안 최적화 — 이론", "스마트한 보상 계수 탐색")

section_label(s, "IRL과 Optuna의 역할 구분 (가장 중요!)", 0.3, 1.45, 9.4)
ml(s, [
    "IRL  가중치 w  =  최종 결과를 채점하는 기준  (에피소드가 끝난 후 점수 계산용)",
    "Optuna 보상 계수  =  AI가 학습하는 도중 매 스텝마다 받는 즉각적 신호",
    "",
    "예)  'makespan이 중요하다'는 건 알지만  →  '작업 완료에 얼마를 보상하면 makespan이 줄어드나?'는 별개 문제",
], 0.3, 1.88, 9.4, 1.0, size=13, bold_idx=[0,1])

section_label(s, "랜덤 탐색 vs 베이지안 최적화 (TPE)", 0.3, 3.05, 5.5)
ml(s, [
    "랜덤 탐색:  매번 7개 파라미터를 완전히 무작위 선택",
    "              → 60번 시도해도 좋은 구간을 잘 못 찾음",
    "",
    "베이지안 (TPE):",
    "  trial  1~20:  넓게 탐색 (정보 수집)",
    "  trial 21~60:  이전 결과를 보고 좋은 구간 집중 탐색",
    "              → 같은 60번이어도 훨씬 효율적",
    "",
    "MedianPruner:  중간 점수가 나쁘면 trial 조기 종료",
    "              → 자원 낭비 방지",
], 0.3, 3.5, 5.5, 2.65, size=12)

section_label(s, "탐색 대상 보상 계수 7개", 6.1, 3.05, 3.6)
params = [
    ("r_single",     "+10",  "1~50",   "작업 1개 완료",  GREEN),
    ("r_all",        "+100", "10~500", "전체 완료",       GREEN),
    ("r_same",       "+3",   "0.1~20", "반경 연속 보너스",GREEN),
    ("p_idle",       "−0.5", "−5~0",  "유휴 패널티",     RED),
    ("p_inter_soft", "−3.0", "−10~0", "간섭 패널티",     RED),
    ("p_time",       "−0.1", "−1~0",  "시간 패널티",     RED),
    ("p_move",       "−0.02","−0.5~0","이동 패널티",     RED),
]
for i, (key, default, rng, desc, col) in enumerate(params):
    y = 3.5 + i * 0.38
    tb(s, key,     6.1,  y, 1.4, 0.34, size=11, bold=True, color=col)
    tb(s, default, 7.55, y, 0.6, 0.34, size=11, color=col)
    tb(s, rng,     8.2,  y, 0.9, 0.34, size=10, color=GRAY_MID)

callout(s,
        "목표:  IRL 가중치로 채점했을 때 totalScore가 가장 높은 보상 계수 조합 찾기",
        0.3, 5.88, 9.4, 0.65, size=13, bg=GREEN_BG, border=GREEN)


# ─────────────────────────────────────────────────────────────
# SLIDE 11  Optuna 적용
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Optuna — 프로젝트 적용", "60번 trial로 최적 보상 계수 자동 탐색")

section_label(s, "1번 trial 전체 흐름", 0.3, 1.45, 9.4)

steps_opt = [
    ("보상 계수\n7개 샘플링\n(TPE 제안)", 0.35),
    ("MAPPO\n학습\n(300 에피소드)", 2.35),
    ("현장\n실행\n(greedy 3회 평균)", 4.35),
    ("IRL 가중치로\n채점\ntotalScore", 6.35),
    ("Optuna에\n점수 보고\n→ 다음 개선", 8.35),
]
for txt, x in steps_opt:
    rect(s, x, 2.0, 1.75, 1.0, BLUE_LIGHT, BLUE_MID, 1.5)
    tb(s, txt, x+0.08, 2.08, 1.59, 0.84, size=11,
       color=BLUE_DARK, align=PP_ALIGN.CENTER)
    if x < 8.2:
        arrow(s, x+1.77, 2.35, size=18)

tb(s, "× 60회  +  warm-start (이전 best 체크포인트에서 시작)",
   1.5, 3.1, 7.0, 0.4, size=13, bold=True,
   color=ORANGE, align=PP_ALIGN.CENTER)

section_label(s, "Optuna 탐색 결과 예시", 0.3, 3.65, 4.5)
ml(s, [
    "trial_001:  r_single=12.3,  r_all=87   → 점수 72.3",
    "trial_008:  r_single=35.7,  r_all=210  → 점수 78.4  ↑",
    "trial_015:  r_single=38.2,  r_all=220  → 점수 81.2  ↑",
    "trial_029:  r_single=39.1,  r_all=215  → 점수 81.7  ★ best",
    "trial_043:  r_single=25.0,  r_all=180  → 점수 75.1",
    "",
    "→  TPE가 r_single=35~40, r_all=200~220 구간이",
    "    좋다는 걸 학습하고 집중 탐색",
], 0.3, 4.08, 4.5, 2.55, size=12)

section_label(s, "최종 산출물 (best.json)", 5.0, 3.65, 4.7)
ml(s, [
    "{",
    '  "bestTrial": 29,',
    '  "bestScore": 81.7,',
    '  "bestReward": {',
    '    "r_single": 39.1,',
    '    "r_all":   215.0,',
    '    "p_idle":   -1.8,',
    '    "p_inter":  -4.2,',
    "    ...  }",
    "}",
    "",
    "→  이 보상 계수로 최종 MAPPO 모델 학습",
    "→  현장 배포",
], 5.0, 4.08, 4.7, 2.55, size=11, color=RGBColor(0x1A,0x6B,0x3A))


# ─────────────────────────────────────────────────────────────
# SLIDE 12  검증 및 실제 결과
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "검증 구조 및 실제 실험 결과", "모델 신뢰성 확보 방법")

section_label(s, "3단계 평가 — 왜 나누는가?", 0.3, 1.45, 9.4)

evals = [
    ("Seen\n시드 101~200",
     "학습 중 반복 노출\n체크포인트 선택 기준 (30%)",
     "같은 문제 반복 → 외울 수 있음",
     BLUE_LIGHT),
    ("Validation\n시드 201~220",
     "학습 중 미노출\n체크포인트 선택 기준 (70%)",
     "과적합 방지 핵심 장치",
     GREEN_BG),
    ("Unseen\n시드 301~330",
     "학습/선택 전혀 미노출\n훈련 완료 후 딱 1번 실행",
     "★ 실전 실력 지표\n  낮을수록 좋음 (단위: 분)",
     ORANGE_BG),
]
for i, (title, desc, note, col) in enumerate(evals):
    x = 0.35 + i * 3.2
    rect(s, x, 2.0, 2.95, 1.55, col, BLUE_MID, 1.5)
    tb(s, title, x+0.1, 2.07, 2.75, 0.5,
       size=12, bold=True, color=BLUE_DARK, align=PP_ALIGN.CENTER)
    tb(s, desc, x+0.1, 2.6, 2.75, 0.55,
       size=11, color=GRAY_DARK, align=PP_ALIGN.CENTER)
    tb(s, note, x+0.1, 3.18, 2.75, 0.3,
       size=10, color=GRAY_MID, align=PP_ALIGN.CENTER)

tb(s, "checkpoint_score = 0.3 × seen_makespan + 0.7 × validation_makespan  (낮을수록 best 선택)",
   0.3, 3.72, 9.4, 0.38, size=12, bold=True, color=BLUE_MID, align=PP_ALIGN.CENTER)

section_label(s, "실제 모델 비교 (makespan 단위: 분, 낮을수록 좋음)", 0.3, 4.2, 9.4)

headers = ["모델명", "에피소드", "Best", "Validation", "Unseen", "판정"]
col_x = [0.3, 2.65, 3.9, 5.05, 6.35, 7.7]
col_w = [2.3, 1.2,  1.1, 1.2,  1.3,  2.0]
y = 4.62
for j, h in enumerate(headers):
    rect(s, col_x[j], y, col_w[j], 0.33, BLUE_DARK)
    tb(s, h, col_x[j]+0.05, y+0.04, col_w[j]-0.1, 0.26,
       size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

rows = [
    ("run_20260519_173831", "100",  "253.3", "317.2", "331.7", "✅ 균형"),
    ("run_20260519_172426", "100",  "254.6", "319.5", "342.4", "✅ 양호"),
    ("run_20260519_171823", "1000", "243.1", "324.3", "360.7", "⚠️ 과적합"),
    ("run_20260519_130749", "1",    "314.7", "288.3", "309.2", "★ Unseen 최고"),
]
for ri, row in enumerate(rows):
    y2 = 4.95 + ri * 0.35
    bg = GRAY_LIGHT if ri % 2 == 0 else WHITE
    for j, val in enumerate(row):
        rect(s, col_x[j], y2, col_w[j], 0.33, bg, BLUE_LIGHT, 0.5)
        c = RED if "과적합" in val else (ORANGE if "★" in val else GRAY_DARK)
        bold = "★" in val or "과적합" in val
        tb(s, val, col_x[j]+0.05, y2+0.04, col_w[j]-0.1, 0.25,
           size=10, bold=bold, color=c, align=PP_ALIGN.CENTER)

callout(s,
        "1000 에피소드 모델이 Best(243분)는 가장 낮지만 Unseen(360분)은 가장 높음\n"
        "→  많이 학습해도 과적합 가능  /  Unseen이 실전 신뢰도의 진짜 지표",
        0.3, 6.5, 9.4, 0.82, size=12)


# ─────────────────────────────────────────────────────────────
# SLIDE 13  시연
# ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, BLUE_DARK)
rect(s, 0, 3.2, 10, 0.08, ORANGE)

tb(s, "LIVE DEMO",
   0.5, 1.1, 9.0, 1.3,
   size=54, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

tb(s, "크레인 스케줄링 AI 대시보드",
   0.5, 2.55, 9.0, 0.55,
   size=20, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)

ml(s, [
    "① 현장 레이아웃 입력 (크레인·양중 위치 배치)",
    "② AI 학습 실행 → 학습 곡선 실시간 확인",
    "③ 최적 스케줄 생성 및 시각화",
    "④ 사람 플레이 vs AI 성능 비교",
    "⑤ IRL → Optuna 파이프라인 시연",
], 2.8, 3.45, 4.4, 2.1,
   size=16, color=GRAY_LIGHT, spacing=6)

tb(s, "Q  &  A",
   0.5, 6.55, 9.0, 0.55,
   size=18, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)


# ── 저장
out = r"C:\Users\D_H_Kim\Desktop\crane_rl_dashboard-main\발표자료_크레인RL_v2.pptx"
prs.save(out)
print(f"저장 완료: {out}")
