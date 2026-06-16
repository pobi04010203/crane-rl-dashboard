"""크레인 RL 발표 PPT v3 — 목차, 수정된 스토리, 다이어그램 강화."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from lxml import etree

# ── 색상 ─────────────────────────────────────────────────────
NAVY       = RGBColor(0x1A, 0x37, 0x6C)
BLUE       = RGBColor(0x23, 0x5A, 0xB5)
BLUE_L     = RGBColor(0xD6, 0xE4, 0xF7)
ORANGE     = RGBColor(0xE8, 0x7D, 0x1E)
ORANGE_L   = RGBColor(0xFF, 0xF0, 0xDD)
GREEN      = RGBColor(0x1E, 0x8B, 0x4C)
GREEN_L    = RGBColor(0xE2, 0xF5, 0xEB)
PURPLE     = RGBColor(0x6C, 0x3A, 0xA0)
PURPLE_L   = RGBColor(0xEF, 0xE6, 0xFA)
RED        = RGBColor(0xC0, 0x39, 0x2B)
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
GRAY1      = RGBColor(0x33, 0x33, 0x33)
GRAY2      = RGBColor(0x66, 0x66, 0x66)
GRAY3      = RGBColor(0xF4, 0xF6, 0xF9)
YELLOW_L   = RGBColor(0xFF, 0xFB, 0xE6)


# ── 기본 헬퍼 ─────────────────────────────────────────────────
def bg(slide, color):
    f = slide.background.fill; f.solid(); f.fore_color.rgb = color


def R(slide, l, t, w, h, fill, line=None, lw=1.0, radius=0):
    """사각형 (radius>0이면 둥근 모서리)."""
    if radius:
        sh = slide.shapes.add_shape(5, Inches(l), Inches(t), Inches(w), Inches(h))
        adj = slide.shapes.add_shape(5, Inches(l), Inches(t), Inches(w), Inches(h))
        slide.shapes._spTree.remove(adj._element)
        # 둥근 사각형은 shape_type 5(rounded rectangle) 대신 일반 rect 사용
    sh = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    return sh


def Rr(slide, l, t, w, h, fill, line=None, lw=1.0):
    """둥근 모서리 사각형."""
    sh = slide.shapes.add_shape(5, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    return sh


def Oval(slide, l, t, w, h, fill, line=None, lw=1.0):
    sh = slide.shapes.add_shape(9, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = Pt(lw)
    else:
        sh.line.fill.background()
    return sh


def T(slide, text, l, t, w, h, size=13, bold=False,
      color=GRAY1, align=PP_ALIGN.LEFT, wrap=True):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    box.word_wrap = wrap
    tf = box.text_frame; tf.word_wrap = wrap
    p = tf.paragraphs[0]; p.alignment = align
    run = p.add_run(); run.text = text
    run.font.size = Pt(size); run.font.bold = bold
    run.font.color.rgb = color
    return box


def ML(slide, lines, l, t, w, h, size=13, color=GRAY1,
       bolds=None, sp=5):
    box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    box.word_wrap = True
    tf = box.text_frame; tf.word_wrap = True
    bolds = bolds or []
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(sp)
        run = p.add_run(); run.text = line
        run.font.size = Pt(size); run.font.color.rgb = color
        run.font.bold = (i in bolds)
    return box


def title_bar(slide, title, sub=None):
    R(slide, 0, 0, 10, 1.28, NAVY)
    R(slide, 0, 1.28, 10, 0.06, ORANGE)
    T(slide, title, 0.35, 0.1, 9.3, 0.75,
      size=26, bold=True, color=WHITE)
    if sub:
        T(slide, sub, 0.35, 0.82, 9.3, 0.42, size=12, color=BLUE_L)


def section_tag(slide, text, l, t, w=2.5, color=BLUE):
    Rr(slide, l, t, w, 0.34, color)
    T(slide, text, l+0.12, t+0.05, w-0.24, 0.26,
      size=11, bold=True, color=WHITE)


def callout_box(slide, text, l, t, w, h, bg_c=YELLOW_L, border=ORANGE, size=12):
    R(slide, l, t, w, h, bg_c, border, 2.0)
    T(slide, text, l+0.15, t+0.1, w-0.3, h-0.2,
      size=size, color=GRAY1, wrap=True)


def icon_box(slide, icon, label, l, t, w=1.6, h=1.3,
             fill=BLUE_L, border=BLUE, icon_size=26, label_size=11):
    Rr(slide, l, t, w, h, fill, border, 1.5)
    T(slide, icon,  l+0.05, t+0.1,  w-0.1, 0.55,
      size=icon_size, align=PP_ALIGN.CENTER, color=GRAY1)
    T(slide, label, l+0.05, t+0.65, w-0.1, 0.55,
      size=label_size, bold=True, align=PP_ALIGN.CENTER, color=GRAY1)


def arrow_h(slide, l, t, length=0.5):
    """수평 화살표 (텍스트)."""
    T(slide, "→", l, t, length, 0.45,
      size=20, bold=True, color=BLUE, align=PP_ALIGN.CENTER)


def arrow_v(slide, l, t):
    T(slide, "↓", l, t, 0.5, 0.45,
      size=20, bold=True, color=BLUE, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(10)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


# ══════════════════════════════════════════════════════════════
# SLIDE 1  표지
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, NAVY)
R(s, 0, 3.0, 10, 0.07, ORANGE)
R(s, 0, 6.8, 10, 0.7, RGBColor(0x11, 0x24, 0x4A))

T(s, "🏗  크레인 스케줄링 AI 자동화 시스템",
  0.5, 1.1, 9.0, 1.1,
  size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
T(s, "Multi-Agent RL  ·  Inverse RL  ·  Bayesian Optimization",
  0.5, 2.3, 9.0, 0.55,
  size=15, color=BLUE_L, align=PP_ALIGN.CENTER)
ML(s, [
    "수동 보상 함수 설계의 한계를 극복하고",
    "사람의 암묵적 선호를 학습해 현장 맞춤형 크레인 AI를 자동 생성",
], 1.2, 3.2, 7.6, 0.9, size=14, color=RGBColor(0xCC,0xDD,0xFF), sp=4)
T(s, "2026", 0.5, 7.0, 9.0, 0.42, size=12, color=BLUE_L, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SLIDE 2  목차
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "목차", "Table of Contents")

items = [
    ("01", "문제 정의",          "수동 보상 함수 설계의 한계",        BLUE,   1.5),
    ("02", "해결 전략 개요",     "Heuristics · Optuna · IRL 상호보완", ORANGE, 2.5),
    ("03", "MAPPO",              "다중 에이전트 강화학습",             GREEN,  3.5),
    ("04", "Optuna",             "베이지안 보상 계수 자동 탐색",       PURPLE, 4.5),
    ("05", "IRL (Bradley-Terry)","사람 선호 역추정",                   BLUE,   5.5),
    ("06", "검증 및 시연",       "Seen / Validation / Unseen + Demo",  ORANGE, 6.5),
]
for num, title, desc, color, y in items:
    Rr(s, 0.4, y-0.88, 0.6, 0.6, color)
    T(s, num, 0.4, y-0.88, 0.6, 0.6,
      size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    T(s, title, 1.15, y-0.82, 2.8, 0.42,
      size=15, bold=True, color=NAVY)
    T(s, desc,  4.05, y-0.82, 5.5, 0.42,
      size=13, color=GRAY2)
    R(s, 1.1, y-0.32, 8.5, 0.02, RGBColor(0xE0,0xE8,0xF5))


# ══════════════════════════════════════════════════════════════
# SLIDE 3  문제 정의
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "01  문제 정의", "수동 보상 함수 설계의 한계")

# 상황 설명
section_tag(s, "현장 상황", 0.3, 1.45)
ML(s, [
    "• 크레인 3대,  양중(호이스트) 24개  →  배정 순서 경우의 수: 수백만 가지",
    "• 현장 관리자가 경험과 직관으로 수동 배정  →  비효율 · 크레인 간 간섭 사고 위험",
], 0.3, 1.86, 9.4, 0.7, size=13)

# 수동 설계 문제 시각화
section_tag(s, "보상 함수를 손으로 만들면?", 0.3, 2.72, 3.5)

# 보상 함수 박스
R(s, 0.3, 3.12, 3.5, 1.55, GRAY3, GRAY2, 1)
T(s, "보상 함수 (수동 설계)", 0.45, 3.18, 3.2, 0.35,
  size=11, bold=True, color=NAVY)
ML(s, [
    "completion  ×  25",
    "makespan    ×  30",
    "interference ×  25",
    "jobBalance  ×  10",
    "timeBalance  ×  10",
], 0.45, 3.55, 3.1, 1.05, size=12, color=GRAY2)

arrow_h(s, 3.85, 3.65, 0.6)

# 문제점 3개
problems = [
    ("❓", "왜 30%?",      "makespan이 30%인 근거가\n없음. 직관에 의존"),
    ("🔁", "현장마다 달라", "크레인 수, 양중 수 바뀌면\n처음부터 다시 튜닝"),
    ("⚠️", "최적 보장 없음","이 숫자가 진짜 최적인지\n검증 방법이 없음"),
]
for i, (icon, title, desc) in enumerate(problems):
    x = 4.6 + i * 1.8
    Rr(s, x, 3.12, 1.65, 1.55, RGBColor(0xFF,0xEB,0xEB), RED, 1.5)
    T(s, icon,  x+0.1, 3.18, 1.45, 0.42,
      size=18, align=PP_ALIGN.CENTER, color=GRAY1)
    T(s, title, x+0.1, 3.6,  1.45, 0.3,
      size=11, bold=True, color=RED, align=PP_ALIGN.CENTER)
    T(s, desc,  x+0.1, 3.93, 1.45, 0.65,
      size=10, color=GRAY2, align=PP_ALIGN.CENTER)

# 결론
R(s, 0.3, 4.88, 9.4, 0.06, ORANGE)
callout_box(s,
    "💡  보상 함수 계수를 손으로 정하는 것이 너무 힘들었다\n"
    "     →  자동으로 찾아주는 방법이 필요  +  '사람이 실제로 뭘 원하는지' 알아야 함",
    0.3, 5.05, 9.4, 0.88, size=13)

# 핵심 지표
Rr(s, 0.3, 6.1, 9.4, 0.72, BLUE_L, BLUE, 1)
T(s, "핵심 최적화 목표:  makespan(전체 작업 완료 시간) 최소화  ←  낮을수록 좋음",
  0.5, 6.25, 9.0, 0.4, size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SLIDE 4  해결 전략 — 세 가지 상호보완
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "02  해결 전략 개요", "세 가지 접근법은 순서가 아닌 상호보완 관계")

section_tag(s, "보상 함수 문제를 어떻게 해결했나?", 0.3, 1.45, 4.5)

# 세 접근법 박스
boxes = [
    ("🎯", "Heuristics\n(휴리스틱)", "최근접 배정 등\n간단한 규칙 기반 정책",
     "비교 기준선(baseline)\n제공 + IRL 학습 데이터",
     GREEN_L, GREEN),
    ("🔍", "Optuna\n(베이지안 최적화)", "보상 계수 7개를\n자동으로 탐색",
     "수동 튜닝을 자동화\nRL 학습 신호 최적화",
     ORANGE_L, ORANGE),
    ("🧠", "IRL\n(역강화학습)", "사람 플레이 데이터로\n선호 가중치 역추정",
     "채점 기준 자동 학습\nOptuna 목표 함수 제공",
     PURPLE_L, PURPLE),
]
for i, (icon, name, what, role, bg_c, border) in enumerate(boxes):
    x = 0.35 + i * 3.2
    Rr(s, x, 1.88, 2.95, 2.55, bg_c, border, 2)
    T(s, icon, x+0.1, 1.95, 2.75, 0.55,
      size=28, align=PP_ALIGN.CENTER, color=GRAY1)
    T(s, name, x+0.1, 2.52, 2.75, 0.5,
      size=13, bold=True, color=GRAY1, align=PP_ALIGN.CENTER)
    R(s, x+0.1, 3.05, 2.75, 0.02, RGBColor(0xCC,0xCC,0xCC))
    T(s, what, x+0.1, 3.1, 2.75, 0.55,
      size=11, color=GRAY2, align=PP_ALIGN.CENTER)
    T(s, role, x+0.1, 3.72, 2.75, 0.55,
      size=11, bold=True, color=border, align=PP_ALIGN.CENTER)

# 상호보완 화살표
T(s, "↔", 3.27, 2.88, 0.45, 0.5,
  size=22, bold=True, color=GRAY2, align=PP_ALIGN.CENTER)
T(s, "↔", 6.47, 2.88, 0.45, 0.5,
  size=22, bold=True, color=GRAY2, align=PP_ALIGN.CENTER)

# 상호보완 설명
section_tag(s, "세 가지가 함께 작동하는 방식", 0.3, 4.62, 4.5)
ML(s, [
    "Heuristics  →  IRL :  AI 기준선 궤적을 제공 → 사람 플레이와 비교해 선호 가중치 학습",
    "IRL  →  Optuna     :  학습된 가중치를 채점 기준으로 사용 → Optuna의 목표 함수",
    "Optuna  →  MAPPO   :  최적 보상 계수로 MAPPO 학습 → 최종 AI 생성",
], 0.3, 5.05, 9.4, 0.95, size=13, bolds=[0,1,2])

callout_box(s,
    "핵심:  IRL이 '무엇이 좋은 결과인가(채점 기준)'를 정하고\n"
    "        Optuna가 '그 기준에서 최고점 내는 RL 보상 설계'를 자동으로 찾는다",
    0.3, 6.12, 9.4, 0.88, size=13, bg_c=BLUE_L, border=BLUE)


# ══════════════════════════════════════════════════════════════
# SLIDE 5  MAPPO 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "03  MAPPO — 강화학습 구조", "Multi-Agent Proximal Policy Optimization")

# 강화학습 기본 루프 (다이어그램)
section_tag(s, "강화학습 기본 원리", 0.3, 1.45, 3.5)

loop_items = [
    ("👁\n상태 관찰", BLUE_L, BLUE),
    ("🤔\n행동 선택", GREEN_L, GREEN),
    ("⚙️\n환경 실행", ORANGE_L, ORANGE),
    ("🎁\n보상 수령", PURPLE_L, PURPLE),
]
for i, (txt, fill, border) in enumerate(loop_items):
    x = 0.35 + i * 1.65
    Rr(s, x, 1.88, 1.45, 0.95, fill, border, 1.5)
    T(s, txt, x+0.05, 1.93, 1.35, 0.83,
      size=13, align=PP_ALIGN.CENTER, color=GRAY1)
    if i < 3:
        arrow_h(s, x+1.47, 2.2, 0.2)

T(s, "↺  300 에피소드 반복",
  0.4, 2.92, 4.5, 0.38,
  size=12, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)

# PPO 핵심
section_tag(s, "PPO — 안정적 학습", 0.3, 3.45, 3.5)
ML(s, [
    "문제:  일반 RL은 정책이 한 번에 크게 바뀌어 학습 불안정",
    "",
    "해결:  업데이트 보폭을 clip으로 제한",
    "       ratio = π_new / π_old",
    "       L = min(ratio·A,  clip(ratio, 0.8~1.2)·A)",
    "",
    "→  정책이 조금씩만 바뀌어 안정적 수렴",
], 0.3, 3.88, 4.3, 2.2, size=12)

# MAPPO 구조 다이어그램
section_tag(s, "MAPPO 구조  (크레인 = 에이전트)", 4.9, 1.45, 4.8)

# 크레인 에이전트들
for i, cid in enumerate(["C1", "C2", "C3"]):
    x = 5.05 + i * 1.6
    Rr(s, x, 1.88, 1.35, 1.3, BLUE_L, BLUE, 1.5)
    T(s, f"🏗",   x+0.1, 1.93, 1.15, 0.42,
      size=22, align=PP_ALIGN.CENTER)
    T(s, f"크레인 {cid}\n(Actor)",
      x+0.1, 2.38, 1.15, 0.68,
      size=11, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# 화살표들 (Actor → Critic)
for i in range(3):
    x = 5.73 + i * 1.6
    arrow_v(s, x, 3.25)

# 중앙 Critic
Rr(s, 5.05, 3.7, 4.55, 1.0, ORANGE_L, ORANGE, 2)
T(s, "🧑‍💼  중앙 Critic  (Centralized Critic)",
  5.15, 3.77, 4.35, 0.4, size=13, bold=True, color=ORANGE)
T(s, "모든 크레인의 전체 상태를 입력 → 가치 V(s) 추정 → Actor에게 학습 신호 제공",
  5.15, 4.18, 4.35, 0.44, size=11, color=GRAY2)

# 파라미터 공유
callout_box(s,
    "비유:  크레인 = 선수(Actor, 자기 행동 결정)  /  Critic = 코치(전체 경기 보고 피드백)\n"
    "파라미터 공유:  크레인 3대가 하나의 Actor 신경망 공유 → 학습 데이터 3배 효과",
    4.9, 4.85, 4.8, 0.88, size=12, bg_c=GREEN_L, border=GREEN)


# ══════════════════════════════════════════════════════════════
# SLIDE 6  MAPPO 적용
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "03  MAPPO — 프로젝트 적용", "학습 설계 상세")

# 좌측: 상태/행동/보상
section_tag(s, "상태 · 행동 · 보상 정의", 0.3, 1.45, 4.5)

items_sad = [
    ("👁 상태",  BLUE_L, BLUE,
     "크레인 위치·가용시간\n남은 양중 목록\n후보 K=5개 정보"),
    ("🎯 행동",  GREEN_L, GREEN,
     "후보 5개 중 하나 선택\n불가 행동은 자동 마스킹"),
    ("🎁 보상",  ORANGE_L, ORANGE,
     "+작업완료 +전체완료\n−유휴 −간섭 −이동"),
]
for i, (name, fill, border, desc) in enumerate(items_sad):
    y = 1.88 + i * 1.05
    Rr(s, 0.3, y, 1.1, 0.9, fill, border, 1.5)
    T(s, name, 0.35, y+0.1, 1.0, 0.7,
      size=12, bold=True, color=GRAY1, align=PP_ALIGN.CENTER)
    T(s, desc, 1.5, y+0.08, 3.1, 0.75,
      size=12, color=GRAY2)

# 보상 계수 표
section_tag(s, "보상 계수 (config.yaml 기본값)", 0.3, 4.2, 4.5)
reward_rows = [
    ("r_single",     "+10.0",  "작업 1개 완료",   GREEN),
    ("r_all",        "+100.0", "전체 완료",         GREEN),
    ("r_same",       "+3.0",   "같은 반경 연속",   GREEN),
    ("p_idle",       "−0.5",   "크레인 유휴",       RED),
    ("p_inter_soft", "−3.0",   "크레인 간섭",       RED),
    ("p_time",       "−0.1",   "시간 초과",         RED),
    ("p_move",       "−0.02",  "이동 패널티",       RED),
]
for i, (key, val, desc, color) in enumerate(reward_rows):
    y = 4.62 + i * 0.34
    bg_c = GRAY3 if i % 2 == 0 else WHITE
    R(s, 0.3, y, 4.5, 0.32, bg_c, RGBColor(0xCC,0xDD,0xFF), 0.5)
    T(s, key, 0.38, y+0.04, 1.7, 0.25, size=11, bold=True, color=color)
    T(s, val, 2.1,  y+0.04, 0.8, 0.25, size=11, bold=True, color=color)
    T(s, desc, 2.95, y+0.04, 1.7, 0.25, size=11, color=GRAY2)

# 우측: 커리큘럼 + 도메인 랜덤화
section_tag(s, "커리큘럼 학습", 5.1, 1.45, 4.6)
levels = [
    ("L1", "2크레인 · 12양중", BLUE_L,  BLUE),
    ("L2", "3크레인 · 24양중", GREEN_L, GREEN),
    ("L3", "4크레인 · 36양중", PURPLE_L,PURPLE),
]
for i, (lv, desc, fill, border) in enumerate(levels):
    x = 5.2 + i * 1.58
    Rr(s, x, 1.88, 1.4, 0.88, fill, border, 1.5)
    T(s, lv,   x+0.1, 1.93, 1.2, 0.38,
      size=16, bold=True, color=border, align=PP_ALIGN.CENTER)
    T(s, desc, x+0.1, 2.35, 1.2, 0.35,
      size=10, color=GRAY2, align=PP_ALIGN.CENTER)
    if i < 2:
        arrow_h(s, x+1.42, 2.22, 0.2)

T(s, "이전 레벨 체크포인트 → 다음 레벨 초기값 (warm-start)",
  5.1, 2.85, 4.6, 0.38, size=11, color=GRAY2)

section_tag(s, "도메인 랜덤화 (±5m Jitter)", 5.1, 3.38, 4.6)
ML(s, [
    "매 에피소드 시작 시 크레인·양중 위치를",
    "기준점에서 ±5m 랜덤 이동",
    "",
    "❌  고정 위치:  그 위치만 외움 (과적합)",
    "✅  랜덤 변동:  위치 변화에 강인 (일반화)",
], 5.1, 3.8, 4.6, 1.4, size=12)

section_tag(s, "검증 분리", 5.1, 5.35, 4.6)
val_items = [("Seen 101~200", "학습 환경", BLUE_L, BLUE),
             ("Val 201~220",  "과적합 방지", GREEN_L, GREEN),
             ("Unseen 301~330","실전 측정 ★", ORANGE_L, ORANGE)]
for i, (label, desc, fill, border) in enumerate(val_items):
    x = 5.15 + i * 1.55
    Rr(s, x, 5.75, 1.42, 0.88, fill, border, 1.5)
    T(s, label, x+0.06, 5.82, 1.3, 0.35,
      size=10, bold=True, color=border, align=PP_ALIGN.CENTER)
    T(s, desc,  x+0.06, 6.18, 1.3, 0.3,
      size=10, color=GRAY2, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# SLIDE 7  Optuna 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "04  Optuna — 베이지안 최적화", "보상 계수를 자동으로 탐색")

section_tag(s, "왜 보상 계수 탐색이 어려운가?", 0.3, 1.45, 5.0)
ML(s, [
    "탐색 공간:  7개 파라미터  ×  각각 연속 범위  →  무한한 조합",
    "한 번 평가 비용:  MAPPO 300 에피소드 학습  (약 수 분)",
    "→  손으로 하나씩 시도 불가  /  랜덤 탐색은 비효율",
], 0.3, 1.88, 9.4, 0.75, size=13, bolds=[2])

# 랜덤 vs 베이지안 시각화
section_tag(s, "랜덤 탐색 vs 베이지안 최적화 비교", 0.3, 2.78, 5.5)

# 랜덤 탐색 시각화
R(s, 0.3, 3.18, 4.2, 2.2, GRAY3, GRAY2, 1)
T(s, "❌  랜덤 탐색", 0.45, 3.22, 3.9, 0.35,
  size=12, bold=True, color=RED)
import random as rnd
rnd.seed(42)
for _ in range(18):
    x = 0.45 + rnd.random() * 3.85
    y = 3.62 + rnd.random() * 1.55
    Oval(s, x, y, 0.18, 0.18, RGBColor(0xAA,0xBB,0xCC), None)
T(s, "고르게 분산 → 좋은 구간을 못 찾음",
  0.35, 5.48, 4.1, 0.35, size=11, color=GRAY2)

# 베이지안 시각화
R(s, 4.8, 3.18, 4.9, 2.2, GRAY3, GRAY2, 1)
T(s, "✅  베이지안 (TPE)", 4.95, 3.22, 4.6, 0.35,
  size=12, bold=True, color=GREEN)
# 좋은 구간 표시
Rr(s, 6.2, 3.62, 1.5, 1.55, RGBColor(0xE2,0xF5,0xEB), GREEN, 1.5)
T(s, "좋은 구간\n집중 탐색", 6.25, 3.9, 1.4, 0.8,
  size=10, bold=True, color=GREEN, align=PP_ALIGN.CENTER)
# 초기 랜덤 점들
for x_, y_ in [(5.0,3.7),(5.3,4.1),(5.7,3.9),(8.9,3.75),(9.1,4.5),(9.3,3.65)]:
    Oval(s, x_, y_, 0.18, 0.18, RGBColor(0xAA,0xBB,0xCC), None)
# 집중 탐색 점들
for x_, y_ in [(6.3,3.72),(6.5,3.85),(6.8,3.95),(7.0,3.78),(6.4,4.1),(6.9,4.2)]:
    Oval(s, x_, y_, 0.18, 0.18, GREEN, None)
T(s, "이전 결과 기반 → 좋은 구간 집중",
  4.85, 5.48, 4.8, 0.35, size=11, color=GRAY2)

# 이 프로젝트 설정
section_tag(s, "이 프로젝트 설정", 0.3, 5.95, 3.5)
ML(s, [
    "• TPESampler:  trial 1~20 랜덤, 21~60 스마트 탐색",
    "• n_trials = 60  /  episodes/trial = 300",
    "• MedianPruner:  중간 점수 나쁘면 조기 종료",
    "• warm-start:  이전 best 모델에서 시작",
], 0.3, 6.38, 4.5, 0.95, size=12)


# ══════════════════════════════════════════════════════════════
# SLIDE 8  Optuna 적용
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "04  Optuna — 프로젝트 적용", "1번 trial 흐름 + 결과")

section_tag(s, "1번 trial 전체 흐름", 0.3, 1.45, 9.4)

trial_steps = [
    ("🎲", "보상 계수\n7개 샘플링\n(TPE 제안)", ORANGE_L, ORANGE),
    ("🏋", "MAPPO\n학습\n300 에피소드", BLUE_L, BLUE),
    ("🏗", "현장\n실행\n3회 평균", GREEN_L, GREEN),
    ("📊", "IRL 기준\n채점\ntotalScore", PURPLE_L, PURPLE),
    ("📝", "결과 보고\n다음 trial\n개선", ORANGE_L, ORANGE),
]
for i, (icon, label, fill, border) in enumerate(trial_steps):
    x = 0.35 + i * 1.9
    Rr(s, x, 1.88, 1.65, 1.2, fill, border, 1.5)
    T(s, icon,  x+0.1, 1.94, 1.45, 0.45,
      size=22, align=PP_ALIGN.CENTER)
    T(s, label, x+0.1, 2.42, 1.45, 0.58,
      size=11, bold=True, color=GRAY1, align=PP_ALIGN.CENTER)
    if i < 4:
        arrow_h(s, x+1.67, 2.35, 0.26)

T(s, "× 60회 반복  +  warm-start (이전 best → 다음 trial 초기값)",
  1.5, 3.17, 7.0, 0.38,
  size=13, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)

# 점수 변화 시각화
section_tag(s, "Optuna 탐색 과정 시각화 (예시)", 0.3, 3.68, 4.5)

# 막대 그래프 흉내
R(s, 0.3, 4.08, 4.5, 2.0, GRAY3, GRAY2, 0.5)
trial_scores = [72, 68, 75, 71, 78, 74, 81, 76, 81, 77]
bar_w = 0.35
for i, score in enumerate(trial_scores):
    bar_h = score / 100 * 1.7
    x = 0.42 + i * 0.41
    y_bot = 5.88
    col = GREEN if score >= 80 else (ORANGE if score >= 75 else BLUE)
    R(s, x, y_bot - bar_h, bar_w, bar_h, col, None)
    T(s, str(score), x, y_bot - bar_h - 0.28, bar_w, 0.26,
      size=9, color=GRAY2, align=PP_ALIGN.CENTER)

# X축 레이블
T(s, "trial →", 0.35, 6.0, 4.2, 0.3, size=10, color=GRAY2)
T(s, "score ↑", 0.3, 4.1, 0.6, 0.4, size=10, color=GRAY2)
T(s, "★ 최고점: trial 7 → 점수 81.7",
  0.35, 6.35, 4.3, 0.35, size=11, bold=True, color=GREEN)

# 결과 JSON
section_tag(s, "최종 산출물  best.json", 5.0, 3.68, 4.7)
ML(s, [
    '{',
    '  "bestTrial":  7,',
    '  "bestScore":  81.7,',
    '  "bestReward": {',
    '    "r_single":  39.1,',
    '    "r_all":    215.0,',
    '    "p_idle":    -1.8,',
    '    "p_inter":   -4.2,',
    '    ... }',
    '}',
    '',
    '→  이 계수로 최종 MAPPO 학습 → 배포',
], 5.0, 4.1, 4.7, 2.3, size=11, color=RGBColor(0x1A,0x6B,0x3A))


# ══════════════════════════════════════════════════════════════
# SLIDE 9  IRL 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "05  IRL — Bradley-Terry 역강화학습", "사람 선호를 데이터에서 역추정")

section_tag(s, "역강화학습이란?", 0.3, 1.45, 9.4)

# RL vs IRL 비교
Rr(s, 0.3, 1.88, 4.3, 1.1, BLUE_L, BLUE, 1.5)
T(s, "일반 강화학습 (RL)", 0.45, 1.93, 4.0, 0.35,
  size=12, bold=True, color=NAVY)
T(s, "보상 함수 주어짐  →  정책 학습",
  0.45, 2.32, 4.0, 0.55, size=12, color=GRAY2)

Rr(s, 5.3, 1.88, 4.4, 1.1, PURPLE_L, PURPLE, 1.5)
T(s, "역강화학습 (IRL)", 5.45, 1.93, 4.1, 0.35,
  size=12, bold=True, color=PURPLE)
T(s, "전문가 행동 주어짐  →  보상 함수 역추정",
  5.45, 2.32, 4.1, 0.55, size=12, color=GRAY2)

callout_box(s,
    "비유:  셰프의 요리를 보고 '이 사람은 간보다 식감을 중요하게 여기는구나'를 역추정\n"
    "  =  사람의 크레인 플레이를 보고 'makespan을 균형보다 중요하게 여긴다'를 학습",
    0.3, 3.1, 9.4, 0.82, size=13)

# 3단계 과정
section_tag(s, "Bradley-Terry 학습 3단계", 0.3, 4.08, 9.4)

steps_irl = [
    ("Step 1\n피처 추출 φ",
     "플레이 결과 → 5차원 벡터\nφ=[완료율, makespan,\n  간섭, job균형, time균형]\n(각 0~1 정규화)",
     BLUE_L, BLUE),
    ("Step 2\n선호 쌍 생성",
     "x = φ_사람 − φ_AI\ny = 1 (사람이 이겼다)\n\n플레이 10개 × 기준선 5개\n= 50쌍",
     GREEN_L, GREEN),
    ("Step 3\n가중치 w 학습",
     "P(A>B) = σ(w·x) 최대화\n로지스틱 회귀\n+ 뉴턴법 800회 반복\n→ w 출력 (합계 100)",
     PURPLE_L, PURPLE),
]
for i, (step, desc, fill, border) in enumerate(steps_irl):
    x = 0.35 + i * 3.22
    Rr(s, x, 4.5, 2.95, 2.15, fill, border, 1.5)
    T(s, step, x+0.12, 4.57, 2.72, 0.55,
      size=12, bold=True, color=border, align=PP_ALIGN.CENTER)
    R(s, x+0.12, 5.15, 2.72, 0.02, border)
    T(s, desc, x+0.12, 5.22, 2.72, 1.3,
      size=12, color=GRAY1, align=PP_ALIGN.CENTER)
    if i < 2:
        arrow_h(s, x+2.97, 5.3, 0.27)


# ══════════════════════════════════════════════════════════════
# SLIDE 10  IRL 결과
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "05  IRL — 결과 및 해석", "사람이 실제로 중요하게 여기는 것")

section_tag(s, "IRL 학습 결과  vs  수작업 기본값 비교", 0.3, 1.45, 9.4)

# 가중치 비교 바 차트
categories = [
    ("완료율\n(completion)",   25, 20),
    ("작업속도\n(makespan)",   30, 35),
    ("간섭최소\n(interference)",25, 25),
    ("작업균형\n(jobBalance)", 10, 11),
    ("시간균형\n(timeBalance)", 10,  9),
]
R(s, 0.3, 1.88, 9.4, 3.2, GRAY3, GRAY2, 0.5)
T(s, "수작업 기본값 (파란색)  vs  IRL 학습 결과 (주황색)",
  0.4, 1.95, 9.0, 0.35, size=11, color=GRAY2)
T(s, "0%", 0.35, 4.72, 0.4, 0.28, size=10, color=GRAY2)
T(s, "40%", 6.3, 4.72, 0.5, 0.28, size=10, color=GRAY2)

for i, (name, default_v, irl_v) in enumerate(categories):
    y_base = 2.35 + i * 0.52
    x_label = 0.38
    x_bar_start = 1.5
    scale = 5.8 / 50

    T(s, name, x_label, y_base, 1.05, 0.45, size=10, color=GRAY1)

    # 기본값 바
    Rr(s, x_bar_start, y_base+0.02, default_v * scale, 0.2, BLUE, None)
    T(s, f"{default_v}%", x_bar_start + default_v * scale + 0.05,
      y_base, 0.5, 0.25, size=10, bold=True, color=BLUE)

    # IRL 바
    highlight = (name.startswith("작업속도"))
    col = ORANGE if highlight else RGBColor(0xE0,0x7B,0x00)
    Rr(s, x_bar_start, y_base+0.25, irl_v * scale, 0.2, col, None)
    T(s, f"{irl_v}%", x_bar_start + irl_v * scale + 0.05,
      y_base+0.23, 0.5, 0.25, size=10, bold=True, color=col)

# 해석
R(s, 0.3, 5.2, 9.4, 0.06, ORANGE)
section_tag(s, "결과 해석", 0.3, 5.38, 3.0)
ML(s, [
    "✅  makespan:  30% → 35%  (사람은 속도를 더 중요하게 여김)",
    "✅  completion: 25% → 20%  (완료율 비중은 오히려 낮게 평가)",
    "✅  나머지는 큰 차이 없음  →  IRL이 합리적으로 수렴",
], 0.3, 5.8, 5.5, 0.95, size=13, bolds=[0,1,2])

section_tag(s, "부트스트랩 신뢰구간", 5.9, 5.38, 3.8)
ML(s, [
    "500회 리샘플링으로 신뢰도 측정",
    "makespan: 35.0  (95% CI: 28.2 ~ 41.8)",
    "→  구간이 좁을수록 학습 결과 신뢰 가능",
], 5.9, 5.8, 3.8, 0.95, size=12)


# ══════════════════════════════════════════════════════════════
# SLIDE 11  검증 및 결과
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, WHITE)
title_bar(s, "06  검증 구조 및 실험 결과", "모델 신뢰성 확보")

# 3단계 평가 다이어그램
section_tag(s, "3단계 평가 구조", 0.3, 1.45, 9.4)

eval_items = [
    ("📚\nSeen\n시드 101~200",
     "학습 중 반복 노출\nbest 체크포인트\n선택 기준 (30%)",
     BLUE_L, BLUE),
    ("🧪\nValidation\n시드 201~220",
     "학습 중 미노출\nbest 선택 시\n70% 비중 반영",
     GREEN_L, GREEN),
    ("🏆\nUnseen\n시드 301~330",
     "완전 미노출\n훈련 후 딱 1번\n★ 실전 실력 지표",
     ORANGE_L, ORANGE),
]
for i, (label, desc, fill, border) in enumerate(eval_items):
    x = 0.35 + i * 3.2
    Rr(s, x, 1.88, 2.95, 1.7, fill, border, 1.5)
    T(s, label, x+0.1, 1.95, 2.75, 0.75,
      size=12, bold=True, color=border, align=PP_ALIGN.CENTER)
    R(s, x+0.1, 2.72, 2.75, 0.02, border)
    T(s, desc, x+0.1, 2.78, 2.75, 0.7,
      size=11, color=GRAY1, align=PP_ALIGN.CENTER)

Rr(s, 0.3, 3.7, 9.4, 0.45, BLUE_L, BLUE, 1)
T(s, "checkpoint_score = 0.3 × seen_makespan + 0.7 × validation_makespan  (낮을수록 best 체크포인트 선택)",
  0.45, 3.8, 9.1, 0.3, size=12, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# 실제 결과 표
section_tag(s, "실제 모델 비교  (makespan 단위: 분, 낮을수록 좋음)", 0.3, 4.28, 9.4)

headers = ["모델명", "에피소드", "Best ↓", "Validation ↓", "Unseen ↓", "판정"]
col_x = [0.3, 2.7, 3.95, 5.15, 6.55, 7.95]
col_w = [2.3, 1.15, 1.1,  1.3,  1.3,  1.8]

y = 4.7
for j, h in enumerate(headers):
    R(s, col_x[j], y, col_w[j], 0.35, NAVY)
    T(s, h, col_x[j]+0.06, y+0.05, col_w[j]-0.12, 0.26,
      size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

rows_data = [
    ("run_20260519_173831","100", "253.3","317.2","331.7","✅ 균형"),
    ("run_20260519_172426","100", "254.6","319.5","342.4","✅ 양호"),
    ("run_20260519_171823","1000","243.1","324.3","360.7","⚠️ 과적합"),
    ("run_20260519_130749","1",   "314.7","288.3","309.2","🏆 Unseen 최고"),
]
for ri, row in enumerate(rows_data):
    y2 = 5.05 + ri * 0.38
    bg_c = GRAY3 if ri % 2 == 0 else WHITE
    for j, val in enumerate(row):
        R(s, col_x[j], y2, col_w[j], 0.36, bg_c, BLUE_L, 0.5)
        over = "과적합" in val
        best = "🏆" in val
        c = RED if over else (ORANGE if best else GRAY1)
        T(s, val, col_x[j]+0.06, y2+0.06, col_w[j]-0.12, 0.24,
          size=10, bold=(over or best), color=c, align=PP_ALIGN.CENTER)

callout_box(s,
    "⚠️  1000 에피소드 모델: Best 243분(가장 낮음)  BUT  Unseen 360분(가장 높음)\n"
    "→  많이 학습해도 과적합 가능  |  Unseen이 진짜 실전 성능 지표",
    0.3, 6.65, 9.4, 0.72, size=12)


# ══════════════════════════════════════════════════════════════
# SLIDE 12  시연
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(blank)
bg(s, NAVY)
R(s, 0, 3.1, 10, 0.08, ORANGE)
R(s, 0, 6.75, 10, 0.75, RGBColor(0x11,0x24,0x4A))

T(s, "🏗  LIVE DEMO",
  0.5, 0.9, 9.0, 1.4,
  size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
T(s, "크레인 스케줄링 AI 대시보드",
  0.5, 2.45, 9.0, 0.55,
  size=20, color=BLUE_L, align=PP_ALIGN.CENTER)

demo_steps = [
    ("①", "현장 레이아웃 입력",    "크레인·양중 위치 배치"),
    ("②", "AI 학습 실행",          "학습 곡선 실시간 확인"),
    ("③", "최적 스케줄 시각화",    "AI vs 휴리스틱 비교"),
    ("④", "IRL → Optuna 파이프라인","보상 함수 자동 설계 과정"),
]
for i, (num, title, desc) in enumerate(demo_steps):
    x = 0.5 + i * 2.3
    Rr(s, x, 3.38, 2.1, 1.15, RGBColor(0x1E,0x3A,0x6E), BLUE, 1.5)
    T(s, num,   x+0.1, 3.43, 1.9, 0.38,
      size=18, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
    T(s, title, x+0.1, 3.82, 1.9, 0.35,
      size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    T(s, desc,  x+0.1, 4.18, 1.9, 0.28,
      size=10, color=BLUE_L, align=PP_ALIGN.CENTER)

T(s, "Q  &  A",
  0.5, 6.85, 9.0, 0.45,
  size=18, color=BLUE_L, align=PP_ALIGN.CENTER)


# ── 저장
out = r"C:\Users\D_H_Kim\Desktop\crane_rl_dashboard-main\발표자료_크레인RL_v3.pptx"
prs.save(out)
print(f"저장 완료: {out}")
