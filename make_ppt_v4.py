"""크레인 RL 발표 PPT v4 — 겹침 제거, 그리드 기반 재설계."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# ── 색상 팔레트 ───────────────────────────────────────────────
NAVY     = RGBColor(0x1A, 0x37, 0x6C)
BLUE     = RGBColor(0x23, 0x5A, 0xB5)
BLUE_L   = RGBColor(0xD6, 0xE4, 0xF7)
ORANGE   = RGBColor(0xE8, 0x7D, 0x1E)
ORANGE_L = RGBColor(0xFF, 0xF0, 0xDD)
GREEN    = RGBColor(0x1E, 0x8B, 0x4C)
GREEN_L  = RGBColor(0xE2, 0xF5, 0xEB)
PURPLE   = RGBColor(0x6C, 0x3A, 0xA0)
PURPLE_L = RGBColor(0xEF, 0xE6, 0xFA)
RED      = RGBColor(0xC0, 0x39, 0x2B)
WHITE    = RGBColor(0xFF, 0xFF, 0xFF)
G1       = RGBColor(0x22, 0x22, 0x22)
G2       = RGBColor(0x55, 0x55, 0x55)
G3       = RGBColor(0xF0, 0xF2, 0xF5)
G4       = RGBColor(0xCC, 0xCC, 0xCC)
YELLOW_L = RGBColor(0xFF, 0xFB, 0xE6)

# ── 슬라이드 그리드 상수 ──────────────────────────────────────
W  = 10.0   # 슬라이드 폭
H  = 7.5    # 슬라이드 높이
LM = 0.35   # 좌 마진
RM = 9.65   # 우 끝
CW = 9.3    # 전체 콘텐츠 폭
TH = 1.38   # 제목 바 높이
CT = 1.52   # 콘텐츠 시작 Y
CB = 7.25   # 콘텐츠 끝 Y


# ── 기본 헬퍼 ─────────────────────────────────────────────────
def set_bg(s, c):
    f = s.background.fill; f.solid(); f.fore_color.rgb = c


def box(s, l, t, w, h, fill, border=None, bw=1.2, rnd=False):
    """사각형 or 둥근사각형."""
    shtype = 5 if rnd else 1
    sh = s.shapes.add_shape(shtype, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if border:
        sh.line.color.rgb = border; sh.line.width = Pt(bw)
    else:
        sh.line.fill.background()
    return sh


def oval(s, l, t, w, h, fill, border=None):
    sh = s.shapes.add_shape(9, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if border:
        sh.line.color.rgb = border; sh.line.width = Pt(1)
    else:
        sh.line.fill.background()


def txt(s, text, l, t, w, h, sz=13, bold=False,
        col=G1, align=PP_ALIGN.LEFT):
    """텍스트박스. 항상 word_wrap=True."""
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tb.word_wrap = True
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.size = Pt(sz); r.font.bold = bold; r.font.color.rgb = col
    return tb


def mtxt(s, lines, l, t, w, h, sz=13, col=G1, bolds=None, sp=5):
    """여러 줄 텍스트박스."""
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tb.word_wrap = True
    tf = tb.text_frame; tf.word_wrap = True
    bolds = bolds or []
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(sp)
        r = p.add_run(); r.text = line
        r.font.size = Pt(sz); r.font.color.rgb = col
        r.font.bold = (i in bolds)


def title_bar(s, title, sub=None):
    box(s, 0, 0, W, TH, NAVY)
    box(s, 0, TH, W, 0.06, ORANGE)
    txt(s, title, LM, 0.1, CW, 0.78, sz=25, bold=True, col=WHITE)
    if sub:
        txt(s, sub, LM, 0.85, CW, 0.45, sz=12, col=BLUE_L)


def sec(s, label, l, t, w=2.8, col=BLUE):
    """섹션 레이블 태그."""
    box(s, l, t, w, 0.32, col, rnd=True)
    txt(s, label, l+0.12, t+0.04, w-0.24, 0.26,
        sz=11, bold=True, col=WHITE)


def note(s, text, l, t, w, h, bg=YELLOW_L, br=ORANGE, sz=12):
    """콜아웃 박스."""
    box(s, l, t, w, h, bg, br, 2.0)
    txt(s, text, l+0.18, t+0.12, w-0.36, h-0.24, sz=sz, col=G1)


# ══════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(W)
prs.slide_height = Inches(H)
BL = prs.slide_layouts[6]


# ══════════════════════════════════════════════════════════════
# S01  표지
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, NAVY)
box(s, 0, 2.9, W, 0.07, ORANGE)
box(s, 0, 6.9, W, 0.6, RGBColor(0x10, 0x20, 0x48))

txt(s, "크레인 스케줄링 AI 자동화 시스템",
    0.6, 1.0, 8.8, 1.2, sz=32, bold=True, col=WHITE,
    align=PP_ALIGN.CENTER)
txt(s, "Multi-Agent RL  ·  Inverse RL  ·  Bayesian Optimization",
    0.6, 2.3, 8.8, 0.5, sz=15, col=BLUE_L, align=PP_ALIGN.CENTER)
mtxt(s, [
    "수동 보상 함수 설계의 한계를 극복하고",
    "사람의 암묵적 선호를 학습해 현장 맞춤형 크레인 AI를 자동 생성",
], 1.2, 3.15, 7.6, 0.85, sz=14, col=RGBColor(0xBB,0xCC,0xEE), sp=4)
txt(s, "2026", 0.6, 7.0, 8.8, 0.38, sz=12, col=BLUE_L,
    align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# S02  목차
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "목차", "Table of Contents")

items = [
    ("01", "문제 정의",           "수동 보상 함수 설계의 한계",           BLUE),
    ("02", "해결 전략 개요",      "Heuristics · Optuna · IRL 상호보완",   ORANGE),
    ("03", "MAPPO",               "다중 에이전트 강화학습 구조 및 학습",  GREEN),
    ("04", "Optuna",              "베이지안 최적화로 보상 계수 자동 탐색",PURPLE),
    ("05", "IRL  (Bradley-Terry)","사람 선호 역추정 원리 및 결과",        BLUE),
    ("06", "검증 및 시연",        "Seen / Validation / Unseen  +  Demo",  ORANGE),
]
for i, (num, title, desc, col) in enumerate(items):
    y = CT + i * 0.92
    box(s, LM, y, 0.58, 0.58, col, rnd=True)
    txt(s, num, LM, y+0.08, 0.58, 0.44,
        sz=14, bold=True, col=WHITE, align=PP_ALIGN.CENTER)
    txt(s, title, 1.1, y+0.06, 2.9, 0.44, sz=14, bold=True, col=NAVY)
    txt(s, desc,  4.1, y+0.06, 5.5, 0.44, sz=13, col=G2)
    box(s, 1.05, y+0.64, 8.55, 0.02, G4)


# ══════════════════════════════════════════════════════════════
# S03  문제 정의
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "01  문제 정의", "수동 보상 함수 설계의 한계")

# 상황
sec(s, "현장 상황", LM, CT)
mtxt(s, [
    "• 크레인 3대,  양중(호이스트) 24개  →  배정 순서 경우의 수: 수백만 가지",
    "• 현장 관리자가 경험과 직관으로 수동 배정  →  비효율 · 크레인 간 간섭 사고 위험",
], LM, 1.9, CW, 0.72, sz=13)

# 보상 함수 박스
sec(s, "보상 함수를 손으로 만들면?", LM, 2.75)
box(s, LM, 3.12, 3.0, 1.65, G3, G4, 1)
txt(s, "⚙️  보상 함수 (수작업)",
    0.5, 3.18, 2.6, 0.38, sz=12, bold=True, col=NAVY)
mtxt(s, [
    "completion   ×  25",
    "makespan     ×  30",
    "interference ×  25",
    "jobBalance   ×  10",
    "timeBalance  ×  10",
], 0.5, 3.56, 2.6, 1.1, sz=12, col=G2)

# 화살표
txt(s, "→", 3.42, 3.72, 0.5, 0.42,
    sz=22, bold=True, col=BLUE, align=PP_ALIGN.CENTER)

# 문제점 3개
problems = [
    ("❓", "근거 없음",     "makespan 30%가\n왜 30%인지 모름"),
    ("🔁", "현장마다 달라", "레이아웃 바뀌면\n처음부터 재설계"),
    ("⚠️", "최적 보장 없음","이 숫자가 진짜\n최적인지 모름"),
]
for i, (icon, ttl, desc) in enumerate(problems):
    x = 4.1 + i * 1.88
    box(s, x, 3.12, 1.72, 1.65,
        RGBColor(0xFF,0xEC,0xEC), RED, 1.5, rnd=True)
    txt(s, icon, x+0.1, 3.2, 1.52, 0.42,
        sz=20, align=PP_ALIGN.CENTER)
    txt(s, ttl, x+0.1, 3.62, 1.52, 0.34,
        sz=11, bold=True, col=RED, align=PP_ALIGN.CENTER)
    txt(s, desc, x+0.1, 3.96, 1.52, 0.72,
        sz=11, col=G2, align=PP_ALIGN.CENTER)

box(s, LM, 4.92, CW, 0.05, ORANGE)
note(s,
     "💡  보상 계수를 손으로 정하는 게 너무 힘들었다\n"
     "     →  자동으로 최적 계수를 찾아주는 방법이 필요  +  '사람이 뭘 원하는지'도 알아야 함",
     LM, 5.05, CW, 0.88, sz=13)

box(s, LM, 6.08, CW, 0.68, BLUE_L, BLUE, 1.5, rnd=True)
txt(s, "핵심 지표:  makespan (전체 작업 완료 시간)  →  낮을수록 좋음",
    0.55, 6.22, 8.8, 0.38, sz=13, bold=True, col=NAVY,
    align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# S04  해결 전략 개요
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "02  해결 전략 개요", "세 가지 접근법의 상호보완 관계")

sec(s, "수동 튜닝을 대체하는 세 가지 접근법", LM, CT)

# 세 카드
cards = [
    ("🎯", "Heuristics",    "최근접·랜덤 등\n규칙 기반 정책",
     "IRL 학습용\n비교 기준선 제공",   GREEN_L,  GREEN),
    ("🔍", "Optuna",        "보상 계수 7개를\n베이지안 자동 탐색",
     "수동 튜닝 자동화\nRL 학습 신호 최적화", ORANGE_L, ORANGE),
    ("🧠", "IRL",           "사람 플레이에서\n선호 가중치 역추정",
     "채점 기준 자동 학습\nOptuna 목표 함수 제공", PURPLE_L, PURPLE),
]
for i, (icon, name, what, role, bgc, bdc) in enumerate(cards):
    x = LM + i * 3.15
    box(s, x, 1.9, 3.0, 2.7, bgc, bdc, 2.0, rnd=True)
    txt(s, icon, x+0.1, 2.0, 2.8, 0.55,
        sz=28, align=PP_ALIGN.CENTER)
    txt(s, name, x+0.1, 2.58, 2.8, 0.42,
        sz=14, bold=True, col=NAVY, align=PP_ALIGN.CENTER)
    box(s, x+0.15, 3.02, 2.7, 0.03, bdc)
    txt(s, what, x+0.1, 3.1, 2.8, 0.5,
        sz=12, col=G2, align=PP_ALIGN.CENTER)
    txt(s, role, x+0.1, 3.65, 2.8, 0.82,
        sz=12, bold=True, col=bdc, align=PP_ALIGN.CENTER)

# 양방향 화살표
for x in [3.37, 6.52]:
    txt(s, "↔", x, 2.95, 0.45, 0.45,
        sz=22, bold=True, col=G4, align=PP_ALIGN.CENTER)

# 연결 관계
sec(s, "세 접근법이 함께 작동하는 방식", LM, 4.78)
rows = [
    ("Heuristics  →  IRL",
     "AI 기준선 궤적을 제공  →  사람 플레이와 비교해 선호 가중치 학습"),
    ("IRL  →  Optuna",
     "학습된 가중치를 채점 기준으로 사용  →  Optuna 목표 함수로 전달"),
    ("Optuna  →  MAPPO",
     "최적 보상 계수로 MAPPO 학습  →  현장 배포 모델 생성"),
]
for i, (label, desc) in enumerate(rows):
    y = 5.18 + i * 0.42
    txt(s, label, LM, y, 2.5, 0.36, sz=12, bold=True, col=NAVY)
    txt(s, ":  " + desc, 2.85, y, 6.75, 0.36, sz=12, col=G1)

note(s,
     "핵심:  IRL이 '무엇이 좋은 결과인지 기준'을 만들고  /  "
     "Optuna가 '그 기준에서 최고점 내는 보상 계수'를 자동으로 찾는다",
     LM, 6.5, CW, 0.65, sz=12, bg=BLUE_L, br=BLUE)


# ══════════════════════════════════════════════════════════════
# S05  MAPPO 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "03  MAPPO — 강화학습 원리", "Multi-Agent Proximal Policy Optimization")

# 강화학습 루프
sec(s, "강화학습 기본 원리  (당근과 채찍)", LM, CT)

loop = [
    ("👁\n상태 관찰",   BLUE_L,   BLUE),
    ("🤔\n행동 선택",   GREEN_L,  GREEN),
    ("⚙️\n환경 실행",  ORANGE_L, ORANGE),
    ("🎁\n보상 수령",   PURPLE_L, PURPLE),
]
for i, (lbl, bgc, bdc) in enumerate(loop):
    x = LM + i * 2.35
    box(s, x, 1.9, 2.1, 1.05, bgc, bdc, 1.5, rnd=True)
    txt(s, lbl, x+0.1, 1.97, 1.9, 0.9,
        sz=14, col=G1, align=PP_ALIGN.CENTER)
    if i < 3:
        txt(s, "→", x+2.12, 2.28, 0.28, 0.38,
            sz=20, bold=True, col=G4, align=PP_ALIGN.CENTER)

txt(s, "↺  300 에피소드 반복  /  좋은 행동(+보상)을 더 자주 선택하도록 학습",
    LM, 3.06, CW, 0.38, sz=12, bold=True, col=ORANGE,
    align=PP_ALIGN.CENTER)

# 좌: PPO
sec(s, "PPO — 안정적 학습 비결", LM, 3.58)
box(s, LM, 3.95, 4.45, 2.65, G3, G4, 1)
mtxt(s, [
    "문제:  정책이 한 번에 크게 바뀌면 학습 불안정",
    "",
    "해결:  업데이트 보폭을 clip으로 제한",
    "",
    "  ratio = π_new / π_old",
    "  L = min(ratio·A,  clip(ratio, 0.8 ~ 1.2)·A)",
    "",
    "  ratio가 범위 밖이면 강제로 잘라냄",
    "→  정책이 조금씩만 바뀌므로 안정적 수렴",
], 0.55, 4.05, 4.1, 2.45, sz=12)

# 우: Multi-Agent
sec(s, "Multi-Agent 확장", 5.05, 3.58, 4.6)
box(s, 5.05, 3.95, 4.6, 2.65, G3, G4, 1)
mtxt(s, [
    "크레인 1대 = 에이전트 1개 (Actor)",
    "크레인 3대 = Actor 3개 동시 학습",
    "",
    "중앙 Critic (Centralized Critic)",
    "→  모든 크레인의 전체 상태를 보고",
    "   가치 V(s) 추정 후 Actor에 피드백",
    "",
    "파라미터 공유:",
    "→  3대가 Actor 1개 공유 (효율 3배)",
], 5.25, 4.05, 4.2, 2.45, sz=12)


# ══════════════════════════════════════════════════════════════
# S06  MAPPO 구조 다이어그램
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "03  MAPPO — 구조 다이어그램", "Actor-Critic 구조와 학습 설계")

# ─ 다이어그램 (상단 절반)
txt(s, "비유:  크레인 = 선수 (Actor)  /  Critic = 코치 (전체 경기 보고 피드백)",
    LM, CT, CW, 0.38, sz=13, bold=True, col=NAVY)

# Actor 박스 3개
for i, cid in enumerate(["C1", "C2", "C3"]):
    x = 0.5 + i * 2.1
    box(s, x, 2.05, 1.85, 1.0, BLUE_L, BLUE, 1.5, rnd=True)
    txt(s, f"🏗  크레인 {cid}", x+0.1, 2.12, 1.65, 0.38,
        sz=13, bold=True, col=NAVY, align=PP_ALIGN.CENTER)
    txt(s, "Actor\n다음 양중 선택",
        x+0.1, 2.52, 1.65, 0.44,
        sz=11, col=G2, align=PP_ALIGN.CENTER)

# 하향 화살표
for i in range(3):
    x = 0.5 + i * 2.1 + 0.73
    txt(s, "↓", x, 3.1, 0.38, 0.38,
        sz=18, bold=True, col=BLUE, align=PP_ALIGN.CENTER)

# Critic 박스
box(s, 0.5, 3.52, 5.85, 0.95, ORANGE_L, ORANGE, 2.0, rnd=True)
txt(s, "🧑‍💼  중앙 Critic  (Centralized Critic)",
    0.65, 3.58, 5.55, 0.38, sz=13, bold=True, col=ORANGE)
txt(s, "모든 크레인의 전체 상태 입력  →  가치 V(s) 추정  →  Actor 학습 신호 제공",
    0.65, 3.96, 5.55, 0.42, sz=11, col=G2)

# 상향 화살표 (피드백)
txt(s, "↑ 학습 신호 피드백",
    6.5, 3.3, 2.5, 0.35, sz=11, bold=True, col=ORANGE)
box(s, 6.45, 3.52, 0.05, 0.95, ORANGE)

# ─ 학습 설정 (하단 절반)
sec(s, "학습 설정", LM, 4.65)

cfg_items = [
    ("에피소드",        "300회"),
    ("hidden_dim",      "128"),
    ("clip_eps (ε)",    "0.20"),
    ("gamma (γ)",       "0.92"),
    ("GAE lambda (λ)",  "0.95"),
    ("actor_lr",        "0.001"),
    ("critic_lr",       "0.002"),
    ("update_epochs",   "4"),
    ("minibatch_size",  "256"),
]
for i, (k, v) in enumerate(cfg_items):
    col = 0 if i < 5 else 1
    row = i if i < 5 else i - 5
    x = LM + col * 3.2
    y = 5.05 + row * 0.38
    if col == 1 and row == 4:
        break
    bgc = G3 if row % 2 == 0 else WHITE
    box(s, x, y, 3.05, 0.34, bgc, G4, 0.5)
    txt(s, k, x+0.1, y+0.05, 1.7, 0.26, sz=11, col=G2)
    txt(s, v, x+1.85, y+0.05, 1.1, 0.26, sz=11, bold=True, col=NAVY,
        align=PP_ALIGN.RIGHT)

sec(s, "커리큘럼 학습", 6.55, 4.65, 3.1)
levels = [
    ("L1", "2크레인 · 12양중", BLUE_L,   BLUE),
    ("L2", "3크레인 · 24양중", GREEN_L,  GREEN),
    ("L3", "4크레인 · 36양중", PURPLE_L, PURPLE),
]
for i, (lv, desc, bgc, bdc) in enumerate(levels):
    y = 5.05 + i * 0.68
    box(s, 6.55, y, 3.1, 0.6, bgc, bdc, 1.5, rnd=True)
    txt(s, f"{lv}  {desc}", 6.7, y+0.13, 2.8, 0.36,
        sz=12, bold=True, col=bdc)
    if i < 2:
        txt(s, "↓", 7.95, y+0.62, 0.3, 0.22,
            sz=12, bold=True, col=G4, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# S07  Optuna 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "04  Optuna — 베이지안 최적화", "보상 계수를 스마트하게 자동 탐색")

sec(s, "왜 보상 계수 탐색이 어려운가?", LM, CT)
mtxt(s, [
    "• 탐색 대상: 7개 파라미터,  각각 연속 범위  →  무한한 조합",
    "• 한 번 평가 비용: MAPPO 300 에피소드 학습 (수 분 소요)",
    "• 손으로 하나씩 시도 불가  /  완전 랜덤 탐색은 비효율",
], LM, 1.9, CW, 0.72, sz=13)

# 비교 그림 (좌: 랜덤 / 우: 베이지안)
sec(s, "랜덤 탐색 vs 베이지안 최적화", LM, 2.75)

# 좌: 랜덤 탐색
box(s, LM, 3.12, 4.3, 2.35, G3, G4, 1)
txt(s, "❌  랜덤 탐색", 0.55, 3.18, 4.0, 0.35, sz=12, bold=True, col=RED)
# 격자 형태로 균일하게 점 배치 (겹침 없음)
grid = [(0.6+c*0.55, 3.65+r*0.5)
        for r in range(3) for c in range(6)]
for gx, gy in grid:
    oval(s, gx, gy, 0.22, 0.22, RGBColor(0x99,0xBB,0xDD))
txt(s, "→ 고르게 분산, 좋은 구간을 못 찾음",
    0.45, 5.15, 4.1, 0.28, sz=11, col=G2)

# 우: 베이지안
box(s, 5.05, 3.12, 4.6, 2.35, G3, G4, 1)
txt(s, "✅  베이지안 (TPE)", 5.2, 3.18, 4.3, 0.35,
    sz=12, bold=True, col=GREEN)
# 외곽 랜덤 (초기 탐색) - 고정 좌표
outer = [(5.25,3.68),(5.5,4.55),(5.35,5.05),(9.25,3.72),
         (9.45,4.6),(9.1,5.08),(8.8,3.65)]
for gx, gy in outer:
    oval(s, gx, gy, 0.22, 0.22, RGBColor(0x99,0xBB,0xDD))
# 집중 구간 박스
box(s, 6.7, 3.58, 1.7, 1.72, GREEN_L, GREEN, 1.5, rnd=True)
txt(s, "집중\n탐색 구간", 6.78, 3.85, 1.54, 0.7,
    sz=11, bold=True, col=GREEN, align=PP_ALIGN.CENTER)
# 집중 점들
for gx, gy in [(6.82,3.65),(7.1,3.72),(6.95,4.0),
               (7.25,3.88),(6.88,4.18),(7.18,4.2)]:
    oval(s, gx, gy, 0.22, 0.22, GREEN)
txt(s, "→ 이전 결과 기반, 좋은 구간 집중 탐색",
    5.1, 5.15, 4.4, 0.28, sz=11, col=G2)

# 설정
sec(s, "이 프로젝트 설정", LM, 5.58)
mtxt(s, [
    "• n_trials = 60  (trial 1~20: 랜덤 탐색  /  trial 21~60: 스마트 탐색)",
    "• episodes/trial = 300  /  MedianPruner (중간 점수 나쁘면 조기 종료)",
    "• warm-start: 이전 best 모델을 다음 trial 초기값으로 사용",
], LM, 5.98, CW, 0.72, sz=12)

# 탐색 계수 목록
sec(s, "탐색 대상 계수 7개", 5.3, 5.58, 4.35)
params = [
    ("r_single",     "1 ~ 50",    "작업 1개 완료 보상", GREEN),
    ("r_all",        "10 ~ 500",  "전체 완료 보상",     GREEN),
    ("r_same",       "0.1 ~ 20",  "반경 연속 보너스",   GREEN),
    ("p_idle",       "-5 ~ 0",    "유휴 패널티",        RED),
    ("p_inter_soft", "-10 ~ 0",   "간섭 패널티",        RED),
    ("p_time",       "-1 ~ 0",    "시간 패널티",        RED),
    ("p_move",       "-0.5 ~ 0",  "이동 패널티",        RED),
]
for i, (k, rng, desc, col) in enumerate(params):
    y = 5.98 + i * 0.28
    bgc = G3 if i % 2 == 0 else WHITE
    box(s, 5.3, y, 4.35, 0.26, bgc, G4, 0.4)
    txt(s, k,    5.38, y+0.03, 1.3, 0.22, sz=10, bold=True, col=col)
    txt(s, rng,  6.72, y+0.03, 0.9, 0.22, sz=10, col=G2)
    txt(s, desc, 7.65, y+0.03, 1.9, 0.22, sz=10, col=G1)


# ══════════════════════════════════════════════════════════════
# S08  Optuna 적용
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "04  Optuna — 프로젝트 적용", "1번 trial 흐름과 결과")

sec(s, "1번 trial 전체 흐름", LM, CT)

steps = [
    ("🎲", "보상 계수\n7개 샘플링",  ORANGE_L, ORANGE),
    ("🏋", "MAPPO\n300 에피소드 학습", BLUE_L,   BLUE),
    ("🏗", "현장 실행\n3회 평균 채점", GREEN_L,  GREEN),
    ("📝", "결과 보고\n다음 trial 개선", PURPLE_L, PURPLE),
]
for i, (icon, lbl, bgc, bdc) in enumerate(steps):
    x = LM + i * 2.35
    box(s, x, 1.9, 2.15, 1.2, bgc, bdc, 1.5, rnd=True)
    txt(s, icon, x+0.1, 1.97, 1.95, 0.48,
        sz=22, align=PP_ALIGN.CENTER)
    txt(s, lbl, x+0.1, 2.47, 1.95, 0.55,
        sz=11, bold=True, col=G1, align=PP_ALIGN.CENTER)
    if i < 3:
        txt(s, "→", x+2.17, 2.3, 0.22, 0.38,
            sz=18, bold=True, col=G4, align=PP_ALIGN.CENTER)

txt(s, "× 60회 반복  +  warm-start (이전 best 모델 → 다음 trial 초기값)",
    LM, 3.2, CW, 0.36, sz=13, bold=True, col=ORANGE,
    align=PP_ALIGN.CENTER)

# 점수 막대 그래프
sec(s, "탐색 과정 점수 변화 (예시)", LM, 3.68)
box(s, LM, 4.05, 5.1, 2.45, G3, G4, 0.8)

scores = [72, 68, 75, 71, 78, 74, 81, 76, 81, 77]
bw = 0.38
for i, sc in enumerate(scores):
    bh = (sc - 60) / 40 * 1.9
    x = 0.5 + i * 0.44
    c = GREEN if sc >= 80 else (ORANGE if sc >= 75 else BLUE)
    box(s, x, 4.05 + (1.9 - bh), bw, bh, c, None)
    txt(s, str(sc), x-0.02, 3.92, 0.42, 0.26,
        sz=9, col=G2, align=PP_ALIGN.CENTER)

txt(s, "trial →", 0.38, 6.28, 4.6, 0.28, sz=10, col=G2)
txt(s, "60%", 0.35, 5.9, 0.45, 0.28, sz=9, col=G4)
txt(s, "100%", 0.3, 4.0, 0.5, 0.28, sz=9, col=G4)
txt(s, "★ 최고: trial 7, 점수 81.7",
    0.38, 6.62, 4.6, 0.32, sz=11, bold=True, col=GREEN)

# best.json
sec(s, "최종 산출물  best.json", 5.55, 3.68, 4.1)
box(s, 5.55, 4.05, 4.1, 2.95, G3, G4, 1)
mtxt(s, [
    '{',
    '  "bestTrial" :  7,',
    '  "bestScore" :  81.7,',
    '  "bestReward": {',
    '    "r_single" :  39.1,',
    '    "r_all"    : 215.0,',
    '    "p_idle"   :  -1.8,',
    '    "p_inter"  :  -4.2,',
    '    ...  }',
    '}',
], 5.72, 4.12, 3.76, 2.78, sz=11,
   col=RGBColor(0x1A, 0x6B, 0x3A))

txt(s, "→  이 계수로 최종 MAPPO 학습 후 현장 배포",
    5.55, 7.1, 4.1, 0.35, sz=11, bold=True, col=GREEN)


# ══════════════════════════════════════════════════════════════
# S09  IRL 이론
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "05  IRL — Bradley-Terry 역강화학습", "사람 선호를 데이터에서 역추정")

# RL vs IRL
sec(s, "일반 RL vs 역강화학습 (IRL)", LM, CT)

box(s, LM,  1.9, 4.3, 0.95, BLUE_L,   BLUE,   1.5, rnd=True)
txt(s, "일반 RL:  보상 함수 주어짐  →  정책 학습",
    0.55, 2.08, 3.9, 0.58, sz=12, col=NAVY)

box(s, 5.25, 1.9, 4.4, 0.95, PURPLE_L, PURPLE, 1.5, rnd=True)
txt(s, "IRL:  전문가 행동 주어짐  →  보상 함수 역추정",
    5.42, 2.08, 4.05, 0.58, sz=12, col=PURPLE)

note(s,
     "비유:  셰프의 요리를 먹어보고 '이 사람은 식감을 간보다 중요하게 여긴다'를 역추정\n"
     "  =  사람의 크레인 플레이를 보고 'makespan을 균형보다 중요하게 여긴다'를 데이터로 학습",
     LM, 2.98, CW, 0.82, sz=13)

# 3단계
sec(s, "Bradley-Terry 학습 3단계", LM, 3.94)

step_data = [
    ("Step 1\n피처 추출  φ",
     ["플레이 결과 → 5차원 벡터",
      "φ = [완료율, makespan,",
      "      간섭, job균형, time균형]",
      "(각 항목 0~1 정규화)"],
     BLUE_L, BLUE),
    ("Step 2\n선호 쌍 생성",
     ["x = φ_사람 − φ_AI",
      "y = 1  (사람이 이겼다)",
      "",
      "10플레이 × 5기준선 = 50쌍"],
     GREEN_L, GREEN),
    ("Step 3\n가중치  w  학습",
     ["P(A>B) = σ(w·x)  최대화",
      "로지스틱 회귀",
      "뉴턴법 800회 반복",
      "→ w 출력 (합계 100)"],
     PURPLE_L, PURPLE),
]
for i, (step, lines, bgc, bdc) in enumerate(step_data):
    x = LM + i * 3.15
    box(s, x, 4.32, 3.0, 2.75, bgc, bdc, 1.5, rnd=True)
    txt(s, step, x+0.12, 4.4, 2.76, 0.55,
        sz=12, bold=True, col=bdc, align=PP_ALIGN.CENTER)
    box(s, x+0.12, 4.97, 2.76, 0.03, bdc)
    mtxt(s, lines, x+0.14, 5.06, 2.72, 1.85, sz=12, col=G1)
    if i < 2:
        txt(s, "→", x+3.02, 5.52, 0.18, 0.36,
            sz=18, bold=True, col=G4, align=PP_ALIGN.CENTER)


# ══════════════════════════════════════════════════════════════
# S10  IRL 결과
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "05  IRL — 학습 결과 해석", "사람이 실제로 중요하게 여기는 것")

sec(s, "IRL 학습 결과  vs  수작업 기본값 비교", LM, CT)
txt(s, "파란 막대 = 수작업 기본값  /  주황 막대 = IRL 학습 결과",
    LM, 1.88, CW, 0.32, sz=11, col=G2)

# 가중치 바 차트
cats = [
    ("완료율\n(completion)",    25, 20),
    ("작업속도\n(makespan)",    30, 35),
    ("간섭최소\n(interference)",25, 25),
    ("작업균형\n(jobBalance)",  10, 11),
    ("시간균형\n(timeBalance)", 10,  9),
]
SCALE = 5.5 / 40   # 40%를 5.5인치로
X0 = 2.1

for i, (name, dv, iv) in enumerate(cats):
    y = 2.28 + i * 0.82
    # 카테고리명
    txt(s, name, LM, y+0.1, 1.65, 0.6, sz=11, col=G1)
    # 기본값 막대
    box(s, X0, y+0.04, dv * SCALE, 0.3, BLUE, None)
    txt(s, f"{dv}%", X0 + dv * SCALE + 0.08, y+0.06,
        0.55, 0.28, sz=11, bold=True, col=BLUE)
    # IRL 막대
    hl = (i == 1)   # makespan 강조
    c = ORANGE if hl else RGBColor(0xCC, 0x66, 0x00)
    box(s, X0, y+0.38, iv * SCALE, 0.3, c, None)
    txt(s, f"{iv}%", X0 + iv * SCALE + 0.08, y+0.4,
        0.55, 0.28, sz=11, bold=True, col=c)

# 범례
box(s, 7.8, 2.32, 0.3, 0.3, BLUE, None)
txt(s, "수작업 기본값", 8.15, 2.35, 1.5, 0.28, sz=11, col=BLUE)
box(s, 7.8, 2.72, 0.3, 0.3, ORANGE, None)
txt(s, "IRL 학습 결과", 8.15, 2.75, 1.5, 0.28, sz=11, col=ORANGE)

box(s, LM, 6.4, CW, 0.04, ORANGE)
sec(s, "결과 해석", LM, 6.55)
mtxt(s, [
    "✅  makespan 30% → 35%:  사람은 속도를 수작업 기준보다 더 중요하게 여김",
    "✅  completion 25% → 20%:  완료율 비중은 오히려 낮게 평가",
    "✅  나머지는 큰 차이 없음  →  IRL이 합리적으로 수렴됨",
], LM, 6.97, CW, 0.72, sz=12, bolds=[0, 1, 2])


# ══════════════════════════════════════════════════════════════
# S11  검증 및 결과
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, WHITE)
title_bar(s, "06  검증 구조 및 실험 결과", "모델 신뢰성 확보")

sec(s, "3단계 평가 구조  (과적합 방지)", LM, CT)

eval_cards = [
    ("📚", "Seen\n시드 101~200",
     "학습 중 반복 노출\nbest 체크포인트\n선택 기준 (30%)",
     BLUE_L, BLUE),
    ("🧪", "Validation\n시드 201~220",
     "학습 중 미노출\nbest 선택 시\n70% 비중 반영",
     GREEN_L, GREEN),
    ("🏆", "Unseen\n시드 301~330",
     "완전 미노출\n훈련 후 딱 1번 실행\n★ 실전 실력 지표",
     ORANGE_L, ORANGE),
]
for i, (icon, label, desc, bgc, bdc) in enumerate(eval_cards):
    x = LM + i * 3.15
    box(s, x, 1.9, 3.0, 1.88, bgc, bdc, 1.5, rnd=True)
    txt(s, icon, x+0.1, 2.0, 2.8, 0.46, sz=22, align=PP_ALIGN.CENTER)
    txt(s, label, x+0.1, 2.48, 2.8, 0.5,
        sz=12, bold=True, col=bdc, align=PP_ALIGN.CENTER)
    box(s, x+0.15, 3.0, 2.7, 0.03, bdc)
    txt(s, desc, x+0.1, 3.08, 2.8, 0.62,
        sz=11, col=G1, align=PP_ALIGN.CENTER)

box(s, LM, 3.92, CW, 0.5, BLUE_L, BLUE, 1.0, rnd=True)
txt(s, "checkpoint_score = 0.3 × seen_makespan + 0.7 × validation_makespan  (낮을수록 best 선택)",
    0.5, 4.04, 9.1, 0.3, sz=12, bold=True, col=NAVY,
    align=PP_ALIGN.CENTER)

# 결과 표
sec(s, "실제 모델 비교  (단위: 분, 낮을수록 좋음)", LM, 4.57)

col_xs = [LM, 2.75, 3.98, 5.12, 6.42, 7.78]
col_ws = [2.3, 1.13, 1.04, 1.2,  1.26, 1.87]
headers = ["모델명", "에피소드", "Best ↓", "Validation ↓", "Unseen ↓", "판정"]

yh = 4.95
for j, h in enumerate(headers):
    box(s, col_xs[j], yh, col_ws[j], 0.36, NAVY)
    txt(s, h, col_xs[j]+0.06, yh+0.06, col_ws[j]-0.12, 0.26,
        sz=10, bold=True, col=WHITE, align=PP_ALIGN.CENTER)

rows = [
    ("run_..._173831", "100",  "253.3", "317.2", "331.7", "✅ 균형"),
    ("run_..._172426", "100",  "254.6", "319.5", "342.4", "✅ 양호"),
    ("run_..._171823", "1000", "243.1", "324.3", "360.7", "⚠️ 과적합"),
    ("run_..._130749", "1",    "314.7", "288.3", "309.2", "🏆 Unseen 최고"),
]
for ri, row in enumerate(rows):
    yr = 5.31 + ri * 0.38
    bgc = G3 if ri % 2 == 0 else WHITE
    for j, val in enumerate(row):
        box(s, col_xs[j], yr, col_ws[j], 0.36, bgc, G4, 0.4)
        c = RED if "과적합" in val else (ORANGE if "🏆" in val else G1)
        txt(s, val, col_xs[j]+0.06, yr+0.07,
            col_ws[j]-0.12, 0.25, sz=10,
            bold=("과적합" in val or "🏆" in val),
            col=c, align=PP_ALIGN.CENTER)

note(s,
     "⚠️  1000 에피소드 모델:  Best 243분(최저)  BUT  Unseen 360분(최고)\n"
     "→  많이 학습해도 과적합 가능  /  Unseen이 진짜 실전 성능 지표",
     LM, 6.88, CW, 0.72, sz=12)


# ══════════════════════════════════════════════════════════════
# S12  시연
# ══════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BL)
set_bg(s, NAVY)
box(s, 0, 3.05, W, 0.07, ORANGE)
box(s, 0, 6.85, W, 0.65, RGBColor(0x10,0x20,0x48))

txt(s, "🏗  LIVE DEMO",
    0.6, 0.85, 8.8, 1.5, sz=52, bold=True, col=WHITE,
    align=PP_ALIGN.CENTER)
txt(s, "크레인 스케줄링 AI 대시보드",
    0.6, 2.45, 8.8, 0.5, sz=20, col=BLUE_L,
    align=PP_ALIGN.CENTER)

demo = [
    ("①", "현장 레이아웃 입력",     "크레인·양중 위치 배치"),
    ("②", "AI 학습 실행",           "학습 곡선 실시간 확인"),
    ("③", "최적 스케줄 시각화",     "AI vs 휴리스틱 비교"),
    ("④", "IRL·Optuna 파이프라인",  "보상 함수 자동 설계 과정"),
]
for i, (num, title, desc) in enumerate(demo):
    x = 0.6 + i * 2.25
    box(s, x, 3.22, 2.05, 1.38,
        RGBColor(0x1E,0x3A,0x6E), BLUE, 1.5, rnd=True)
    txt(s, num, x+0.1, 3.3, 1.85, 0.42,
        sz=18, bold=True, col=ORANGE, align=PP_ALIGN.CENTER)
    txt(s, title, x+0.1, 3.74, 1.85, 0.38,
        sz=12, bold=True, col=WHITE, align=PP_ALIGN.CENTER)
    txt(s, desc, x+0.1, 4.14, 1.85, 0.36,
        sz=11, col=BLUE_L, align=PP_ALIGN.CENTER)

txt(s, "Q  &  A",
    0.6, 6.92, 8.8, 0.42, sz=18, col=BLUE_L,
    align=PP_ALIGN.CENTER)


# ── 저장 ─────────────────────────────────────────────────────
out = r"C:\Users\D_H_Kim\Desktop\crane_rl_dashboard-main\발표자료_크레인RL_v4.pptx"
prs.save(out)
print(f"저장 완료: {out}")
