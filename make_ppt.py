"""크레인 RL 프로젝트 발표 PPT 초안 생성 스크립트."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── 색상 팔레트 ──────────────────────────────────────────────
BLUE_DARK   = RGBColor(0x1A, 0x37, 0x6C)   # 제목 배경
BLUE_MID    = RGBColor(0x23, 0x5A, 0xB5)   # 강조
BLUE_LIGHT  = RGBColor(0xD6, 0xE4, 0xF7)   # 배경 연파랑
ORANGE      = RGBColor(0xE8, 0x7D, 0x1E)   # 포인트
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_DARK   = RGBColor(0x33, 0x33, 0x33)
GRAY_LIGHT  = RGBColor(0xF4, 0xF6, 0xF9)


def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, l, t, w, h, fill_color, line_color=None, line_width=None):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(l), Inches(t), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width or 1)
    else:
        shape.line.fill.background()
    return shape


def add_text_box(slide, text, l, t, w, h,
                 font_size=18, bold=False, color=GRAY_DARK,
                 align=PP_ALIGN.LEFT, wrap=True):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    txBox.word_wrap = wrap
    tf = txBox.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return txBox


def add_multiline(slide, lines, l, t, w, h,
                  font_size=15, color=GRAY_DARK, bold_first=False,
                  line_spacing=1.2):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    txBox.word_wrap = True
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(4)
        run = p.add_run()
        run.text = line
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        run.font.bold = (bold_first and i == 0)
    return txBox


def title_bar(slide, title, subtitle=None):
    """상단 파란 바 + 제목."""
    add_rect(slide, 0, 0, 10, 1.3, BLUE_DARK)
    add_text_box(slide, title, 0.3, 0.15, 9.4, 0.75,
                 font_size=28, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        add_text_box(slide, subtitle, 0.3, 0.82, 9.4, 0.38,
                     font_size=14, color=BLUE_LIGHT, align=PP_ALIGN.LEFT)


def section_box(slide, label, l, t, w, h):
    """이론/적용 구분 박스."""
    add_rect(slide, l, t, w, 0.38, BLUE_MID)
    add_text_box(slide, label, l + 0.1, t + 0.04, w - 0.2, 0.3,
                 font_size=13, bold=True, color=WHITE)


def arrow_box(slide, text, l, t, w, h, fill=BLUE_LIGHT, font_size=13):
    add_rect(slide, l, t, w, h, fill, BLUE_MID, 1.5)
    add_text_box(slide, text, l + 0.1, t + 0.05, w - 0.2, h - 0.1,
                 font_size=font_size, color=BLUE_DARK, align=PP_ALIGN.CENTER, bold=True)


# ════════════════════════════════════════════════════════════════
prs = Presentation()
prs.slide_width  = Inches(10)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]   # 완전 빈 레이아웃


# ── SLIDE 1: 표지 ──────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, BLUE_DARK)

add_rect(s, 0, 2.8, 10, 0.08, ORANGE)   # 구분선

add_text_box(s, "크레인 스케줄링 AI 자동화 시스템",
             0.6, 1.5, 8.8, 1.1,
             font_size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

add_text_box(s, "Multi-Agent Reinforcement Learning + Inverse RL + Bayesian Optimization",
             0.6, 3.0, 8.8, 0.6,
             font_size=16, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)

add_text_box(s, "사람의 선호를 학습해 현장 맞춤형 크레인 스케줄링 AI를 자동 생성하는 파이프라인",
             0.6, 3.7, 8.8, 0.8,
             font_size=14, color=GRAY_LIGHT, align=PP_ALIGN.CENTER)

add_text_box(s, "2026",
             0.6, 6.6, 8.8, 0.5,
             font_size=13, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)


# ── SLIDE 2: 문제 정의 ─────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "우리가 만든 것", "크레인 스케줄링 자동화")

add_text_box(s, "❓ 기존의 문제",
             0.4, 1.5, 4.0, 0.4, font_size=15, bold=True, color=BLUE_DARK)
add_multiline(s, [
    "• 현장 관리자가 수동으로 크레인 작업 배정",
    "• 크레인 3대 × 양중 24개 → 수백만 가지 조합",
    "• 경험에 의존 → 비효율 & 간섭 사고 위험",
], 0.4, 1.9, 4.2, 1.8, font_size=14, color=GRAY_DARK)

add_text_box(s, "✅ 우리의 해결책",
             5.2, 1.5, 4.4, 0.4, font_size=15, bold=True, color=BLUE_MID)
add_multiline(s, [
    "• 사람 플레이 데이터로 선호 학습 (IRL)",
    "• 보상 함수 자동 최적화 (Optuna)",
    "• 멀티에이전트 강화학습으로 AI 생성 (MAPPO)",
    "• 대시보드에서 원클릭 실행 및 시연",
], 5.2, 1.9, 4.4, 2.0, font_size=14, color=GRAY_DARK)

add_rect(s, 0.4, 4.1, 9.2, 0.06, ORANGE)
add_text_box(s,
             "현장 레이아웃을 입력하면 → AI가 최적 크레인 스케줄을 자동 생성",
             0.4, 4.3, 9.2, 0.6,
             font_size=16, bold=True, color=BLUE_DARK, align=PP_ALIGN.CENTER)


# ── SLIDE 3: 전체 워크플로우 ───────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "전체 워크플로우", "파이프라인 개요")

boxes = [
    ("① 사람 플레이\n데이터 수집",   1.0),
    ("② IRL\n사람 선호 역추정",      2.8),
    ("③ Optuna\n보상 계수 탐색",     4.6),
    ("④ MAPPO\n강화학습",           6.4),
    ("⑤ 현장\n스케줄링",            8.2),
]
for label, x in boxes:
    arrow_box(s, label, x - 0.7, 2.0, 1.55, 1.3, font_size=12)

# 화살표 텍스트
for x in [2.0, 3.8, 5.6, 7.4]:
    add_text_box(s, "→", x, 2.5, 0.5, 0.4, font_size=20,
                 bold=True, color=BLUE_MID, align=PP_ALIGN.CENTER)

# 하단 설명
details = [
    ("게임 UI로\n궤적 수집", 0.3),
    ("Bradley-Terry\n로지스틱 회귀", 2.1),
    ("베이지안\n최적화 60 trial", 3.9),
    ("PPO 기반\n다중 에이전트", 5.7),
    ("그리디 정책\n실행", 7.5),
]
for txt, x in details:
    add_text_box(s, txt, x, 3.55, 1.8, 0.8,
                 font_size=11, color=GRAY_DARK, align=PP_ALIGN.CENTER)

add_rect(s, 0.3, 4.6, 9.4, 0.06, BLUE_LIGHT)
add_text_box(s,
             "IRL이 '채점 기준(가중치 w)'을 만들면, Optuna가 그 기준으로 최고점 내는 '보상 계수'를 탐색, MAPPO가 그 보상으로 학습",
             0.3, 4.8, 9.4, 0.7, font_size=12, color=GRAY_DARK, align=PP_ALIGN.CENTER)


# ── SLIDE 4: MAPPO 이론 ────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "MAPPO — 이론", "Multi-Agent Proximal Policy Optimization")

section_box(s, "PPO란?", 0.3, 1.45, 4.3, 0.38)
add_multiline(s, [
    "• 정책(Policy)을 너무 크게 바꾸지 않도록",
    "  clip ratio로 업데이트 보폭 제한",
    "• 안정적 학습 + 빠른 수렴",
    "• 수식: L = min(r·A,  clip(r, 1-ε, 1+ε)·A)",
], 0.3, 1.9, 4.3, 1.8, font_size=13, color=GRAY_DARK)

section_box(s, "Multi-Agent로 확장 (MAPPO)", 4.8, 1.45, 4.9, 0.38)
add_multiline(s, [
    "• 크레인 1대 = 에이전트 1개 (Actor)",
    "• 중앙 비평가(Centralized Critic)",
    "  → 모든 크레인의 전체 상태를 보고 판단",
    "• 파라미터 공유: 모든 크레인이 같은 Actor 공유",
], 4.8, 1.9, 4.9, 1.8, font_size=13, color=GRAY_DARK)

# 구조 그림 (텍스트 박스로 표현)
add_rect(s, 0.3, 3.9, 9.4, 2.4, GRAY_LIGHT, BLUE_LIGHT, 1)
add_text_box(s, "MAPPO 구조",
             0.5, 3.95, 2.0, 0.35, font_size=12, bold=True, color=BLUE_DARK)

for i, (label, x) in enumerate([("크레인 C1\n(Actor)", 0.5),
                                  ("크레인 C2\n(Actor)", 2.8),
                                  ("크레인 C3\n(Actor)", 5.1)]):
    add_rect(s, x, 4.35, 1.8, 0.85, BLUE_LIGHT, BLUE_MID, 1.5)
    add_text_box(s, label, x+0.1, 4.45, 1.6, 0.65,
                 font_size=12, color=BLUE_DARK, align=PP_ALIGN.CENTER, bold=True)

add_rect(s, 7.1, 4.35, 2.4, 0.85, RGBColor(0xFF,0xE0,0xB2), ORANGE, 1.5)
add_text_box(s, "중앙 Critic\n(전체 상태 입력)",
             7.1, 4.45, 2.4, 0.65,
             font_size=12, color=RGBColor(0x7A,0x3B,0x00), align=PP_ALIGN.CENTER, bold=True)

add_text_box(s, "각 Actor → 행동 선택 (다음 양중 배정)\n중앙 Critic → 전체 상태 보고 가치 판단 → 학습 신호 제공",
             0.5, 5.35, 9.0, 0.7, font_size=12, color=GRAY_DARK)


# ── SLIDE 5: MAPPO 적용 ────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "MAPPO — 프로젝트 적용", "크레인 스케줄링에 어떻게 적용했나")

section_box(s, "상태 / 행동 / 보상 정의", 0.3, 1.45, 9.4, 0.38)

cols = [
    ("상태 (State)", [
        "• 각 크레인의 위치, 가용 시간",
        "• 남은 양중 목록",
        "• 상위 K개 후보 정보",
    ], 0.3),
    ("행동 (Action)", [
        "• 후보 K개 중 하나 선택",
        "• 어떤 양중을 다음에 할지",
        "• 마스킹으로 불가행동 제거",
    ], 3.5),
    ("보상 (Reward)", [
        "• r_single: 작업 완료 +보상",
        "• r_all: 전체 완료 +보상",
        "• p_idle: 유휴 -패널티",
        "• p_inter: 간섭 -패널티",
    ], 6.7),
]
for title, items, x in cols:
    add_text_box(s, title, x, 2.0, 3.0, 0.38,
                 font_size=13, bold=True, color=BLUE_MID)
    add_multiline(s, items, x, 2.4, 3.0, 1.8, font_size=12, color=GRAY_DARK)

section_box(s, "학습 설정", 0.3, 4.35, 9.4, 0.38)
add_multiline(s, [
    "• 에피소드 300회  |  hidden_dim 128  |  γ=0.92  |  GAE λ=0.95",
    "• 커리큘럼 학습: L1(2크레인 12양중) → L2(3크레인 24양중) → L3(4크레인 36양중)",
    "• 도메인 랜덤화: 매 에피소드 크레인/양중 위치 ±5m 변동 → 현장 변화에 강인",
    "• Seen / Validation / Unseen 분리로 과적합 방지",
], 0.3, 4.8, 9.4, 1.8, font_size=13, color=GRAY_DARK)


# ── SLIDE 6: IRL 이론 ──────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Bradley-Terry IRL — 이론", "Inverse Reinforcement Learning")

section_box(s, "역강화학습이란?", 0.3, 1.45, 9.4, 0.38)
add_multiline(s, [
    "• 일반 RL: 보상 함수가 주어짐 → 정책 학습",
    "• IRL:  전문가 행동이 주어짐 → 보상 함수 역추정",
    "• 핵심 질문: '이 사람은 무엇을 최적화하려고 이렇게 행동했는가?'",
], 0.3, 1.9, 9.4, 1.1, font_size=14, color=GRAY_DARK)

section_box(s, "Bradley-Terry 모델", 0.3, 3.15, 4.6, 0.38)
add_multiline(s, [
    "쌍별 비교로 선호 확률 모델링:",
    "",
    "P(A가 B보다 좋음) = σ(w · (φ_A − φ_B))",
    "",
    "φ = [완료율, makespan, 간섭, job균형, time균형]",
    "w = 학습할 가중치 벡터",
    "σ = 시그모이드 함수",
], 0.3, 3.6, 4.6, 2.5, font_size=13, color=GRAY_DARK)

section_box(s, "학습 방법 (뉴턴법 로지스틱 회귀)", 5.1, 3.15, 4.6, 0.38)
add_multiline(s, [
    "목표: w가 최대화할수록",
    "      사람이 이길 확률이 높아짐",
    "",
    "① 선호 쌍 생성: x = φ_사람 − φ_AI",
    "② 레이블: y = 1 (사람이 이겼다)",
    "③ 뉴턴법 800번 반복으로 w 학습",
    "④ 부트스트랩 500회 → 신뢰구간",
], 5.1, 3.6, 4.6, 2.5, font_size=13, color=GRAY_DARK)


# ── SLIDE 7: IRL 적용 ──────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Bradley-Terry IRL — 프로젝트 적용", "사람 플레이에서 선호 가중치 추정")

section_box(s, "데이터 수집 및 피처 추출", 0.3, 1.45, 4.5, 0.38)
add_multiline(s, [
    "1. 사람이 웹 대시보드에서 크레인 게임 플레이",
    "2. 궤적을 5차원 피처 벡터로 변환:",
    "",
    "   φ = [완료율, makespan점수, 간섭점수,",
    "         job균형, time균형]  ← 각 0~1",
    "",
    "3. AI 휴리스틱 기준선과 선호 쌍 구성",
    "   x = φ_사람 − φ_AI",
], 0.3, 1.9, 4.5, 2.8, font_size=13, color=GRAY_DARK)

section_box(s, "IRL 결과 예시", 5.0, 1.45, 4.7, 0.38)

weights_data = [
    ("completion",       "완료율",    20),
    ("makespan",         "작업속도",  35),
    ("softInterference", "간섭 최소", 25),
    ("jobBalance",       "작업균형",  11),
    ("timeBalance",      "시간균형",   9),
]
y_start = 1.9
for i, (key, kor, val) in enumerate(weights_data):
    y = y_start + i * 0.52
    add_text_box(s, f"{kor}", 5.0, y, 1.5, 0.4, font_size=12, color=GRAY_DARK)
    bar_w = val / 100.0 * 2.8
    add_rect(s, 6.6, y + 0.05, bar_w, 0.32, BLUE_MID)
    add_text_box(s, f"{val}%", 6.6 + bar_w + 0.08, y, 0.6, 0.4,
                 font_size=12, bold=True, color=BLUE_DARK)

add_text_box(s, "→ 사람은 작업속도(makespan)를 가장 중요하게 여김",
             5.0, 4.65, 4.7, 0.45, font_size=12, bold=True, color=ORANGE)

section_box(s, "다음 단계로 전달", 0.3, 4.85, 9.4, 0.38)
add_text_box(s,
             "이 가중치(w)가 Optuna의 채점 기준으로 사용됨 → \"사람 선호 기준으로 가장 좋은 보상 계수 찾기\"",
             0.3, 5.3, 9.4, 0.55, font_size=13, color=GRAY_DARK)


# ── SLIDE 8: Optuna 이론 ───────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Optuna 베이지안 최적화 — 이론", "보상 함수 자동 탐색")

section_box(s, "왜 Optuna가 필요한가?", 0.3, 1.45, 9.4, 0.38)
add_multiline(s, [
    "• IRL 가중치 w = 최종 결과를 채점하는 기준 (게임 끝난 후 평가)",
    "• RL 학습엔 매 스텝마다 즉각적인 보상 신호(r_single, p_idle ...)가 별도로 필요",
    "• 이 7개 보상 계수를 손으로 정하면 현장마다 다르고 비효율 → 자동 탐색 필요",
], 0.3, 1.9, 9.4, 1.0, font_size=13, color=GRAY_DARK)

section_box(s, "베이지안 최적화 (TPE)", 0.3, 3.05, 4.5, 0.38)
add_multiline(s, [
    "• 랜덤 탐색: 매번 무작위로 시도",
    "• 베이지안: 이전 결과를 보고",
    "  좋은 구간에 집중 탐색",
    "",
    "• TPESampler:",
    "  trial 1~20: 랜덤 탐색 (정보 수집)",
    "  trial 21~60: 스마트 탐색",
    "",
    "• MedianPruner: 나쁜 trial 조기 종료",
], 0.3, 3.5, 4.5, 2.6, font_size=13, color=GRAY_DARK)

section_box(s, "탐색 대상 보상 계수 7개", 5.0, 3.05, 4.7, 0.38)
reward_params = [
    ("r_single",     "작업 1개 완료",   "1.0 ~ 50.0",  True),
    ("r_all",        "전체 완료",        "10 ~ 500",    True),
    ("r_same",       "반경 연속",        "0.1 ~ 20.0",  True),
    ("p_idle",       "유휴 패널티",      "-5.0 ~ 0",    False),
    ("p_inter_soft", "간섭 패널티",      "-10 ~ 0",     False),
    ("p_time",       "시간 패널티",      "-1.0 ~ 0",    False),
    ("p_move",       "이동 패널티",      "-0.5 ~ 0",    False),
]
for i, (key, desc, rng, is_pos) in enumerate(reward_params):
    y = 3.5 + i * 0.37
    color = BLUE_MID if is_pos else RGBColor(0xC0, 0x39, 0x2B)
    add_text_box(s, f"{key}", 5.0, y, 1.7, 0.32, font_size=11, bold=True, color=color)
    add_text_box(s, f"{desc}  [{rng}]", 6.75, y, 2.9, 0.32, font_size=11, color=GRAY_DARK)


# ── SLIDE 9: Optuna 적용 ───────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "Optuna — 프로젝트 적용", "60번의 trial로 최적 보상 계수 탐색")

section_box(s, "1번 trial 흐름", 0.3, 1.45, 9.4, 0.38)

steps = [
    ("보상 계수\n샘플링", "r_single=38\nr_all=210\np_idle=-1.2\n..."),
    ("MAPPO\n학습", "300 에피소드\n± 5m 지터 환경"),
    ("현장\n실행", "학습된 모델로\n그리디 1회 실행"),
    ("IRL 기준\n채점", "w 가중치 적용\ntotalScore 계산"),
    ("Optuna\n보고", "점수 기록\n다음 trial 개선"),
]
for i, (title, detail) in enumerate(steps):
    x = 0.3 + i * 1.88
    add_rect(s, x, 2.0, 1.7, 0.55, BLUE_MID)
    add_text_box(s, title, x+0.05, 2.05, 1.6, 0.45,
                 font_size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_rect(s, x, 2.6, 1.7, 0.9, GRAY_LIGHT, BLUE_LIGHT, 1)
    add_text_box(s, detail, x+0.07, 2.65, 1.56, 0.8,
                 font_size=10, color=GRAY_DARK, align=PP_ALIGN.CENTER)
    if i < 4:
        add_text_box(s, "→", x+1.72, 2.25, 0.2, 0.4,
                     font_size=16, bold=True, color=BLUE_MID, align=PP_ALIGN.CENTER)

add_text_box(s, "× 60회 반복 (warm-start: 이전 best 모델에서 시작)",
             0.3, 3.6, 9.4, 0.4, font_size=13, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)

section_box(s, "최종 결과", 0.3, 4.1, 9.4, 0.38)
add_multiline(s, [
    "• 60 trial 중 totalScore 최고인 보상 계수 조합 선택 → best.json 저장",
    "• 선택된 보상 계수로 최종 MAPPO 모델 학습 → 현장 배포",
    "• IRL 가중치(채점 기준) + Optuna(보상 계수 탐색) = 사람 선호 반영된 AI",
], 0.3, 4.55, 9.4, 1.3, font_size=13, color=GRAY_DARK)


# ── SLIDE 10: 검증 및 결과 ─────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, WHITE)
title_bar(s, "검증 구조 및 결과", "Seen / Validation / Unseen")

section_box(s, "3단계 평가 구조 (과적합 방지)", 0.3, 1.45, 9.4, 0.38)

eval_items = [
    ("Seen\n(시드 101~200)", "학습 중 반복 노출\nbest 체크포인트 선택 기준", BLUE_LIGHT),
    ("Validation\n(시드 201~220)", "학습 중 미노출\nbest 선택 시 70% 비중 반영", RGBColor(0xE8,0xF5,0xE9)),
    ("Unseen\n(시드 301~330)", "학습/선택 전혀 미노출\n실제 실력 측정 (가장 중요)", RGBColor(0xFF,0xF3,0xE0)),
]
for i, (label, desc, color) in enumerate(eval_items):
    x = 0.4 + i * 3.1
    add_rect(s, x, 2.0, 2.8, 1.5, color, BLUE_MID, 1.5)
    add_text_box(s, label, x+0.1, 2.1, 2.6, 0.6,
                 font_size=13, bold=True, color=BLUE_DARK, align=PP_ALIGN.CENTER)
    add_text_box(s, desc, x+0.1, 2.72, 2.6, 0.65,
                 font_size=11, color=GRAY_DARK, align=PP_ALIGN.CENTER)

add_text_box(s, "낮을수록 좋음 (makespan = 작업 완료까지 걸린 시간, 단위: 분)",
             0.3, 3.65, 9.4, 0.38, font_size=12, color=GRAY_DARK, align=PP_ALIGN.CENTER)

section_box(s, "최근 모델 비교", 0.3, 4.1, 9.4, 0.38)

headers = ["모델", "에피소드", "Best (분)", "Validation (분)", "Unseen (분)"]
rows = [
    ["run_20260519_173831", "100",  "253.3", "317.2", "331.7"],
    ["run_20260519_172426", "100",  "254.6", "319.5", "342.4"],
    ["run_20260519_171823", "1000", "243.1", "324.3", "360.7"],
    ["run_20260519_130749", "1",    "314.7", "288.3", "309.2 ★"],
]
col_x = [0.3, 2.7, 4.3, 5.9, 7.7]
col_w = [2.3, 1.4, 1.4, 1.7, 1.7]
y = 4.55
for j, h in enumerate(headers):
    add_rect(s, col_x[j], y, col_w[j], 0.35, BLUE_DARK)
    add_text_box(s, h, col_x[j]+0.05, y+0.04, col_w[j]-0.1, 0.28,
                 font_size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
for ri, row in enumerate(rows):
    y2 = 4.9 + ri * 0.34
    bg = GRAY_LIGHT if ri % 2 == 0 else WHITE
    for j, val in enumerate(row):
        add_rect(s, col_x[j], y2, col_w[j], 0.32, bg, BLUE_LIGHT, 0.5)
        c = ORANGE if "★" in val else GRAY_DARK
        add_text_box(s, val, col_x[j]+0.05, y2+0.04, col_w[j]-0.1, 0.25,
                     font_size=10, color=c, align=PP_ALIGN.CENTER)


# ── SLIDE 11: 시연 ─────────────────────────────────────────────
s = prs.slides.add_slide(blank)
set_bg(s, BLUE_DARK)

add_rect(s, 0, 3.1, 10, 0.08, ORANGE)

add_text_box(s, "LIVE DEMO",
             0.5, 1.2, 9.0, 1.2,
             font_size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

add_text_box(s, "크레인 스케줄링 AI 대시보드 시연",
             0.5, 2.5, 9.0, 0.55,
             font_size=20, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)

add_multiline(s, [
    "① 현장 레이아웃 입력 (크레인 / 양중 위치)",
    "② AI 스케줄 생성 및 시각화",
    "③ 사람 플레이 vs AI 성능 비교",
], 2.5, 3.4, 5.0, 1.8,
    font_size=16, color=GRAY_LIGHT)

add_text_box(s, "Q & A",
             0.5, 6.5, 9.0, 0.55,
             font_size=18, color=BLUE_LIGHT, align=PP_ALIGN.CENTER)


# ── 저장 ───────────────────────────────────────────────────────
out = r"C:\Users\D_H_Kim\Desktop\crane_rl_dashboard-main\발표자료_크레인RL.pptx"
prs.save(out)
print(f"저장 완료: {out}")
