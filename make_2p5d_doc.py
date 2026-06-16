# -*- coding: utf-8 -*-
"""2.5D(양중물 높이 z축) 적용 현황 정리 → Word(.docx) 생성.
실행:  python -X utf8 make_2p5d_doc.py
산출:  2.5D_적용현황.docx
"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = '맑은 고딕'
doc = Document()
doc.styles['Normal'].font.name = FONT
doc.styles['Normal'].font.size = Pt(10.5)
# 한글 글꼴이 동아시아 폰트로도 적용되도록
doc.styles['Normal'].element.rPr.rFonts.set(qn('w:eastAsia'), FONT)


def _set(run, bold=False, size=None, color=None, italic=False):
    run.font.name = FONT
    run.font.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)


def h1(t):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(18); p.paragraph_format.space_after = Pt(6)
    _set(p.add_run(t), bold=True, size=16, color=(0x1F, 0x49, 0x7D)); return p


def h2(t):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(4)
    _set(p.add_run(t), bold=True, size=13, color=(0x2E, 0x74, 0xB5)); return p


def body(t, indent=False):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.left_indent = Inches(0.3)
    _set(p.add_run(t), size=10.5); return p


def bullet(t):
    p = doc.add_paragraph(style='List Bullet'); p.paragraph_format.space_after = Pt(2)
    _set(p.add_run(t), size=10.5); return p


def code(t):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(6); p.paragraph_format.left_indent = Inches(0.3)
    r = p.add_run(t); r.font.name = 'Consolas'; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    return p


def _shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), hexcolor)
    tcPr.append(sh)


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = 'Table Grid'
    for i, htext in enumerate(headers):
        c = t.rows[0].cells[i]; _shade(c, '1F497D')
        para = c.paragraphs[0]; _set(para.add_run(htext), bold=True, size=10, color=(0xFF, 0xFF, 0xFF))
    for r in rows:
        cells = t.add_row().cells
        for i, val in enumerate(r):
            para = cells[i].paragraphs[0]; _set(para.add_run(str(val)), size=9.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ════════════════════════════════════════════════════════════════════
# 표지
# ════════════════════════════════════════════════════════════════════
title = doc.add_paragraph(); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
_set(title.add_run('크레인 RL 대시보드 — 2.5D(양중물 높이 z축) 적용 현황'), bold=True, size=20, color=(0x1F, 0x49, 0x7D))
sub = doc.add_paragraph(); sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
_set(sub.add_run('z(높이) → 붐 길이 → 정격하중 derating 으로 이어지는 2.5D 물리의 코드 적용 위치 일괄 정리'),
     size=11, color=(0x60, 0x60, 0x60))
doc.add_paragraph()

# ════════════════════════════════════════════════════════════════════
h1('1. 개요 — 여기서 "2.5D"란')
body('플레이/리플레이 화면과 좌표 조작은 2D(x, y)를 유지하되, 양중물에 높이 속성 z를 추가하여 '
     '정격하중 계산을 3차원적으로 처리하는 것을 2.5D라 한다. 모바일 크레인은 더 높이/멀리 닿을수록 붐을 길게 '
     '뽑아야 하고, 같은 수평반경이라도 붐이 길어지면 정격하중(들 수 있는 무게)이 줄어든다. 이 관계를 코드에 반영했다.')
h2('핵심 물리 모델')
body('수평반경 R, 높이 z(크레인 지면 기준 Δz)에 닿으려면 필요한 붐 슬랜트 길이:')
code('필요_붐_길이 = sqrt(R² + Δz²)')
body('이 길이를 커버하는 가장 짧은 붐(=용량이 가장 큰 붐)을 골라, 그 붐의 정격곡선에서 반경 R의 용량을 읽는다. '
     '높이가 높을수록 더 긴 붐이 강제되어 같은 반경에서도 용량이 깎인다. 붐이 닿지 못하면(Δz ≥ 최대붐) 양중 불가.')

# ════════════════════════════════════════════════════════════════════
h1('2. 데이터 모델 변경')
table(
    ['대상', '추가/변경된 필드', '의미'],
    [
        ['Lift (양중물)', 'z', '배치(서비스) 높이 (m). z_from/z_to를 단일 z로 통합'],
        ['Crane (크레인)', 'boom_len, ground_z', '붐 길이(m), 크레인 지면 높이(m)'],
        ['정격 모델', 'crane_capacity_chart', '붐길이×반경 2D 정격표 (1D 곡선 대체, 모든 시나리오 기본)'],
        ['학습 설정', 'lift_z_min, lift_z_max', '랜덤 생성 양중물 높이 범위'],
    ],
    widths=[1.6, 2.2, 3.4],
)

# ════════════════════════════════════════════════════════════════════
h1('3. 적용 위치 (완전 적용)')
body('z(높이)를 직접 읽고 결과를 바꾸는, 즉 "높이를 이해하는" 핵심 물리·데이터·학습 경로.')

h2('crane_core/env.py — 물리 계산의 핵심')
table(
    ['요소', '역할'],
    [
        ['Lift.z / Crane.boom_len, ground_z', '데이터클래스 필드'],
        ['_delta_z(crane, lift)', '크레인 지면 기준 유효 높이 Δz'],
        ['_boom_reach_radius()', '높이 고려한 최대 수평 도달반경 sqrt(boom²-Δz²)'],
        ['_normalize_capacity_chart()', '붐길이×반경 2D 정격표 정규화'],
        ['_capacity_at(radius, Δz)', '높이-인지 용량 조회 (슬랜트로 붐 선택)'],
        ['_max_radius_chart()', '무게+높이 기준 최대반경 (이분탐색)'],
        ['_lift_max_radius(crane, lift)', '무게·높이·붐 도달 통합 최대반경'],
        ['_sample_lift_z() / _lift_z_from_dict()', '랜덤 높이 샘플 / dict에서 z 읽기'],
        ['reset() · reset_layout()', '랜덤/앵커/외부레이아웃 생성 시 z·boom_len·ground_z 부여'],
        ['setup_target / candidate_outcome / outcome_for_setup', 'Δz 계산 → 용량·도달성·restricted 판정'],
        ['step() · apply_planned_event() 이벤트', "z, boomReachRadius, requiredBoomLen 기록"],
    ],
    widths=[3.0, 4.2],
)

h2('crane_core/scenarios.py — 시나리오 데이터')
bullet('DEFAULT_CAPACITY_CHART: 4단 붐(13/22/32/42m) 2D 정격표 — 모든 시나리오 기본 정격 모델')
bullet('_default_config(): 기본값으로 2D 정격표 + 높이 파라미터 주입')
bullet('_apply_tier_default_heights(): tier별 양중 높이 부여 — 튜토리얼 0m, 표준 0/4/8m, 전문가 무게반비례 4/10/16m')

h2('crane_db/storage.py — 사용자 시나리오 검증')
bullet('config 검증: crane_capacity_chart, crane_boom_len, lift_z_min, lift_z_max')
bullet('lift 검증: z (구 데이터 호환 위해 z_to/zTo/height 별칭 허용)')
bullet('crane 검증: boom_len')

h2('app.py — API')
bullet('/api/plan/run: 설정 키 crane_boom_len, lift_z_min, lift_z_max 허용')
bullet('2D 정격표 패스스루 (모델 cfg 또는 payload의 chart 우선순위 처리)')

h2('rl_trainer/config.yaml — RL 학습')
bullet('lift_z_min: 0, lift_z_max: 18 (학습 시 양중물 높이 무작위 생성)')
bullet('crane_capacity_chart: 4단 붐 2D 정격표 (1D 곡선 대체)')

# ════════════════════════════════════════════════════════════════════
h1('4. 부분 적용 / 미적용 (정직한 정리)')
body('"가능/불가 계산"은 높이를 완전히 이해하지만, 아래 네 곳은 높이를 직접 보지 못하거나(간접 반영) 2D로 남아 있다.')
table(
    ['위치', '상태', '설명'],
    [
        ['RL 관찰값 (observe / _fill_candidate_features)', '간접만',
         'z 명시 특성 없음. actual/maxRadius(높이로 줄어든 값)로만 간접 반영. 모델이 높이를 개념으로 직접 학습 못함. 보강 시 관찰차원 증가 → 재학습 필요'],
        ['간섭 판정 (risk_counts)', '2D 수평만',
         '수평거리·수평반경 합으로만 충돌 판정. 같은 xy·다른 높이도 충돌로 계산 (지면 풋프린트 기준이면 의도적일 수 있음)'],
        ['IRL 특성벡터 (irl_from_plays)', '간접만',
         '7차원에 높이 항목 없음. 높이는 결과(restricted→미완료/유휴)로만 간접 반영 (높이는 선호가 아닌 하드제약이라 타당할 수 있음)'],
        ['프론트엔드 (web/index.html)', '미적용(2D)',
         'z/boom 개념 0개. 클라이언트 정격 표시는 1D·수평만. 단, 실제 가능/불가 판정은 백엔드(2.5D)가 내리므로 플레이 정합성은 유지 — 시각 힌트만 2D'],
    ],
    widths=[2.4, 1.0, 3.8],
)

# ════════════════════════════════════════════════════════════════════
h1('5. 하위호환')
bullet('lift.z 미지정 시 0(평지) → 기존 2D와 동일')
bullet('crane_capacity_chart 미지정 시 기존 1D 곡선/무제약 동작')
bullet('구 데이터의 z_to/zTo 필드는 별칭으로 읽어 깨지지 않음 (신규는 단일 z 사용)')

# ════════════════════════════════════════════════════════════════════
h1('6. 검증')
body('전용 검증 스크립트 verify_25d.py로 다음을 확인함 (python -X utf8 verify_25d.py):')
bullet('정격표가 붐길이↑·반경↑ 방향으로 용량 단조감소')
bullet('같은 반경에서 높이↑ → 용량↓ (예: 반경 9m에서 z=0→33t, z=16→30t, z=28→24t)')
bullet('사람(고정 위치)은 height로 restricted, AI는 자동 재배치로 해결 (둘 다 물리적으로 타당)')
bullet('전 시나리오 109/109 양중 풀이 가능 (회귀 없음)')
bullet('학습 config로 랜덤 높이 생성 + 에피소드 정상 완주')

doc.add_paragraph()
note = doc.add_paragraph(); _set(note.add_run('※ 본 문서는 코드 기준 자동 정리본입니다. 파일/함수명은 안정 식별자 기준으로 표기했습니다.'),
                                 size=9, color=(0x80, 0x80, 0x80), italic=True)

OUT = '2.5D_적용현황.docx'
doc.save(OUT)
print('생성 완료:', OUT)
