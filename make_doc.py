from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

# ── 기본 스타일 ──────────────────────────────────────────
style = doc.styles['Normal']
style.font.name = '맑은 고딕'
style.font.size = Pt(10.5)

def set_font(run, bold=False, size=None, color=None):
    run.font.name = '맑은 고딕'
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)

def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_font(run, bold=True, size=16, color=(0x1F, 0x49, 0x7D))
    return p

def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_font(run, bold=True, size=13, color=(0x2E, 0x74, 0xB5))
    return p

def h3(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_font(run, bold=True, size=11, color=(0x40, 0x40, 0x40))
    return p

def body(text, indent=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.left_indent = Inches(0.3)
    run = p.add_run(text)
    set_font(run, size=10.5)
    return p

def bullet(text):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_font(run, size=10.5)
    return p

def quote(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.space_after = Pt(4)
    shading = OxmlElement('w:pPr')
    run = p.add_run(text)
    set_font(run, size=10, color=(0x44, 0x44, 0x44))
    run.italic = True
    return p

def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for run in hdr[i].paragraphs[0].runs:
            run.font.bold = True
            run.font.size = Pt(10)
            run.font.name = '맑은 고딕'
        hdr[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        tc = hdr[i]._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:fill'), '2E74B5')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:val'), 'clear')
        tcPr.append(shd)
    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1].cells
        for c_idx, cell_text in enumerate(row_data):
            row[c_idx].text = cell_text
            for run in row[c_idx].paragraphs[0].runs:
                run.font.size = Pt(10)
                run.font.name = '맑은 고딕'
        if r_idx % 2 == 0:
            for c_idx in range(len(row_data)):
                tc = row[c_idx]._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement('w:shd')
                shd.set(qn('w:fill'), 'DEEAF1')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:val'), 'clear')
                tcPr.append(shd)
    doc.add_paragraph()
    return table

# ════════════════════════════════════════════════════════
# 표지
# ════════════════════════════════════════════════════════
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.paragraph_format.space_before = Pt(40)
title.paragraph_format.space_after = Pt(10)
r = title.add_run('크레인 RL 대시보드\n전체 내용 설명서')
r.font.name = '맑은 고딕'
r.font.size = Pt(22)
r.bold = True
r.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.paragraph_format.space_after = Pt(40)
rs = sub.add_run('다중 크레인 양중 스케줄링을 위한 PyTorch Curriculum MAPPO 강화학습 시스템')
rs.font.name = '맑은 고딕'
rs.font.size = Pt(12)
rs.font.color.rgb = RGBColor(0x44, 0x72, 0xC4)

doc.add_page_break()

# ════════════════════════════════════════════════════════
# 1. 이게 뭘 만든 건가요?
# ════════════════════════════════════════════════════════
h1('1. 이게 뭘 만든 건가요?')
body('한 줄 요약: 건설 현장에서 여러 크레인이 여러 물건을 들어올려야 할 때, '
     '"어떤 크레인이 어떤 순서로 어떤 작업을 하면 가장 빨리 끝나는가?"를 AI(강화학습)가 '
     '스스로 학습하도록 만든 시스템입니다.')

h2('왜 이게 필요한가요?')
body('플랜트/EPC 공사 현장을 상상해보세요. 크레인 3대가 있고, 들어올려야 할 철골이나 '
     '장비(양중물)가 24개 있습니다. 각 크레인이 어떤 순서로 일하면 가장 빨리 전부 끝낼 수 있을까요?')

bullet('사람이 직접 짜면: 경험에 의존, 시간 오래 걸림, 최적이라는 보장 없음')
bullet('기존 컴퓨터 방법(Nearest heuristic): "지금 내 위치에서 가장 가까운 작업부터"라는 단순 규칙')
bullet('이 연구: AI가 수백 번 시뮬레이션을 반복하면서 더 좋은 방법을 스스로 터득')

# ════════════════════════════════════════════════════════
# 2. 강화학습
# ════════════════════════════════════════════════════════
h1('2. 강화학습(RL)이 뭔가요?')
body('게임을 배우는 방식과 같습니다.')
quote('아이가 자전거를 배울 때: 타보고 → 넘어지면 "아 이건 안 되는구나" → 다시 시도 → 점점 잘 타게 됨')
body('강화학습도 같습니다:')
bullet('Agent(에이전트) = AI (여기서는 크레인)')
bullet('Environment(환경) = 크레인 작업 시뮬레이터')
bullet('Action(행동) = 어떤 양중 작업을 선택할지')
bullet('Reward(보상) = 작업을 잘 마치면 점수 +, 충돌하거나 낭비하면 점수 -')
bullet('학습 = 점수를 최대로 받는 방법을 스스로 찾아가는 과정')

# ════════════════════════════════════════════════════════
# 3. MAPPO
# ════════════════════════════════════════════════════════
h1('3. MAPPO가 뭔가요?')
body('MAPPO = Multi-Agent PPO (다중 에이전트 강화학습)')
body('이 프로젝트에서는 크레인이 여러 대(2~4대)입니다. 크레인 1대 = AI 1개(에이전트 1개)입니다. '
     '여러 AI가 동시에 협력해서 행동해야 하므로 "다중 에이전트" 방식이 필요합니다.')

add_table(
    ['구성요소', '역할', '비유'],
    [
        ['Actor', '각 크레인이 "다음에 뭘 할지" 결정', '현장 작업자'],
        ['Critic', '전체 상황을 보고 "지금 이 결정이 좋은가" 평가', '현장 감독관'],
    ]
)
body('핵심 포인트: Actor는 자기 크레인 주변만 보지만, Critic은 모든 크레인의 전체 상황을 봅니다. '
     '덕분에 크레인들이 서로를 고려하면서 행동을 학습합니다.')

# ════════════════════════════════════════════════════════
# 4. Curriculum
# ════════════════════════════════════════════════════════
h1('4. Curriculum 학습이 뭔가요?')
body('사람이 공부할 때와 같습니다.')
quote('수학을 배울 때: 덧셈 → 뺄셈 → 곱셈 → 나눗셈 순서로 배우지, 처음부터 미적분을 배우지 않음')
body('이 프로젝트도 3단계로 나눠서 학습합니다:')

add_table(
    ['단계', '크레인 수', '양중 작업 수', '의미'],
    [
        ['Level 1', '2대', '12개', '쉬운 문제로 기초 학습'],
        ['Level 2', '3대', '24개', '중간 난이도'],
        ['Level 3', '4대', '36개', '어려운 문제에 도전'],
    ]
)
body('중요한 점: 각 단계를 처음부터 다시 배우는 게 아니라, 이전 단계에서 배운 내용을 이어받아서 '
     '더 어려운 문제에 적응합니다.')

# ════════════════════════════════════════════════════════
# 5. 환경 작동 방식
# ════════════════════════════════════════════════════════
h1('5. 환경이 어떻게 작동하나요?')

h2('크레인이 작업을 선택하는 방법: Candidate-K')
body('매 순간 크레인은 전체 남은 작업 중에서 K개(기본값: K=5) 후보만 골라서 그 중 하나를 선택합니다.')
quote('식당에서 메뉴를 고를 때: 100가지 메뉴를 다 읽지 않고 오늘의 추천 5개 중에서 고르는 것과 같습니다.')

h2('안전 처리 (충돌 방지)')
add_table(
    ['종류', '설명', '처리 방식'],
    [
        ['Hard overlap', '실제 양중 반경이 겹침 → 진짜 위험', '아예 선택 불가능하게 차단 (HardMask)'],
        ['Soft overlap', '작업 반경이 좀 겹침 → 주의 필요', '점수를 깎는 방식으로 페널티'],
    ]
)
body('HardMask는 "위험한 행동을 AI가 선택조차 못하게 막은 횟수"입니다. '
     '이게 높다고 나쁜 게 아니라, 오히려 안전 필터가 잘 작동하고 있다는 증거입니다.')

h2('제한 구역 (Restricted Zone) — 최신 기능')
body('현실 공사 현장에는 크레인이 들어가면 안 되는 구역이 있습니다. 최신 모델에서 이 기능이 추가되었습니다:')
bullet('no_restricted: 제한 구역 없음')
bullet('single_restricted: 제한 구역 1개')
bullet('multi_restricted: 제한 구역 여러 개')
body('제한 구역이 있으면 크레인이 우회(detour)해야 하므로 시간이 더 걸리지만, '
     '모델이 이를 피하면서도 효율적으로 작업하도록 학습합니다.')

# ════════════════════════════════════════════════════════
# 6. 보상 설계
# ════════════════════════════════════════════════════════
h1('6. 보상(Reward) 설계')
body('AI가 뭘 잘하면 점수를 받고, 뭘 못하면 깎이는지입니다:')
add_table(
    ['항목', '내용', '점수'],
    [
        ['양중 1개 완료', '작업 하나 끝냄', '+점수'],
        ['전체 완료', '모든 작업 끝냄', '+큰 점수'],
        ['같은 위치 반복 작업', '크레인 이동 없이 연속 작업', '+점수'],
        ['Idle (놀고 있음)', '크레인이 아무것도 안 함', '-점수'],
        ['Soft overlap', '작업 반경 겹침', '-점수'],
        ['이동 거리', '크레인이 많이 이동', '-점수 (pMove = -0.02/m)'],
        ['시간 초과', 'makespan 길어짐', '-점수'],
    ]
)

# ════════════════════════════════════════════════════════
# 7. Validation-aware
# ════════════════════════════════════════════════════════
h1('7. Validation-aware Checkpoint 선택이 뭔가요?')
body('학습 중 "어떤 시점의 모델이 가장 좋은가"를 고르는 방법입니다.')
body('문제: 학습 데이터에서만 잘하고, 새로운 데이터에서는 못하는 모델(과적합)을 피해야 합니다.')
body('해결책: 세 종류의 데이터를 분리해서 관리합니다:')

add_table(
    ['데이터 종류', 'Seed 범위', '용도'],
    [
        ['Train', '101~140', '학습에 사용'],
        ['Seen', '101~110', '학습 중 성능 확인'],
        ['Validation', '201~220', '최적 모델 선택 기준'],
        ['Unseen (Test)', '301~330', '최종 성능 평가'],
    ]
)
body('모델 선택 공식:')
body('점수 = (Seen makespan × 0.3) + (Validation makespan × 0.7) + 2.0 × max(0, Validation MAPPO − Validation Nearest)', indent=True)
body('Validation을 더 높게 가중치(0.7)를 주는 이유: 본 적 없는 상황에서도 잘하는 모델을 뽑기 위해서입니다.')

# ════════════════════════════════════════════════════════
# 8. 최종 성능 결과
# ════════════════════════════════════════════════════════
h1('8. 최종 성능 결과')
h2('핵심 지표 이해')
bullet('Makespan: 모든 작업이 끝나는 총 시간 (낮을수록 좋음)')
bullet('Nearest: 비교 대상인 기존 방법 ("가장 가까운 것부터")')
bullet('Completion: 작업 완료율 (100%가 목표)')
bullet('Executed hard overlap: 실제 충돌 발생 횟수 (반드시 0이어야 함)')

h2('결과 요약')
body('모든 레벨에서 완료율 100%, 충돌 0회를 달성하면서 Nearest보다 빠릅니다:')
add_table(
    ['Level', '조건', 'MAPPO', 'Nearest', '개선율'],
    [
        ['L1 (2C/12L)', 'Unseen', '232.4', '241.1', '+3.6%'],
        ['L2 (3C/24L)', 'Validation', '317.3', '355.5', '+10.7%'],
        ['L2 (3C/24L)', 'Unseen', '322.9', '338.0', '+4.5%'],
        ['L3 (4C/36L)', 'Unseen', '374.0', '399.5', '+6.4%'],
    ]
)
body('Unseen이 중요한 이유: 학습할 때 본 적 없는 새 시나리오에서도 잘 된다는 의미입니다. '
     '즉, 암기가 아닌 진짜 학습이 된 것입니다.')

# ════════════════════════════════════════════════════════
# 9. Auto Reward Optimization
# ════════════════════════════════════════════════════════
h1('9. 자동 보상 계수 탐색 (Auto Reward Optimization) — 최신 기능')
body('보상 설계의 7개 숫자를 사람이 직접 튜닝하지 않고 AI가 자동으로 찾아주는 기능입니다.')
body('탐색 대상 계수: r_single, r_all, r_same, p_idle, p_inter_soft, p_time, p_move')

h2('작동 방식')
bullet('① 현장 레이아웃(site.json)을 입력')
bullet('② Optuna(AI 하이퍼파라미터 탐색 도구)가 30번의 시도(trial)를 반복')
bullet('③ 매 시도마다: 보상 계수 선택 → 전체 학습 → 현장에서 평가 → 점수 반환')
bullet('④ 가장 좋은 점수의 계수 조합을 best.json으로 저장')

body('이게 왜 중요한가? 실제 현장마다 중요한 게 다릅니다. A 현장은 이동 거리가 중요하고, '
     'B 현장은 makespan이 더 중요할 수 있습니다. 이 기능을 쓰면 현장별 맞춤 최적화가 가능합니다.')

# ════════════════════════════════════════════════════════
# 10. 대시보드
# ════════════════════════════════════════════════════════
h1('10. 대시보드가 하는 일')
body('대시보드(Start.bat으로 실행)는 브라우저에서 다음을 할 수 있는 UI입니다:')
add_table(
    ['기능', '설명'],
    [
        ['학습 실행', 'Python 없이 버튼으로 RL 학습 시작'],
        ['결과 비교', 'MAPPO vs Nearest vs Random 성능 표'],
        ['Replay', '크레인이 실제로 어떻게 움직였는지 애니메이션으로 재생'],
        ['Level 선택', 'L1/L2/L3 결과를 탭으로 전환'],
        ['Seen/Validation/Unseen', '데이터 분할별 결과 확인'],
    ]
)

# ════════════════════════════════════════════════════════
# 11. 한계와 앞으로의 방향
# ════════════════════════════════════════════════════════
h1('11. 한계와 앞으로의 방향')

h2('현재 한계')
bullet('크레인 종류가 50톤 모바일 크레인으로 고정')
bullet('양중 시간이 고정값 (실제로는 무게·날씨 등에 따라 다름)')
bullet('지반 조건, 작업 허가, 자재 반입 동선 등 실제 현장 제약 미반영')

h2('다음 단계')
bullet('다양한 크레인 타입 지원')
bullet('양중 시간 분포화')
bullet('현장별 자동 보상 튜닝(Auto Reward Opt) 고도화')
bullet('실제 프로젝트 데이터로 검증')

# ════════════════════════════════════════════════════════
# 12. 용어 정리
# ════════════════════════════════════════════════════════
h1('12. 핵심 용어 정리')
add_table(
    ['용어', '쉬운 설명'],
    [
        ['MAPPO', '여러 AI가 함께 학습하는 강화학습 알고리즘'],
        ['Makespan', '모든 작업이 끝나는 총 시간'],
        ['Candidate-K', '매 순간 고려하는 작업 후보 수 (K=5)'],
        ['HardMask', '충돌 위험 작업을 사전 차단한 횟수'],
        ['Curriculum', '쉬운 문제 → 어려운 문제 순서로 단계적 학습'],
        ['Validation-aware', '새로운 상황에서도 잘 되는 모델 선택 기법'],
        ['Nearest heuristic', '비교 기준: 가장 가까운 작업부터 하는 단순 방법'],
        ['Unseen seeds', '학습에 쓰지 않은 완전히 새로운 테스트 시나리오'],
        ['Restricted Zone', '크레인 진입 금지 구역'],
        ['Auto Reward Opt', 'Optuna로 보상 계수 자동 탐색 기능'],
    ]
)

out = r'C:\Users\D_H_Kim\Desktop\크레인RL_설명서.docx'
doc.save(out)
print(f'saved: {out}')
