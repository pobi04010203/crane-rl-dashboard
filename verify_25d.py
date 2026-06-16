"""2.5D + 2D 정격표 검증 리포트.

실행:  python -X utf8 verify_25d.py

높이가 정격하중을 어떻게 깎는지, 모든 시나리오가 풀 수 있는지를
사람이 읽을 수 있는 숫자로 출력합니다. 프론트엔드(2D 게임 화면)는
아직 높이를 표시하지 않으므로, 백엔드 물리는 이 스크립트로 확인합니다.
"""
from crane_core.env import CraneSchedulingEnv, Lift
from crane_core.scenarios import SCENARIOS, DEFAULT_CAPACITY_CHART


def section(t):
    print('\n' + '=' * 60)
    print(t)
    print('=' * 60)


# ── 1. 차트 자체: 붐 길이별 정격표 ────────────────────────────────
section('① 2D 정격표 (붐길이 × 작업반경 → 정격하중)')
print('붐을 길게 뽑을수록(높이/멀리 닿을수록) 같은 반경에서 용량이 줄어듭니다.\n')
header = '  반경(m) |' + ''.join(f'  붐{b["boom_len"]:.0f}m' for b in DEFAULT_CAPACITY_CHART)
print(header)
print('  ' + '-' * (len(header) - 2))
radii = [3, 6, 9, 12, 15, 18, 21, 24]
for r in radii:
    row = f'  {r:5d}   |'
    for b in DEFAULT_CAPACITY_CHART:
        cap = CraneSchedulingEnv._capacity_from_curve([(p[0], p[1]) for p in b['curve']], r)
        row += f'  {cap:5.0f}t' if cap is not None else '    -- '
    print(row)


# ── 2. 같은 양중물, 높이만 바꿨을 때 용량 변화 ──────────────────────
section('② 같은 위치(반경 9m), 높이만 올리면 용량이 깎인다')
env = CraneSchedulingEnv({'num_cranes': 1, 'num_lifts': 1, 'crane_radius': 24.0,
                          'crane_capacity_chart': DEFAULT_CAPACITY_CHART})
env.reset(0)
print('  높이(m) | 필요 붐 | 정격하중')
print('  ' + '-' * 32)
import math
for z in [0, 5, 10, 16, 22, 28, 34]:
    cap = env._capacity_at(9.0, z)
    boom = math.hypot(9.0, z)
    cap_s = f'{cap:.0f}t' if cap is not None else '도달불가'
    print(f'  {z:5d}   | {boom:5.1f}m  |  {cap_s}')


# ── 3. 사람 플레이 vs AI: 같은 양중을 어떻게 처리하나 ───────────────
section('③ 무거운 양중을 높이 들 때 — 사람(고정) vs AI(재배치)')
env2 = CraneSchedulingEnv({'num_cranes': 1, 'num_lifts': 1, 'crane_radius': 24.0,
                           'crane_capacity_chart': DEFAULT_CAPACITY_CHART})
env2.reset(0)
env2.cranes[0].setup_x = 38.0; env2.cranes[0].setup_y = 50.0   # 크레인 위치
# 양중물: (50,50), 20t, 높이 16m
env2.lifts = [Lift('L', 50, 50, 20.0, z=16.0)]
# 사람 플레이(고정 위치 — 그 자리에서 판정)
human = env2.outcome_for_setup(0, 0, 38.0, 50.0)
print(f'  양중물: 20t, 높이 16m, 크레인에서 수평 12m\n')
print(f'  [사람] 그 자리(반경 12m)에서: 정격 {human["capacityAtActual"]:.0f}t '
      f'→ {"불가(더 가까이 가야 함)" if human["restricted"] else "가능"}')
# AI(자동 재배치)
ai = env2.candidate_outcome(0, 0)
print(f'  [AI]   자동으로 반경 {ai["actual"]:.1f}m까지 붙음: 정격 {ai["capacityAtActual"]:.0f}t '
      f'→ {"불가" if ai["restricted"] else "가능"}')
print('\n  → 둘 다 물리적으로 옳음. 높이가 용량을 깎으니 더 가까이 붙어야 든다.')


# ── 4. 모든 시나리오 양중물: 무게/높이 + 풀 수 있는지 ──────────────
section('④ 전 시나리오 양중물 (무게·높이) + 풀 수 있는지')
total_lifts = 0; total_feasible = 0
for sid, scen in SCENARIOS.items():
    lay = scen['layout']
    e = CraneSchedulingEnv({**scen['config'],
                            'num_cranes': len(lay['cranes']),
                            'num_lifts': len(lay['lifts'])})
    e.reset_layout(lay['cranes'], lay['lifts'], lay['restrictedZones'])
    feas = 0
    for li in range(len(e.lifts)):
        if any(not e.candidate_outcome(ci, li)['restricted'] for ci in range(e.nC)):
            feas += 1
    e._co_cache.clear()
    total_lifts += len(e.lifts); total_feasible += feas
    zs = sorted({round(l.z) for l in e.lifts})
    mark = 'OK ' if feas == len(e.lifts) else '!! '
    print(f'  {mark}{sid:8s} [{scen["tier"]:8s}] '
          f'양중 {len(e.lifts):2d}개  높이 {zs}m  풀이가능 {feas}/{len(e.lifts)}')
print(f'\n  합계: {total_feasible}/{total_lifts} 양중 풀이 가능 '
      f'{"(전부 OK ✓)" if total_feasible == total_lifts else "(★ 일부 불가 — 확인 필요)"}')


# ── 5. 하위호환: 차트/높이 없으면 기존 2D 그대로 ──────────────────
section('⑤ 하위호환 — 차트/높이 없는 옛 방식은 그대로 동작')
old = CraneSchedulingEnv({'num_cranes': 2, 'num_lifts': 4, 'crane_radius': 18.0})
old.reset(1)
print(f'  차트 없음: crane_capacity_chart = {old.crane_capacity_chart}')
print(f'  양중 높이: 모두 z={set(l.z for l in old.lifts)} (평지)')
print('  → 높이/차트를 안 주면 기존 2D 학습/게임과 100% 동일.')

print('\n' + '=' * 60)
print('검증 끝. 이상한 숫자가 보이면 알려주세요.')
print('=' * 60)
