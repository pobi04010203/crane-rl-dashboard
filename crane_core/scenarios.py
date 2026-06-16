"""Fixed scenario pool for the human-play (gamification) tab.

Each scenario is a self-contained layout (cranes / lifts / restricted zones)
plus env config (fixed_duration, setup_time, crane_radius, optional
crane_capacity_curve). Scenarios are versioned by tier:

- "tutorial": constraints are relaxed so the user can learn the interaction
  loop without hitting rated-load failures.
- "standard": typical site sizes (2-3 cranes, ~10 lifts), one restricted
  zone, mild soft-interference pressure.
- "expert": rated-load is binding, multiple restricted zones, hard trade-off
  between makespan / interference / balance. This is the tier used for
  human demonstration IRL fitting.

A scenario layout/config is dicts only (no env instance) so it can be
serialized to JSON and re-used by both /api/game/scenarios (frontend list)
and /api/game/session/* (session creation).
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional


# Reasonable rated-load curve for the expert tier. (radius_m, capacity_t)
# Points should be sorted by radius; capacity decreases as radius grows.
# At radius 10m the crane can pick 24t; at 22m only 9t. Heavy lifts placed
# far from the crane setup become infeasible without re-positioning.
EXPERT_CAPACITY_CURVE = [
    [8.0, 28.0],
    [12.0, 22.0],
    [16.0, 16.0],
    [20.0, 11.0],
    [24.0, 7.0],
]


# 2D rated-load chart (boom-length × radius), the mobile-crane standard format and
# the DEFAULT rated-load model for every scenario tier. One capacity-vs-radius curve
# per boom length: extending the boom to reach higher (or farther) derates capacity
# at the same horizontal radius. Reaching radius R at height H needs a boom of slant
# length sqrt(R²+H²); the env picks the SHORTEST boom that covers it (most capacity)
# and reads capacity at R from that boom's curve. The longest boom (42m) also sets the
# absolute reach limit. Radius range extends past the largest scenario crane_radius
# (24m) so flat (z=0) lifts near the working-radius edge stay liftable.
# ~50t-class mobile crane. Monotonic: longer boom → less capacity at the same radius.
# The shortest boom is 13m (a real 50t main-boom minimum) so that placement heights
# in the 8–18m range actually push a close-in lift onto a longer boom and derate it —
# with a 22m+ shortest boom, those heights would still fit the strongest boom and the
# height would never bite. Radius range reaches 27m to cover the largest scenario
# crane_radius (24m) for flat lifts near the working-radius edge.
DEFAULT_CAPACITY_CHART = [
    {"boom_len": 13.0, "curve": [[3, 50], [6, 42], [9, 33], [12, 26]]},
    {"boom_len": 22.0, "curve": [[3, 46], [6, 38], [9, 30], [12, 24], [15, 18], [18, 13], [21, 10]]},
    {"boom_len": 32.0, "curve": [[3, 40], [6, 32], [9, 24], [12, 19], [15, 14], [18, 10], [24, 6]]},
    {"boom_len": 42.0, "curve": [[3, 34], [6, 26], [9, 19], [12, 15], [15, 10], [18, 7],  [27, 4]]},
]

# Back-compat alias — earlier code referenced EXPERT_CAPACITY_CHART.
EXPERT_CAPACITY_CHART = DEFAULT_CAPACITY_CHART


def _default_config(
    fixed_duration: float = 25.0,
    setup_time: float = 10.0,
    teardown_time: float = 5.0,
    crane_radius: float = 18.0,
    site_size: float = 100.0,
    candidate_k: int = 999,  # human play: unrestricted candidate list
    max_steps: int = 220,
    crane_capacity_curve: Optional[List[List[float]]] = None,
    lift_weight_min_t: float = 0.0,
    lift_weight_max_t: float = 50.0,
    # 2.5D height parameters
    crane_boom_len: float = 0.0,   # default boom length (m); 0 = 2D mode
    lift_z_min: float = 0.0,       # random lift departure/arrival height range (m)
    lift_z_max: float = 0.0,
    crane_capacity_chart: Optional[List[Dict]] = DEFAULT_CAPACITY_CHART,  # 2D rated-load chart (default model); supersedes the 1D curve
) -> Dict:
    cfg = {
        "fixed_duration": fixed_duration,
        "setup_time": setup_time,
        "teardown_time": teardown_time,
        "crane_radius": crane_radius,
        "candidate_k": candidate_k,
        "max_steps": max_steps,
        "site_width": site_size,
        "site_height": site_size,
        "lift_weight_min_t": lift_weight_min_t,
        "lift_weight_max_t": lift_weight_max_t,
        "default_lift_weight_t": 10.0,
        "crane_boom_len": crane_boom_len,
        "lift_z_min": lift_z_min,
        "lift_z_max": lift_z_max,
    }
    if crane_capacity_curve:
        cfg["crane_capacity_curve"] = crane_capacity_curve
    if crane_capacity_chart:
        cfg["crane_capacity_chart"] = crane_capacity_chart
    return cfg


SCENARIOS: Dict[str, Dict] = {
    # =========================================================
    # Tutorial — single goal, no traps, learn the click loop
    # =========================================================
    # TUT_00 is the explicit "walkthrough" scenario. Selecting it always
    # launches the step-by-step tutorial overlay (regardless of whether the
    # user has seen it before). Minimal layout — 1 crane, 2 lifts — so the
    # learner can focus on the gestures instead of planning.
    "TUT_00": {
        "id": "TUT_00",
        "tier": "tutorial",
        "name": "튜토리얼 가이드 — 처음이라면 여기부터",
        "description": "조작법 8단계 가이드가 자동으로 뜹니다. 크레인 1대로 양중 2개만 옮기면 끝 — 클릭, 드래그, step 진행, undo 까지 한 판에 익힐 수 있습니다.",
        "difficulty": 1,
        "walkthrough": True,
        "layout": {
            "cranes": [{"id": "C1", "x": 20, "y": 25}],
            "lifts": [
                {"id": "L1", "x": 45, "y": 35, "weight_t": 10},
                {"id": "L2", "x": 55, "y": 60, "weight_t": 10},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(),
    },
    "TUT_01": {
        "id": "TUT_01",
        "tier": "tutorial",
        "name": "튜토리얼 1 — 단일 크레인",
        "description": "크레인 1대로 양중 3개를 처리. 클릭 → 양중 선택 → step 진행 흐름을 익힙니다.",
        "difficulty": 1,
        "layout": {
            "cranes": [{"id": "C1", "x": 20, "y": 20}],
            "lifts": [
                {"id": "L1", "x": 35, "y": 30, "weight_t": 10},
                {"id": "L2", "x": 55, "y": 40, "weight_t": 10},
                {"id": "L3", "x": 40, "y": 60, "weight_t": 10},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(),
    },
    "TUT_02": {
        "id": "TUT_02",
        "tier": "tutorial",
        "name": "튜토리얼 2 — 크레인 2대 분담",
        "description": "크레인 2대로 양중 4개. 부하 균형을 직접 분배해 보세요.",
        "difficulty": 1,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 20},
                {"id": "C2", "x": 80, "y": 20},
            ],
            "lifts": [
                {"id": "L1", "x": 25, "y": 50, "weight_t": 10},
                {"id": "L2", "x": 40, "y": 50, "weight_t": 10},
                {"id": "L3", "x": 60, "y": 50, "weight_t": 10},
                {"id": "L4", "x": 75, "y": 50, "weight_t": 10},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(),
    },

    "TUT_03": {
        "id": "TUT_03",
        "tier": "tutorial",
        "name": "튜토리얼 3 — 제한구역 입문",
        "description": "크레인 2대로 양중 5개, 제한구역 1개. 진입 제약을 처음 경험합니다.",
        "difficulty": 2,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 15},
                {"id": "C2", "x": 85, "y": 15},
            ],
            "lifts": [
                {"id": "L1", "x": 25, "y": 35, "weight_t": 10},
                {"id": "L2", "x": 75, "y": 35, "weight_t": 10},
                {"id": "L3", "x": 50, "y": 55, "weight_t": 10},
                {"id": "L4", "x": 30, "y": 70, "weight_t": 10},
                {"id": "L5", "x": 70, "y": 70, "weight_t": 10},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 42, "y1": 40, "x2": 58, "y2": 50},
            ],
        },
        "config": _default_config(crane_radius=22.0),
    },

    "TUT_04": {
        "id": "TUT_04",
        "tier": "tutorial",
        "name": "튜토리얼 4 — 우회 경로 익히기",
        "description": "크레인 1대로 양중 4개. 가운데 큰 제한구역 1개가 있어 매 양중마다 우회 경로가 필요합니다. movePath 잔상으로 경로를 확인해 보세요.",
        "difficulty": 2,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 15},
            ],
            "lifts": [
                {"id": "L1", "x": 32, "y": 30, "weight_t": 10},
                {"id": "L2", "x": 75, "y": 28, "weight_t": 10},
                {"id": "L3", "x": 78, "y": 75, "weight_t": 10},
                {"id": "L4", "x": 28, "y": 75, "weight_t": 10},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 38, "y1": 38, "x2": 62, "y2": 62},
            ],
        },
        "config": _default_config(crane_radius=22.0),
    },

    # =========================================================
    # Standard — typical site, mild trade-offs
    # =========================================================
    "STD_01": {
        "id": "STD_01",
        "tier": "standard",
        "name": "표준 1 — 8 양중 / 2 크레인",
        "description": "크레인 2대, 양중 8개. soft interference가 가능한 배치입니다.",
        "difficulty": 2,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 25},
                {"id": "C2", "x": 85, "y": 25},
            ],
            "lifts": [
                {"id": "L1", "x": 30, "y": 35, "weight_t": 12},
                {"id": "L2", "x": 45, "y": 40, "weight_t": 12},
                {"id": "L3", "x": 55, "y": 45, "weight_t": 12},
                {"id": "L4", "x": 70, "y": 40, "weight_t": 12},
                {"id": "L5", "x": 25, "y": 65, "weight_t": 12},
                {"id": "L6", "x": 45, "y": 70, "weight_t": 12},
                {"id": "L7", "x": 60, "y": 70, "weight_t": 12},
                {"id": "L8", "x": 80, "y": 65, "weight_t": 12},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(crane_radius=20.0),
    },
    "STD_02": {
        "id": "STD_02",
        "tier": "standard",
        "name": "표준 2 — 10 양중 / 3 크레인 + 제한구역",
        "description": "크레인 3대, 양중 10개, 제한구역 1개. 크레인 진입로 우회 필요.",
        "difficulty": 3,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 15},
                {"id": "C2", "x": 85, "y": 15},
                {"id": "C3", "x": 50, "y": 85},
            ],
            "lifts": [
                {"id": "L1", "x": 25, "y": 35, "weight_t": 14},
                {"id": "L2", "x": 35, "y": 50, "weight_t": 14},
                {"id": "L3", "x": 50, "y": 35, "weight_t": 14},
                {"id": "L4", "x": 65, "y": 50, "weight_t": 14},
                {"id": "L5", "x": 75, "y": 35, "weight_t": 14},
                {"id": "L6", "x": 25, "y": 60, "weight_t": 14},
                {"id": "L7", "x": 40, "y": 65, "weight_t": 14},
                {"id": "L8", "x": 60, "y": 65, "weight_t": 14},
                {"id": "L9", "x": 75, "y": 60, "weight_t": 14},
                {"id": "L10", "x": 50, "y": 70, "weight_t": 14},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 42, "y1": 42, "x2": 58, "y2": 58},
            ],
        },
        "config": _default_config(crane_radius=22.0),
    },

    "STD_04": {
        "id": "STD_04",
        "tier": "standard",
        "name": "표준 4 — 양옆 제한구역 좁은 통로",
        "description": "좌우에 큰 제한구역 2개가 있어 가운데 통로로만 양중에 접근할 수 있습니다. 어느 크레인이 어느 쪽 영역을 책임질지 분담이 makespan을 좌우.",
        "difficulty": 3,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 50, "y": 12},
                {"id": "C2", "x": 50, "y": 88},
            ],
            "lifts": [
                {"id": "L1", "x": 20, "y": 30, "weight_t": 12},
                {"id": "L2", "x": 35, "y": 30, "weight_t": 12},
                {"id": "L3", "x": 65, "y": 30, "weight_t": 12},
                {"id": "L4", "x": 80, "y": 30, "weight_t": 12},
                {"id": "L5", "x": 50, "y": 50, "weight_t": 14},
                {"id": "L6", "x": 20, "y": 70, "weight_t": 12},
                {"id": "L7", "x": 35, "y": 70, "weight_t": 12},
                {"id": "L8", "x": 65, "y": 70, "weight_t": 12},
                {"id": "L9", "x": 80, "y": 70, "weight_t": 12},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 12, "y1": 40, "x2": 40, "y2": 60},
                {"id": "RZ2", "x1": 60, "y1": 40, "x2": 88, "y2": 60},
            ],
        },
        "config": _default_config(crane_radius=20.0),
    },

    "STD_03": {
        "id": "STD_03",
        "tier": "standard",
        "name": "표준 3 — 12 양중 / 3 크레인 / 중첩 위험",
        "description": "양중 12개, 크레인 3대, 중앙 클러스터에서 soft interference 트레이드오프가 발생합니다.",
        "difficulty": 3,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 20, "y": 20},
                {"id": "C2", "x": 80, "y": 20},
                {"id": "C3", "x": 50, "y": 85},
            ],
            "lifts": [
                {"id": "L1", "x": 35, "y": 35, "weight_t": 13},
                {"id": "L2", "x": 50, "y": 35, "weight_t": 13},
                {"id": "L3", "x": 65, "y": 35, "weight_t": 13},
                {"id": "L4", "x": 30, "y": 50, "weight_t": 13},
                {"id": "L5", "x": 45, "y": 50, "weight_t": 13},
                {"id": "L6", "x": 55, "y": 50, "weight_t": 13},
                {"id": "L7", "x": 70, "y": 50, "weight_t": 13},
                {"id": "L8", "x": 35, "y": 65, "weight_t": 13},
                {"id": "L9", "x": 50, "y": 65, "weight_t": 13},
                {"id": "L10", "x": 65, "y": 65, "weight_t": 13},
                {"id": "L11", "x": 25, "y": 75, "weight_t": 13},
                {"id": "L12", "x": 75, "y": 75, "weight_t": 13},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(crane_radius=24.0),
    },

    # =========================================================
    # Expert — rated-load binding, multiple restricted zones,
    # forced trade-off between makespan / interference / balance
    # =========================================================
    "EXP_01": {
        "id": "EXP_01",
        "tier": "expert",
        "name": "전문가 1 — 정격하중 binding",
        "description": "양중물 무게 편차가 커서 정격하중 곡선이 binding됩니다. 무거운 양중을 가까운 크레인에 분배하는 트레이드오프.",
        "difficulty": 4,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 20},
                {"id": "C2", "x": 50, "y": 20},
                {"id": "C3", "x": 85, "y": 20},
            ],
            "lifts": [
                # heavy near edges (only nearest crane can pick)
                {"id": "L1", "x": 18, "y": 35, "weight_t": 24},
                {"id": "L2", "x": 82, "y": 35, "weight_t": 24},
                # heavy at center (any crane can reach but with margin)
                {"id": "L3", "x": 50, "y": 40, "weight_t": 18},
                # medium spread
                {"id": "L4", "x": 30, "y": 55, "weight_t": 14},
                {"id": "L5", "x": 70, "y": 55, "weight_t": 14},
                {"id": "L6", "x": 50, "y": 60, "weight_t": 14},
                # light, anywhere
                {"id": "L7", "x": 25, "y": 75, "weight_t": 8},
                {"id": "L8", "x": 50, "y": 80, "weight_t": 8},
                {"id": "L9", "x": 75, "y": 75, "weight_t": 8},
                # extra spread
                {"id": "L10", "x": 35, "y": 45, "weight_t": 10},
                {"id": "L11", "x": 60, "y": 45, "weight_t": 10},
                {"id": "L12", "x": 40, "y": 70, "weight_t": 10},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 42, "y1": 30, "x2": 58, "y2": 38},
            ],
        },
        "config": _default_config(
            crane_radius=22.0,
            lift_weight_max_t=30.0,
        ),
    },
    "EXP_03": {
        "id": "EXP_03",
        "tier": "expert",
        "name": "전문가 3 — 부하 균형 vs 정격하중",
        "description": "양중 무게가 한쪽 영역에 편중되어, makespan 우선 시 부하가 한 크레인에 쏠리고 균형 우선 시 정격 여유가 빠듯해지는 트레이드오프.",
        "difficulty": 4,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 20, "y": 20},
                {"id": "C2", "x": 50, "y": 20},
                {"id": "C3", "x": 80, "y": 20},
            ],
            "lifts": [
                # heavy cluster on left side (C1 natural, but overloads C1)
                {"id": "L1", "x": 25, "y": 40, "weight_t": 20},
                {"id": "L2", "x": 30, "y": 50, "weight_t": 20},
                {"id": "L3", "x": 35, "y": 60, "weight_t": 20},
                {"id": "L4", "x": 22, "y": 65, "weight_t": 18},
                # medium center (any crane viable)
                {"id": "L5", "x": 50, "y": 45, "weight_t": 12},
                {"id": "L6", "x": 50, "y": 60, "weight_t": 12},
                {"id": "L7", "x": 45, "y": 75, "weight_t": 12},
                {"id": "L8", "x": 55, "y": 75, "weight_t": 12},
                # light right side
                {"id": "L9", "x": 70, "y": 50, "weight_t": 8},
                {"id": "L10", "x": 75, "y": 60, "weight_t": 8},
                {"id": "L11", "x": 80, "y": 70, "weight_t": 8},
                {"id": "L12", "x": 70, "y": 75, "weight_t": 8},
                {"id": "L13", "x": 65, "y": 60, "weight_t": 8},
            ],
            "restrictedZones": [],
        },
        "config": _default_config(
            crane_radius=22.0,
            lift_weight_max_t=30.0,
        ),
    },
    "EXP_02": {
        "id": "EXP_02",
        "tier": "expert",
        "name": "전문가 2 — 다중 제한구역",
        "description": "양중 15개, 제한구역 3개로 진입로가 좁아지는 케이스. 우회 거리와 부하 균형의 트레이드오프.",
        "difficulty": 5,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 12, "y": 15},
                {"id": "C2", "x": 88, "y": 15},
                {"id": "C3", "x": 50, "y": 88},
            ],
            "lifts": [
                {"id": "L1", "x": 25, "y": 35, "weight_t": 16},
                {"id": "L2", "x": 38, "y": 40, "weight_t": 16},
                {"id": "L3", "x": 50, "y": 35, "weight_t": 16},
                {"id": "L4", "x": 62, "y": 40, "weight_t": 16},
                {"id": "L5", "x": 75, "y": 35, "weight_t": 16},
                {"id": "L6", "x": 25, "y": 55, "weight_t": 12},
                {"id": "L7", "x": 75, "y": 55, "weight_t": 12},
                {"id": "L8", "x": 30, "y": 70, "weight_t": 12},
                {"id": "L9", "x": 50, "y": 70, "weight_t": 18},
                {"id": "L10", "x": 70, "y": 70, "weight_t": 12},
                {"id": "L11", "x": 20, "y": 80, "weight_t": 8},
                {"id": "L12", "x": 80, "y": 80, "weight_t": 8},
                {"id": "L13", "x": 45, "y": 50, "weight_t": 14},
                {"id": "L14", "x": 55, "y": 50, "weight_t": 14},
                {"id": "L15", "x": 50, "y": 60, "weight_t": 14},
            ],
            "restrictedZones": [
                {"id": "RZ1", "x1": 38, "y1": 25, "x2": 50, "y2": 32},
                {"id": "RZ2", "x1": 50, "y1": 25, "x2": 62, "y2": 32},
                {"id": "RZ3", "x1": 45, "y1": 75, "x2": 55, "y2": 85},
            ],
        },
        "config": _default_config(
            crane_radius=20.0,
            lift_weight_max_t=30.0,
        ),
    },
    "EXP_04": {
        "id": "EXP_04",
        "tier": "expert",
        "name": "전문가 4 — 분리된 영역 + 경계 양중",
        "description": "수직 제한구역 2개가 현장을 세 영역으로 나눕니다. 각 크레인이 책임지는 영역이 자연스럽게 갈리지만, 경계의 무거운 양중(L10~L12)은 정격 여유가 빠듯해 어떤 크레인이 처리할지 트레이드오프가 발생합니다.",
        "difficulty": 4,
        "layout": {
            "cranes": [
                {"id": "C1", "x": 15, "y": 15},
                {"id": "C2", "x": 85, "y": 15},
                {"id": "C3", "x": 50, "y": 88},
            ],
            "lifts": [
                # 좌측 영역 (C1 자연 담당)
                {"id": "L1", "x": 25, "y": 30, "weight_t": 12},
                {"id": "L2", "x": 35, "y": 40, "weight_t": 12},
                {"id": "L3", "x": 22, "y": 55, "weight_t": 10},
                # 우측 영역 (C2 자연 담당)
                {"id": "L4", "x": 65, "y": 30, "weight_t": 12},
                {"id": "L5", "x": 78, "y": 40, "weight_t": 12},
                {"id": "L6", "x": 75, "y": 25, "weight_t": 10},
                # 하단 영역 (C3 자연 담당)
                {"id": "L7", "x": 30, "y": 72, "weight_t": 14},
                {"id": "L8", "x": 50, "y": 72, "weight_t": 14},
                {"id": "L9", "x": 70, "y": 72, "weight_t": 14},
                # 경계 무거운 양중 — 정격 여유가 빠듯해 가까운 크레인 필요
                {"id": "L10", "x": 50, "y": 28, "weight_t": 18},
                {"id": "L11", "x": 32, "y": 58, "weight_t": 16},
                {"id": "L12", "x": 68, "y": 58, "weight_t": 16},
            ],
            "restrictedZones": [
                # 좌측 수직 차단벽 (좌-가운데 영역 분리)
                {"id": "RZ1", "x1": 40, "y1": 38, "x2": 48, "y2": 68},
                # 우측 수직 차단벽 (우-가운데 영역 분리)
                {"id": "RZ2", "x1": 52, "y1": 38, "x2": 60, "y2": 68},
            ],
        },
        "config": _default_config(
            crane_radius=22.0,
            lift_weight_max_t=30.0,
        ),
    },
}


def _diversify_standard(scenarios: Dict[str, Dict]) -> None:
    """Give STANDARD-tier lifts a spread of weights (and matching heights) so each
    lift's rated radius differs — the authored standard scenarios used a single
    uniform weight, which made every liftable-radius identical and hid the 2.5D
    effect. Tutorial (kept simple/uniform) and expert (already varied) are untouched.

    Weight cycle 8/12/16/20 t maps to distinct radii (~21/18/15/12 m at ground).
    Height is assigned INVERSELY to weight (light loads go high so height also bites,
    heavy loads stay low so they remain liftable after the crane repositions).
    Runs BEFORE _apply_tier_default_heights, which then leaves these z values alone.
    """
    weight_cycle = [8.0, 12.0, 16.0, 20.0]
    height_for = {8.0: 16.0, 12.0: 10.0, 16.0: 4.0, 20.0: 0.0}
    for scen in scenarios.values():
        if scen.get("tier") != "standard":
            continue
        for i, lift in enumerate(scen["layout"]["lifts"]):
            w = weight_cycle[i % len(weight_cycle)]
            lift["weight_t"] = w
            if "z" not in lift:
                lift["z"] = height_for[w]


def _apply_tier_default_heights(scenarios: Dict[str, Dict]) -> None:
    """Give every fixed-scenario lift a sample placement height (z) so the 2D
    rated-load chart actually engages across all tiers. Deterministic and editable:
    set `z` explicitly on a lift in its layout to override.

    Design intent (CLAUDE.md): tutorials stay at ground level so learners don't hit
    rated-load failures; standard gets modest heights; expert gets meaningful ones,
    but assigned INVERSELY to weight (heavy loads stay low) so every lift remains
    liftable once the crane repositions closer.
    """
    standard_cycle = [0.0, 4.0, 8.0]
    for scen in scenarios.values():
        tier = scen.get("tier")
        for i, lift in enumerate(scen["layout"]["lifts"]):
            if "z" in lift:
                continue  # respect explicit per-lift height
            if tier == "tutorial":
                z = 0.0
            elif tier == "standard":
                z = standard_cycle[i % len(standard_cycle)]
            else:  # expert: heavier loads placed lower to keep them feasible
                w = float(lift.get("weight_t", 10.0))
                z = 16.0 if w <= 10.0 else (10.0 if w <= 16.0 else 4.0)
            lift["z"] = z


_diversify_standard(SCENARIOS)
_apply_tier_default_heights(SCENARIOS)


# Tier groups for the frontend list view
TIER_ORDER = ["tutorial", "standard", "expert"]
TIER_LABEL = {
    "tutorial": "튜토리얼",
    "standard": "표준",
    "expert": "전문가",
}


def list_scenarios(tier: Optional[str] = None) -> List[Dict]:
    """Return scenario metadata (id, tier, name, description, difficulty,
    counts). Excludes full layout to keep the list payload small.

    Pass tier=None to get all scenarios sorted by tier then id.
    """
    out = []
    items = SCENARIOS.values()
    for s in items:
        if tier and s["tier"] != tier:
            continue
        out.append({
            "id": s["id"],
            "tier": s["tier"],
            "tier_label": TIER_LABEL.get(s["tier"], s["tier"]),
            "name": s["name"],
            "description": s["description"],
            "difficulty": s["difficulty"],
            "num_cranes": len(s["layout"]["cranes"]),
            "num_lifts": len(s["layout"]["lifts"]),
            "num_restricted": len(s["layout"]["restrictedZones"]),
            "walkthrough": bool(s.get("walkthrough", False)),
        })
    # Sort tutorial walkthrough scenarios to the very top of the tutorial tier
    # so first-time players see it before TUT_01..TUT_04.
    out.sort(key=lambda s: (
        TIER_ORDER.index(s["tier"]) if s["tier"] in TIER_ORDER else 99,
        0 if s.get("walkthrough") else 1,
        s["id"],
    ))
    return out


def get_scenario(scenario_id: str) -> Optional[Dict]:
    """Return a deep copy of a scenario by id, or None if not found.
    Deep copy so callers can mutate without affecting the registry.

    IDs that start with ``usr_`` are user-created scenarios stored in
    Postgres (see crane_db.storage.user_scenarios); we resolve those
    here so existing callers (human_play.create_session, etc.) keep
    working without branching on the id."""
    if scenario_id and scenario_id.startswith("usr_"):
        try:
            from crane_db import storage as _storage
        except ImportError:
            from crane_db import storage as _storage  # type: ignore
        custom = _storage.get_user_scenario(scenario_id)
        return _storage.user_scenario_to_play_format(custom) if custom else None
    s = SCENARIOS.get(scenario_id)
    return copy.deepcopy(s) if s else None
