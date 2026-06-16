"""Human-play session manager.

Wraps CraneSchedulingEnv so a human can step through a scenario one decision
at a time via /api/game/session/*. The same session can be undone (replays
from start) and finally submitted, which scores the trajectory with the
rule-based scorer and persists the play to disk for later IRL fitting.

Sessions live in process memory; restarting the server drops in-flight
sessions. Only submitted plays are persisted (under human_plays/).
"""
from __future__ import annotations

import json
import functools
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from crane_core.env import CraneSchedulingEnv
    from crane_core.scorer import score_schedule, DEFAULT_WEIGHTS
    from crane_core.scenarios import get_scenario
    from crane_db import storage as _storage
except ImportError:
    from crane_core.env import CraneSchedulingEnv
    from crane_core.scorer import score_schedule, DEFAULT_WEIGHTS
    from crane_core.scenarios import get_scenario
    from crane_db import storage as _storage


ROOT = Path(__file__).resolve().parent.parent
PLAYS_DIR = ROOT / "human_plays"

_SESSIONS: Dict[str, "PlaySession"] = {}
_LOCK = threading.Lock()
SESSION_TTL_SECONDS = max(60, int(os.environ.get("CRANE_GAME_SESSION_TTL", "86400") or 86400))
MAX_SESSIONS = max(10, int(os.environ.get("CRANE_GAME_MAX_SESSIONS", "1000") or 1000))
_NICK_RE = re.compile(r"^[A-Za-z0-9가-힣_-]{1,24}$")
_ROLE_MAX = 80


def _safe_nick(raw) -> str:
    """Clean a nickname to a filesystem-safe form. Empty/invalid → 'anon'."""
    if not raw:
        return "anon"
    raw = str(raw).strip()
    if not _NICK_RE.match(raw):
        # strip everything except allowed characters
        cleaned = re.sub(r"[^A-Za-z0-9가-힣_-]", "", raw)
        return cleaned[:24] or "anon"
    return raw


def _session_locked(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._session_lock:
            result = method(self, *args, **kwargs)
            self.last_active_at = time.time()
            return result
    return wrapped


class PlaySession:
    """Single human-play session for one scenario.

    The env is fully rebuilt from the scenario each time the user undoes,
    then all preceding accepted actions are replayed. Scenarios are small
    enough (<=20 lifts) that replay-based undo is simpler than snapshotting
    env internals.
    """

    def __init__(self, scenario_id: str, tier: str, nickname: str, role: str = "",
                 user: Optional[Dict] = None):
        scen = get_scenario(scenario_id)
        if not scen:
            raise ValueError(f"unknown scenario: {scenario_id}")
        user = user or {}
        self._session_lock = threading.RLock()
        self.session_id: str = uuid.uuid4().hex[:16]
        self.scenario = scen
        self.scenario_id = scenario_id
        self.tier = tier
        self.user_id = str(user.get("id") or "") or None
        self.display_name = _safe_nick(user.get("display_name") or nickname)
        self.nickname = _safe_nick(nickname)
        self.role = str(role or "")[:_ROLE_MAX]
        self.started_at = time.time()
        self.last_active_at = self.started_at
        # Accepted user step decisions (each step = dict {crane_id: lift_id or None})
        self.user_steps: List[Dict] = []
        # Undo count for telemetry
        self.undo_count = 0
        self.submitted = False
        # Events appended during the most recent submit_step call. Used by the
        # frontend to animate the just-completed step (crane movePath, hoist).
        # Empty until the first step; cleared on undo/restart so stale frames
        # don't replay when the session jumps back in history.
        self._last_step_events: List[Dict] = []
        self.env: CraneSchedulingEnv = self._build_env()
        self._reset_env()

    # ------------------------------------------------------------------
    # env construction / replay

    def _build_env(self) -> CraneSchedulingEnv:
        cfg = dict(self.scenario["config"])
        # Force unrestricted candidate list for human play so the user can
        # pick any non-done lift (env.candidate_actions returns scored[:K]).
        nL = len(self.scenario["layout"]["lifts"])
        cfg["candidate_k"] = max(int(cfg.get("candidate_k", nL)), nL)
        cfg["num_cranes"] = len(self.scenario["layout"]["cranes"])
        cfg["num_lifts"] = nL
        return CraneSchedulingEnv(cfg)

    def _reset_env(self):
        layout = self.scenario["layout"]
        self.env.reset_layout(
            layout["cranes"],
            layout["lifts"],
            layout.get("restrictedZones") or [],
        )

    def _replay(self):
        """Rebuild env from scratch and apply all accepted user_steps.
        Each step is in the rich normalized shape produced by
        _normalize_decision (auto vs custom setup is preserved)."""
        self._reset_env()
        saved = self.user_steps
        self.user_steps = []
        for step_decisions in saved:
            # submit_step / submit_sweep_step validate, mutate env, and append.
            self._apply_saved_step(step_decisions)
        # Replay reconstructs state; it is not a new user action. Do not expose
        # the last replayed step as fresh animation data in the undo response.
        self._last_step_events = []

    # ------------------------------------------------------------------
    # action translation

    def _normalize_decision(self, raw) -> Dict:
        """Normalize a per-crane decision into {lift_id, setup_x?, setup_y?}.

        Accepted shapes:
          - None / '' / '__idle__'         → {lift_id: None}
          - 'L4'                            → {lift_id: 'L4'} (auto setup)
          - {'lift_id': 'L4'}               → {lift_id: 'L4'} (auto setup)
          - {'lift_id': 'L4', 'setup_x': .., 'setup_y': ..} → user-supplied
        """
        if raw in (None, '', '__idle__'):
            return {'lift_id': None}
        if isinstance(raw, str):
            return {'lift_id': raw}
        if isinstance(raw, dict):
            lift_id = raw.get('lift_id') or raw.get('liftId')
            if not lift_id:
                return {'lift_id': None}
            out: Dict = {'lift_id': str(lift_id)}
            if raw.get('setup_x') is not None and raw.get('setup_y') is not None:
                out['setup_x'] = float(raw['setup_x'])
                out['setup_y'] = float(raw['setup_y'])
            return out
        raise ValueError(f"unsupported decision shape: {raw!r}")

    def _execute_step_with_setups(self, decisions: Dict[str, Dict]):
        """Apply one step honoring user-supplied setup positions where given,
        otherwise falling back to env.candidate_outcome's auto setup.

        Mirrors env.step's order (earliest-available crane first) and its
        bookkeeping (events list, restricted/hard/soft totals). Raises
        ValueError on validation failure BEFORE mutating env state.
        """
        env = self.env
        order = sorted(range(env.nC), key=lambda i: env.cranes[i].available)
        crane_id_by_idx = {i: c.id for i, c in enumerate(env.cranes)}
        lift_idx_by_id = {l.id: i for i, l in enumerate(env.lifts)}
        # Phase 1: precompute outcomes + validate everything (no env mutation)
        planned: List[Dict] = []
        idle_cis: set = set()
        used: set = set()
        soft_total = 0
        any_assigned = False
        for ci in order:
            crane_id = crane_id_by_idx[ci]
            decision = decisions.get(crane_id, {'lift_id': None})
            lift_id = decision.get('lift_id')
            if not lift_id:
                idle_cis.add(ci)
                continue
            any_assigned = True
            li = lift_idx_by_id.get(lift_id)
            if li is None:
                raise ValueError(f"unknown lift id: {lift_id}")
            if env.lifts[li].done:
                raise ValueError(f"lift {lift_id} is already completed")
            if li in used:
                raise ValueError(f"lift {lift_id} already assigned to another crane in this step")
            if 'setup_x' in decision and 'setup_y' in decision:
                out = env.outcome_for_setup(ci, li, decision['setup_x'], decision['setup_y'])
            else:
                # Fall back to the auto-selected setup point.
                out = env.candidate_outcome(ci, li)
            if out.get('restricted'):
                cap = out.get('capacityMargin')
                if out.get('outOfBounds'):
                    reason = (
                        f"크레인 {crane_id}의 setup 위치가 현장 경계 "
                        f"(0~{env.site_width:.1f}, 0~{env.site_height:.1f}) 밖에 있습니다"
                    )
                elif out.get('pathBlocked'):
                    reason = f"크레인 {crane_id}의 이동 경로가 제한구역을 가로지릅니다"
                elif cap is not None and cap < -1e-6:
                    reason = (
                        f"크레인 {crane_id}{'(드래그 위치)' if 'setup_x' in decision else ''}에서 "
                        f"{lift_id}({out.get('weightT'):.1f}t)는 정격 초과 — "
                        f"정격 {out.get('capacityAtActual'):.1f}t (여유 {cap:+.1f}t)"
                    )
                elif out.get('actual', 0) > out.get('maxRadius', 0) + 1e-6:
                    reason = (
                        f"크레인 {crane_id} 위치가 {lift_id}의 허용반경 "
                        f"{out.get('maxRadius'):.1f}m를 초과 (실제 {out.get('actual'):.1f}m)"
                    )
                else:
                    reason = f"크레인 {crane_id}의 위치가 제한구역 또는 정격 곡선 밖에 있습니다"
                raise ValueError(reason)
            # Hard interference vs other already-planned events of THIS step.
            # risk_counts reads event-shaped dicts; build a minimal one per planned out.
            planned_events_for_risk = [{
                'start': p['out']['start'], 'finish': p['out']['finish'],
                'liftStart': p['out']['liftStart'], 'liftFinish': p['out']['liftFinish'],
                'radiusCenterX': p['out']['sx'], 'radiusCenterY': p['out']['sy'],
                'actualLiftRadius': p['out']['actual'],
                'craneRadius': env.crane_radius,
            } for p in planned]
            hard, soft = env.risk_counts(out, planned_events_for_risk)
            if hard > 0:
                raise ValueError(
                    f"크레인 {crane_id}의 위치가 다른 크레인의 양중반경과 충돌합니다 (hard interference)"
                )
            used.add(li)
            planned.append({'ci': ci, 'li': li, 'out': out, 'soft': soft})
            soft_total += soft
        if not any_assigned:
            raise ValueError("적어도 한 크레인에는 양중을 배정해야 합니다")
        # Phase 2: apply (mutates env). Order matters — replicate the order list.
        env.step_count += 1
        planned_by_ci = {p['ci']: p for p in planned}
        for ci in order:
            p = planned_by_ci.get(ci)
            if p is None:
                if ci in idle_cis and env.done_count() < env.nL:
                    env.record_idle_step(ci)
                continue
            event = env.apply_planned_event(p['ci'], p['li'], p['out'],
                                              soft=p['soft'], hard=0)
            p['event'] = event
        if env.done_count() >= env.nL:
            env._apply_final_teardowns(rewards=None)

    def _decisions_to_action_vector(self, decisions: Dict[str, Optional[str]]) -> List[int]:
        """Translate {crane_id: lift_id_or_None} into the slot-action vector
        expected by env.step. Mirrors env.step's processing order (earliest-
        available crane first) so candidate slot indices align."""
        env = self.env
        order = sorted(range(env.nC), key=lambda i: env.cranes[i].available)
        used: set = set()
        actions = [0] * env.nC
        crane_idx_by_id = {c.id: i for i, c in enumerate(env.cranes)}
        lift_idx_by_id = {l.id: i for i, l in enumerate(env.lifts)}
        for ci in order:
            crane_id = env.cranes[ci].id
            chosen_lift_id = decisions.get(crane_id)
            cands = env.candidate_actions(ci, used)
            if chosen_lift_id in (None, "", "__idle__"):
                # find a None slot for clean idling; if there is none (all K
                # slots filled with real candidates), fall through to 0 — the
                # crane will pick whatever cands[0] is. The user explicitly
                # chose to idle so this is acceptable noise.
                actions[ci] = next((s for s, li in enumerate(cands) if li is None), 0)
                continue
            li_idx = lift_idx_by_id.get(chosen_lift_id)
            if li_idx is None:
                raise ValueError(f"unknown lift id: {chosen_lift_id}")
            if env.lifts[li_idx].done:
                raise ValueError(f"lift {chosen_lift_id} is already completed")
            if li_idx in used:
                raise ValueError(f"lift {chosen_lift_id} already assigned to another crane in this step")
            if li_idx not in cands:
                # Could happen if candidate K filtered it out. Should not
                # happen for human play (K = nL) but we surface the error
                # clearly anyway.
                raise ValueError(f"lift {chosen_lift_id} is not a legal candidate for crane {crane_id}")
            actions[ci] = cands.index(li_idx)
            used.add(li_idx)
        return actions

    # ------------------------------------------------------------------
    # public state snapshot

    def candidates_by_crane(self) -> Dict[str, List[Dict]]:
        """Per-crane list of currently legal lift candidates (id, weight, x, y,
        soft conflict count, finish time, same-radius flag). Excludes done
        lifts. Used by the frontend to render each crane's option list."""
        env = self.env
        out: Dict[str, List[Dict]] = {}
        for ci, c in enumerate(env.cranes):
            cands_idxs = env.candidate_actions(ci)
            cand_list = []
            for li in cands_idxs:
                if li is None:
                    continue
                lift = env.lifts[li]
                out_outcome = env.candidate_outcome(ci, li)
                hard, soft = env.risk_counts(out_outcome)
                cand_list.append({
                    "lift_id": lift.id,
                    "lift_x": lift.x,
                    "lift_y": lift.y,
                    "weight_t": lift.weight_t,
                    "finish": round(float(out_outcome.get("finish", 0.0)), 2),
                    "move": round(float(out_outcome.get("move", 0.0)), 2),
                    "soft_conflict": int(soft),
                    "hard_conflict": int(hard),
                    "same_radius": bool(out_outcome.get("same")),
                    "rated_capacity_t": (
                        None if out_outcome.get("capacityAtActual") is None
                        else round(float(out_outcome["capacityAtActual"]), 2)
                    ),
                    "rated_margin_t": (
                        None if out_outcome.get("capacityMargin") is None
                        else round(float(out_outcome["capacityMargin"]), 2)
                    ),
                    "restricted": bool(out_outcome.get("restricted")),
                    # Frontend uses these to render the draggable setup handle and
                    # CLAMPS the drag exactly to this radius; the backend then re-validates
                    # against the true (unrounded) maxRadius AND the stepped rated-load
                    # capacity. Two boundary hazards, both surfaced by 2.5D:
                    #   1) rounding UP would advertise more reach than allowed,
                    #   2) the true maxRadius can sit exactly on a capacity STEP edge
                    #      (e.g. 18.0m), where float jitter at the edge drops capacity a
                    #      whole tier (13t→10t) and the step is rejected.
                    # Fix: pull in a 5 cm safety margin, THEN floor to 2 decimals. 5 cm is
                    # imperceptible and far above any float error, and keeps the drag edge
                    # strictly inside both the radius and the capacity step.
                    "max_radius": math.floor(max(0.0, float(out_outcome.get("maxRadius") or env.crane_radius) - 0.05) * 100) / 100,
                    "auto_setup_x": round(float(out_outcome.get("sx", 0.0)), 2),
                    "auto_setup_y": round(float(out_outcome.get("sy", 0.0)), 2),
                    # Phase 2 — timing + actual radius so the client can preview
                    # hard/soft interference *before* the user finalizes a step.
                    # Mirrors env.risk_counts inputs (liftStart/liftFinish + actual).
                    "start": round(float(out_outcome.get("start", 0.0)), 2),
                    "lift_start": round(float(out_outcome.get("liftStart", 0.0)), 2),
                    "lift_finish": round(float(out_outcome.get("liftFinish", 0.0)), 2),
                    "actual": round(float(out_outcome.get("actual", 0.0)), 2),
                })
            out[c.id] = cand_list
        return out

    def crane_status(self) -> List[Dict]:
        """Per-crane live status — position, available time, job count."""
        return [
            {
                "id": c.id,
                "x": round(c.x, 2),
                "y": round(c.y, 2),
                "setup_x": round(c.setup_x, 2),
                "setup_y": round(c.setup_y, 2),
                "available": round(c.available, 2),
                "jobs": c.jobs,
                "type": c.type,
            }
            for c in self.env.cranes
        ]

    def lift_status(self) -> List[Dict]:
        return [
            {
                "id": l.id,
                "x": l.x,
                "y": l.y,
                "weight_t": l.weight_t,
                "done": l.done,
                "assigned": l.assigned,
            }
            for l in self.env.lifts
        ]

    def interference_events(self) -> List[Dict]:
        """Compact geometry and hoist timing for live interference previews."""
        return [
            {
                "event_id": f"{e.get('craneId')}:{e.get('liftId')}:{idx}",
                "crane_id": e.get("craneId"),
                "lift_id": e.get("liftId"),
                "setup_x": float(e.get("radiusCenterX", e.get("toX", 0.0))),
                "setup_y": float(e.get("radiusCenterY", e.get("toY", 0.0))),
                "actual_radius": float(e.get("actualLiftRadius", 0.0)),
                "lift_start": float(e.get("liftStart", e.get("start", 0.0))),
                "lift_finish": float(e.get("liftFinish", e.get("finish", 0.0))),
            }
            for idx, e in enumerate(self.env.events)
        ]

    def raw_counters(self) -> Dict:
        """Plain non-weighted counters shown to the user mid-play.

        IMPORTANT: do NOT compute the weighted scorer total here. Surfacing
        a weighted score during play would anchor the user toward the
        current weights and defeat the IRL signal (see design doc §0).
        """
        env = self.env
        summary = env.summary()
        per_jobs = {c.id: c.jobs for c in env.cranes}
        per_busy: Dict[str, float] = {c.id: 0.0 for c in env.cranes}
        for e in env.events:
            cid = str(e.get("craneId") or "")
            if cid in per_busy:
                per_busy[cid] += (
                    float(e.get("teardown", 0) or 0)
                    + float(e.get("finalTeardown", 0) or 0)
                    + float(e.get("travel", 0) or 0)
                    + float(e.get("setup", 0) or 0)
                    + float(e.get("duration", 0) or 0)
                )
        jobs_vals = list(per_jobs.values())
        busy_vals = list(per_busy.values()) if per_busy else [0.0]
        return {
            "done": summary["done"],
            "total": summary["total"],
            "makespan": summary["makespan"],
            "soft_interference_count": summary["softInter"],
            "idle_steps_total": summary.get("idleStepsTotal", 0),
            "idle_steps_per_crane": summary.get("idleStepsPerCrane") or [],
            "restricted_executed": summary["restrictedExecuted"],
            "per_crane_jobs": per_jobs,
            "per_crane_busy": {k: round(v, 2) for k, v in per_busy.items()},
            "job_balance_min_max": [int(min(jobs_vals)), int(max(jobs_vals))] if jobs_vals else [0, 0],
            "time_balance_min_max": [round(min(busy_vals), 2), round(max(busy_vals), 2)],
        }

    @_session_locked
    def state(self) -> Dict:
        """Full state snapshot the frontend uses to re-render after each step."""
        return {
            "session_id": self.session_id,
            "scenario_id": self.scenario_id,
            "tier": self.tier,
            "nickname": self.nickname,
            "step": len(self.user_steps),
            "undo_count": self.undo_count,
            "is_done": bool(self.env.is_done()),
            "cranes": self.crane_status(),
            "lifts": self.lift_status(),
            "candidates_by_crane": self.candidates_by_crane(),
            "interference_events": self.interference_events(),
            "restricted_zones": [
                {
                    "id": z.get("id"),
                    "x1": z["x1"], "y1": z["y1"], "x2": z["x2"], "y2": z["y2"],
                }
                for z in self.env.restricted_zones
            ],
            "raw_counters": self.raw_counters(),
            "site_width": self.env.site_width,
            "site_height": self.env.site_height,
            # crane_radius is the soft-interference threshold (operating swing
            # radius). The client uses it to flag soft conflicts in candidate
            # previews; hard threshold is computed per-candidate from `actual`.
            "crane_radius": float(self.env.crane_radius),
            # Events that the most recent submit_step appended. Empty unless
            # the previous call was a step (start/undo/restart clear this). The
            # client uses these to animate the just-completed step.
            "last_step_events": list(self._last_step_events),
        }

    # ------------------------------------------------------------------
    # session ops

    @_session_locked
    def submit_step(self, decisions: Dict):
        """Accept a step. `decisions[crane_id]` can be:
          - None / '' / '__idle__': idle that crane this step
          - 'L4' (lift id string): assign that lift with auto setup
          - {'lift_id': 'L4'}: same as above
          - {'lift_id': 'L4', 'setup_x': 30.0, 'setup_y': 45.5}: user-supplied
            crane setup position

        Validates first; only mutates env on success. Raises ValueError on
        invalid input. Returns the new state dict.
        """
        if self.env.is_done():
            raise ValueError("session already finished")
        normalized = {c.id: self._normalize_decision(decisions.get(c.id)) for c in self.env.cranes}
        # All steps go through _execute_step_with_setups so the user gets the
        # SAME strict feedback whether they dragged a setup point or not. env.step's
        # behavior of silently swapping a hard-interfering lift for a feasible
        # alternative is desirable for RL training but confusing in a human-play
        # UI ("I clicked L5 but it executed L3?"); we surface a clear error here
        # instead. The auto branch in _execute_step_with_setups uses
        # env.candidate_outcome so the auto setup math is unchanged.
        prev_event_count = len(self.env.events)
        self._execute_step_with_setups(normalized)
        # Capture the events that the step just appended so the client can
        # animate them. _summarize_event() trims the dict to the fields the
        # animation actually needs (movePath + timing markers + ids).
        self._last_step_events = [
            self._summarize_event(e) for e in self.env.events[prev_event_count:]
        ]
        # Persist the normalized decisions so undo / replay reproduces the
        # exact trajectory (including custom setup positions).
        self.user_steps.append(normalized)
        state = self.state()
        persist_session(self)
        return state

    # ------------------------------------------------------------------
    # Sweep mode (drag-to-park): one button press = every crane works ALL
    # reachable not-done lifts from its parked setup, nearest-first. Lifts in
    # two cranes' range go to the nearer crane. Coexists with submit_step
    # (lift-pick mode) — both record into user_steps and replay identically.

    def _apply_saved_step(self, step):
        """Replay one saved step through the mode it was recorded in."""
        if isinstance(step, dict) and step.get('__mode__') == 'sweep':
            self.submit_sweep_step(step.get('setups') or {})
        else:
            self.submit_step(step)

    def _hard_conflict_finish(self, out):
        """Latest liftFinish among already-applied events that HARD-interfere with
        `out` (time overlap + setup-center distance < sum of actual lift radii).
        Used by the sweep to delay a crane past conflicting work. None = no conflict."""
        env = self.env
        os_ = out.get('liftStart', out['start'])
        of_ = out.get('liftFinish', out['finish'])
        latest = None
        for e in env.events:
            es = e.get('liftStart', e.get('start', 0.0))
            ef = e.get('liftFinish', e.get('finish', 0.0))
            if not (os_ < ef and es < of_):   # no time overlap
                continue
            cx, cy = e.get('radiusCenterX'), e.get('radiusCenterY')
            if cx is None or cy is None:
                continue
            cd = math.hypot(out['sx'] - cx, out['sy'] - cy)
            if cd < out['actual'] + float(e.get('actualLiftRadius', 0.0)) - 1e-9:
                latest = ef if latest is None else max(latest, ef)
        return latest

    def _execute_sweep(self, setups: Dict) -> Dict:
        """Assign every reachable not-done lift to the nearest feasible crane (by
        distance from that crane's parked setup, using the 2.5D max_radius +
        rated capacity), then each crane works its lifts nearest-first from the
        fixed setup (so consecutive lifts at the same spot pay no extra travel/
        setup — env's same-radius path). Mutates env; returns the resolved
        per-crane setups actually used, for persistence/replay.

        Skips any lift that would be restricted (e.g. the drag-to-setup path
        crosses a zone) or hard-interfere — those stay not-done for a later step,
        mirroring the RL env's rule of never executing a hard-overlap lift.
        """
        env = self.env
        targets = {}
        resolved: Dict[str, Dict] = {}
        for ci, c in enumerate(env.cranes):
            s = (setups or {}).get(c.id) or {}
            try:
                sx = float(s.get('setup_x', c.setup_x))
                sy = float(s.get('setup_y', c.setup_y))
            except (TypeError, ValueError):
                sx, sy = c.setup_x, c.setup_y
            targets[ci] = (sx, sy)
            resolved[c.id] = {'setup_x': sx, 'setup_y': sy}
        # nearest feasible crane per lift
        assign = {ci: [] for ci in range(env.nC)}
        for li, l in enumerate(env.lifts):
            if l.done:
                continue
            w = float(getattr(l, 'weight_t', 0.0))
            best_ci = None
            best_d = float('inf')
            for ci, (sx, sy) in targets.items():
                c = env.cranes[ci]
                d = math.hypot(sx - l.x, sy - l.y)
                mr = env._lift_max_radius(c, l)
                if mr < -1e-9 or d > mr + 1e-6:
                    continue
                cap = env._capacity_at(d, env._delta_z(c, l))
                if cap is None or cap + 1e-9 < w:
                    continue
                if d < best_d:
                    best_d = d
                    best_ci = ci
            if best_ci is not None:
                assign[best_ci].append((best_d, li))
        # execute per crane, nearest-first
        for ci in range(env.nC):
            ordered = [li for _, li in sorted(assign[ci], key=lambda t: t[0])]
            if not ordered:
                if env.done_count() < env.nL:
                    env.record_idle_step(ci)
                continue
            sx, sy = targets[ci]
            for li in ordered:
                out = env.outcome_for_setup(ci, li, sx, sy)
                if out.get('restricted'):
                    continue
                # Resolve hard interference by DELAYING this crane past the conflicting
                # events (two cranes with overlapping swing radii take turns) instead of
                # silently dropping the lift. Bounded retry; each pass clears one overlap.
                tries = 0
                while tries < 16:
                    hard, soft = env.risk_counts(out)
                    if hard <= 0:
                        break
                    cf = self._hard_conflict_finish(out)
                    if cf is None or cf <= env.cranes[ci].available + 1e-9:
                        break  # can't resolve by waiting → leave for a later step
                    env.cranes[ci].available = cf
                    out = env.outcome_for_setup(ci, li, sx, sy)
                    tries += 1
                hard, soft = env.risk_counts(out)
                if hard > 0:
                    continue
                env.apply_planned_event(ci, li, out, soft=int(soft), hard=0)
        if env.done_count() >= env.nL:
            env._apply_final_teardowns(rewards=None)
        env.step_count += 1
        return resolved

    def submit_sweep_step(self, setups: Dict) -> Dict:
        """One sweep step. `setups[crane_id] = {'setup_x':.., 'setup_y':..}`
        (missing cranes default to their current position). Validates nothing to
        reject — it simply works what's reachable — but raises if NO crane can
        reach any lift so the player gets feedback to move closer."""
        if self.env.is_done():
            raise ValueError("session already finished")
        prev_event_count = len(self.env.events)
        resolved = self._execute_sweep(setups or {})
        if len(self.env.events) == prev_event_count:
            raise ValueError("반경 안에 처리할 양중이 없습니다 — 크레인을 양중물 가까이 옮기세요")
        self._last_step_events = [
            self._summarize_event(e) for e in self.env.events[prev_event_count:]
        ]
        self.user_steps.append({'__mode__': 'sweep', 'setups': resolved})
        state = self.state()
        persist_session(self)
        return state

    @_session_locked
    def undo(self) -> Dict:
        if not self.user_steps:
            return self.state()
        self.user_steps.pop()
        self.undo_count += 1
        self._replay()
        state = self.state()
        persist_session(self)
        return state

    @_session_locked
    def restart(self) -> Dict:
        self.user_steps.clear()
        self.undo_count = 0
        self._last_step_events = []
        self._reset_env()
        state = self.state()
        persist_session(self)
        return state

    @staticmethod
    def _summarize_event(e: Dict) -> Dict:
        """Trim an env event dict to the keys the frontend animation needs.
        Keeps movePath + the phase timings so the client can interpolate the
        crane along its actual route (with detours around restricted zones).
        """
        path = e.get('movePath') or []
        return {
            'craneId': e.get('craneId'),
            'liftId': e.get('liftId'),
            'fromX': float(e.get('fromX', 0.0)),
            'fromY': float(e.get('fromY', 0.0)),
            'toX': float(e.get('toX', 0.0)),
            'toY': float(e.get('toY', 0.0)),
            'liftX': float(e.get('liftX', 0.0)),
            'liftY': float(e.get('liftY', 0.0)),
            'movePath': [[float(p[0]), float(p[1])] if isinstance(p, (list, tuple))
                         else [float(p.get('x', 0.0)), float(p.get('y', 0.0))]
                         for p in path],
            'start': float(e.get('start', 0.0)),
            'travelStart': float(e.get('travelStart', e.get('start', 0.0))),
            'travelFinish': float(e.get('travelFinish', e.get('start', 0.0))),
            'setupFinish': float(e.get('setupFinish', e.get('start', 0.0))),
            'liftStart': float(e.get('liftStart', e.get('start', 0.0))),
            'liftFinish': float(e.get('liftFinish', e.get('finish', 0.0))),
            'finish': float(e.get('finish', 0.0)),
        }

    @_session_locked
    def submit(self, scorer_weights: Optional[Dict] = None) -> Tuple[Dict, str]:
        """Finalize the play: run scorer for the post-hoc snapshot and write
        the play file to disk. Returns (response_payload, relative_path_str).
        """
        if self.submitted:
            raise ValueError("이미 제출된 세션입니다")
        env = self.env
        # If the user hasn't completed every lift, env may not have applied
        # final teardowns. Apply them best-effort so makespan reflects the
        # closing teardown bar — mirrors run_policy_layout behavior.
        env._apply_final_teardowns(rewards=None)
        result = env.summary()
        # Wrap layout info similar to /api/plan/run for downstream consumers.
        result["layout"] = self.scenario["layout"]
        result["policy"] = "human"
        params = {
            "fixed_duration": env.fixed_duration,
            "setup_time": env.setup_time,
            "teardown_time": env.teardown_time,
            "num_cranes": env.nC,
            "num_lifts": env.nL,
        }
        weights = scorer_weights or dict(DEFAULT_WEIGHTS)
        score = score_schedule(result, params=params, weights=weights)
        raw = self.raw_counters()
        outcome_raw = {
            "completion": raw["done"] / max(1, raw["total"]),
            "makespan": raw["makespan"],
            "soft_interference_count": raw["soft_interference_count"],
            "idle_steps_total": raw.get("idle_steps_total", 0),
            "idle_steps_per_crane": raw.get("idle_steps_per_crane") or [],
            "restricted_executed": raw["restricted_executed"],
            "per_crane_jobs": raw["per_crane_jobs"],
            "per_crane_busy": raw["per_crane_busy"],
        }
        play_doc = {
            "meta": {
                "tier": self.tier,
                "scenario_id": self.scenario_id,
                "user_id": self.user_id,
                "display_name": self.display_name,
                "nickname": self.nickname,
                "role": self.role,
                "started_at": _iso_ts(self.started_at),
                "submitted_at": _iso_ts(time.time()),
                "play_seconds": round(time.time() - self.started_at, 2),
                "undo_count": self.undo_count,
            },
            "layout": self.scenario["layout"],
            "config": self.scenario["config"],
            "actions": self.user_steps,
            "outcome": {
                "events": result["events"],
                "makespan": result["makespan"],
                "done": result["done"],
                "total": result["total"],
                "raw": outcome_raw,
            },
            "scorer_snapshot": {
                "weights": dict(weights),
                "categories": score["categories"],
                "totalScore": score["totalScore"],
                "grade": score["grade"],
            },
        }
        # Route persistence through the storage abstraction (Postgres when
        # DATABASE_URL is configured, else file). The returned `ref` is the
        # opaque path that load_play/list_plays will surface.
        ref = _storage.save_play(play_doc)
        self.submitted = True
        # The session has been promoted to a permanent play row; drop the
        # in-flight session record so it stops occupying the persistence layer.
        try:
            _storage.delete_game_session(self.session_id)
        except Exception:
            pass
        return play_doc, ref

    # ------------------------------------------------------------------
    # cross-restart persistence (env is rebuilt via replay on hydration)

    def to_persisted_doc(self) -> Dict:
        """Snapshot the fields needed to rebuild this session after a server
        restart. Env state is omitted — it is reconstructed by replaying
        user_steps on a fresh env (same logic as _replay)."""
        return {
            "session_id": self.session_id,
            "scenario_id": self.scenario_id,
            "tier": self.tier,
            "nickname": self.nickname,
            "display_name": self.display_name,
            "role": self.role,
            "user_id": self.user_id,
            "started_at": float(self.started_at),
            "last_active_at": float(self.last_active_at),
            "user_steps": list(self.user_steps),
            "undo_count": int(self.undo_count),
            "submitted": bool(self.submitted),
            # _last_step_events is purely for animation continuity. Cheap to
            # keep but safe to drop if missing on hydration.
            "last_step_events": list(self._last_step_events),
        }

    @classmethod
    def from_persisted_doc(cls, doc: Dict) -> "PlaySession":
        """Rebuild a PlaySession from a doc produced by to_persisted_doc.
        Replays user_steps on a fresh env so the env state matches what the
        user had when the doc was saved."""
        user = {
            "id": doc.get("user_id"),
            "display_name": doc.get("display_name") or doc.get("nickname"),
        }
        sess = cls(
            scenario_id=str(doc.get("scenario_id") or ""),
            tier=str(doc.get("tier") or "unknown"),
            nickname=str(doc.get("nickname") or "anon"),
            role=str(doc.get("role") or ""),
            user=user,
        )
        # Overwrite the freshly-generated session_id and timestamps with the
        # persisted ones so the client's stored session_id keeps working.
        sess.session_id = str(doc.get("session_id") or sess.session_id)
        try:
            sess.started_at = float(doc.get("started_at") or sess.started_at)
        except (TypeError, ValueError):
            pass
        try:
            sess.last_active_at = float(doc.get("last_active_at") or sess.last_active_at)
        except (TypeError, ValueError):
            pass
        sess.undo_count = int(doc.get("undo_count") or 0)
        sess.submitted = bool(doc.get("submitted") or False)
        # Replay each saved step through submit_step so env state is rebuilt
        # exactly (validation, event bookkeeping, counters all match what the
        # user had). submit_step appends to user_steps, so clear first.
        saved_steps = list(doc.get("user_steps") or [])
        sess.user_steps = []
        for step in saved_steps:
            sess._apply_saved_step(step)
        # Replay populated _last_step_events from the final replayed step.
        # Prefer the persisted animation buffer when present so the client's
        # next animation matches the one it would have shown pre-restart.
        persisted_last = doc.get("last_step_events")
        if isinstance(persisted_last, list):
            sess._last_step_events = list(persisted_last)
        return sess


# ----------------------------------------------------------------------
# disk persistence

def _iso_ts(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def _save_play(tier: str, scenario_id: str, nickname: str, doc: Dict) -> Path:
    """Legacy file-only writer retained for direct CLI usage. The session
    flow goes through storage.save_play (which routes Postgres/file based on
    DATABASE_URL); this helper just calls into the file branch."""
    safe_tier = re.sub(r"[^A-Za-z0-9_-]", "", tier or "unknown") or "unknown"
    safe_scen = re.sub(r"[^A-Za-z0-9_-]", "", scenario_id or "unknown") or "unknown"
    safe_nick = _safe_nick(nickname)
    dirpath = PLAYS_DIR / safe_scen / safe_tier
    dirpath.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = dirpath / f"{stamp}_{safe_nick}_{uuid.uuid4().hex[:10]}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def list_plays(scenario_id: Optional[str] = None, tier: Optional[str] = None,
               user_id: Optional[str] = None) -> List[Dict]:
    """Plays listing — delegates to storage so Postgres and file modes share
    the same caller contract."""
    return _storage.list_plays(scenario_id=scenario_id, tier=tier, user_id=user_id)


def summary_by_scenario(tier: Optional[str] = None, user_id: Optional[str] = None) -> List[Dict]:
    """Leaderboard view — delegates to storage so Postgres + file modes share
    the aggregation logic."""
    return _storage.summary_by_scenario(tier=tier, user_id=user_id)


def _histogram(values, bins: int = 10, lo: float = 0, hi: float = 100) -> List[int]:
    """Legacy histogram helper retained for direct importers (the storage
    module has its own private copy used by summary_by_scenario)."""
    if not values:
        return [0] * bins
    out = [0] * bins
    step = (hi - lo) / max(1, bins)
    for v in values:
        idx = int((v - lo) / step) if step else 0
        idx = max(0, min(bins - 1, idx))
        out[idx] += 1
    return out


def load_play(rel_path: str) -> Optional[Dict]:
    """Load a single play doc by its opaque reference (DB id-prefix or file
    path relative to ROOT). Returns None if missing or unreachable."""
    return _storage.load_play(rel_path)


def delete_play(rel_path: str) -> bool:
    """Delete a single play by opaque ref. Returns True if removed, False if
    not found / outside the plays sandbox / DB unavailable."""
    return _storage.delete_play(rel_path)


# ----------------------------------------------------------------------
# session registry (thread-safe)

def _prune_sessions_locked(now: Optional[float] = None):
    now = time.time() if now is None else float(now)
    expired = [
        sid for sid, sess in _SESSIONS.items()
        if sess.submitted or now - getattr(sess, "last_active_at", sess.started_at) > SESSION_TTL_SECONDS
    ]
    for sid in expired:
        _SESSIONS.pop(sid, None)
    overflow = len(_SESSIONS) - MAX_SESSIONS + 1
    if overflow > 0:
        oldest = sorted(
            _SESSIONS.items(),
            key=lambda item: getattr(item[1], "last_active_at", item[1].started_at),
        )
        for sid, _ in oldest[:overflow]:
            _SESSIONS.pop(sid, None)
    # Best-effort sweep of persisted rows older than the TTL so stale sessions
    # don't accumulate forever in Postgres / disk. Failures are non-fatal.
    try:
        _storage.purge_expired_game_sessions(now - SESSION_TTL_SECONDS)
    except Exception:
        pass


def persist_session(sess: PlaySession) -> None:
    """Best-effort write-through to the storage layer. Called after any
    state-mutating session op so a server restart can rehydrate from the
    last known step. Storage errors are swallowed because losing one
    persistence write is better than 500-ing the active gameplay request."""
    try:
        _storage.save_game_session(sess.to_persisted_doc())
    except Exception:
        pass


def create_session(scenario_id: str, tier: str, nickname: str, role: str = "",
                   user: Optional[Dict] = None) -> PlaySession:
    sess = PlaySession(scenario_id, tier, nickname, role, user=user)
    with _LOCK:
        _prune_sessions_locked()
        _SESSIONS[sess.session_id] = sess
    persist_session(sess)
    return sess


def get_session(session_id: str) -> Optional[PlaySession]:
    """Return the session for `session_id`, falling back to the storage
    layer when the in-memory cache misses (e.g. after a server restart).
    Hydrated sessions are reinserted into _SESSIONS so subsequent calls
    skip the disk hit."""
    if not session_id:
        return None
    with _LOCK:
        sess = _SESSIONS.get(session_id)
        if sess is not None:
            return sess
    try:
        doc = _storage.load_game_session(session_id)
    except Exception:
        doc = None
    if not doc or doc.get("submitted"):
        return None
    try:
        sess = PlaySession.from_persisted_doc(doc)
    except Exception:
        # Corrupted or scenario-changed doc — drop it so the user gets a
        # clean "session not found" rather than a permanent 500.
        try:
            _storage.delete_game_session(session_id)
        except Exception:
            pass
        return None
    with _LOCK:
        _SESSIONS[sess.session_id] = sess
    return sess


def drop_session(session_id: str):
    with _LOCK:
        _SESSIONS.pop(session_id, None)
    try:
        _storage.delete_game_session(session_id)
    except Exception:
        pass


def session_count() -> int:
    with _LOCK:
        return len(_SESSIONS)
