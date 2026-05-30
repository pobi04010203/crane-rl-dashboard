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
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from .env import CraneSchedulingEnv
    from .scorer import score_schedule, DEFAULT_WEIGHTS
    from .scenarios import get_scenario
except ImportError:
    from env import CraneSchedulingEnv
    from scorer import score_schedule, DEFAULT_WEIGHTS
    from scenarios import get_scenario


ROOT = Path(__file__).resolve().parent.parent
PLAYS_DIR = ROOT / "human_plays"
PREFERENCES_DIR = ROOT / "human_preferences"

_SESSIONS: Dict[str, "PlaySession"] = {}
_LOCK = threading.Lock()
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


class PlaySession:
    """Single human-play session for one scenario.

    The env is fully rebuilt from the scenario each time the user undoes,
    then all preceding accepted actions are replayed. Scenarios are small
    enough (<=20 lifts) that replay-based undo is simpler than snapshotting
    env internals.
    """

    def __init__(self, scenario_id: str, tier: str, nickname: str, role: str = ""):
        scen = get_scenario(scenario_id)
        if not scen:
            raise ValueError(f"unknown scenario: {scenario_id}")
        self.session_id: str = uuid.uuid4().hex[:16]
        self.scenario = scen
        self.scenario_id = scenario_id
        self.tier = tier
        self.nickname = _safe_nick(nickname)
        self.role = str(role or "")[:_ROLE_MAX]
        self.started_at = time.time()
        # Accepted user step decisions (each step = dict {crane_id: lift_id or None})
        self.user_steps: List[Dict] = []
        # Undo count for telemetry
        self.undo_count = 0
        self.submitted = False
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
        """Rebuild env from scratch and apply all accepted user_steps."""
        self._reset_env()
        for step_decisions in self.user_steps:
            actions = self._decisions_to_action_vector(step_decisions)
            self.env.step(actions)

    # ------------------------------------------------------------------
    # action translation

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
            "restricted_executed": summary["restrictedExecuted"],
            "per_crane_jobs": per_jobs,
            "per_crane_busy": {k: round(v, 2) for k, v in per_busy.items()},
            "job_balance_min_max": [int(min(jobs_vals)), int(max(jobs_vals))] if jobs_vals else [0, 0],
            "time_balance_min_max": [round(min(busy_vals), 2), round(max(busy_vals), 2)],
        }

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
        }

    # ------------------------------------------------------------------
    # session ops

    def submit_step(self, decisions: Dict[str, Optional[str]]):
        """Accept a step. `decisions` maps crane_id → lift_id (or None / '__idle__'
        to idle that crane this step). Validates first, only mutates env on
        success. Raises ValueError on invalid input.

        Returns the new state dict.
        """
        if self.env.is_done():
            raise ValueError("session already finished")
        # Validate by re-running translation. _decisions_to_action_vector
        # raises ValueError before any env mutation occurs.
        actions = self._decisions_to_action_vector(decisions)
        if not any(decisions.get(c.id) not in (None, "", "__idle__") for c in self.env.cranes):
            raise ValueError("적어도 한 크레인에는 양중을 배정해야 합니다")
        self.env.step(actions)
        # Persist the decisions verbatim so undo / replay reproduces exactly
        # the same trajectory.
        normalized = {c.id: decisions.get(c.id) or None for c in self.env.cranes}
        self.user_steps.append(normalized)
        return self.state()

    def undo(self) -> Dict:
        if not self.user_steps:
            return self.state()
        self.user_steps.pop()
        self.undo_count += 1
        self._replay()
        return self.state()

    def restart(self) -> Dict:
        self.user_steps.clear()
        self.undo_count = 0
        self._reset_env()
        return self.state()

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
            "restricted_executed": raw["restricted_executed"],
            "per_crane_jobs": raw["per_crane_jobs"],
            "per_crane_busy": raw["per_crane_busy"],
        }
        play_doc = {
            "meta": {
                "tier": self.tier,
                "scenario_id": self.scenario_id,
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
        path = _save_play(self.tier, self.scenario_id, self.nickname, play_doc)
        self.submitted = True
        return play_doc, str(path.relative_to(ROOT))


# ----------------------------------------------------------------------
# disk persistence

def _iso_ts(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def _save_play(tier: str, scenario_id: str, nickname: str, doc: Dict) -> Path:
    safe_tier = re.sub(r"[^A-Za-z0-9_-]", "", tier or "unknown") or "unknown"
    safe_scen = re.sub(r"[^A-Za-z0-9_-]", "", scenario_id or "unknown") or "unknown"
    safe_nick = _safe_nick(nickname)
    dirpath = PLAYS_DIR / safe_scen / safe_tier
    dirpath.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = dirpath / f"{stamp}_{safe_nick}.json"
    # If a play with the same timestamp/nick exists, append a numeric suffix.
    if path.exists():
        i = 1
        while True:
            cand = dirpath / f"{stamp}_{safe_nick}_{i}.json"
            if not cand.exists():
                path = cand
                break
            i += 1
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def list_plays(scenario_id: Optional[str] = None, tier: Optional[str] = None) -> List[Dict]:
    """Walk human_plays/ and return play summaries (meta + score). Used by
    leaderboard (Phase 2) and IRL loader (Phase 3)."""
    out = []
    if not PLAYS_DIR.exists():
        return out
    for scen_dir in sorted(PLAYS_DIR.iterdir()):
        if not scen_dir.is_dir():
            continue
        if scenario_id and scen_dir.name != scenario_id:
            continue
        for tier_dir in sorted(scen_dir.iterdir()):
            if not tier_dir.is_dir():
                continue
            if tier and tier_dir.name != tier:
                continue
            for f in sorted(tier_dir.glob("*.json")):
                try:
                    doc = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                meta = doc.get("meta") or {}
                score = doc.get("scorer_snapshot") or {}
                outcome = doc.get("outcome") or {}
                out.append({
                    "path": str(f.relative_to(ROOT)),
                    "scenario_id": meta.get("scenario_id"),
                    "tier": meta.get("tier"),
                    "nickname": meta.get("nickname"),
                    "submitted_at": meta.get("submitted_at"),
                    "play_seconds": meta.get("play_seconds"),
                    "undo_count": meta.get("undo_count"),
                    "makespan": outcome.get("makespan"),
                    "done": outcome.get("done"),
                    "total": outcome.get("total"),
                    "totalScore": score.get("totalScore"),
                    "grade": score.get("grade"),
                })
    return out


def summary_by_scenario(tier: Optional[str] = None) -> List[Dict]:
    """Aggregate stats per scenario for the leaderboard view.

    For each scenario that has at least one play, returns:
      n_plays, score min / avg / median / max, grade distribution,
      avg makespan, completion rate, latest 5 entries.

    Filters by tier when given. Plays are bucketed by scenario_id +
    tier folder, so the returned tier matches the disk layout.
    """
    if not PLAYS_DIR.exists():
        return []
    buckets: Dict[tuple, List[Dict]] = {}
    for scen_dir in sorted(PLAYS_DIR.iterdir()):
        if not scen_dir.is_dir():
            continue
        for tier_dir in sorted(scen_dir.iterdir()):
            if not tier_dir.is_dir():
                continue
            if tier and tier_dir.name != tier:
                continue
            key = (scen_dir.name, tier_dir.name)
            for f in sorted(tier_dir.glob("*.json")):
                try:
                    doc = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                meta = doc.get("meta") or {}
                snap = doc.get("scorer_snapshot") or {}
                outcome = doc.get("outcome") or {}
                buckets.setdefault(key, []).append({
                    "path": str(f.relative_to(ROOT)),
                    "nickname": meta.get("nickname"),
                    "submitted_at": meta.get("submitted_at"),
                    "play_seconds": meta.get("play_seconds"),
                    "undo_count": meta.get("undo_count"),
                    "totalScore": snap.get("totalScore"),
                    "grade": snap.get("grade"),
                    "makespan": outcome.get("makespan"),
                    "done": outcome.get("done"),
                    "total": outcome.get("total"),
                })
    out = []
    for (scen, tr), plays in buckets.items():
        scores = [p["totalScore"] for p in plays if isinstance(p["totalScore"], (int, float))]
        scores.sort()
        makespans = [p["makespan"] for p in plays if isinstance(p["makespan"], (int, float))]
        completion = sum(1 for p in plays if p["done"] == p["total"]) / max(1, len(plays))
        grade_dist: Dict[str, int] = {}
        for p in plays:
            g = p.get("grade") or "?"
            grade_dist[g] = grade_dist.get(g, 0) + 1
        out.append({
            "scenario_id": scen,
            "tier": tr,
            "n_plays": len(plays),
            "completion_rate": round(completion, 3),
            "score_min": round(min(scores), 2) if scores else None,
            "score_max": round(max(scores), 2) if scores else None,
            "score_avg": round(sum(scores) / len(scores), 2) if scores else None,
            "score_median": round(scores[len(scores) // 2], 2) if scores else None,
            "makespan_avg": round(sum(makespans) / len(makespans), 2) if makespans else None,
            "grade_dist": grade_dist,
            "recent": sorted(plays, key=lambda p: p.get("submitted_at") or "", reverse=True)[:5],
            "score_histogram": _histogram(scores, bins=10, lo=0, hi=100),
        })
    out.sort(key=lambda s: (s["scenario_id"], s["tier"]))
    return out


def _histogram(values, bins: int = 10, lo: float = 0, hi: float = 100) -> List[int]:
    """Simple integer histogram of `values` over [lo, hi) with `bins` equal
    bins. Values outside the range are clamped into the nearest bin."""
    if not values:
        return [0] * bins
    out = [0] * bins
    step = (hi - lo) / max(1, bins)
    for v in values:
        idx = int((v - lo) / step) if step else 0
        idx = max(0, min(bins - 1, idx))
        out[idx] += 1
    return out


def save_preference(scenario_id: str, human_play_path: str, ai_baseline: Dict,
                     chosen: str, reason: str = "", nickname: str = "anon",
                     tier: str = "unknown", role: str = "") -> Path:
    """Persist an explicit A/B preference label (Phase 5).

    `chosen` is one of 'human' / 'ai' / 'tie'. 'tie' is recorded but excluded
    from the IRL pair generation (no information).

    `ai_baseline` should include the policy name and outcome (events / makespan
    / raw counters) so the IRL loader can reconstruct φ without re-running
    the AI rollout.
    """
    if chosen not in ("human", "ai", "tie"):
        raise ValueError(f"chosen must be 'human', 'ai', or 'tie' (got {chosen})")
    safe_tier = re.sub(r"[^A-Za-z0-9_-]", "", tier or "unknown") or "unknown"
    safe_scen = re.sub(r"[^A-Za-z0-9_-]", "", scenario_id or "unknown") or "unknown"
    safe_nick = _safe_nick(nickname)
    dirpath = PREFERENCES_DIR / safe_scen / safe_tier
    dirpath.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = dirpath / f"{stamp}_{safe_nick}.json"
    if path.exists():
        i = 1
        while True:
            cand = dirpath / f"{stamp}_{safe_nick}_{i}.json"
            if not cand.exists():
                path = cand
                break
            i += 1
    doc = {
        "meta": {
            "tier": tier,
            "scenario_id": scenario_id,
            "nickname": safe_nick,
            "role": role,
            "ts": _iso_ts(time.time()),
        },
        "human_play_path": human_play_path,
        "ai_baseline": ai_baseline,
        "chosen": chosen,
        "reason": str(reason or "")[:240],
    }
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def list_preferences(scenario_id: Optional[str] = None, tier: Optional[str] = None) -> List[Dict]:
    """Enumerate stored preference labels (Phase 5)."""
    out = []
    if not PREFERENCES_DIR.exists():
        return out
    for scen_dir in sorted(PREFERENCES_DIR.iterdir()):
        if not scen_dir.is_dir():
            continue
        if scenario_id and scen_dir.name != scenario_id:
            continue
        for tier_dir in sorted(scen_dir.iterdir()):
            if not tier_dir.is_dir():
                continue
            if tier and tier_dir.name != tier:
                continue
            for f in sorted(tier_dir.glob("*.json")):
                try:
                    doc = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                out.append({
                    "path": str(f.relative_to(ROOT)),
                    "scenario_id": (doc.get("meta") or {}).get("scenario_id"),
                    "tier": (doc.get("meta") or {}).get("tier"),
                    "nickname": (doc.get("meta") or {}).get("nickname"),
                    "chosen": doc.get("chosen"),
                    "reason": doc.get("reason"),
                    "ts": (doc.get("meta") or {}).get("ts"),
                })
    return out


def load_play(rel_path: str) -> Optional[Dict]:
    """Load a single play doc by its relative-to-ROOT path. Returns None if
    the path is outside human_plays/ or missing."""
    target = (ROOT / rel_path).resolve()
    try:
        target.relative_to(PLAYS_DIR.resolve())
    except ValueError:
        return None
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


# ----------------------------------------------------------------------
# session registry (thread-safe)

def create_session(scenario_id: str, tier: str, nickname: str, role: str = "") -> PlaySession:
    sess = PlaySession(scenario_id, tier, nickname, role)
    with _LOCK:
        _SESSIONS[sess.session_id] = sess
    return sess


def get_session(session_id: str) -> Optional[PlaySession]:
    with _LOCK:
        return _SESSIONS.get(session_id)


def drop_session(session_id: str):
    with _LOCK:
        _SESSIONS.pop(session_id, None)


def session_count() -> int:
    with _LOCK:
        return len(_SESSIONS)
