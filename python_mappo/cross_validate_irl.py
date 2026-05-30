"""Mutual-validation report between the game-IRL track and the
auto_reward_opt track.

Design decision (GAMIFICATION_BT_IRL_DESIGN.md option 2):

  Game-IRL  →  5-dim *evaluation* category weights (what humans value)
  auto_reward → 7-dim *training* reward-shaping coefficients (how to train RL)

These two outputs live in different spaces and are NOT directly comparable.
Rather than feeding one into the other (the `--irl-prior` flow), this module
keeps them independent and produces a *cross-validation report*:

  • Re-score every auto_reward trial under both DEFAULT_WEIGHTS and the IRL
    weights, then report ranking shift (Kendall tau, top-K overlap, best-
    trial agreement). If the two rankings agree, the auto-search and human
    preferences are converging on the same training reward; if they diverge,
    the user needs to decide which signal to trust for the final model.

  • Compare average human-play scores against the auto_reward best-trial
    score on the SAME scoring scale (so we can say "humans outperform AI under
    their own preference weights by Δ").

Does NOT mutate any state. Does NOT trigger RL training. Read-only analysis.

CLI:
    python -m python_mappo.cross_validate_irl \\
        --irl-prior irl_priors/irl_prior_<DATE>.json \\
        --auto-reward-run python_mappo/auto_reward_runs/<RUN_NAME> \\
        --out irl_priors/cross_validate_<DATE>.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from .scorer import score_schedule, DEFAULT_WEIGHTS
    from .human_play import PLAYS_DIR, ROOT, list_plays, load_play
    from .scenarios import get_scenario
except ImportError:
    from scorer import score_schedule, DEFAULT_WEIGHTS
    from human_play import PLAYS_DIR, ROOT, list_plays, load_play
    from scenarios import get_scenario


# ---------------------------------------------------------------------------
# Loaders

def _load_irl_weights(path: Path) -> Dict[str, float]:
    """Pull the 5-dim weights dict out of an irl_prior JSON file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return _load_irl_weights_from_doc(doc, source=str(path))


def _load_irl_weights_from_doc(doc: Dict, source: str = "doc") -> Dict[str, float]:
    """Pull the 5-dim weights dict from an in-memory IRL prior doc (e.g. one
    just fetched from the Postgres storage). Same validation as the
    file-based loader."""
    w = doc.get("weights") if isinstance(doc, dict) else None
    if not isinstance(w, dict):
        raise SystemExit(f"IRL prior does not contain top-level 'weights' dict: {source}")
    return {k: float(v) for k, v in w.items() if k in DEFAULT_WEIGHTS}


def _load_trials(run_dir: Path) -> List[Dict]:
    """Read each trial's site_eval.json (has the full event-level result).
    Falls back to trial_summary.json if site_eval is missing (older runs)."""
    out: List[Dict] = []
    for tdir in sorted(run_dir.glob("trial_*")):
        site_eval_path = tdir / "site_eval.json"
        if site_eval_path.exists():
            try:
                doc = json.loads(site_eval_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            result = doc.get("result") if isinstance(doc, dict) and "result" in doc else doc
            if not isinstance(result, dict) or not result.get("events"):
                continue
            trial_num_str = tdir.name.replace("trial_", "")
            try:
                trial_num = int(trial_num_str)
            except ValueError:
                continue
            params = {
                "fixed_duration": result.get("fixed_duration") or 25.0,
                "setup_time": result.get("setup_time") or 10.0,
                "teardown_time": result.get("teardown_time") or 5.0,
            }
            out.append({
                "trial": trial_num,
                "trial_dir": str(tdir),
                "result": result,
                "params": params,
            })
        else:
            # Fall back to summary if no site_eval. We can only re-score under
            # the original weights — flag this so the report shows it.
            sf = tdir / "trial_summary.json"
            if not sf.exists():
                continue
            try:
                summ = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append({
                "trial": int(summ.get("trial") or 0),
                "trial_dir": str(tdir),
                "result": None,
                "params": {},
                "stored_score": (summ.get("score") or {}).get("totalScore"),
                "stored_reward": summ.get("reward") or {},
            })
    out.sort(key=lambda t: t["trial"])
    return out


# ---------------------------------------------------------------------------
# Re-scoring + ranking

def _rescore(result: Dict, params: Dict, weights: Dict[str, float]) -> Dict:
    """score_schedule wrapper that fills missing weight keys from DEFAULT.
    The IRL output normalizes to sum=100 over the 5 scorer categories, but
    if it dropped a category, treat that as weight 0 (no preference)."""
    full = {k: float(weights.get(k, 0.0)) for k in DEFAULT_WEIGHTS}
    if sum(full.values()) <= 1e-9:
        # Pathological IRL output — fall back to default for the rescore so
        # we don't divide by zero. Surface this in the report.
        full = dict(DEFAULT_WEIGHTS)
    return score_schedule(result, params=params, weights=full)


def _kendall_tau(rank_a: List[int], rank_b: List[int]) -> Optional[float]:
    """Trial-id list ordered best→worst under each weighting. Returns
    Kendall tau-b in [-1, 1]; 1=perfect agreement, -1=fully reversed,
    0=no correlation."""
    n = len(rank_a)
    if n < 2 or n != len(rank_b):
        return None
    pos_b = {t: i for i, t in enumerate(rank_b)}
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_i, a_j = i, j
            b_i, b_j = pos_b.get(rank_a[i]), pos_b.get(rank_a[j])
            if b_i is None or b_j is None:
                continue
            sign_a = a_i - a_j   # always negative (i < j)
            sign_b = b_i - b_j
            if sign_a * sign_b > 0:
                concordant += 1
            elif sign_a * sign_b < 0:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return None
    return (concordant - discordant) / total


def _topk_overlap(rank_a: List[int], rank_b: List[int], k: int) -> Optional[float]:
    if not rank_a or not rank_b:
        return None
    sa = set(rank_a[:k])
    sb = set(rank_b[:k])
    return len(sa & sb) / max(1, k)


# ---------------------------------------------------------------------------
# Per-scenario human vs auto_reward comparison

def _aggregate_human_scores_per_scenario(irl_weights: Dict[str, float]) -> Dict[str, Dict]:
    """For each scenario with human plays, compute the average human play
    score under (default, IRL) weights. The play's outcome.events are stored
    inside the play JSON; we re-score them here."""
    out: Dict[str, Dict] = {}
    for entry in list_plays():
        doc = load_play(entry["path"])
        if not doc:
            continue
        outcome = doc.get("outcome") or {}
        layout = doc.get("layout") or {}
        cfg = doc.get("config") or {}
        result = {
            "events": outcome.get("events") or [],
            "makespan": outcome.get("makespan", 0.0),
            "done": outcome.get("done", 0),
            "total": outcome.get("total", 0),
            "softInter": outcome.get("raw", {}).get("soft_interference_count", 0),
            "cranes": [{"id": c.get("id")} for c in layout.get("cranes") or []],
            "lifts": layout.get("lifts") or [],
            "restrictedZones": layout.get("restrictedZones") or [],
        }
        params = {
            "fixed_duration": cfg.get("fixed_duration", 25.0),
            "setup_time": cfg.get("setup_time", 10.0),
            "teardown_time": cfg.get("teardown_time", 5.0),
        }
        s_default = score_schedule(result, params=params, weights=dict(DEFAULT_WEIGHTS))["totalScore"]
        s_irl = _rescore(result, params, irl_weights)["totalScore"]
        sid = entry["scenario_id"]
        bucket = out.setdefault(sid, {"n": 0, "default_scores": [], "irl_scores": []})
        bucket["n"] += 1
        bucket["default_scores"].append(s_default)
        bucket["irl_scores"].append(s_irl)
    for sid, b in out.items():
        b["default_avg"] = round(statistics.mean(b["default_scores"]), 2) if b["default_scores"] else None
        b["irl_avg"] = round(statistics.mean(b["irl_scores"]), 2) if b["irl_scores"] else None
        b["default_max"] = round(max(b["default_scores"]), 2) if b["default_scores"] else None
        b["irl_max"] = round(max(b["irl_scores"]), 2) if b["irl_scores"] else None
        # Drop the raw arrays once we have summary stats — keeps the report
        # output compact for the leaderboard view.
        del b["default_scores"]
        del b["irl_scores"]
    return out


# ---------------------------------------------------------------------------
# Main report builder

def cross_validate(irl_prior_source, auto_reward_run_dir: Path) -> Dict:
    """`irl_prior_source` may be a Path to a JSON file or an in-memory dict
    (the latter is what `/api/game/irl/cross-validate` passes after pulling
    the doc from storage)."""
    if isinstance(irl_prior_source, dict):
        irl_w = _load_irl_weights_from_doc(irl_prior_source, source="storage")
        prior_label = "storage"
    else:
        irl_w = _load_irl_weights(Path(irl_prior_source))
        prior_label = str(irl_prior_source)
    trials = _load_trials(auto_reward_run_dir)
    trials_with_result = [t for t in trials if t["result"] is not None]
    rescored: List[Dict] = []
    for t in trials_with_result:
        s_default = score_schedule(t["result"], params=t["params"], weights=dict(DEFAULT_WEIGHTS))
        s_irl = _rescore(t["result"], t["params"], irl_w)
        rescored.append({
            "trial": t["trial"],
            "trial_dir": t["trial_dir"],
            "default_score": s_default["totalScore"],
            "default_grade": s_default["grade"],
            "irl_score": s_irl["totalScore"],
            "irl_grade": s_irl["grade"],
            "delta": round(s_irl["totalScore"] - s_default["totalScore"], 3),
        })
    rank_default = [r["trial"] for r in sorted(rescored, key=lambda x: -x["default_score"])]
    rank_irl = [r["trial"] for r in sorted(rescored, key=lambda x: -x["irl_score"])]
    top5_overlap = _topk_overlap(rank_default, rank_irl, 5)
    tau = _kendall_tau(rank_default, rank_irl)
    best_default = rank_default[0] if rank_default else None
    best_irl = rank_irl[0] if rank_irl else None
    best_agreement = (best_default == best_irl) if (best_default is not None and best_irl is not None) else None

    # Human comparison
    human_per_scenario = _aggregate_human_scores_per_scenario(irl_w)

    return {
        "ok": True,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "irl_prior_path": prior_label,
        "auto_reward_run_dir": str(auto_reward_run_dir),
        "irl_weights": irl_w,
        "default_weights": dict(DEFAULT_WEIGHTS),
        "n_trials": len(trials_with_result),
        "n_trials_skipped_no_site_eval": len(trials) - len(trials_with_result),
        "trial_rescores": sorted(rescored, key=lambda x: -x["irl_score"]),
        "ranking_default_top5": rank_default[:5],
        "ranking_irl_top5": rank_irl[:5],
        "best_default": best_default,
        "best_irl": best_irl,
        "best_agreement": best_agreement,
        "top5_overlap": top5_overlap,
        "kendall_tau": tau,
        "human_scores_per_scenario": human_per_scenario,
        "interpretation": (
            "kendall_tau≈+1: 두 기준이 같은 순위를 매김 → IRL prior 주입 효과 미미. "
            "kendall_tau≈0: 두 기준이 독립적 → 어느 쪽을 택할지 명시적 선택 필요. "
            "kendall_tau<0: 반대 방향 → 인간 선호와 시스템 기본 채점 기준이 실제로 다름 → IRL 신호가 의미 있음."
        ),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Cross-validate game-IRL weights against an auto_reward_opt run (no integration, just agreement check)."
    )
    ap.add_argument("--irl-prior", required=True, help="IRL prior JSON (from irl_from_plays.py)")
    ap.add_argument("--auto-reward-run", required=True,
                    help="auto_reward_runs subdir containing trial_* dirs with site_eval.json")
    ap.add_argument("--out", default="", help="output JSON path; default = irl_priors/cross_validate_<DATE>.json")
    args = ap.parse_args()
    report = cross_validate(Path(args.irl_prior), Path(args.auto_reward_run))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        ref = str(out_path)
    else:
        try:
            from .storage import save_irl_artifact, IRL_KIND_CROSS_VALIDATE
        except ImportError:
            from storage import save_irl_artifact, IRL_KIND_CROSS_VALIDATE
        ref = save_irl_artifact(IRL_KIND_CROSS_VALIDATE, report,
                                 label=f"cli:{Path(args.auto_reward_run).name}")
    print(f"wrote {ref}")
    print(f"n_trials rescored: {report['n_trials']}")
    print(f"best by DEFAULT weights:  trial #{report['best_default']}")
    print(f"best by IRL weights:      trial #{report['best_irl']}")
    print(f"top-5 overlap: {report['top5_overlap']}")
    print(f"Kendall tau:   {report['kendall_tau']}")


if __name__ == "__main__":
    main()
