"""Conditional MaxEnt IRL on human crane-game demonstrations.

Reads submitted human plays and automatically generated baseline rollouts for
the same scenarios, then fits the 7 training reward coefficients used by
``CraneSchedulingEnv``:

    r_single, r_all, r_same, p_idle, p_inter_soft, p_time, p_move

The user does not need to choose between two alternatives. Each submitted play
is treated as an expert demonstration. For each scenario, the model asks:

    P(human trajectory | human trajectory + automatic candidate pool)

and maximizes that conditional likelihood. Bootstrap resampling of
demonstration pools gives confidence intervals, which ``auto_reward_opt`` can
use to narrow its Optuna search bounds.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from crane_core.env import CraneSchedulingEnv
    from crane_core.scenarios import get_scenario
    from .human_play import PLAYS_DIR, PREFERENCES_DIR, ROOT, load_play, list_plays
except ImportError:
    from crane_core.env import CraneSchedulingEnv
    from crane_core.scenarios import get_scenario
    from human_play import PLAYS_DIR, PREFERENCES_DIR, ROOT, load_play, list_plays


FEATURE_NAMES = [
    "r_single",
    "r_all",
    "r_same",
    "p_idle",
    "p_inter_soft",
    "p_time",
    "p_move",
]

# Same defaults as rl_trainer/config.yaml. Kept local so game IRL still works in
# lightweight deployments where PyTorch/rl_trainer imports may be unavailable.
DEFAULT_REWARD_COEFS = {
    "r_single": 10.0,
    "r_all": 100.0,
    "r_same": 3.0,
    "p_idle": -0.5,
    "p_inter_soft": -3.0,
    "p_time": -0.1,
    "p_move": -0.02,
}

# Fit dimensionless multipliers around the current reward scale, then convert
# back to raw reward coefficients. This preserves reward-space units while
# keeping the optimizer well-conditioned across count/time/distance features.
COEF_SCALE = {k: max(abs(v), 1e-9) for k, v in DEFAULT_REWARD_COEFS.items()}
PRIOR_THETA = np.array(
    [DEFAULT_REWARD_COEFS[k] / COEF_SCALE[k] for k in FEATURE_NAMES],
    dtype=np.float64,
)
SCALE_VEC = np.array([COEF_SCALE[k] for k in FEATURE_NAMES], dtype=np.float64)


# ---------------------------------------------------------------------------
# Feature extraction

def _event_busy_time(e: Dict) -> float:
    return (
        float(e.get("teardown", 0.0) or 0.0)
        + float(e.get("travel", 0.0) or 0.0)
        + float(e.get("setup", 0.0) or 0.0)
        + float(e.get("duration", 0.0) or 0.0)
        + float(e.get("finalTeardown", 0.0) or 0.0)
    )


def _infer_idle_from_actions(doc: Dict) -> int:
    """Best-effort legacy fallback for plays saved before idle counters existed."""
    actions = doc.get("actions") or []
    if not isinstance(actions, list):
        return 0
    idle = 0
    for step in actions:
        if not isinstance(step, dict):
            continue
        for decision in step.values():
            if decision in (None, "", "__idle__"):
                idle += 1
            elif isinstance(decision, dict) and not (decision.get("lift_id") or decision.get("liftId")):
                idle += 1
    return idle


def _phi_from_result(result: Dict, fallback_doc: Optional[Dict] = None) -> np.ndarray:
    """7-dim raw reward feature vector for one trajectory.

    The vector is the coefficient-free part of the environment reward:

      reward = coef · phi

    Costs are represented as positive magnitudes; their coefficients are
    expected to be negative if the demonstrations avoid them.
    """
    events = result.get("events") or []
    total = int(result.get("total") or len(result.get("lifts") or []))
    done = int(result.get("done") or len({e.get("liftId") for e in events if e.get("liftId") is not None}))
    soft = result.get("softInter")
    if soft is None:
        soft = result.get("soft")
    if soft is None:
        soft = sum(int(e.get("softConflict", 0) or 0) for e in events)
    idle = result.get("idleStepsTotal")
    if idle is None:
        raw = result.get("raw") if isinstance(result.get("raw"), dict) else {}
        idle = raw.get("idle_steps_total") if raw else None
    if idle is None and fallback_doc is not None:
        outcome = fallback_doc.get("outcome") or {}
        raw = outcome.get("raw") if isinstance(outcome.get("raw"), dict) else {}
        idle = raw.get("idle_steps_total")
    if idle is None and fallback_doc is not None:
        idle = _infer_idle_from_actions(fallback_doc)
    if idle is None:
        idle = 0

    vec = np.array([
        float(len(events) or done),
        1.0 if total > 0 and done >= total else 0.0,
        float(sum(1 for e in events if e.get("sameRadius"))),
        float(idle or 0.0),
        float(soft or 0.0),
        float(sum(_event_busy_time(e) for e in events)),
        float(sum(float(e.get("move", 0.0) or 0.0) for e in events)),
    ], dtype=np.float64)
    vec[~np.isfinite(vec)] = 0.0
    return vec


def _result_from_play_doc(doc: Dict) -> Dict:
    outcome = doc.get("outcome") or {}
    raw = outcome.get("raw") if isinstance(outcome.get("raw"), dict) else {}
    layout = doc.get("layout") or {}
    return {
        "events": outcome.get("events") or [],
        "makespan": outcome.get("makespan", 0.0),
        "done": outcome.get("done", 0),
        "total": outcome.get("total", 0),
        "softInter": raw.get("soft_interference_count", 0),
        "idleStepsTotal": raw.get("idle_steps_total"),
        "idleStepsPerCrane": raw.get("idle_steps_per_crane") or [],
        "cranes": [{"id": c.get("id")} for c in layout.get("cranes") or []],
        "lifts": layout.get("lifts") or [],
        "restrictedZones": layout.get("restrictedZones") or [],
    }


def _params_from_scenario(scenario_id: str, fallback_doc: Optional[Dict] = None) -> Dict:
    scen = get_scenario(scenario_id)
    if scen and scen.get("config"):
        cfg = scen["config"]
    elif fallback_doc and fallback_doc.get("config"):
        cfg = fallback_doc["config"]
    else:
        cfg = {}
    return {
        "fixed_duration": cfg.get("fixed_duration", 25.0),
        "setup_time": cfg.get("setup_time", 10.0),
        "teardown_time": cfg.get("teardown_time", 5.0),
        "num_cranes": len(scen["layout"]["cranes"]) if scen else None,
        "num_lifts": len(scen["layout"]["lifts"]) if scen else None,
    }


# ---------------------------------------------------------------------------
# Trajectory sources

def _load_play_entries(plays_dir: Path, tier: Optional[str] = None) -> List[Tuple[Dict, Dict]]:
    """Load summaries and docs from storage or an explicitly supplied directory."""
    requested = Path(plays_dir).resolve()
    if requested == Path(PLAYS_DIR).resolve():
        out: List[Tuple[Dict, Dict]] = []
        for summary in list_plays(tier=tier):
            ref = summary.get("path")
            doc = load_play(ref) if ref else None
            if doc:
                out.append((summary, doc))
        return out

    if not requested.exists() or not requested.is_dir():
        return []
    out = []
    for path in sorted(requested.rglob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
        play_tier = meta.get("tier") or "unknown"
        if tier and play_tier != tier:
            continue
        summary = {
            "path": str(path),
            "scenario_id": meta.get("scenario_id") or "unknown",
            "tier": play_tier,
        }
        out.append((summary, doc))
    return out


def load_human_trajectories(plays_dir: Path, tier: Optional[str] = None) -> List[Dict]:
    out = []
    for summary, doc in _load_play_entries(plays_dir, tier=tier):
        ref = summary.get("path")
        scen_id = summary.get("scenario_id") or "unknown"
        result = _result_from_play_doc(doc)
        phi = _phi_from_result(result, fallback_doc=doc)
        out.append({
            "scenario_id": scen_id,
            "source": "human",
            "tier": summary.get("tier") or "unknown",
            "path": ref,
            "phi": phi,
            "outcome": result,
        })
    return out


def generate_heuristic_baselines(
    scenario_ids: Iterable[str],
    policies: Sequence[str] = ("nearest", "radiusPriority", "random"),
    random_seeds: int = 5,
) -> List[Dict]:
    out = []
    for sid in scenario_ids:
        scen = get_scenario(sid)
        if not scen:
            continue
        cfg = dict(scen["config"])
        cfg["num_cranes"] = len(scen["layout"]["cranes"])
        cfg["num_lifts"] = len(scen["layout"]["lifts"])
        nL = cfg["num_lifts"]
        cfg["candidate_k"] = max(int(cfg.get("candidate_k", nL)), nL)
        for policy in policies:
            seeds = range(random_seeds) if policy == "random" else (0,)
            for seed in seeds:
                env = CraneSchedulingEnv(cfg)
                env.rng = random.Random(seed)
                try:
                    result = env.run_policy_layout(
                        policy,
                        scen["layout"]["cranes"],
                        scen["layout"]["lifts"],
                        restricted_zones=scen["layout"].get("restrictedZones") or [],
                    )
                except Exception:
                    continue
                out.append({
                    "scenario_id": sid,
                    "source": f"heuristic:{policy}:s{seed}",
                    "phi": _phi_from_result(result),
                    "outcome": result,
                })
    return out


def load_auto_reward_baselines(auto_reward_root: Path) -> List[Dict]:
    """Best-effort loader for auto_reward site evaluations.

    These only contribute when the saved result carries a scenario id matching a
    human-play scenario. Most ad-hoc site runs are therefore ignored by design;
    heuristic baselines remain the stable same-scenario pool.
    """
    out = []
    if not auto_reward_root.exists():
        return out
    for run_dir in sorted(auto_reward_root.iterdir()):
        if not run_dir.is_dir():
            continue
        for trial_dir in sorted(run_dir.glob("trial_*")):
            for candidate in ("site_eval.json", "dashboard_baseline_result.json", "result.json"):
                rp = trial_dir / candidate
                if not rp.exists():
                    continue
                try:
                    doc = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                result = doc.get("result") if isinstance(doc, dict) and "result" in doc else doc
                if not isinstance(result, dict) or not result.get("events"):
                    continue
                sid = result.get("scenarioId") or result.get("scenario_id")
                if not sid:
                    continue
                out.append({
                    "scenario_id": str(sid),
                    "source": f"auto_reward:{run_dir.name}/{trial_dir.name}",
                    "phi": _phi_from_result(result),
                    "outcome": result,
                })
                break
    return out


# ---------------------------------------------------------------------------
# Conditional MaxEnt model

def build_demo_pools(human: List[Dict], baselines: List[Dict]) -> List[Dict]:
    by_scen: Dict[str, List[Dict]] = {}
    for b in baselines:
        by_scen.setdefault(b["scenario_id"], []).append(b)

    pools = []
    for h in human:
        bs = by_scen.get(h["scenario_id"], [])
        if not bs:
            continue
        # Candidate 0 is always the demonstrated trajectory.
        phis = [h["phi"]] + [b["phi"] for b in bs]
        pools.append({
            "scenario_id": h["scenario_id"],
            "human": h,
            "baselines": bs,
            "phi": np.stack(phis, axis=0),
            "positive_index": 0,
        })
    return pools


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(x - m))))


def _conditional_loss_grad(theta: np.ndarray, pools: Sequence[Dict], l2: float) -> Tuple[float, np.ndarray]:
    if not pools:
        return 0.0, np.zeros_like(theta)
    loss = 0.0
    grad = np.zeros_like(theta)
    for pool in pools:
        # Z has reward-space utility units for dimensionless theta.
        z = np.asarray(pool["phi"], dtype=np.float64) * SCALE_VEC[None, :]
        pos = int(pool.get("positive_index", 0))
        utilities = z @ theta
        lse = _logsumexp(utilities)
        probs = np.exp(utilities - lse)
        loss += -float(utilities[pos]) + lse
        grad += -z[pos] + probs @ z
    n = float(len(pools))
    loss /= n
    grad /= n
    if l2 > 0:
        delta = theta - PRIOR_THETA
        loss += 0.5 * float(l2) * float(np.dot(delta, delta))
        grad += float(l2) * delta
    return loss, grad


def _conditional_maxent_fit(
    pools: Sequence[Dict],
    l2: float = 1.0,
    lr: float = 0.05,
    max_iter: int = 2500,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict]:
    """Fit dimensionless reward multipliers with Adam."""
    theta = PRIOR_THETA.astype(np.float64).copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    prev_loss: Optional[float] = None
    best_theta = theta.copy()
    best_loss = float("inf")
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for it in range(1, max_iter + 1):
        loss, grad = _conditional_loss_grad(theta, pools, l2=l2)
        if loss < best_loss:
            best_loss = loss
            best_theta = theta.copy()
        if prev_loss is not None and abs(prev_loss - loss) < tol:
            break
        prev_loss = loss
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
        theta = np.clip(theta, -1000.0, 1000.0)
    return best_theta, {"loss": best_loss, "iterations": it}


def _coef_from_theta(theta: np.ndarray) -> np.ndarray:
    return np.asarray(theta, dtype=np.float64) * SCALE_VEC


def fit_conditional_maxent(
    pools: Sequence[Dict],
    l2: float = 1.0,
    bootstrap: int = 0,
    seed: int = 0,
) -> Dict:
    if not pools:
        return {
            "coef": [DEFAULT_REWARD_COEFS[k] for k in FEATURE_NAMES],
            "std": [0.0] * len(FEATURE_NAMES),
            "ci_low": [DEFAULT_REWARD_COEFS[k] for k in FEATURE_NAMES],
            "ci_high": [DEFAULT_REWARD_COEFS[k] for k in FEATURE_NAMES],
            "n_pools": 0,
            "diagnostic": "no same-scenario demonstration pools available",
        }
    theta, diag = _conditional_maxent_fit(pools, l2=l2)
    coef_main = _coef_from_theta(theta)
    if bootstrap <= 0:
        return {
            "coef": coef_main.tolist(),
            "std": [0.0] * len(FEATURE_NAMES),
            "ci_low": coef_main.tolist(),
            "ci_high": coef_main.tolist(),
            "n_pools": int(len(pools)),
            "diagnostic": diag,
        }

    rng = np.random.default_rng(seed)
    samples = np.zeros((bootstrap, len(FEATURE_NAMES)), dtype=np.float64)
    n = len(pools)
    for i in range(bootstrap):
        idx = rng.integers(0, n, size=n)
        sample_pools = [pools[int(j)] for j in idx]
        theta_i, _ = _conditional_maxent_fit(sample_pools, l2=l2)
        samples[i] = _coef_from_theta(theta_i)
    std = samples.std(axis=0)
    ci_low = np.percentile(samples, 2.5, axis=0)
    ci_high = np.percentile(samples, 97.5, axis=0)
    return {
        "coef": coef_main.tolist(),
        "std": std.tolist(),
        "ci_low": ci_low.tolist(),
        "ci_high": ci_high.tolist(),
        "n_pools": int(n),
        "diagnostic": diag,
    }


# ---------------------------------------------------------------------------
# Orchestration

def run_irl(
    plays_dir: Path,
    auto_reward_root: Optional[Path] = None,
    tier: Optional[str] = None,
    labeler: str = "conditional_maxent",
    bootstrap: int = 0,
    heuristic_seeds: int = 5,
    include_heuristic: bool = True,
    l2: float = 1.0,
    prefs_dir: Optional[Path] = None,
) -> Dict:
    """End-to-end run. `labeler` is kept for API compatibility."""
    human = load_human_trajectories(plays_dir, tier=tier)
    if not human:
        all_plays = [summary for summary, _ in _load_play_entries(plays_dir)]
        if tier and all_plays:
            tier_counts: Dict[str, int] = {}
            for s in all_plays:
                t = s.get("tier") or "unknown"
                tier_counts[t] = tier_counts.get(t, 0) + 1
            avail = ", ".join(f"{t}={n}" for t, n in sorted(tier_counts.items()))
            msg = (f"플레이 기록이 tier='{tier}'에는 0건입니다. "
                   f"사용 가능한 tier 분포: {avail}.")
        else:
            msg = f"저장된 사람 플레이 기록이 없습니다 (tier={tier or '전체'})."
        return {"ok": False, "message": msg, "feature_names": FEATURE_NAMES}

    scenarios_seen = sorted({h["scenario_id"] for h in human})
    baselines: List[Dict] = []
    if include_heuristic and scenarios_seen:
        baselines += generate_heuristic_baselines(scenarios_seen, random_seeds=heuristic_seeds)
    if auto_reward_root is not None:
        baselines += load_auto_reward_baselines(auto_reward_root)

    pools = build_demo_pools(human, baselines)
    if not pools:
        return {
            "ok": False,
            "message": "같은 scenario의 자동 baseline이 없어 conditional MaxEnt pool을 만들 수 없습니다.",
            "feature_names": FEATURE_NAMES,
            "n_human": len(human),
            "n_baseline": len(baselines),
        }

    fit = fit_conditional_maxent(pools, l2=l2, bootstrap=bootstrap)

    diag_per_scenario: Dict[str, Dict] = {}
    for sid in scenarios_seen:
        h_n = sum(1 for h in human if h["scenario_id"] == sid)
        b_n = sum(1 for b in baselines if b["scenario_id"] == sid)
        p_n = sum(1 for p in pools if p["scenario_id"] == sid)
        diag_per_scenario[sid] = {"human": h_n, "baseline": b_n, "pools": p_n}

    reward_coef = dict(zip(FEATURE_NAMES, fit["coef"]))
    reward_std = dict(zip(FEATURE_NAMES, fit["std"]))
    reward_ci_low = dict(zip(FEATURE_NAMES, fit["ci_low"]))
    reward_ci_high = dict(zip(FEATURE_NAMES, fit["ci_high"]))
    return {
        "ok": True,
        "method": "conditional_maxent_v1",
        "feature_names": FEATURE_NAMES,
        "feature_semantics": "reward = sum(reward_coef[k] * phi[k]); cost features are positive magnitudes",
        "labeler": labeler or "conditional_maxent",
        "tier_filter": tier,
        "n_human": len(human),
        "n_baseline": len(baselines),
        "n_demo_pools": len(pools),
        # Backward-compatible alias for older UI text.
        "n_pairs": len(pools),
        "n_explicit_prefs": 0,
        "scenarios": sorted(diag_per_scenario.keys()),
        "per_scenario": diag_per_scenario,
        "reward_coef": reward_coef,
        "reward_coef_std": reward_std,
        "reward_coef_ci_low": reward_ci_low,
        "reward_coef_ci_high": reward_ci_high,
        # Backward-compatible aliases. These are no longer 5-dim scorer weights.
        "weights": reward_coef,
        "weight_std": reward_std,
        "weight_ci_low": reward_ci_low,
        "weight_ci_high": reward_ci_high,
        "reward_default_coef": dict(DEFAULT_REWARD_COEFS),
        "coef_scale": dict(COEF_SCALE),
        "bootstrap_iters": bootstrap,
        "l2": l2,
        "fit_diagnostic": fit.get("diagnostic"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# CLI

def main():
    ap = argparse.ArgumentParser(description="Conditional MaxEnt IRL on human crane-game demonstrations.")
    ap.add_argument("--plays", default=str(PLAYS_DIR), help="human_plays/ directory")
    ap.add_argument("--auto-reward-root", default="", help="optional auto_reward_runs/ root for same-scenario baselines")
    ap.add_argument("--tier", default=None, help="filter human plays by tier (general / expert)")
    ap.add_argument("--labeler", default="conditional_maxent",
                    help="kept for API compatibility; all non-explicit values use conditional MaxEnt")
    ap.add_argument("--prefs", default=str(PREFERENCES_DIR),
                    help="kept for API compatibility; explicit preferences are not required")
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="bootstrap iters for CI; 0 disables")
    ap.add_argument("--heuristic-seeds", type=int, default=5)
    ap.add_argument("--no-heuristic", action="store_true",
                    help="skip on-the-fly heuristic baseline generation")
    ap.add_argument("--l2", type=float, default=1.0,
                    help="ridge strength around the current default reward scale")
    ap.add_argument("--out", default="", help="output JSON path; default = irl_priors/irl_prior_<DATE>.json")
    args = ap.parse_args()

    result = run_irl(
        plays_dir=Path(args.plays),
        auto_reward_root=(Path(args.auto_reward_root) if args.auto_reward_root else None),
        tier=args.tier,
        labeler=args.labeler,
        bootstrap=args.bootstrap,
        heuristic_seeds=args.heuristic_seeds,
        include_heuristic=not args.no_heuristic,
        l2=args.l2,
        prefs_dir=Path(args.prefs) if args.prefs else None,
    )
    if not result.get("ok"):
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(2)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        ref = str(out_path)
    else:
        try:
            from crane_db.storage import save_irl_artifact, IRL_KIND_PRIOR
        except ImportError:
            from crane_db.storage import save_irl_artifact, IRL_KIND_PRIOR
        ref = save_irl_artifact(IRL_KIND_PRIOR, result,
                                 label=f"cli:conditional_maxent:{args.tier or 'all'}")
    print(f"wrote {ref}")
    print("reward coefficients: "
          + ", ".join(f"{k}={result['reward_coef'][k]:.4g}" for k in FEATURE_NAMES))
    print(f"n_pools={result['n_demo_pools']}, n_human={result['n_human']}, n_baseline={result['n_baseline']}")


if __name__ == "__main__":
    main()
