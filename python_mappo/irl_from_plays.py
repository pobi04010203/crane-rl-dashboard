"""Bradley-Terry IRL on human plays + baseline rollouts.

Reads human plays from `human_plays/<scenario>/<tier>/*.json` and AI baseline
rollouts (heuristic + optionally `auto_reward_runs/*/trial_*/*.json`) for the
same scenarios, builds preference pairs, and fits the 5 scorer-category
weights via logistic regression. Output is a JSON file consumable as a
warm-start / prior for `auto_reward_opt.py` in Phase 4.

Pipeline overview (see GAMIFICATION_BT_IRL_DESIGN.md §5):

  human plays  ─────────────┐
                            │  per scenario, compute φ(τ) ∈ R^5
  AI baselines  ────────────┘
                            │
                            ▼
                  preference pairs (winner φ, loser φ)
                  labeled by current scorer total
                            │
                            ▼
                  sklearn LogisticRegression(fit_intercept=False, L2)
                            │
                            ▼
                  bootstrap CI → w_irl ∈ R^5
                            │
                            ▼
                  irl_prior_<date>.json

By default the labeler is the existing scorer (sanity-check mode): if the
pipeline is wired correctly the recovered weights should approximate
`scorer.DEFAULT_WEIGHTS`. For real human-preference IRL, pass
`--labeler human_wins` to assume every human trajectory beats every AI
trajectory from the same scenario (Phase 3 default for non-tutorial tiers).

CLI:
    python -m python_mappo.irl_from_plays \\
        --plays human_plays \\
        --auto-reward-root python_mappo/auto_reward_runs \\
        --tier expert \\
        --labeler human_wins \\
        --bootstrap 500 \\
        --out python_mappo/irl_priors/irl_prior_<DATE>.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    from .env import CraneSchedulingEnv
    from .scorer import score_schedule, DEFAULT_WEIGHTS
    from .scenarios import get_scenario, SCENARIOS
    from .human_play import PLAYS_DIR, PREFERENCES_DIR, ROOT, load_play
except ImportError:
    from env import CraneSchedulingEnv
    from scorer import score_schedule, DEFAULT_WEIGHTS
    from scenarios import get_scenario, SCENARIOS
    from human_play import PLAYS_DIR, PREFERENCES_DIR, ROOT, load_play


# Feature names — must align with the 5 scorer categories so the recovered
# weights have the same semantics and can be directly compared with
# scorer.DEFAULT_WEIGHTS.
FEATURE_NAMES = ["completion", "makespan", "softInterference", "jobBalance", "timeBalance"]


# ---------------------------------------------------------------------------
# Feature extraction

def _phi_from_result(result: Dict, params: Optional[Dict] = None) -> np.ndarray:
    """5-dim feature vector for one trajectory, mirroring scorer.py's
    per-category scores normalized to [0, 1].

    We piggyback on scorer.score_schedule with uniform weights so we don't
    re-implement the per-category math here. The returned vector is:
        [completion, makespan, softInterference, jobBalance, timeBalance]
    each in [0, 1]. Bradley-Terry then learns the weight per dimension.
    """
    uniform = {k: 1.0 for k in FEATURE_NAMES}
    score = score_schedule(result, params=params, weights=uniform)
    cats = score.get("categories") or {}
    vec = np.array([
        cats.get(name, {}).get("score", 0.0) / 100.0
        for name in FEATURE_NAMES
    ], dtype=np.float64)
    return vec


def _result_from_play_doc(doc: Dict) -> Dict:
    """A human play JSON stores `outcome.events` + makespan + done. Convert
    that back into a result dict shaped like env.summary() so it can flow
    through scorer / _phi_from_result identically to an AI rollout."""
    outcome = doc.get("outcome") or {}
    layout = doc.get("layout") or {}
    return {
        "events": outcome.get("events") or [],
        "makespan": outcome.get("makespan", 0.0),
        "done": outcome.get("done", 0),
        "total": outcome.get("total", 0),
        "softInter": outcome.get("raw", {}).get("soft_interference_count", 0),
        "cranes": [{"id": c.get("id")} for c in layout.get("cranes") or []],
        "lifts": layout.get("lifts") or [],
        "restrictedZones": layout.get("restrictedZones") or [],
    }


def _params_from_scenario(scenario_id: str, fallback_doc: Optional[Dict] = None) -> Dict:
    """Pull env params (fixed_duration etc) from scenarios.py if we know the
    scenario, else fall back to the play's stored config."""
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

def load_human_trajectories(plays_dir: Path, tier: Optional[str] = None) -> List[Dict]:
    """Return [{scenario_id, source='human', phi, total_score, doc}, ...]
    for all submitted human plays under plays_dir. Filters by tier when given."""
    out = []
    if not plays_dir.exists():
        return out
    for scen_dir in sorted(plays_dir.iterdir()):
        if not scen_dir.is_dir():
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
                scen_id = scen_dir.name
                params = _params_from_scenario(scen_id, fallback_doc=doc)
                result = _result_from_play_doc(doc)
                phi = _phi_from_result(result, params=params)
                snap = doc.get("scorer_snapshot") or {}
                out.append({
                    "scenario_id": scen_id,
                    "source": "human",
                    "tier": tier_dir.name,
                    "path": str(f.relative_to(ROOT)),
                    "phi": phi,
                    "total_score": float(snap.get("totalScore") or 0.0),
                    "outcome": result,
                })
    return out


def generate_heuristic_baselines(scenario_ids: Iterable[str], policies=("nearest", "random"),
                                  random_seeds: int = 5) -> List[Dict]:
    """For each scenario, roll out a small set of heuristic policies (nearest,
    random with multiple seeds). Provides a comparison group when no
    auto_reward sweep exists yet."""
    out = []
    for sid in scenario_ids:
        scen = get_scenario(sid)
        if not scen:
            continue
        cfg = dict(scen["config"])
        cfg["num_cranes"] = len(scen["layout"]["cranes"])
        cfg["num_lifts"] = len(scen["layout"]["lifts"])
        nL = cfg["num_lifts"]
        # We want every legal lift visible — match human-play env so phi
        # comparison stays apples-to-apples on action availability.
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
                params = _params_from_scenario(sid)
                phi = _phi_from_result(result, params=params)
                # weighted total under current scorer DEFAULTs (used only for
                # 'scorer_label' labeler).
                tot = score_schedule(result, params=params, weights=dict(DEFAULT_WEIGHTS))["totalScore"]
                out.append({
                    "scenario_id": sid,
                    "source": f"heuristic:{policy}:s{seed}",
                    "phi": phi,
                    "total_score": float(tot),
                    "outcome": result,
                })
    return out


def load_auto_reward_baselines(auto_reward_root: Path) -> List[Dict]:
    """Walk auto_reward_runs/*/trial_*/dashboard_baseline_result.json (or
    similar) and load each as a baseline trajectory tagged with the trial's
    reward coefficients. Best-effort — missing/corrupt files are skipped.

    Each result must include `layout` so we can identify the scenario it
    targets. Phase 3 scope: we won't try to *match* an auto_reward rollout
    to a human-played scenario layout (their layouts may differ). Instead we
    bucket auto_reward results by their own internal `scenario_id` if present.
    """
    out = []
    if not auto_reward_root.exists():
        return out
    for run_dir in sorted(auto_reward_root.iterdir()):
        if not run_dir.is_dir():
            continue
        for trial_dir in sorted(run_dir.glob("trial_*")):
            for candidate in ("dashboard_baseline_result.json", "result.json"):
                rp = trial_dir / candidate
                if not rp.exists():
                    continue
                try:
                    doc = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                result = doc.get("result") if isinstance(doc, dict) and "result" in doc and "events" not in doc else doc
                if not isinstance(result, dict) or not result.get("events"):
                    continue
                # Auto-reward results don't carry a scenario_id by default —
                # we tag them with the trial path as the identifier so we can
                # at least keep them distinct.
                sid = result.get("scenarioId") or trial_dir.name
                params = {
                    "fixed_duration": result.get("fixed_duration") or 25.0,
                    "setup_time": result.get("setup_time") or 10.0,
                    "teardown_time": result.get("teardown_time") or 5.0,
                }
                phi = _phi_from_result(result, params=params)
                tot = score_schedule(result, params=params, weights=dict(DEFAULT_WEIGHTS))["totalScore"]
                out.append({
                    "scenario_id": sid,
                    "source": f"auto_reward:{run_dir.name}/{trial_dir.name}",
                    "phi": phi,
                    "total_score": float(tot),
                    "outcome": result,
                })
                break
    return out


def load_explicit_preferences(prefs_dir: Path) -> List[Dict]:
    """Load Phase 5 explicit preference labels. Each label is a (human_play,
    ai_baseline, chosen) triple. Returns design rows directly:
      [{phi_winner, phi_loser, source, scenario_id, ...}, ...]
    Ties are skipped.
    """
    out = []
    if not prefs_dir.exists():
        return out
    for scen_dir in sorted(prefs_dir.iterdir()):
        if not scen_dir.is_dir():
            continue
        for tier_dir in sorted(scen_dir.iterdir()):
            if not tier_dir.is_dir():
                continue
            for f in sorted(tier_dir.glob("*.json")):
                try:
                    pref = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                chosen = pref.get("chosen")
                if chosen not in ("human", "ai"):
                    continue
                human_path = pref.get("human_play_path")
                ai_baseline = pref.get("ai_baseline") or {}
                if not human_path or not ai_baseline:
                    continue
                human_doc = load_play(human_path)
                if not human_doc:
                    continue
                scen_id = scen_dir.name
                params = _params_from_scenario(scen_id, fallback_doc=human_doc)
                human_phi = _phi_from_result(_result_from_play_doc(human_doc), params=params)
                ai_outcome = ai_baseline.get("outcome") or ai_baseline
                # Normalize: ai_baseline can be either a full result dict or
                # nested {policy, outcome}. The IRL feature extractor expects
                # env-summary shape.
                ai_phi = _phi_from_result(ai_outcome, params=params)
                if chosen == "human":
                    winner_phi, loser_phi = human_phi, ai_phi
                else:
                    winner_phi, loser_phi = ai_phi, human_phi
                out.append({
                    "scenario_id": scen_id,
                    "winner_phi": winner_phi,
                    "loser_phi": loser_phi,
                    "chosen": chosen,
                    "reason": pref.get("reason"),
                    "path": str(f.relative_to(ROOT)),
                })
    return out


# ---------------------------------------------------------------------------
# Preference pair construction

def build_pairs(human: List[Dict], baselines: List[Dict],
                labeler: str = "human_wins",
                explicit_prefs: Optional[List[Dict]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Build the design matrix X (P x 5) and label vector y (P,) for
    logistic regression.

    Each row encodes a preference: winner φ − loser φ, label=1. We don't
    use label=0 (it would be the symmetric inverse, redundant for unbiased
    fit_intercept=False).

    labeler:
      - "human_wins": every human trajectory beats every baseline from the
        same scenario_id. Use for true IRL (Phase 3 default).
      - "scorer_label": within each (human ∪ baseline) pool per scenario,
        higher current scorer total wins. Sanity check — recovered weights
        should approximate scorer.DEFAULT_WEIGHTS.
      - "mixed": both — useful for hybrid training data.
      - "explicit": ONLY use rows from `explicit_prefs`. Highest quality
        signal but typically smallest dataset (Phase 5).
    """
    rows: List[np.ndarray] = []
    if labeler != "explicit":
        by_scen: Dict[str, Dict[str, List[Dict]]] = {}
        for h in human:
            by_scen.setdefault(h["scenario_id"], {"human": [], "baseline": []})["human"].append(h)
        for b in baselines:
            by_scen.setdefault(b["scenario_id"], {"human": [], "baseline": []})["baseline"].append(b)
        for sid, buckets in by_scen.items():
            hs, bs = buckets["human"], buckets["baseline"]
            if labeler in ("human_wins", "mixed"):
                for h in hs:
                    for b in bs:
                        rows.append(h["phi"] - b["phi"])
            if labeler in ("scorer_label", "mixed"):
                pool = hs + bs
                for i in range(len(pool)):
                    for j in range(i + 1, len(pool)):
                        a, b = pool[i], pool[j]
                        if a["total_score"] > b["total_score"]:
                            rows.append(a["phi"] - b["phi"])
                        elif a["total_score"] < b["total_score"]:
                            rows.append(b["phi"] - a["phi"])
                        # ties contribute no information
    if labeler in ("explicit", "mixed") and explicit_prefs:
        for p in explicit_prefs:
            rows.append(p["winner_phi"] - p["loser_phi"])
    if not rows:
        return np.empty((0, len(FEATURE_NAMES))), np.empty((0,))
    X = np.stack(rows, axis=0)
    y = np.ones(X.shape[0], dtype=np.float64)
    return X, y


# ---------------------------------------------------------------------------
# Logistic regression (Bradley-Terry on linear features)

def _logistic_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
                   lr: float = 0.3, max_iter: int = 800, tol: float = 1e-7) -> np.ndarray:
    """Simple no-intercept logistic regression with L2 penalty, solved by
    Newton steps with backtracking. No sklearn dependency — keeps this module
    self-contained and easy to drop into the existing python_mappo package.

    We force w >= 0 at the END (project negative weights to 0), then
    renormalize. This is a coarse way to encode the "higher feature = better"
    monotonicity constraint without going to constrained optimization.
    """
    if X.size == 0:
        return np.zeros(X.shape[1])
    n, d = X.shape
    w = np.zeros(d)
    prev_loss = None
    for _ in range(max_iter):
        z = X @ w
        # logistic loss: -mean(log σ(y * z)) since y is always 1 here.
        # σ(z) = 1 / (1 + exp(-z))
        # loss = mean(log(1 + exp(-z)))
        # Use stable form: log1p(exp(-|z|)) + max(-z, 0)
        nz = -z
        loss = np.mean(np.logaddexp(0.0, nz)) + 0.5 * l2 * np.sum(w * w) / n
        if prev_loss is not None and abs(prev_loss - loss) < tol:
            break
        prev_loss = loss
        sigma = 1.0 / (1.0 + np.exp(-z))  # P(y=1 | x) given current w
        # gradient of -log σ(z) wrt w = -(1 - σ) * X
        grad = -X.T @ (1.0 - sigma) / n + l2 * w / n
        # Hessian approximation: X^T diag(σ(1-σ)) X / n  + l2/n I
        diag = sigma * (1.0 - sigma)
        H = (X * diag[:, None]).T @ X / n + (l2 / n) * np.eye(d)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = grad  # fall back to gradient descent
        new_w = w - lr * step
        w = new_w
    # project to non-negative orthant + normalize to sum 100 (scorer convention)
    w = np.maximum(w, 0.0)
    s = w.sum()
    if s > 1e-9:
        w = w * 100.0 / s
    else:
        # All-zero fit (no signal). Fall back to uniform.
        w = np.full_like(w, 100.0 / d)
    return w


def fit_bradley_terry(X: np.ndarray, y: np.ndarray, l2: float = 1.0,
                       bootstrap: int = 0, seed: int = 0) -> Dict:
    """Fit weights and optionally compute bootstrap confidence intervals.
    Returns {weights, ci_low, ci_high, std, n_pairs}."""
    if X.size == 0:
        return {
            "weights": [0.0] * len(FEATURE_NAMES),
            "std": [0.0] * len(FEATURE_NAMES),
            "ci_low": [0.0] * len(FEATURE_NAMES),
            "ci_high": [0.0] * len(FEATURE_NAMES),
            "n_pairs": 0,
            "diagnostic": "no pairs available",
        }
    w_main = _logistic_fit(X, y, l2=l2)
    if bootstrap <= 0:
        return {
            "weights": w_main.tolist(),
            "std": [0.0] * len(FEATURE_NAMES),
            "ci_low": w_main.tolist(),
            "ci_high": w_main.tolist(),
            "n_pairs": int(X.shape[0]),
        }
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    samples = np.zeros((bootstrap, X.shape[1]))
    for i in range(bootstrap):
        idx = rng.integers(0, n, size=n)
        Xs, ys = X[idx], y[idx]
        samples[i] = _logistic_fit(Xs, ys, l2=l2)
    std = samples.std(axis=0)
    ci_low = np.percentile(samples, 2.5, axis=0)
    ci_high = np.percentile(samples, 97.5, axis=0)
    return {
        "weights": w_main.tolist(),
        "std": std.tolist(),
        "ci_low": ci_low.tolist(),
        "ci_high": ci_high.tolist(),
        "n_pairs": int(n),
    }


# ---------------------------------------------------------------------------
# Orchestration

def run_irl(plays_dir: Path, auto_reward_root: Optional[Path] = None,
             tier: Optional[str] = None,
             labeler: str = "human_wins",
             bootstrap: int = 0,
             heuristic_seeds: int = 5,
             include_heuristic: bool = True,
             l2: float = 1.0,
             prefs_dir: Optional[Path] = None) -> Dict:
    """End-to-end run. Returns a result dict ready for JSON dump."""
    human = load_human_trajectories(plays_dir, tier=tier)
    explicit_prefs: List[Dict] = []
    if prefs_dir is not None:
        explicit_prefs = load_explicit_preferences(prefs_dir)
    if not human and labeler != "explicit":
        return {
            "ok": False,
            "message": f"no human plays under {plays_dir} (tier={tier})",
            "feature_names": FEATURE_NAMES,
        }
    if labeler == "explicit" and not explicit_prefs:
        return {
            "ok": False,
            "message": f"labeler=explicit requires preferences under {prefs_dir}",
            "feature_names": FEATURE_NAMES,
        }
    scenarios_seen = sorted({h["scenario_id"] for h in human})
    baselines: List[Dict] = []
    if labeler != "explicit":
        if include_heuristic and scenarios_seen:
            baselines += generate_heuristic_baselines(scenarios_seen, random_seeds=heuristic_seeds)
        if auto_reward_root is not None:
            baselines += load_auto_reward_baselines(auto_reward_root)
    X, y = build_pairs(human, baselines, labeler=labeler, explicit_prefs=explicit_prefs)
    fit = fit_bradley_terry(X, y, l2=l2, bootstrap=bootstrap)
    diag_per_scenario: Dict[str, Dict] = {}
    for sid in scenarios_seen:
        h_n = sum(1 for h in human if h["scenario_id"] == sid)
        b_n = sum(1 for b in baselines if b["scenario_id"] == sid)
        diag_per_scenario[sid] = {"human": h_n, "baseline": b_n}
    for p in explicit_prefs:
        sid = p["scenario_id"]
        diag_per_scenario.setdefault(sid, {"human": 0, "baseline": 0})
        diag_per_scenario[sid].setdefault("explicit", 0)
        diag_per_scenario[sid]["explicit"] += 1
    return {
        "ok": True,
        "method": "bradley_terry_v1",
        "feature_names": FEATURE_NAMES,
        "labeler": labeler,
        "tier_filter": tier,
        "n_human": len(human),
        "n_baseline": len(baselines),
        "n_explicit_prefs": len(explicit_prefs),
        "n_pairs": fit["n_pairs"],
        "scenarios": sorted(diag_per_scenario.keys()),
        "per_scenario": diag_per_scenario,
        "weights": dict(zip(FEATURE_NAMES, fit["weights"])),
        "weight_std": dict(zip(FEATURE_NAMES, fit["std"])),
        "weight_ci_low": dict(zip(FEATURE_NAMES, fit["ci_low"])),
        "weight_ci_high": dict(zip(FEATURE_NAMES, fit["ci_high"])),
        "scorer_default_weights": dict(DEFAULT_WEIGHTS),
        "bootstrap_iters": bootstrap,
        "l2": l2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# CLI

def main():
    ap = argparse.ArgumentParser(description="Bradley-Terry IRL on human plays.")
    ap.add_argument("--plays", default=str(PLAYS_DIR), help="human_plays/ directory")
    ap.add_argument("--auto-reward-root", default="", help="optional auto_reward_runs/ root for baselines")
    ap.add_argument("--tier", default=None, help="filter human plays by tier (general / expert)")
    ap.add_argument("--labeler", default="human_wins",
                    choices=["human_wins", "scorer_label", "mixed", "explicit"])
    ap.add_argument("--prefs", default=str(PREFERENCES_DIR),
                    help="human_preferences/ directory for explicit A/B labels (Phase 5)")
    ap.add_argument("--bootstrap", type=int, default=200,
                    help="bootstrap iters for CI; 0 disables")
    ap.add_argument("--heuristic-seeds", type=int, default=5)
    ap.add_argument("--no-heuristic", action="store_true",
                    help="skip on-the-fly heuristic baseline generation")
    ap.add_argument("--l2", type=float, default=1.0)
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
    else:
        out_path = ROOT / "irl_priors" / f"irl_prior_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"weights (sum to 100): "
          + ", ".join(f"{k}={result['weights'][k]:.2f}" for k in FEATURE_NAMES))
    print(f"n_pairs={result['n_pairs']}, n_human={result['n_human']}, n_baseline={result['n_baseline']}")


if __name__ == "__main__":
    main()
