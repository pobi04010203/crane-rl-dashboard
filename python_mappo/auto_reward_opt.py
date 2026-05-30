"""Automated reward-coefficient optimization for the crane MAPPO pipeline.

For each Optuna trial we:
  1. Sample 7 reward coefficients (r_single, r_all, r_same, p_idle,
     p_inter_soft, p_time, p_move) from a configurable search space.
  2. Train a fresh MAPPO model with the sampled coefficients via train().
  3. Run the trained model on the *user's* site layout with
     env.run_policy_layout() (greedy, deterministic).
  4. Score the resulting schedule with scorer.score_schedule().
  5. Return totalScore to Optuna (maximize).

By default the user layout is also injected as `anchor_layout` into the
training cfg, so training scenarios are jittered around the real site
geometry. Pass --no-anchor to train on the default synthetic distribution
instead (still scored on the user site).

The study is persisted in a SQLite file under <outroot>/study.db so a
long sweep can be resumed by re-running the same command. Each trial
gets its own outdir with the trained checkpoint + result JSON.

Usage:
    python -m python_mappo.auto_reward_opt \
        --layout site.json \
        --n-trials 30 \
        --episodes 150 \
        --outroot python_mappo/auto_reward_runs

site.json schema (matches /api/plan/run payload):
    {
      "cranes": [{"id": "C1", "x": 20, "y": 30, "type": "..."}, ...],
      "lifts":  [{"id": "L1", "x": 55, "y": 12}, ...],
      "restrictedZones": [{"id": "RZ1", "x1": 40, "y1": 40, "x2": 60, "y2": 60}, ...]
    }
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .train import load_cfg, train
    from .env import CraneSchedulingEnv
    from .mappo import MAPPOAgent
    from .scorer import score_schedule, DEFAULT_WEIGHTS
except ImportError:
    from train import load_cfg, train
    from env import CraneSchedulingEnv
    from mappo import MAPPOAgent
    from scorer import score_schedule, DEFAULT_WEIGHTS


# Tunable reward coefficients. Each entry: (key, kind, low, high)
#   kind: 'pos'  -> uniform on [low, high], values > 0
#         'neg'  -> uniform on [low, high], values < 0 (low < high <= 0)
DEFAULT_SEARCH_SPACE: Dict[str, Dict[str, Any]] = {
    'r_single':     {'kind': 'pos', 'low':  1.0,  'high':  50.0},
    'r_all':        {'kind': 'pos', 'low': 10.0,  'high': 500.0},
    'r_same':       {'kind': 'pos', 'low':  0.1,  'high':  20.0},
    'p_idle':       {'kind': 'neg', 'low': -5.0,  'high':  0.0},
    'p_inter_soft': {'kind': 'neg', 'low': -10.0, 'high':  0.0},
    'p_time':       {'kind': 'neg', 'low': -1.0,  'high':  0.0},
    'p_move':       {'kind': 'neg', 'low': -0.5,  'high':  0.0},
}


def _emit_progress(payload: Dict[str, Any]) -> None:
    print(f"PROGRESS_JSON: {json.dumps(payload, ensure_ascii=True)}", flush=True)


def _require_optuna():
    try:
        import optuna  # noqa: F401
        return optuna
    except ImportError as e:
        raise SystemExit(
            "optuna is required for auto_reward_opt. Install with:\n"
            "    pip install optuna\n"
            f"(import error: {e})"
        )


def _load_layout(path: Path) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    # Allow either { cranes, lifts, ... } or { layout: { ... } } or
    # { result: { layout: { ... } } } (the shape produced by /api/plan/run).
    if 'layout' in data and 'cranes' not in data:
        data = data['layout']
    if 'result' in data and 'cranes' not in data:
        data = data['result'].get('layout', data['result'])
    cranes = data.get('cranes') or []
    lifts = data.get('lifts') or []
    if not cranes or not lifts:
        raise SystemExit(f"layout file {path} must contain non-empty 'cranes' and 'lifts'")
    rz = data.get('restrictedZones') or data.get('restricted_zones') or []
    out = {'cranes': cranes, 'lifts': lifts, 'restrictedZones': rz}
    # Optional site dimensions (default 100x100 if absent).
    for src_key, dst_key in (('siteWidth', 'site_width'), ('site_width', 'site_width'),
                              ('siteHeight', 'site_height'), ('site_height', 'site_height')):
        if data.get(src_key) is not None:
            try:
                out[dst_key] = float(data[src_key])
            except (TypeError, ValueError):
                pass
    return out


def _load_search_space(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    space = copy.deepcopy(DEFAULT_SEARCH_SPACE)
    if not path:
        return space
    override = json.loads(Path(path).read_text(encoding='utf-8'))
    for key, conf in (override or {}).items():
        if key not in space:
            continue
        for k in ('kind', 'low', 'high'):
            if k in conf and conf[k] is not None:
                space[key][k] = conf[k]
    for key, conf in space.items():
        if conf['low'] >= conf['high']:
            raise SystemExit(f"search space for {key}: low ({conf['low']}) must be < high ({conf['high']})")
        if conf['kind'] == 'pos' and conf['low'] <= 0:
            raise SystemExit(f"search space for {key}: kind=pos requires low > 0 (got {conf['low']})")
        if conf['kind'] == 'neg' and conf['high'] > 0:
            raise SystemExit(f"search space for {key}: kind=neg requires high <= 0 (got {conf['high']})")
    return space


def _suggest_reward(trial, space: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, conf in space.items():
        out[key] = float(trial.suggest_float(key, conf['low'], conf['high']))
    return out


def _build_trial_cfg(base_cfg: dict, reward: Dict[str, float], layout: Dict[str, Any], use_anchor: bool, anchor_jitter: float) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault('reward', {})
    cfg['reward'].update(reward)
    # Propagate site dimensions from the layout file when present, so trials
    # train at the same scale as the user's site.
    if 'site_width' in layout:
        cfg['site_width'] = float(layout['site_width'])
    if 'site_height' in layout:
        cfg['site_height'] = float(layout['site_height'])
    if use_anchor:
        cfg['anchor_layout'] = {
            'cranes': layout['cranes'],
            'lifts': layout['lifts'],
            'restrictedZones': layout['restrictedZones'],
        }
        cfg['anchor_jitter'] = float(anchor_jitter)
        cfg['num_cranes'] = len(layout['cranes'])
        cfg['num_lifts'] = len(layout['lifts'])
    return cfg


def _score_user_site(model_path: Path, cfg: dict, layout: Dict[str, Any], weights: Optional[Dict[str, float]]) -> Dict[str, Any]:
    """Load the trained model and run a single greedy evaluation on the user's site."""
    model = MAPPOAgent.load(str(model_path), device='cpu')
    env = CraneSchedulingEnv(cfg)
    result = env.run_policy_layout(
        'mappo', layout['cranes'], layout['lifts'],
        model=model, greedy=True,
        restricted_zones=layout['restrictedZones'],
    )
    result['layout'] = {
        'cranes': layout['cranes'],
        'lifts': layout['lifts'],
        'restrictedZones': layout['restrictedZones'],
    }
    score = score_schedule(result, params={
        'fixed_duration': cfg.get('fixed_duration'),
        'setup_time': cfg.get('setup_time'),
        'teardown_time': cfg.get('teardown_time'),
        'num_cranes': len(layout['cranes']),
        'num_lifts': len(layout['lifts']),
    }, weights=weights)
    return {'result': result, 'score': score}


def _run_trial(
    trial,
    base_cfg: dict,
    layout: Dict[str, Any],
    episodes: int,
    outroot: Path,
    total_trials: int,
    use_anchor: bool,
    anchor_jitter: float,
    weights: Optional[Dict[str, float]],
    space: Dict[str, Dict[str, Any]],
    device: str,
    progress_base: int = 0,
    progress_start_trial: int = 0,
) -> float:
    reward = _suggest_reward(trial, space)
    trial_dir = outroot / f"trial_{trial.number:04d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    cfg = _build_trial_cfg(base_cfg, reward, layout, use_anchor, anchor_jitter)
    (trial_dir / 'config.yaml').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')

    t0 = time.time()
    train(
        cfg,
        episodes=episodes,
        outdir=str(trial_dir),
        device=device,
        no_representative=True,
        skip_final_eval=True,
    )
    model_path = trial_dir / 'pytorch_mappo_model.pt'
    if not model_path.exists():
        raise RuntimeError(f"trial {trial.number}: no model artifact at {model_path}")

    eval_out = _score_user_site(model_path, cfg, layout, weights)
    total = float(eval_out['score']['totalScore'])
    elapsed = time.time() - t0

    summary = {
        'trial': trial.number,
        'reward': reward,
        'score': eval_out['score'],
        'siteResult': {
            'done': eval_out['result'].get('done'),
            'total': eval_out['result'].get('total'),
            'makespan': eval_out['result'].get('makespan'),
            'softInter': eval_out['result'].get('softInter'),
        },
        'elapsedSec': elapsed,
        'modelPath': str(model_path),
        'episodes': episodes,
        'anchor': use_anchor,
    }
    (trial_dir / 'trial_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (trial_dir / 'site_eval.json').write_text(
        json.dumps(eval_out, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    completed_for_run = min(total_trials, progress_base + max(0, trial.number - progress_start_trial) + 1)
    _emit_progress({
        'type': 'auto_reward_trial',
        'trial': trial.number,
        'trialNumber': trial.number,
        'completedTrials': completed_for_run,
        'totalTrials': total_trials,
        'progressPct': completed_for_run / max(1, total_trials) * 100.0,
        'totalScore': total,
        'grade': eval_out['score'].get('grade'),
        'categories': eval_out['score'].get('categories') or {},
        'reward': reward,
        'elapsedSec': elapsed,
        'episodes': episodes,
        'anchor': use_anchor,
        'modelPath': str(model_path),
        'trialDir': str(trial_dir),
        'siteResult': summary['siteResult'],
    })

    # Per-category breakdown so we can also see Pareto trade-offs in the log.
    cat = ', '.join(f"{k}={v['score']:.1f}" for k, v in eval_out['score']['categories'].items())
    print(f"[trial {trial.number}] total={total:.2f} grade={eval_out['score']['grade']} ({cat}) "
          f"elapsed={elapsed:.1f}s reward={reward}", flush=True)
    return total


def _write_best(study, outroot: Path) -> None:
    if not study.trials:
        return
    completed = [t for t in study.trials if t.value is not None]
    if not completed:
        return
    best = max(completed, key=lambda t: t.value)
    best_dir = outroot / f"trial_{best.number:04d}"
    payload = {
        'bestTrial': best.number,
        'bestScore': best.value,
        'bestReward': best.params,
        'bestModelPath': str(best_dir / 'pytorch_mappo_model.pt'),
        'bestTrialDir': str(best_dir),
        'completedTrials': len(completed),
    }
    (outroot / 'best.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'
    )


def main():
    ap = argparse.ArgumentParser(description='Auto-tune reward coefficients to maximize site score.')
    ap.add_argument('--layout', required=True, help='Path to user site layout JSON ({cranes, lifts, restrictedZones})')
    ap.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')), help='Base MAPPO config.yaml')
    ap.add_argument('--n-trials', type=int, default=30)
    ap.add_argument('--episodes', type=int, default=None, help='Train episodes per trial (default: cfg.train_episodes)')
    ap.add_argument('--outroot', default=str(Path(__file__).with_name('auto_reward_runs')))
    ap.add_argument('--study-name', default=None, help='Optuna study name; default derived from layout filename')
    ap.add_argument('--storage', default=None, help='Optuna storage URI; default sqlite:///<outroot>/study.db')
    ap.add_argument('--sampler-seed', type=int, default=42)
    ap.add_argument('--anchor', dest='anchor', action='store_true', help='Train with user layout as anchor (default)')
    ap.add_argument('--no-anchor', dest='anchor', action='store_false', help='Train on default synthetic distribution; score on user site only')
    ap.set_defaults(anchor=True)
    ap.add_argument('--anchor-jitter', type=float, default=5.0)
    ap.add_argument('--score-weights', default=None, help='Optional JSON file with scorer weight overrides')
    ap.add_argument('--irl-prior', default=None,
                    help='[ADVANCED — tight integration mode] IRL prior JSON (from '
                         'python_mappo.irl_from_plays). The inner `weights` field is '
                         'used as scorer overrides for trial scoring, so the search '
                         'optimizes for the human-preferred objective. Mutually '
                         'exclusive with --score-weights — if both are given, '
                         '--irl-prior wins. Default workflow is mutual-validation '
                         'mode (run auto_reward without prior, then '
                         'python -m python_mappo.cross_validate_irl to check '
                         'agreement); use this flag only if you intend to bake the '
                         'IRL signal into the search itself.')
    ap.add_argument('--search-space', default=None, help='Optional JSON file with search-space overrides')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    optuna = _require_optuna()

    layout = _load_layout(Path(args.layout))
    base_cfg = load_cfg(args.config)
    episodes = int(args.episodes or base_cfg.get('train_episodes', 150))

    weights: Optional[Dict[str, float]] = None
    weights_source: Optional[str] = None
    if args.irl_prior:
        ppath = Path(args.irl_prior)
        prior_doc = json.loads(ppath.read_text(encoding='utf-8'))
        # IRL output schema: top-level `weights` dict matching scorer category names.
        prior_w = prior_doc.get('weights') if isinstance(prior_doc, dict) else None
        if not isinstance(prior_w, dict):
            raise SystemExit(f"--irl-prior file does not contain a top-level 'weights' dict: {ppath}")
        weights = {k: float(v) for k, v in prior_w.items() if k in DEFAULT_WEIGHTS}
        weights_source = f"irl_prior:{ppath.name}"
    elif args.score_weights:
        wpath = Path(args.score_weights)
        weights = json.loads(wpath.read_text(encoding='utf-8'))
        for k in list(weights.keys()):
            if k not in DEFAULT_WEIGHTS:
                weights.pop(k)
        weights_source = f"score_weights:{wpath.name}"

    space = _load_search_space(Path(args.search_space) if args.search_space else None)
    outroot = Path(args.outroot)
    outroot.mkdir(parents=True, exist_ok=True)

    study_name = args.study_name or f"auto_reward_{Path(args.layout).stem}"
    storage = args.storage or f"sqlite:///{(outroot / 'study.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        direction='maximize',
        load_if_exists=True,
    )
    completed_before = len([t for t in study.trials if t.value is not None])
    target_trials = max(1, int(args.n_trials))
    remaining_trials = max(0, target_trials - completed_before)
    start_trial_number = len(study.trials)

    print(f"[auto_reward_opt] study={study_name} storage={storage}", flush=True)
    print(f"[auto_reward_opt] layout cranes={len(layout['cranes'])} lifts={len(layout['lifts'])} zones={len(layout['restrictedZones'])}", flush=True)
    print(f"[auto_reward_opt] target_trials={target_trials} completed={completed_before} remaining={remaining_trials} episodes/trial={episodes} anchor={args.anchor} device={args.device}", flush=True)
    if weights_source:
        print(f"[auto_reward_opt] scoring weights override: {weights_source} → {weights}", flush=True)

    def _objective(trial):
        return _run_trial(
            trial, base_cfg, layout, episodes, outroot, target_trials,
            args.anchor, args.anchor_jitter, weights, space, args.device,
            completed_before, start_trial_number,
        )

    try:
        if remaining_trials > 0:
            study.optimize(_objective, n_trials=remaining_trials, gc_after_trial=True)
        else:
            print(f"[auto_reward_opt] target already reached: completed={completed_before} target={target_trials}", flush=True)
    finally:
        _write_best(study, outroot)

    completed = [t for t in study.trials if t.value is not None]
    if completed:
        best = max(completed, key=lambda t: t.value)
        print(json.dumps({
            'ok': True,
            'studyName': study_name,
            'completedTrials': len(completed),
            'bestTrial': best.number,
            'bestScore': best.value,
            'bestReward': best.params,
            'bestModelPath': str((outroot / f"trial_{best.number:04d}" / 'pytorch_mappo_model.pt').resolve()),
        }, ensure_ascii=False, indent=2))
        _emit_progress({
            'type': 'auto_reward_done',
            'studyName': study_name,
            'completedTrials': min(len(completed), target_trials),
            'totalTrials': target_trials,
            'bestTrial': best.number,
            'bestScore': best.value,
            'bestReward': best.params,
            'bestModelPath': str((outroot / f"trial_{best.number:04d}" / 'pytorch_mappo_model.pt').resolve()),
        })
    else:
        print(json.dumps({'ok': False, 'message': 'no completed trials'}, ensure_ascii=False))
        sys.exit(1)


if __name__ == '__main__':
    main()
