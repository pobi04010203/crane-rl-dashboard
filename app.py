from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from collections import deque
from pathlib import Path
from typing import Dict, Tuple
import os, sys, json, time, subprocess, threading, urllib.parse
import yaml

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
JOBS = {}
JOBS_LOCK = threading.Lock()
LATEST_JOB_ID = None
LATEST_AUTO_REWARD_JOB_ID = None
# Max retained per-job training-progress entries. A 150-episode train fits trivially;
# a 2000-episode curriculum still fits in memory. Older entries are evicted from the
# deque but progressTotal keeps counting, so the dashboard's "ep N/M" display stays right.
PROGRESS_RETAIN = 2000

def _send_json(handler, obj, status=200):
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)

def _read_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def _write_yaml(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

_REWARD_KEYS = ('r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move')


def _apply_crane_types_to_cfg(cfg: dict, payload: dict):
    """Forward crane_types / default_crane_type from a train-start payload into cfg.
    Only writes when the payload contains a non-empty crane_types dict — otherwise leaves cfg unchanged
    so the default single-type behavior is preserved."""
    raw_types = payload.get('crane_types')
    if isinstance(raw_types, dict) and raw_types:
        cleaned = {}
        for name, conf in raw_types.items():
            if not name:
                continue
            reward_overrides = ((conf or {}).get('reward') or {})
            r_clean = {}
            for k, v in reward_overrides.items():
                if k in _REWARD_KEYS and v not in (None, ''):
                    try:
                        r_clean[k] = float(v)
                    except (TypeError, ValueError):
                        continue
            cleaned[str(name)] = {'reward': r_clean}
        if cleaned:
            cfg['crane_types'] = cleaned
    default_type = payload.get('default_crane_type')
    if default_type:
        cfg['default_crane_type'] = str(default_type)


def _apply_restricted_zones_to_cfg(cfg: dict, payload: dict):
    """Forward optional restricted_zones / restricted_clearance from a train-start
    payload into cfg so env.reset() picks them up via the top-level scenario branch.
    Accepts snake_case or camelCase keys. Only writes when the payload supplies a
    non-empty list — otherwise leaves cfg untouched so unrelated runs aren't affected.
    Note: when anchor_layout is also present, env prefers anchor.restrictedZones first
    (see env.py:reset), so writing top-level zones in addition is harmless."""
    raw_zones = payload.get('restricted_zones')
    if raw_zones is None:
        raw_zones = payload.get('restrictedZones')
    if isinstance(raw_zones, list) and raw_zones:
        cleaned = []
        for i, z in enumerate(raw_zones):
            if not isinstance(z, dict):
                continue
            try:
                x1 = float(z.get('x1', z.get('x', 0)))
                y1 = float(z.get('y1', z.get('y', 0)))
                x2 = float(z.get('x2', x1 + float(z.get('w', 0) or 0)))
                y2 = float(z.get('y2', y1 + float(z.get('h', 0) or 0)))
            except (TypeError, ValueError):
                continue
            cleaned.append({'id': str(z.get('id') or f'RZ{i+1}'), 'type': 'rect',
                            'x1': min(x1, x2), 'y1': min(y1, y2),
                            'x2': max(x1, x2), 'y2': max(y1, y2)})
        if cleaned:
            cfg['restricted_zones'] = cleaned
    clearance = payload.get('restricted_clearance')
    if clearance is None:
        clearance = payload.get('restrictedClearance')
    if clearance not in (None, ''):
        try:
            cfg['restricted_clearance'] = float(clearance)
        except (TypeError, ValueError):
            pass
    raw_random = payload.get('restricted_random')
    if raw_random is None:
        raw_random = payload.get('restrictedRandom')
    if isinstance(raw_random, dict):
        block = {}
        if 'enabled' in raw_random:
            block['enabled'] = bool(raw_random.get('enabled'))
        for src_key, dst_key, cast in (
            ('count_min', 'count_min', int), ('countMin', 'count_min', int),
            ('count_max', 'count_max', int), ('countMax', 'count_max', int),
            ('width_min', 'width_min', float), ('widthMin', 'width_min', float),
            ('width_max', 'width_max', float), ('widthMax', 'width_max', float),
            ('height_min', 'height_min', float), ('heightMin', 'height_min', float),
            ('height_max', 'height_max', float), ('heightMax', 'height_max', float),
        ):
            if src_key in raw_random and raw_random[src_key] not in (None, ''):
                try:
                    block[dst_key] = cast(raw_random[src_key])
                except (TypeError, ValueError):
                    continue
        if block:
            cfg['restricted_random'] = block


def _coerce_crane_types(model_stats: dict):
    """Pull crane type list out of a modelStats dict, handling both new (craneTypes list) and legacy (craneType single string) schemas."""
    if not model_stats:
        return None
    if isinstance(model_stats.get('craneTypes'), list):
        return [str(t) for t in model_stats['craneTypes'] if t]
    legacy = model_stats.get('craneType')
    if legacy:
        return [str(legacy)]
    return None


def _extract_model_meta(pt_path: Path):
    meta = {}
    d = pt_path.parent
    cfg_path = d/'config.yaml'
    if cfg_path.exists():
        try:
            cfg = _read_yaml(cfg_path)
            meta['num_cranes'] = cfg.get('num_cranes')
            meta['num_lifts'] = cfg.get('num_lifts')
            meta['candidate_k'] = cfg.get('candidate_k')
            meta['crane_radius'] = cfg.get('crane_radius')
            meta['configEpisodes'] = cfg.get('train_episodes')
        except Exception:
            pass
    val_path = d/'pytorch_mappo_validation_result.json'
    curr_path = d/'curriculum_mappo_result.json'
    # Curriculum and single-train result files are mutually exclusive in normal use.
    # If both exist, prefer curriculum (it's the more recent / more specific schema) and skip
    # the single-train block, otherwise it would partially overwrite curriculum fields.
    if val_path.exists() and not curr_path.exists():
        try:
            with open(val_path, encoding='utf-8') as f:
                v = json.load(f)
            meta['trainEpisodes'] = v.get('trainEpisodes')
            meta['elapsedSec'] = v.get('elapsedSec')
            best = (v.get('trainSummary') or {}).get('best') or {}
            meta['bestMakespan'] = best.get('makespan')
            val_mappo = (v.get('validation') or {}).get('mappo') or {}
            meta['validationMakespan'] = val_mappo.get('makespan')
            unseen_mappo = (v.get('unseen') or {}).get('mappo') or {}
            meta['unseenMakespan'] = unseen_mappo.get('makespan')
            meta['kind'] = 'single'
            ms = (v.get('trainSummary') or {}).get('modelStats') or {}
            meta['craneTypes'] = _coerce_crane_types(ms)
        except Exception:
            pass
    if curr_path.exists():
        try:
            with open(curr_path, encoding='utf-8') as f:
                c = json.load(f)
            levels = c.get('levels') or []
            meta['trainEpisodes'] = sum(int(l.get('episodes') or 0) for l in levels)
            meta['elapsedSec'] = c.get('elapsedSec')
            meta['kind'] = 'curriculum'
            matched = None
            for lv in levels:
                best = (lv.get('trainSummary') or {}).get('best') or {}
                lvl_name = best.get('level') or lv.get('name')
                if lvl_name and pt_path.name.startswith(str(lvl_name)):
                    matched = (lvl_name, best)
                    break
            if matched is None and levels:
                last_best = (levels[-1].get('trainSummary') or {}).get('best') or {}
                matched = (last_best.get('level') or 'final', last_best)
            if matched:
                meta['levelName'] = matched[0]
                meta['bestMakespan'] = matched[1].get('makespan')
            ms = c.get('modelStats') or {}
            meta['craneTypes'] = _coerce_crane_types(ms)
        except Exception:
            pass
    auto_path = d/'trial_summary.json'
    if auto_path.exists():
        try:
            with open(auto_path, encoding='utf-8') as f:
                a = json.load(f)
            meta['kind'] = 'auto_reward'
            meta['trainEpisodes'] = a.get('episodes')
            meta['autoRewardTrial'] = a.get('trial')
            meta['autoRewardScore'] = ((a.get('score') or {}).get('totalScore'))
            meta['autoRewardGrade'] = ((a.get('score') or {}).get('grade'))
            meta['autoRewardReward'] = a.get('reward')
            site = a.get('siteResult') or {}
            meta['bestMakespan'] = site.get('makespan')
        except Exception:
            pass
    label_path = pt_path.with_suffix('.label.json')
    if label_path.exists():
        try:
            with open(label_path, encoding='utf-8') as f:
                meta['label'] = json.load(f)
        except Exception:
            pass
    return meta


# Cache for _list_models. Each entry is `(pt_mtime, label_mtime_or_None, meta_dict)`.
# Invalidated purely by mtime comparison — when either the .pt file or its
# .label.json mtime differs from the cached value, we recompute. The label handler
# triggers this implicitly by rewriting the .label.json (which bumps its mtime).
_MODEL_META_CACHE: Dict[str, Tuple] = {}


def _label_mtime_ns(pt: Path):
    lp = pt.with_suffix('.label.json')
    try:
        return lp.stat().st_mtime_ns
    except OSError:
        return None


def _list_models():
    base = ROOT/'python_mappo'
    items = []
    for pt in base.rglob('*.pt'):
        if '__pycache__' in pt.parts:
            continue
        try:
            rel = pt.relative_to(ROOT).as_posix()
            st = pt.stat()
            # Use ns-precision mtime for cache invalidation: int-seconds tied on the
            # same-second case (common when label.json gets rewritten right after a
            # /api/models/list). The wire value stays in integer seconds since the
            # dashboard reads `m.mtime * 1000` to construct a JS Date.
            pt_mtime_ns = st.st_mtime_ns
            lb_mtime_ns = _label_mtime_ns(pt)
            cache_key = str(pt)
            cached = _MODEL_META_CACHE.get(cache_key)
            if cached and cached[0] == pt_mtime_ns and cached[1] == lb_mtime_ns:
                meta = cached[2]
            else:
                meta = _extract_model_meta(pt)
                _MODEL_META_CACHE[cache_key] = (pt_mtime_ns, lb_mtime_ns, meta)
            entry = {'path': rel, 'name': pt.name, 'dir': pt.parent.relative_to(ROOT).as_posix(), 'size': st.st_size, 'mtime': int(st.st_mtime)}
            entry['meta'] = meta
            items.append(entry)
        except Exception:
            continue
    items.sort(key=lambda x: x['mtime'], reverse=True)
    return items


def _resolve_model_path(rel_path: str) -> Path:
    if not rel_path:
        raise ValueError('path required')
    target = (ROOT/rel_path).resolve()
    allowed_root = (ROOT/'python_mappo').resolve()
    try:
        target.relative_to(allowed_root)
    except ValueError:
        raise ValueError('path must be under python_mappo/')
    if target.suffix != '.pt':
        raise ValueError('path must point to a .pt file')
    if not target.exists():
        raise FileNotFoundError(f'model not found: {rel_path}')
    return target


def _job_response_snapshot(job: dict) -> dict:
    """Return the browser-facing job fields without live deque objects."""
    snap = {k: v for k, v in job.items() if k not in ('log', 'progress', 'process')}
    snap.setdefault('progressTotal', 0)
    snap['progress'] = []
    return snap


def _reader(job_id, proc):
    job = JOBS[job_id]
    try:
        for line in proc.stdout:
            text = line.rstrip('\n')
            if text.startswith('PROGRESS_JSON: '):
                try:
                    parsed = json.loads(text[len('PROGRESS_JSON: '):])
                except Exception:
                    continue
                # progress is a bounded deque so very long curriculum runs (1000s of
                # episodes) don't grow JOBS unboundedly. progressTotal is the lifetime
                # count; deque retains only the last PROGRESS_RETAIN entries. Both
                # mutations under JOBS_LOCK so the status handler sees a consistent view.
                with JOBS_LOCK:
                    is_auto_reward = job.get('mode') == 'auto_reward'
                    is_auto_reward_event = parsed.get('type') in ('auto_reward_trial', 'auto_reward_done')
                    if is_auto_reward and not is_auto_reward_event:
                        job['latestInnerProgress'] = parsed
                        continue
                    job['progress'].append(parsed)
                    job['progressTotal'] = job.get('progressTotal', 0) + 1
                    if is_auto_reward and parsed.get('type') == 'auto_reward_trial':
                        score = parsed.get('totalScore')
                        if isinstance(score, (int, float)):
                            current_best = job.get('bestScore')
                            if current_best is None or float(score) > float(current_best):
                                job['bestScore'] = float(score)
                                job['bestTrial'] = parsed.get('trialNumber', parsed.get('trial'))
                                job['bestReward'] = parsed.get('reward')
                                job['bestModelPath'] = parsed.get('modelPath')
                continue
            if text.startswith('EPISODE_LAYOUT_JSON: '):
                # Lightweight per-episode scenario snapshot for the dashboard's live
                # preview. We only keep the latest one — older layouts are not useful
                # for an at-a-glance "what is the policy training on right now" view.
                try:
                    layout = json.loads(text[len('EPISODE_LAYOUT_JSON: '):])
                except Exception:
                    continue
                with JOBS_LOCK:
                    job['latestLayout'] = layout
                continue
            # log is a bounded deque (maxlen=300); append is atomic and the maxlen
            # eviction means we never reassign job['log'], so readers always see a
            # live, consistent reference.
            job['log'].append(text)
    finally:
        proc.wait()
        with JOBS_LOCK:
            job['running'] = False
            job['exitCode'] = proc.returncode
            # resultPath is kept relative for the browser-side fetch; resolve against ROOT
            # for the filesystem check so it doesn't depend on the process CWD.
            result = ROOT / job['resultPath']
            job['resultExists'] = result.exists()
            if result.exists():
                if job.get('mode') == 'auto_reward':
                    job['message'] = '보상 계수 자동 탐색 완료: best.json 생성됨'
                else:
                    job['message'] = '학습 완료: 결과 JSON 생성됨'
            else:
                if job.get('stopRequested'):
                    job['message'] = '사용자 요청으로 실행 중단됨'
                elif job.get('mode') == 'auto_reward':
                    job['message'] = '보상 계수 자동 탐색 종료: best.json을 찾지 못함'
                else:
                    job['message'] = '학습 종료: 결과 JSON을 찾지 못함'

class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == '/api/config':
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            return _send_json(self, cfg)
        if parsed.path == '/api/auto-reward/status':
            return self._handle_auto_reward_status(parsed)
        if parsed.path == '/api/train/status':
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = qs.get('jobId', [LATEST_JOB_ID])[0]
            if not job_id or job_id not in JOBS:
                return _send_json(self, {'ok': False, 'message': '학습 job이 없습니다.'}, 404)
            with JOBS_LOCK:
                src = JOBS[job_id]
                # Snapshot shared mutable structures while holding the lock so the
                # reader thread can't mutate them mid-serialization.
                log_snap = list(src['log'])
                progress_snap = list(src['progress'])
                progress_total = int(src.get('progressTotal', len(progress_snap)))
                latest_layout = src.get('latestLayout')
                job = {k: v for k, v in src.items() if k not in ('log', 'progress', 'process')}
            job['latestLayout'] = latest_layout
            job['logTail'] = log_snap[-80:]
            # Map the client's `since` (absolute lifetime count of entries it already has)
            # onto the bounded deque snapshot. progress_offset is how many entries fell off
            # the front; if the client is behind by more than the deque capacity it'll see a
            # gap, which is preferable to letting JOBS grow without bound on 1000-ep runs.
            since_abs = max(0, min(progress_total, int(qs.get('since', ['0'])[0] or 0)))
            progress_offset = progress_total - len(progress_snap)
            rel = max(0, since_abs - progress_offset)
            job['progress'] = progress_snap[rel:]
            job['progressTotal'] = progress_total
            return _send_json(self, {'ok': True, 'job': job})
        if parsed.path == '/api/models/list':
            return _send_json(self, {'ok': True, 'models': _list_models()})
        return super().do_GET()

    def do_POST(self):
        global LATEST_JOB_ID
        if self.path == '/api/plan/run':
            return self._handle_plan_run()
        if self.path == '/api/score-schedule':
            return self._handle_score_schedule()
        if self.path == '/api/auto-reward/start':
            return self._handle_auto_reward_start()
        if self.path == '/api/auto-reward/stop':
            return self._handle_auto_reward_stop()
        if self.path == '/api/curriculum/start':
            return self._handle_curriculum_start()
        if self.path == '/api/models/label':
            return self._handle_model_label()
        if self.path != '/api/train/start':
            return _send_json(self, {'ok': False, 'message': 'unknown endpoint'}, 404)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            for key in ['num_cranes','num_lifts','fixed_duration','setup_time','crane_radius','candidate_k','max_steps','base_seed','seed_runs','seen_seed_start','seen_seed_count','validation_seed_start','validation_seed_count','unseen_seed_start','unseen_seed_count']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key not in ['fixed_duration','setup_time','crane_radius'] else float(payload[key])
            cfg['train_episodes'] = int(payload.get('episodes') or cfg.get('train_episodes', 150))
            cfg.setdefault('reward', {})
            for key in ['r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['reward'][key] = float(payload[key])
            _apply_crane_types_to_cfg(cfg, payload)
            _apply_restricted_zones_to_cfg(cfg, payload)
            cfg.setdefault('mappo', {})
            for key in ['gamma','gae_lambda','actor_lr','critic_lr','clip_eps','entropy_coef','value_coef','max_grad_norm','update_epochs','minibatch_size','hidden_dim','eps_start','eps_end']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['mappo'][key] = int(payload[key]) if key in ['update_epochs','minibatch_size','hidden_dim'] else float(payload[key])
            if payload.get('anchor_layout'):
                al = payload['anchor_layout']
                cfg['anchor_layout'] = {
                    'cranes': al.get('cranes') or [],
                    'lifts': al.get('lifts') or [],
                    'restrictedZones': al.get('restrictedZones') or al.get('restricted_zones') or [],
                }
                if cfg['anchor_layout']['cranes']:
                    cfg['num_cranes'] = len(cfg['anchor_layout']['cranes'])
                if cfg['anchor_layout']['lifts']:
                    cfg['num_lifts'] = len(cfg['anchor_layout']['lifts'])
            if 'anchor_jitter' in payload and payload['anchor_jitter'] not in (None, ''):
                cfg['anchor_jitter'] = float(payload['anchor_jitter'])
            job_id = time.strftime('run_%Y%m%d_%H%M%S')
            outdir = ROOT/'python_mappo'/'dashboard_runs'/job_id
            outdir.mkdir(parents=True, exist_ok=True)
            cfg_path = outdir/'config.yaml'
            _write_yaml(cfg_path, cfg)
            cmd = [sys.executable,'-u','-m','python_mappo.train','--config',str(cfg_path),'--episodes',str(cfg['train_episodes']),'--outdir',str(outdir),'--validation-start',str(cfg.get('validation_seed_start',201)),'--validation-count',str(cfg.get('validation_seed_count',20)),'--unseen-start',str(cfg.get('unseen_seed_start',301)),'--unseen-count',str(cfg.get('unseen_seed_count',30))]
            init_model = payload.get('initModelPath')
            if init_model:
                try:
                    init_path = _resolve_model_path(init_model)
                except FileNotFoundError as e:
                    return _send_json(self, {'ok': False, 'message': str(e)}, 404)
                except ValueError as e:
                    return _send_json(self, {'ok': False, 'message': str(e)}, 400)
                cmd += ['--init-model', str(init_path)]
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            result_path = outdir/'pytorch_mappo_validation_result.json'
            with JOBS_LOCK:
                JOBS[job_id] = {'jobId': job_id, 'running': True, 'exitCode': None, 'startedAt': time.time(), 'command': ' '.join(cmd), 'outdir': str(outdir.relative_to(ROOT)), 'resultPath': str(result_path.relative_to(ROOT)), 'resultExists': False, 'message': '학습 실행 중', 'log': deque(maxlen=300), 'progress': deque(maxlen=PROGRESS_RETAIN), 'progressTotal': 0}
                LATEST_JOB_ID = job_id
                response = _job_response_snapshot(JOBS[job_id])
            threading.Thread(target=_reader, args=(job_id, proc), daemon=True).start()
            return _send_json(self, {'ok': True, 'job': response})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_auto_reward_status(self, parsed):
        qs = urllib.parse.parse_qs(parsed.query)
        job_id = qs.get('jobId', [LATEST_AUTO_REWARD_JOB_ID])[0]
        if not job_id or job_id not in JOBS:
            return _send_json(self, {'ok': False, 'message': '보상 계수 자동 탐색 job이 없습니다.'}, 404)
        with JOBS_LOCK:
            src = JOBS[job_id]
            if src.get('mode') != 'auto_reward':
                return _send_json(self, {'ok': False, 'message': 'auto-reward jobId가 아닙니다.'}, 400)
            log_snap = list(src['log'])
            progress_snap = list(src['progress'])
            progress_total = int(src.get('progressTotal', len(progress_snap)))
            job = {k: v for k, v in src.items() if k not in ('log', 'progress', 'process')}
        since_abs = max(0, min(progress_total, int(qs.get('since', ['0'])[0] or 0)))
        progress_offset = progress_total - len(progress_snap)
        rel = max(0, since_abs - progress_offset)
        job['progress'] = progress_snap[rel:]
        job['progressTotal'] = progress_total
        job['logTail'] = log_snap[-120:]
        trial_events = [p for p in progress_snap if isinstance(p, dict) and p.get('type') == 'auto_reward_trial']
        total_trials = int(job.get('totalTrials') or job.get('nTrials') or 0)
        completed = len(trial_events)
        job['completedTrials'] = completed
        job['currentTrial'] = min(total_trials, completed + 1) if job.get('running') and total_trials else completed
        job['recentTrials'] = trial_events[-50:]
        if not job.get('bestScore') and job.get('resultExists'):
            try:
                with open(ROOT / job['resultPath'], encoding='utf-8') as f:
                    best = json.load(f)
                job['bestScore'] = best.get('bestScore')
                job['bestTrial'] = best.get('bestTrial')
                job['bestReward'] = best.get('bestReward')
                job['bestModelPath'] = best.get('bestModelPath')
            except Exception:
                pass
        return _send_json(self, {'ok': True, 'job': job})


    def _handle_auto_reward_start(self):
        global LATEST_AUTO_REWARD_JOB_ID
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            layout = payload.get('layout') if isinstance(payload.get('layout'), dict) else {}
            cranes = layout.get('cranes') or payload.get('cranes') or []
            lifts = layout.get('lifts') or payload.get('lifts') or []
            restricted_zones = (
                layout.get('restrictedZones') or layout.get('restricted_zones') or
                payload.get('restrictedZones') or payload.get('restricted_zones') or []
            )
            if not isinstance(cranes, list) or not cranes or not isinstance(lifts, list) or not lifts:
                return _send_json(self, {'ok': False, 'message': 'layout.cranes와 layout.lifts가 필요합니다.'}, 400)
            n_trials = max(1, int(payload.get('n_trials') or payload.get('nTrials') or 30))
            episodes = max(1, int(payload.get('episodes') or 150))
            anchor = payload.get('anchor', True)
            if isinstance(anchor, str):
                anchor = anchor.lower() not in ('0', 'false', 'no', 'off')
            anchor_jitter = float(payload.get('anchor_jitter') or payload.get('anchorJitter') or 5.0)
            job_id = time.strftime('auto_reward_%Y%m%d_%H%M%S')
            outroot = ROOT/'python_mappo'/'auto_reward_runs'/job_id
            outroot.mkdir(parents=True, exist_ok=True)
            layout_path = outroot/'site_layout.json'
            with open(layout_path, 'w', encoding='utf-8') as f:
                json.dump({'cranes': cranes, 'lifts': lifts, 'restrictedZones': restricted_zones}, f, ensure_ascii=False, indent=2)

            cmd = [
                sys.executable, '-u', '-m', 'python_mappo.auto_reward_opt',
                '--layout', str(layout_path),
                '--n-trials', str(n_trials),
                '--episodes', str(episodes),
                '--outroot', str(outroot),
                '--study-name', job_id,
                '--anchor-jitter', str(anchor_jitter),
            ]
            if not anchor:
                cmd.append('--no-anchor')
            search_space = payload.get('search_space') or payload.get('searchSpace')
            if isinstance(search_space, dict) and search_space:
                search_path = outroot/'search_space.json'
                with open(search_path, 'w', encoding='utf-8') as f:
                    json.dump(search_space, f, ensure_ascii=False, indent=2)
                cmd += ['--search-space', str(search_path)]
            score_weights = payload.get('score_weights') or payload.get('scoreWeights')
            if isinstance(score_weights, dict) and score_weights:
                weights_path = outroot/'score_weights.json'
                with open(weights_path, 'w', encoding='utf-8') as f:
                    json.dump(score_weights, f, ensure_ascii=False, indent=2)
                cmd += ['--score-weights', str(weights_path)]
            if payload.get('device'):
                cmd += ['--device', str(payload.get('device'))]

            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            result_path = outroot/'best.json'
            with JOBS_LOCK:
                JOBS[job_id] = {
                    'jobId': job_id,
                    'mode': 'auto_reward',
                    'running': True,
                    'exitCode': None,
                    'startedAt': time.time(),
                    'command': ' '.join(cmd),
                    'outdir': str(outroot.relative_to(ROOT)),
                    'resultPath': str(result_path.relative_to(ROOT)),
                    'resultExists': False,
                    'message': '보상 계수 자동 탐색 실행 중',
                    'log': deque(maxlen=400),
                    'progress': deque(maxlen=PROGRESS_RETAIN),
                    'progressTotal': 0,
                    'totalTrials': n_trials,
                    'episodes': episodes,
                    'anchor': bool(anchor),
                    'anchorJitter': anchor_jitter,
                    'layoutPath': str(layout_path.relative_to(ROOT)),
                    'process': proc,
                }
                LATEST_AUTO_REWARD_JOB_ID = job_id
                response = _job_response_snapshot(JOBS[job_id])
            threading.Thread(target=_reader, args=(job_id, proc), daemon=True).start()
            return _send_json(self, {'ok': True, 'job': response})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_auto_reward_stop(self):
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            job_id = payload.get('jobId') or LATEST_AUTO_REWARD_JOB_ID
            if not job_id or job_id not in JOBS:
                return _send_json(self, {'ok': False, 'message': '보상 계수 자동 탐색 job이 없습니다.'}, 404)
            with JOBS_LOCK:
                job = JOBS[job_id]
                if job.get('mode') != 'auto_reward':
                    return _send_json(self, {'ok': False, 'message': 'auto-reward jobId가 아닙니다.'}, 400)
                proc = job.get('process')
                if not job.get('running') or proc is None:
                    return _send_json(self, {'ok': True, 'job': _job_response_snapshot(job), 'message': '이미 종료된 job입니다.'})
                job['stopRequested'] = True
                job['message'] = '중단 요청됨'
            proc.terminate()
            with JOBS_LOCK:
                response = _job_response_snapshot(JOBS[job_id])
            return _send_json(self, {'ok': True, 'job': response})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_model_label(self):
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            target = _resolve_model_path(payload.get('path'))
            label_path = target.with_suffix('.label.json')
            name = str(payload.get('name', '') or '').strip()
            memo = str(payload.get('memo', '') or '').strip()
            if not name and not memo:
                if label_path.exists():
                    label_path.unlink()
                return _send_json(self, {'ok': True, 'cleared': True})
            data = {'name': name, 'memo': memo, 'updatedAt': int(time.time())}
            with open(label_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return _send_json(self, {'ok': True, 'label': data})
        except (ValueError, FileNotFoundError) as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_curriculum_start(self):
        global LATEST_JOB_ID
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            for key in ['fixed_duration','setup_time','crane_radius','candidate_k','base_seed','seed_runs','seen_seed_start','seen_seed_count','validation_seed_start','validation_seed_count','unseen_seed_start','unseen_seed_count']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key not in ['fixed_duration','setup_time','crane_radius'] else float(payload[key])
            cfg.setdefault('reward', {})
            for key in ['r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['reward'][key] = float(payload[key])
            _apply_crane_types_to_cfg(cfg, payload)
            _apply_restricted_zones_to_cfg(cfg, payload)
            cfg.setdefault('mappo', {})
            for key in ['gamma','gae_lambda','actor_lr','critic_lr','clip_eps','entropy_coef','value_coef','max_grad_norm','update_epochs','minibatch_size','hidden_dim','eps_start','eps_end']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['mappo'][key] = int(payload[key]) if key in ['update_epochs','minibatch_size','hidden_dim'] else float(payload[key])
            levels = payload.get('levels') or []
            if not levels:
                return _send_json(self, {'ok': False, 'message': '레벨 정보가 비어있습니다.'}, 400)
            normalized_levels = []
            episodes_per_level = []
            for i, lv in enumerate(levels):
                normalized_levels.append({
                    'name': str(lv.get('name') or f'L{i+1}'),
                    'num_cranes': int(lv.get('num_cranes') or 2),
                    'num_lifts': int(lv.get('num_lifts') or 12),
                    'max_steps': int(lv.get('max_steps') or 200),
                })
                episodes_per_level.append(int(lv.get('episodes') or 60))
            cfg['curriculum_levels'] = normalized_levels
            job_id = time.strftime('run_curriculum_%Y%m%d_%H%M%S')
            outdir = ROOT/'python_mappo'/'dashboard_runs'/job_id
            outdir.mkdir(parents=True, exist_ok=True)
            cfg_path = outdir/'config.yaml'
            _write_yaml(cfg_path, cfg)
            cmd = [sys.executable,'-u','-m','python_mappo.curriculum',
                   '--config', str(cfg_path),
                   '--episodes'] + [str(e) for e in episodes_per_level] + [
                   '--outdir', str(outdir),
                   '--base-seed', str(cfg.get('base_seed', 101)),
                   '--seed-runs', str(cfg.get('seed_runs', 10)),
                   '--seen-start', str(cfg.get('seen_seed_start', 101)),
                   '--seen-count', str(cfg.get('seen_seed_count', 10)),
                   '--validation-start', str(cfg.get('validation_seed_start', 201)),
                   '--validation-count', str(cfg.get('validation_seed_count', 20)),
                   '--unseen-start', str(cfg.get('unseen_seed_start', 301)),
                   '--unseen-count', str(cfg.get('unseen_seed_count', 30)),
            ]
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            result_path = outdir/'curriculum_mappo_result.json'
            with JOBS_LOCK:
                JOBS[job_id] = {'jobId': job_id, 'running': True, 'exitCode': None, 'startedAt': time.time(), 'command': ' '.join(cmd), 'outdir': str(outdir.relative_to(ROOT)), 'resultPath': str(result_path.relative_to(ROOT)), 'resultExists': False, 'message': '커리큘럼 학습 실행 중', 'log': deque(maxlen=300), 'progress': deque(maxlen=PROGRESS_RETAIN), 'progressTotal': 0, 'mode': 'curriculum'}
                LATEST_JOB_ID = job_id
                response = _job_response_snapshot(JOBS[job_id])
            threading.Thread(target=_reader, args=(job_id, proc), daemon=True).start()
            return _send_json(self, {'ok': True, 'job': response})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_score_schedule(self):
        """Rule-based scorer over a single schedule result.

        Accepts: { result: <plan/run result dict>, params?: { fixed_duration, setup_time, num_cranes, num_lifts }, weights?: {...} }
        Or:      { path: 'python_mappo/.../some_result.json' }  (relative to ROOT, .json under python_mappo/)
        Returns: { ok, score: { totalScore, grade, categories, ... } }
        """
        try:
            from python_mappo.scorer import score_schedule
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            result = payload.get('result')
            rel_path = payload.get('path')
            if not result and rel_path:
                target = (ROOT/rel_path).resolve()
                allowed_root = (ROOT/'python_mappo').resolve()
                try:
                    target.relative_to(allowed_root)
                except ValueError:
                    return _send_json(self, {'ok': False, 'message': 'path must be under python_mappo/'}, 400)
                if target.suffix.lower() != '.json' or not target.exists():
                    return _send_json(self, {'ok': False, 'message': 'JSON file not found'}, 404)
                with open(target, encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and 'result' in loaded and 'events' not in loaded:
                    result = loaded['result']
                else:
                    result = loaded
            if not isinstance(result, dict):
                return _send_json(self, {'ok': False, 'message': 'result dict required'}, 400)
            params = payload.get('params') if isinstance(payload.get('params'), dict) else None
            weights = payload.get('weights') if isinstance(payload.get('weights'), dict) else None
            # If params not provided, fall back to the active config so makespan bounds match training.
            if params is None:
                try:
                    cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
                    params = {'fixed_duration': cfg.get('fixed_duration'), 'setup_time': cfg.get('setup_time')}
                except Exception:
                    params = None
            score = score_schedule(result, params=params, weights=weights)
            return _send_json(self, {'ok': True, 'score': score})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_plan_run(self):
        try:
            from python_mappo.env import CraneSchedulingEnv
            from python_mappo.mappo import MAPPOAgent
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            cranes = payload.get('cranes') or []
            lifts = payload.get('lifts') or []
            restricted_zones = payload.get('restrictedZones') or payload.get('restricted_zones') or []
            if not cranes or not lifts:
                return _send_json(self, {'ok': False, 'message': 'cranes/lifts layout is required'}, 400)
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            cfg['num_cranes'] = len(cranes); cfg['num_lifts'] = len(lifts)
            for key in ['candidate_k','fixed_duration','setup_time','crane_radius','max_steps']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key in ['candidate_k','max_steps'] else float(payload[key])
            cfg.setdefault('reward', {})
            for key in ['r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['reward'][key] = float(payload[key])
            policy = payload.get('policy', 'mappo')
            model = None
            if policy == 'mappo':
                rel_model = payload.get('modelPath') or 'python_mappo/baselines/restricted_detour_mappo_150ep_valaware_baseline/pytorch_mappo_model.pt'
                try:
                    model_path = _resolve_model_path(rel_model)
                except (ValueError, FileNotFoundError) as e:
                    return _send_json(self, {'ok': False, 'message': str(e)}, 400)
                model = MAPPOAgent.load(str(model_path), device='cpu')
            env = CraneSchedulingEnv(cfg)
            result = env.run_policy_layout(policy, cranes, lifts, model=model, greedy=True, restricted_zones=restricted_zones)
            result['policy'] = policy
            result['layout'] = {'cranes': cranes, 'lifts': lifts, 'restrictedZones': restricted_zones}
            return _send_json(self, {'ok': True, 'result': result})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8000'))
    print(f'Crane RL dashboard running at http://0.0.0.0:{port}')
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
