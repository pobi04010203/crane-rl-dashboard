from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from http.cookies import SimpleCookie
from collections import deque
from pathlib import Path
from typing import Dict, Tuple
import os, sys, json, time, subprocess, threading, urllib.parse, urllib.request, urllib.error, hmac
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
DASHBOARD_TOKEN = os.environ.get('CRANE_DASHBOARD_TOKEN', '').strip()
ALLOWED_STATIC_PATHS = {'/', '/index.html'}
# Public-game mode: when CRANE_PUBLIC_GAME=1, /api/game/* paths bypass the
# token / loopback gate. Intended for Render-style public deployments where
# anyone can play and submit. Training / model / config endpoints stay gated
# so RL runs and stored credentials can't be triggered externally.
PUBLIC_GAME_MODE = os.environ.get('CRANE_PUBLIC_GAME', '').strip().lower() in ('1', 'true', 'yes', 'on')
PUBLIC_GAME_PREFIXES = ('/api/game/',)
PUBLIC_AUTH_PREFIXES = ('/api/auth/',)
# In-process cache for cross-continent Postgres calls. The public custom
# scenarios list rarely changes and is hit on every page load; without
# this cache Render(US) ↔ Supabase(IN) round-trips dominate latency.
# Mutating endpoints (create / update / delete) bust the cache so
# changes appear immediately for the author.
_PUBLIC_SCENARIOS_CACHE_TTL = 30  # seconds
_public_scenarios_cache = {'data': None, 'expires_at': 0.0}
_public_scenarios_cache_lock = threading.Lock()
AUTH_COOKIE_NAME = 'crane_auth'
AUTH_REFRESH_COOKIE_NAME = 'crane_refresh'
AUTH_COOKIE_MAX_AGE = 60 * 60 * 24 * int(os.environ.get('CRANE_AUTH_SESSION_DAYS', '30') or 30)
SUPABASE_URL = os.environ.get('SUPABASE_URL', '').strip().rstrip('/')
SUPABASE_ANON_KEY = os.environ.get('SUPABASE_ANON_KEY', '').strip()
SUPABASE_AUTH_ENABLED = bool(SUPABASE_URL and SUPABASE_ANON_KEY)
SUPABASE_AUTH_TIMEOUT = float(os.environ.get('SUPABASE_AUTH_TIMEOUT', '8') or 8)
# Public-facing base URL used when building the email-confirmation redirect that
# Supabase embeds in its confirmation message. Without this Supabase falls back
# to its own Site URL setting, which often sends users back to supabase.io.
PUBLIC_BASE_URL = (
    os.environ.get('PUBLIC_BASE_URL', '').strip().rstrip('/')
    or os.environ.get('RENDER_EXTERNAL_URL', '').strip().rstrip('/')
)
# Throttle "확인 메일 다시 보내기" so a single email can't be flooded. The
# entries are kept in memory — a fresh process restart wipes them, which is
# fine because Supabase itself rate-limits at the project level too.
RESEND_COOLDOWN_SECONDS = int(os.environ.get('CRANE_RESEND_COOLDOWN', '30') or 30)
_resend_cooldown_lock = threading.Lock()
_resend_cooldown_last: Dict[str, float] = {}


def _host_name(host_header: str) -> str:
    host = (host_header or '').split(',', 1)[0].strip().lower()
    if host.startswith('['):
        end = host.find(']')
        return host[1:end] if end >= 0 else host.strip('[]')
    return host.split(':', 1)[0]


def _is_loopback_name(name: str) -> bool:
    return name in ('localhost', '127.0.0.1', '::1') or name.startswith('127.')


def _is_loopback_client(addr) -> bool:
    host = addr[0] if addr else ''
    return _is_loopback_name(str(host).lower())

def _send_json(handler, obj, status=200, extra_headers=None):
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(data)))
    for headers in (getattr(handler, '_pending_extra_headers', None), extra_headers):
        for k, v in (headers or {}).items():
            if isinstance(v, (list, tuple)):
                for item in v:
                    handler.send_header(k, str(item))
            else:
                handler.send_header(k, str(v))
    handler._pending_extra_headers = {}
    handler.end_headers()
    handler.wfile.write(data)


def _get_public_scenarios_cached():
    """Return the public custom-scenarios list from the in-process cache.
    Refreshes from Postgres when the cache is empty or stale (TTL controlled
    by _PUBLIC_SCENARIOS_CACHE_TTL). Network errors degrade to an empty list
    so the page still renders the system scenarios."""
    now = time.time()
    with _public_scenarios_cache_lock:
        if (_public_scenarios_cache['data'] is not None
                and _public_scenarios_cache['expires_at'] > now):
            return _public_scenarios_cache['data']
    # Outside the lock so a slow DB call doesn't block other callers.
    try:
        from python_mappo import storage as _storage
        data = _storage.list_user_scenarios(visibility='public', with_layout=False)
    except Exception:
        data = []
    with _public_scenarios_cache_lock:
        _public_scenarios_cache['data'] = data
        _public_scenarios_cache['expires_at'] = time.time() + _PUBLIC_SCENARIOS_CACHE_TTL
    return data


def _invalidate_public_scenarios_cache():
    """Bust the cache after a user creates / updates / deletes a scenario so
    public-visibility changes propagate without a 30 s wait."""
    with _public_scenarios_cache_lock:
        _public_scenarios_cache['data'] = None
        _public_scenarios_cache['expires_at'] = 0.0


class SupabaseAuthError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _supabase_error_message(data):
    if isinstance(data, dict):
        msg = (
            data.get('msg')
            or data.get('message')
            or data.get('error_description')
            or data.get('error')
        )
    else:
        msg = str(data or '')
    msg = str(msg or 'Supabase Auth request failed').strip()
    lower = msg.lower()
    if 'invalid login credentials' in lower or 'invalid credentials' in lower:
        return '이메일 또는 비밀번호가 올바르지 않습니다.'
    if 'email not confirmed' in lower or 'email_not_confirmed' in lower:
        return '가입 확인 메일을 먼저 확인한 뒤 로그인하세요.'
    if 'already registered' in lower or 'already exists' in lower or 'user already' in lower:
        return '이미 가입된 이메일입니다. 로그인해 주세요.'
    if 'valid email' in lower or 'invalid email' in lower:
        return '올바른 이메일 주소를 입력하세요.'
    if 'password' in lower and ('six' in lower or '6' in lower or 'short' in lower):
        return '비밀번호는 6자 이상이어야 합니다.'
    return msg


def _supabase_public_user(user):
    if not isinstance(user, dict) or not user.get('id'):
        return None
    meta = user.get('user_metadata') or user.get('raw_user_meta_data') or {}
    email = user.get('email') or ''
    display_name = (
        meta.get('display_name')
        or meta.get('displayName')
        or meta.get('nickname')
        or meta.get('name')
        or (email.split('@', 1)[0] if email else 'user')
    )
    role = str(meta.get('role') or '')[:160]
    # Surface structured role fields (role_kind / role_grade / role_years).
    # Prefer values already stored in user_metadata; fall back to parsing the
    # composed role string when older accounts predate the structured fields.
    role_kind  = meta.get('role_kind')
    role_grade = meta.get('role_grade')
    role_years = meta.get('role_years')
    if role_kind is None and role_grade is None and role_years is None and role:
        try:
            from python_mappo.storage import _parse_role
            role_kind, role_grade, role_years = _parse_role(role)
        except Exception:
            pass
    return {
        'id': str(user.get('id')),
        'email': email,
        'display_name': str(display_name or 'user')[:80],
        'role': role,
        'role_kind': role_kind,
        'role_grade': role_grade,
        'role_years': role_years,
        'created_at': user.get('created_at'),
        'auth_provider': 'supabase',
    }


def _supabase_auth_request(path, method='POST', payload=None, access_token=None):
    if not SUPABASE_AUTH_ENABLED:
        raise SupabaseAuthError('SUPABASE_URL과 SUPABASE_ANON_KEY가 설정되지 않았습니다.', 500)
    body = None
    headers = {
        'apikey': SUPABASE_ANON_KEY,
        'Authorization': f"Bearer {access_token or SUPABASE_ANON_KEY}",
        'Accept': 'application/json',
    }
    if payload is not None:
        body = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(
        f'{SUPABASE_URL}/auth/v1{path}',
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=SUPABASE_AUTH_TIMEOUT) as res:
            raw = res.read().decode('utf-8')
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode('utf-8', 'replace')
        try:
            parsed = json.loads(raw) if raw else {}
        except Exception:
            parsed = raw
        raise SupabaseAuthError(_supabase_error_message(parsed), e.code)
    except urllib.error.URLError as e:
        raise SupabaseAuthError(f'Supabase Auth 연결 실패: {e.reason}', 502)


def _supabase_session_payload(data):
    session = data.get('session') if isinstance(data, dict) else None
    if not isinstance(session, dict):
        session = data if isinstance(data, dict) else {}
    user = data.get('user') if isinstance(data, dict) else None
    if not isinstance(user, dict):
        user = session.get('user') if isinstance(session, dict) else None
    access_token = session.get('access_token') if isinstance(session, dict) else None
    refresh_token = session.get('refresh_token') if isinstance(session, dict) else None
    try:
        expires_in = int(session.get('expires_in') or 3600)
    except Exception:
        expires_in = 3600
    return {
        'access_token': access_token,
        'refresh_token': refresh_token,
        'expires_in': max(60, expires_in),
        'user': _supabase_public_user(user),
    }


def _supabase_signup(email, password, display_name='', role='', email_redirect_to=None,
                     role_kind=None, role_grade=None, role_years=None):
    path = '/signup'
    if email_redirect_to:
        path += '?redirect_to=' + urllib.parse.quote(email_redirect_to, safe='')
    # Parse server-side when the client didn't already split the role so the
    # Supabase auth.users.raw_user_meta_data row carries the structured fields
    # too (lets analysts run `WHERE raw_user_meta_data->>'role_kind' = 'expert'`).
    if role and role_kind is None and role_grade is None and role_years is None:
        try:
            from python_mappo.storage import _parse_role
            role_kind, role_grade, role_years = _parse_role(role)
        except Exception:
            pass
    data = _supabase_auth_request(path, payload={
        'email': email,
        'password': password,
        'data': {
            'display_name': display_name,
            'role': role,
            'role_kind': role_kind,
            'role_grade': role_grade,
            'role_years': role_years,
        },
    })
    result = _supabase_session_payload(data)
    if not result.get('user') and isinstance(data, dict):
        # GoTrue / Supabase variants: confirm-required signups sometimes return
        # the bare user record at the top level (no 'user' or 'session' nesting),
        # which _supabase_session_payload can't see.
        result['user'] = _supabase_public_user(data.get('user') or data)
    result['needs_email_confirmation'] = not bool(result.get('access_token'))
    return result


def _supabase_resend_signup(email, email_redirect_to=None):
    """Re-send the signup confirmation email via GoTrue's /resend endpoint."""
    path = '/resend'
    if email_redirect_to:
        path += '?redirect_to=' + urllib.parse.quote(email_redirect_to, safe='')
    return _supabase_auth_request(path, payload={'type': 'signup', 'email': email})


def _supabase_login(email, password):
    return _supabase_session_payload(_supabase_auth_request(
        '/token?grant_type=password',
        payload={'email': email, 'password': password},
    ))


def _supabase_refresh(refresh_token):
    return _supabase_session_payload(_supabase_auth_request(
        '/token?grant_type=refresh_token',
        payload={'refresh_token': refresh_token},
    ))


def _supabase_get_user(access_token):
    data = _supabase_auth_request('/user', method='GET', access_token=access_token)
    return _supabase_public_user(data.get('user') if isinstance(data, dict) and 'user' in data else data)


def _supabase_logout(access_token):
    return _supabase_auth_request('/logout', method='POST', payload={}, access_token=access_token)

def _read_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def _write_yaml(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

_REWARD_KEYS = ('r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move')
_MODEL_PLAN_CONFIG_KEYS = (
    'candidate_k',
    'max_steps',
    'fixed_duration',
    'setup_time',
    'teardown_time',
    'crane_radius',
    'lift_setup_inner_fraction',
    'lift_setup_area_rings',
    'lift_setup_area_angles',
    'default_lift_weight_t',
    'lift_weight_min_t',
    'lift_weight_max_t',
    'crane_capacity_curve',
    'site_width',
    'site_height',
)
_MODEL_PLAN_INT_KEYS = {'candidate_k', 'max_steps', 'lift_setup_area_rings', 'lift_setup_area_angles'}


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


def _coerce_capacity_curve(raw_curve):
    if raw_curve in (None, ''):
        return None
    if isinstance(raw_curve, str):
        text = raw_curve.strip()
        if not text:
            return None
        try:
            raw_curve = json.loads(text)
        except Exception:
            rows = []
            for line in text.replace(';', '\n').splitlines():
                parts = [p.strip() for p in line.split(',') if p.strip()]
                if len(parts) >= 2:
                    rows.append({'radius': parts[0], 'capacityT': parts[1]})
            raw_curve = rows
    if not isinstance(raw_curve, list):
        return None
    cleaned = []
    for p in raw_curve:
        try:
            if isinstance(p, dict):
                radius = float(p.get('radius', p.get('r')))
                capacity = float(p.get('capacityT', p.get('capacity_t', p.get('capacity', p.get('loadT')))))
            else:
                radius = float(p[0])
                capacity = float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if radius >= 0 and capacity >= 0:
            cleaned.append({'radius': radius, 'capacityT': capacity})
    cleaned.sort(key=lambda x: x['radius'])
    return cleaned or None


def _apply_lift_load_config_to_cfg(cfg: dict, payload: dict):
    aliases = {
        'default_lift_weight_t': ('default_lift_weight_t', 'default_lift_weight', 'lift_weight_t', 'defaultLiftWeightT'),
        'lift_weight_min_t': ('lift_weight_min_t', 'lift_weight_min', 'liftWeightMinT'),
        'lift_weight_max_t': ('lift_weight_max_t', 'lift_weight_max', 'liftWeightMaxT'),
    }
    for dst, srcs in aliases.items():
        for src in srcs:
            if src in payload and payload[src] not in (None, ''):
                try:
                    cfg[dst] = max(0.0, min(50.0, float(payload[src])))
                except (TypeError, ValueError):
                    pass
                break
    raw_curve = payload.get('crane_capacity_curve')
    if raw_curve is None:
        raw_curve = payload.get('rated_load_curve', payload.get('ratedLoadCurve'))
    curve = _coerce_capacity_curve(raw_curve)
    if curve:
        cfg['crane_capacity_curve'] = curve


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


def _copy_model_plan_config(meta: dict, cfg: dict):
    if not isinstance(cfg, dict):
        return
    for key in _MODEL_PLAN_CONFIG_KEYS:
        if key in cfg and cfg.get(key) is not None:
            meta[key] = cfg.get(key)
    if 'teardown_time' not in meta and 'fixed_duration' in meta:
        meta['teardown_time'] = 0.0


def _apply_model_plan_config(cfg: dict, model_cfg: dict):
    if not isinstance(model_cfg, dict):
        return
    for key in _MODEL_PLAN_CONFIG_KEYS:
        val = model_cfg.get(key)
        if val in (None, ''):
            continue
        if key == 'crane_capacity_curve':
            curve = _coerce_capacity_curve(val)
            if curve:
                cfg[key] = curve
        else:
            try:
                cfg[key] = int(val) if key in _MODEL_PLAN_INT_KEYS else float(val)
            except (TypeError, ValueError):
                continue
    if 'teardown_time' not in model_cfg and model_cfg.get('fixed_duration') is not None:
        cfg['teardown_time'] = 0.0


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
            _copy_model_plan_config(meta, cfg)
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


def _running_job_snapshot() -> dict | None:
    with JOBS_LOCK:
        for job in JOBS.values():
            if job.get('running'):
                return _job_response_snapshot(job)
    return None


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

    def _auth_cookie_secure(self):
        forced = os.environ.get('CRANE_AUTH_COOKIE_SECURE', '').strip().lower()
        if forced in ('1', 'true', 'yes', 'on'):
            return True
        proto = self.headers.get('X-Forwarded-Proto', '').split(',', 1)[0].strip().lower()
        return proto == 'https'

    def _auth_cookie_header(self, token: str, max_age: int = AUTH_COOKIE_MAX_AGE, name: str = AUTH_COOKIE_NAME):
        value = urllib.parse.quote(token or '', safe='')
        parts = [
            f'{name}={value}',
            'Path=/',
            f'Max-Age={int(max_age)}',
            'HttpOnly',
            'SameSite=Lax',
        ]
        if self._auth_cookie_secure():
            parts.append('Secure')
        return '; '.join(parts)

    def _auth_cookie_token(self, name: str = AUTH_COOKIE_NAME):
        raw = self.headers.get('Cookie', '')
        if not raw:
            return ''
        try:
            jar = SimpleCookie()
            jar.load(raw)
            morsel = jar.get(name)
            return urllib.parse.unquote(morsel.value) if morsel else ''
        except Exception:
            return ''

    def _auth_clear_cookie_headers(self):
        return [
            self._auth_cookie_header('', max_age=0, name=AUTH_COOKIE_NAME),
            self._auth_cookie_header('', max_age=0, name=AUTH_REFRESH_COOKIE_NAME),
        ]

    def _auth_session_cookie_headers(self, session):
        headers = []
        access_token = (session or {}).get('access_token')
        refresh_token = (session or {}).get('refresh_token')
        if access_token:
            headers.append(self._auth_cookie_header(
                access_token,
                max_age=min(AUTH_COOKIE_MAX_AGE, int((session or {}).get('expires_in') or 3600)),
                name=AUTH_COOKIE_NAME,
            ))
        if refresh_token:
            headers.append(self._auth_cookie_header(
                refresh_token,
                max_age=AUTH_COOKIE_MAX_AGE,
                name=AUTH_REFRESH_COOKIE_NAME,
            ))
        return headers

    def _queue_set_cookies(self, cookies):
        if not cookies:
            return
        pending = getattr(self, '_pending_extra_headers', {}) or {}
        existing = pending.get('Set-Cookie') or []
        if isinstance(existing, str):
            existing = [existing]
        pending['Set-Cookie'] = existing + list(cookies)
        self._pending_extra_headers = pending

    def _current_user(self):
        if hasattr(self, '_current_user_cache'):
            return self._current_user_cache
        token = self._auth_cookie_token()
        user = None
        if SUPABASE_AUTH_ENABLED:
            if token:
                try:
                    user = _supabase_get_user(token)
                except SupabaseAuthError:
                    user = None
            if not user:
                refresh_token = self._auth_cookie_token(AUTH_REFRESH_COOKIE_NAME)
                if refresh_token:
                    try:
                        session = _supabase_refresh(refresh_token)
                        user = session.get('user')
                        self._queue_set_cookies(self._auth_session_cookie_headers(session))
                    except SupabaseAuthError:
                        user = None
        elif token:
            from python_mappo.storage import load_auth_session
            user = load_auth_session(token)
        self._current_user_cache = user
        return user

    def _require_game_user(self):
        user = self._current_user()
        if user:
            return user
        _send_json(self, {'ok': False, 'message': '로그인이 필요합니다.'}, 401)
        return None

    def _require_api_access(self):
        path = urllib.parse.urlparse(self.path).path
        if any(path.startswith(p) for p in PUBLIC_AUTH_PREFIXES):
            return True
        # Public-game mode: /api/game/* bypasses auth so external players can
        # submit plays without a token. Everything else still goes through
        # the token / loopback gate.
        if PUBLIC_GAME_MODE:
            if any(path.startswith(p) for p in PUBLIC_GAME_PREFIXES):
                return True
        if DASHBOARD_TOKEN:
            supplied = self.headers.get('X-Crane-Token', '')
            auth = self.headers.get('Authorization', '')
            if not supplied and auth.lower().startswith('bearer '):
                supplied = auth[7:].strip()
            if hmac.compare_digest(supplied, DASHBOARD_TOKEN):
                return True
            _send_json(self, {'ok': False, 'message': 'valid X-Crane-Token required'}, 401)
            return False
        host = _host_name(self.headers.get('Host', ''))
        if (not host or _is_loopback_name(host)) and _is_loopback_client(self.client_address):
            return True
        _send_json(
            self,
            {'ok': False, 'message': 'API disabled for non-loopback hosts unless CRANE_DASHBOARD_TOKEN is set'},
            401,
        )
        return False

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith('/api/') and not self._require_api_access():
            return
        if parsed.path == '/api/auth/me':
            return self._handle_auth_me()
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
        if parsed.path == '/api/game/scenarios':
            return self._handle_game_scenarios(parsed)
        if parsed.path == '/api/game/scenarios/custom':
            return self._handle_user_scenario_get(parsed)
        if parsed.path == '/api/game/plays':
            return self._handle_game_plays(parsed)
        if parsed.path == '/api/game/leaderboard':
            return self._handle_game_leaderboard(parsed)
        if parsed.path == '/api/game/irl/latest':
            return self._handle_game_irl_latest(parsed)
        if parsed.path == '/api/game/irl/ab-report':
            return self._handle_game_irl_ab_report(parsed)
        if parsed.path == '/api/game/irl/cross-validate':
            return self._handle_game_irl_cross_validate(parsed)
        if parsed.path == '/api/game/auto-reward/runs':
            return self._handle_game_auto_reward_runs(parsed)
        if parsed.path == '/api/game/irl/list':
            return self._handle_game_irl_list(parsed)
        if parsed.path == '/api/game/irl':
            return self._handle_game_irl_artifact_get(parsed)
        if parsed.path == '/api/game/preferences':
            return self._handle_game_preferences_get(parsed)
        if parsed.path in ALLOWED_STATIC_PATHS:
            return super().do_GET()
        if parsed.path.startswith('/api/'):
            return _send_json(self, {'ok': False, 'message': 'unknown endpoint'}, 404)
        return _send_json(self, {'ok': False, 'message': 'static file access is restricted'}, 403)

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith('/api/') and not self._require_api_access():
            return
        if parsed.path == '/api/game/plays':
            return self._handle_game_play_delete(parsed)
        if parsed.path == '/api/game/preferences':
            return self._handle_game_preference_delete(parsed)
        if parsed.path == '/api/game/irl':
            return self._handle_game_irl_artifact_delete(parsed)
        if parsed.path == '/api/game/scenarios/custom':
            return self._handle_user_scenario_delete(parsed)
        if parsed.path.startswith('/api/'):
            return _send_json(self, {'ok': False, 'message': 'unknown endpoint'}, 404)
        return _send_json(self, {'ok': False, 'message': 'not found'}, 404)

    def do_PUT(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path.startswith('/api/') and not self._require_api_access():
            return
        if parsed.path == '/api/game/scenarios/custom':
            return self._handle_user_scenario_put(parsed)
        if parsed.path.startswith('/api/'):
            return _send_json(self, {'ok': False, 'message': 'unknown endpoint'}, 404)
        return _send_json(self, {'ok': False, 'message': 'not found'}, 404)

    def _is_admin_request(self):
        if not PUBLIC_GAME_MODE:
            return True
        if DASHBOARD_TOKEN:
            supplied = self.headers.get('X-Crane-Token', '') or ''
            auth = self.headers.get('Authorization', '')
            if not supplied and auth.lower().startswith('bearer '):
                supplied = auth[7:].strip()
            if supplied and hmac.compare_digest(supplied, DASHBOARD_TOKEN):
                return True
        host = _host_name(self.headers.get('Host', ''))
        if (not host or _is_loopback_name(host)) and _is_loopback_client(self.client_address):
            return True
        return False

    def _require_admin_access(self, message='관리자 권한이 필요합니다 (admin token 또는 loopback).'):
        if self._is_admin_request():
            return True
        _send_json(self, {'ok': False, 'message': message}, 401)
        return False

    def _require_admin_for_destructive(self):
        """In PUBLIC_GAME_MODE, /api/game/* bypasses auth so external players can
        submit plays without a token. Destructive endpoints (DELETE) must still
        require an admin path (loopback or matching token); otherwise refuse.
        Returns True if the caller is allowed; sends a 401 + False otherwise."""
        if self._is_admin_request():
            return True
        _send_json(self, {'ok': False, 'message': '관리자 권한이 필요합니다 (admin token 또는 loopback).'}, 401)
        return False

    def _require_doc_owner_or_admin(self, doc, label='document'):
        if self._is_admin_request():
            return True
        user = self._current_user()
        if not user:
            _send_json(self, {'ok': False, 'message': '로그인이 필요합니다.'}, 401)
            return False
        meta = (doc or {}).get('meta') or {}
        owner_id = str(meta.get('user_id') or '')
        if owner_id and owner_id == str(user.get('id') or ''):
            return True
        _send_json(self, {'ok': False, 'message': f'다른 사용자의 {label}입니다.'}, 403)
        return False

    def do_POST(self):
        global LATEST_JOB_ID
        if self.path.startswith('/api/') and not self._require_api_access():
            return
        if self.path == '/api/auth/signup':
            return self._handle_auth_signup()
        if self.path == '/api/auth/login':
            return self._handle_auth_login()
        if self.path == '/api/auth/logout':
            return self._handle_auth_logout()
        if self.path == '/api/auth/resend':
            return self._handle_auth_resend()
        if self.path == '/api/plan/run':
            return self._handle_plan_run()
        if self.path == '/api/score-schedule':
            return self._handle_score_schedule()
        if self.path == '/api/auto-reward/start':
            return self._handle_auto_reward_start()
        if self.path == '/api/auto-reward/stop':
            return self._handle_auto_reward_stop()
        if self.path == '/api/train/stop':
            return self._handle_train_stop()
        if self.path == '/api/curriculum/start':
            return self._handle_curriculum_start()
        if self.path == '/api/models/label':
            return self._handle_model_label()
        if self.path == '/api/game/scenarios/custom':
            return self._handle_user_scenario_post()
        if self.path == '/api/game/session/start':
            return self._handle_game_session_start()
        if self.path == '/api/game/session/step':
            return self._handle_game_session_step()
        if self.path == '/api/game/session/undo':
            return self._handle_game_session_undo()
        if self.path == '/api/game/session/restart':
            return self._handle_game_session_restart()
        if self.path == '/api/game/session/state':
            return self._handle_game_session_state()
        if self.path == '/api/game/session/submit':
            return self._handle_game_session_submit()
        if self.path == '/api/game/session/drop':
            return self._handle_game_session_drop()
        if self.path == '/api/game/irl/run':
            return self._handle_game_irl_run()
        if self.path == '/api/game/baseline/run':
            return self._handle_game_baseline_run()
        if self.path == '/api/game/preference/submit':
            return self._handle_game_preference_submit()
        if self.path != '/api/train/start':
            return _send_json(self, {'ok': False, 'message': 'unknown endpoint'}, 404)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            running = _running_job_snapshot()
            if running:
                return _send_json(self, {'ok': False, 'message': f"이미 실행 중인 job이 있습니다: {running.get('jobId')}", 'job': running}, 409)
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            for key in ['num_cranes','num_lifts','fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','lift_setup_area_rings','lift_setup_area_angles','candidate_k','max_steps','base_seed','seed_runs','seen_seed_start','seen_seed_count','validation_seed_start','validation_seed_count','unseen_seed_start','unseen_seed_count','site_width','site_height']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key not in ['fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','site_width','site_height'] else float(payload[key])
            _apply_lift_load_config_to_cfg(cfg, payload)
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
            cmd = [sys.executable,'-u','-m','python_mappo.train','--config',str(cfg_path),'--episodes',str(cfg['train_episodes']),'--outdir',str(outdir),'--validation-start',str(cfg.get('validation_seed_start',201)),'--validation-count',str(cfg.get('validation_seed_count',20)),'--unseen-start',str(cfg.get('unseen_seed_start',301)),'--unseen-count',str(cfg.get('unseen_seed_count',30)),'--final-eval-max','1','--skip-final-checkpoint-eval']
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
                JOBS[job_id] = {'jobId': job_id, 'running': True, 'exitCode': None, 'startedAt': time.time(), 'command': ' '.join(cmd), 'outdir': str(outdir.relative_to(ROOT)), 'resultPath': str(result_path.relative_to(ROOT)), 'resultExists': False, 'message': '학습 실행 중', 'log': deque(maxlen=300), 'progress': deque(maxlen=PROGRESS_RETAIN), 'progressTotal': 0, 'mode': 'train', 'process': proc}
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
            running = _running_job_snapshot()
            if running:
                return _send_json(self, {'ok': False, 'message': f"이미 실행 중인 job이 있습니다: {running.get('jobId')}", 'job': running}, 409)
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
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            for key in ['fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','lift_setup_area_rings','lift_setup_area_angles','candidate_k','site_width','site_height']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key in ['candidate_k','lift_setup_area_rings','lift_setup_area_angles'] else float(payload[key])
            _apply_lift_load_config_to_cfg(cfg, payload)
            cfg_path = outroot/'config.yaml'
            _write_yaml(cfg_path, cfg)
            layout_path = outroot/'site_layout.json'
            layout_doc = {'cranes': cranes, 'lifts': lifts, 'restrictedZones': restricted_zones}
            for src in ('site_width', 'siteWidth'):
                if payload.get(src) not in (None, ''):
                    try:
                        layout_doc['siteWidth'] = float(payload[src]); break
                    except (TypeError, ValueError):
                        pass
            for src in ('site_height', 'siteHeight'):
                if payload.get(src) not in (None, ''):
                    try:
                        layout_doc['siteHeight'] = float(payload[src]); break
                    except (TypeError, ValueError):
                        pass
            with open(layout_path, 'w', encoding='utf-8') as f:
                json.dump(layout_doc, f, ensure_ascii=False, indent=2)

            cmd = [
                sys.executable, '-u', '-m', 'python_mappo.auto_reward_opt',
                '--layout', str(layout_path),
                '--config', str(cfg_path),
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


    def _handle_train_stop(self):
        try:
            n = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(n).decode('utf-8') or '{}')
            job_id = payload.get('jobId') or LATEST_JOB_ID
            if not job_id or job_id not in JOBS:
                return _send_json(self, {'ok': False, 'message': '학습 job이 없습니다.'}, 404)
            with JOBS_LOCK:
                job = JOBS[job_id]
                if job.get('mode') == 'auto_reward':
                    return _send_json(self, {'ok': False, 'message': 'auto-reward job은 /api/auto-reward/stop을 사용하세요.'}, 400)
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
            running = _running_job_snapshot()
            if running:
                return _send_json(self, {'ok': False, 'message': f"이미 실행 중인 job이 있습니다: {running.get('jobId')}", 'job': running}, 409)
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            for key in ['fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','lift_setup_area_rings','lift_setup_area_angles','candidate_k','base_seed','seed_runs','seen_seed_start','seen_seed_count','validation_seed_start','validation_seed_count','unseen_seed_start','unseen_seed_count','site_width','site_height']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key not in ['fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','site_width','site_height'] else float(payload[key])
            _apply_lift_load_config_to_cfg(cfg, payload)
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
                JOBS[job_id] = {'jobId': job_id, 'running': True, 'exitCode': None, 'startedAt': time.time(), 'command': ' '.join(cmd), 'outdir': str(outdir.relative_to(ROOT)), 'resultPath': str(result_path.relative_to(ROOT)), 'resultExists': False, 'message': '커리큘럼 학습 실행 중', 'log': deque(maxlen=300), 'progress': deque(maxlen=PROGRESS_RETAIN), 'progressTotal': 0, 'mode': 'curriculum', 'process': proc}
                LATEST_JOB_ID = job_id
                response = _job_response_snapshot(JOBS[job_id])
            threading.Thread(target=_reader, args=(job_id, proc), daemon=True).start()
            return _send_json(self, {'ok': True, 'job': response})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    def _handle_score_schedule(self):
        """Rule-based scorer over a single schedule result.

        Accepts: { result: <plan/run result dict>, params?: { fixed_duration, setup_time, teardown_time, num_cranes, num_lifts }, weights?: {...} }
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
                    params = {'fixed_duration': cfg.get('fixed_duration'), 'setup_time': cfg.get('setup_time'), 'teardown_time': cfg.get('teardown_time')}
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
            policy = payload.get('policy', 'mappo')
            model = None
            model_cfg = None
            if policy == 'mappo':
                rel_model = payload.get('modelPath') or 'python_mappo/baselines/restricted_detour_mappo_150ep_valaware_baseline/pytorch_mappo_model.pt'
                try:
                    model_path = _resolve_model_path(rel_model)
                except (ValueError, FileNotFoundError) as e:
                    return _send_json(self, {'ok': False, 'message': str(e)}, 400)
                model = MAPPOAgent.load(str(model_path), device='cpu')
                model_cfg = getattr(model, 'cfg', None)
            cfg = _read_yaml(ROOT/'python_mappo'/'config.yaml')
            cfg['num_cranes'] = len(cranes); cfg['num_lifts'] = len(lifts)
            model_curve = None
            if model_cfg:
                _apply_model_plan_config(cfg, model_cfg)
                model_curve = _coerce_capacity_curve(
                    model_cfg.get('crane_capacity_curve') or model_cfg.get('rated_load_curve') or model_cfg.get('ratedLoadCurve')
                )
            for key in ['candidate_k','fixed_duration','setup_time','teardown_time','crane_radius','lift_setup_inner_fraction','lift_setup_area_rings','lift_setup_area_angles','max_steps','site_width','site_height']:
                if key in payload and payload[key] not in (None, ''):
                    cfg[key] = int(payload[key]) if key in ['candidate_k','max_steps','lift_setup_area_rings','lift_setup_area_angles'] else float(payload[key])
            _apply_lift_load_config_to_cfg(cfg, payload)
            if model_curve:
                cfg['crane_capacity_curve'] = model_curve
            else:
                cfg.pop('crane_capacity_curve', None)
            cfg.setdefault('reward', {})
            for key in ['r_single','r_all','r_same','p_idle','p_inter_soft','p_time','p_move']:
                if key in payload and payload[key] not in (None, ''):
                    cfg['reward'][key] = float(payload[key])
            env = CraneSchedulingEnv(cfg)
            result = env.run_policy_layout(policy, cranes, lifts, model=model, greedy=True, restricted_zones=restricted_zones)
            result['policy'] = policy
            result['layout'] = {'cranes': cranes, 'lifts': lifts, 'restrictedZones': restricted_zones}
            result['appliedConfig'] = {key: cfg.get(key) for key in _MODEL_PLAN_CONFIG_KEYS}
            return _send_json(self, {'ok': True, 'result': result})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


    # ------------------------------------------------------------------
    # Game / human-play endpoints (Phase 1 of GAMIFICATION_BT_IRL_DESIGN.md)
    # ------------------------------------------------------------------

    def _read_json_payload(self):
        n = int(self.headers.get('Content-Length', '0'))
        try:
            return json.loads(self.rfile.read(n).decode('utf-8') or '{}')
        except Exception:
            return None

    def _handle_auth_me(self):
        try:
            user = self._current_user()
            return _send_json(self, {
                'ok': True,
                'user': user,
                'supabase_enabled': SUPABASE_AUTH_ENABLED,
                'auth_provider': 'supabase' if SUPABASE_AUTH_ENABLED else 'local',
            })
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _request_base_url(self):
        """Derive a public-facing base URL for email-confirmation redirects.
        Order: PUBLIC_BASE_URL/RENDER_EXTERNAL_URL env → https://Host header.
        Returns None when only a loopback host is available — Supabase rejects
        loopback URLs from its allowlist and falls back to its Site URL setting."""
        if PUBLIC_BASE_URL:
            return PUBLIC_BASE_URL
        host = (self.headers.get('Host') or '').strip()
        if not host:
            return None
        name = _host_name(host)
        if _is_loopback_name(name):
            return None
        proto = (self.headers.get('X-Forwarded-Proto') or '').split(',')[0].strip().lower()
        if proto not in ('http', 'https'):
            proto = 'https'
        return f'{proto}://{host}'

    def _email_confirm_redirect(self):
        base = self._request_base_url()
        return f'{base}/?confirmed=1' if base else None

    def _handle_auth_signup(self):
        try:
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            email = payload.get('email') or ''
            password = payload.get('password') or ''
            display_name = payload.get('display_name') or payload.get('displayName') or payload.get('nickname') or ''
            role = payload.get('role') or ''
            role_kind  = (payload.get('role_kind')  or None) or None
            role_grade = (payload.get('role_grade') or None) or None
            role_years_raw = payload.get('role_years')
            try:
                role_years = int(role_years_raw) if role_years_raw not in (None, '') else None
            except (TypeError, ValueError):
                role_years = None
            if SUPABASE_AUTH_ENABLED:
                session = _supabase_signup(
                    email, password,
                    display_name=display_name,
                    role=role,
                    email_redirect_to=self._email_confirm_redirect(),
                    role_kind=role_kind,
                    role_grade=role_grade,
                    role_years=role_years,
                )
                headers = self._auth_session_cookie_headers(session)
                return _send_json(
                    self,
                    {
                        'ok': True,
                        'user': session.get('user'),
                        'needs_email_confirmation': bool(session.get('needs_email_confirmation')),
                        'auth_provider': 'supabase',
                    },
                    extra_headers={'Set-Cookie': headers} if headers else None,
                )
            from python_mappo.storage import create_auth_session, create_user
            user = create_user(email, password, display_name=display_name, role=role)
            token = create_auth_session(user['id'])
            return _send_json(
                self,
                {'ok': True, 'user': user, 'auth_provider': 'local'},
                extra_headers={'Set-Cookie': self._auth_cookie_header(token)},
            )
        except SupabaseAuthError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, e.status)
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_auth_login(self):
        try:
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            if SUPABASE_AUTH_ENABLED:
                session = _supabase_login(payload.get('email') or '', payload.get('password') or '')
                if not session.get('user') or not session.get('access_token'):
                    return _send_json(self, {'ok': False, 'message': '이메일 또는 비밀번호가 올바르지 않습니다.'}, 401)
                return _send_json(
                    self,
                    {'ok': True, 'user': session.get('user'), 'auth_provider': 'supabase'},
                    extra_headers={'Set-Cookie': self._auth_session_cookie_headers(session)},
                )
            from python_mappo.storage import authenticate_user, create_auth_session
            user = authenticate_user(payload.get('email') or '', payload.get('password') or '')
            if not user:
                return _send_json(self, {'ok': False, 'message': '이메일 또는 비밀번호가 올바르지 않습니다.'}, 401)
            token = create_auth_session(user['id'])
            return _send_json(
                self,
                {'ok': True, 'user': user, 'auth_provider': 'local'},
                extra_headers={'Set-Cookie': self._auth_cookie_header(token)},
            )
        except SupabaseAuthError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, e.status)
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_auth_logout(self):
        try:
            token = self._auth_cookie_token()
            if SUPABASE_AUTH_ENABLED:
                if token:
                    try:
                        _supabase_logout(token)
                    except SupabaseAuthError:
                        pass
            elif token:
                from python_mappo.storage import delete_auth_session
                delete_auth_session(token)
            return _send_json(self, {'ok': True}, extra_headers={'Set-Cookie': self._auth_clear_cookie_headers()})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_auth_resend(self):
        try:
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            email = str(payload.get('email') or '').strip().lower()
            if not email or '@' not in email:
                return _send_json(self, {'ok': False, 'message': '이메일을 입력하세요.'}, 400)
            if not SUPABASE_AUTH_ENABLED:
                return _send_json(self, {
                    'ok': False,
                    'message': '이 배포는 Supabase Auth가 활성화되어 있지 않아 확인 메일 재발송이 불가능합니다.',
                }, 400)
            key = f'resend:{email}'
            now = time.time()
            with _resend_cooldown_lock:
                last = _resend_cooldown_last.get(key, 0.0)
                wait = int(RESEND_COOLDOWN_SECONDS - (now - last))
                if wait > 0:
                    return _send_json(self, {
                        'ok': False,
                        'message': f'잠시 후 다시 시도하세요. ({wait}초 남음)',
                    }, 429)
                _resend_cooldown_last[key] = now
            _supabase_resend_signup(email, email_redirect_to=self._email_confirm_redirect())
            return _send_json(self, {
                'ok': True,
                'message': '확인 메일을 다시 보냈습니다. 메일함(스팸함 포함)을 확인하세요.',
            })
        except SupabaseAuthError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, e.status)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_scenarios(self, parsed):
        try:
            from python_mappo.scenarios import list_scenarios, get_scenario
            qs = urllib.parse.parse_qs(parsed.query)
            tier = qs.get('tier', [None])[0] or None
            scenario_id = qs.get('id', [None])[0] or None
            if scenario_id:
                scen = get_scenario(scenario_id)
                if not scen:
                    return _send_json(self, {'ok': False, 'message': f'unknown scenario: {scenario_id}'}, 404)
                return _send_json(self, {'ok': True, 'scenario': scen})
            # System scenarios from code + public user-created scenarios from
            # the TTL-cached helper (avoids a Postgres round-trip on every
            # page load — the public list rarely changes).
            scenarios = list_scenarios(tier=tier)
            publics = _get_public_scenarios_cached()
            for p in publics:
                if tier and p.get('tier') != tier:
                    continue
                scenarios.append({
                    'id': p['id'],
                    'tier': p.get('tier') or 'custom',
                    'tier_label': '커뮤니티',
                    'name': p['name'],
                    'description': p.get('description') or '',
                    'difficulty': p.get('difficulty') or 3,
                    'num_cranes': p.get('num_cranes', 0),
                    'num_lifts': p.get('num_lifts', 0),
                    'num_restricted': p.get('num_restricted', 0),
                    'walkthrough': False,
                    'custom': True,
                    'owner_display_name': p.get('owner_display_name') or '',
                    'updated_at': p.get('updated_at'),
                })
            return _send_json(self, {'ok': True, 'scenarios': scenarios})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    # ------------------------------------------------------------------
    # User-created scenarios (CRUD + share-code lookup)

    def _handle_user_scenario_get(self, parsed):
        """GET /api/game/scenarios/custom

        Query modes:
          ?id=usr_xxx      → single scenario (owner OR public OR has share)
          ?share=shr_xxx   → lookup by share code (bypasses visibility check)
          ?mine=1          → list caller's own scenarios (login required)
          (no params)      → list public scenarios
        """
        try:
            from python_mappo import storage as _storage
            qs = urllib.parse.parse_qs(parsed.query)
            share = (qs.get('share', [''])[0] or '').strip()
            scenario_id = (qs.get('id', [''])[0] or '').strip()
            mine = (qs.get('mine', [''])[0] or '').strip().lower() in ('1', 'true', 'yes', 'on')
            if share:
                scen = _storage.get_user_scenario_by_share_code(share)
                if not scen:
                    return _send_json(self, {'ok': False, 'message': '공유 코드로 시나리오를 찾을 수 없습니다.'}, 404)
                return _send_json(self, {'ok': True, 'scenario': scen})
            if scenario_id:
                scen = _storage.get_user_scenario(scenario_id)
                if not scen:
                    return _send_json(self, {'ok': False, 'message': 'scenario not found'}, 404)
                user = self._current_user()
                is_owner = bool(user and str(scen.get('owner_id')) == str(user.get('id') or ''))
                if scen.get('visibility') != 'public' and not is_owner:
                    return _send_json(self, {'ok': False, 'message': '비공개 시나리오입니다. 공유 코드가 필요합니다.'}, 403)
                return _send_json(self, {'ok': True, 'scenario': scen})
            if mine:
                user = self._require_game_user()
                if not user:
                    return
                rows = _storage.list_user_scenarios(owner_id=str(user.get('id')), with_layout=False)
                return _send_json(self, {'ok': True, 'scenarios': rows, 'count': len(rows)})
            rows = _storage.list_user_scenarios(visibility='public', with_layout=False)
            return _send_json(self, {'ok': True, 'scenarios': rows, 'count': len(rows)})
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_user_scenario_post(self):
        try:
            from python_mappo import storage as _storage
            user = self._require_game_user()
            if not user:
                return
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            scen = _storage.create_user_scenario(
                owner_id=str(user.get('id') or ''),
                owner_display_name=str(user.get('display_name') or user.get('email') or '')[:64],
                payload=payload,
            )
            if scen.get('visibility') == 'public':
                _invalidate_public_scenarios_cache()
            return _send_json(self, {'ok': True, 'scenario': scen}, 201)
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_user_scenario_put(self, parsed):
        try:
            from python_mappo import storage as _storage
            user = self._require_game_user()
            if not user:
                return
            qs = urllib.parse.parse_qs(parsed.query)
            scenario_id = (qs.get('id', [''])[0] or '').strip()
            if not scenario_id:
                return _send_json(self, {'ok': False, 'message': 'id query param required'}, 400)
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            updated = _storage.update_user_scenario(
                scenario_id=scenario_id,
                owner_id=str(user.get('id') or ''),
                payload=payload,
            )
            if not updated:
                return _send_json(self, {'ok': False, 'message': '시나리오를 찾을 수 없거나 권한이 없습니다.'}, 404)
            # Any update can change visibility, so bust unconditionally.
            _invalidate_public_scenarios_cache()
            return _send_json(self, {'ok': True, 'scenario': updated})
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_user_scenario_delete(self, parsed):
        try:
            from python_mappo import storage as _storage
            user = self._require_game_user()
            if not user:
                return
            qs = urllib.parse.parse_qs(parsed.query)
            scenario_id = (qs.get('id', [''])[0] or '').strip()
            if not scenario_id:
                return _send_json(self, {'ok': False, 'message': 'id query param required'}, 400)
            ok = _storage.delete_user_scenario(scenario_id=scenario_id,
                                               owner_id=str(user.get('id') or ''))
            if not ok:
                return _send_json(self, {'ok': False, 'message': '시나리오를 찾을 수 없거나 권한이 없습니다.'}, 404)
            _invalidate_public_scenarios_cache()
            return _send_json(self, {'ok': True})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_plays(self, parsed):
        try:
            from python_mappo.human_play import list_plays, load_play
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if path:
                doc = load_play(path)
                if doc is None:
                    return _send_json(self, {'ok': False, 'message': 'play not found'}, 404)
                if not self._require_doc_owner_or_admin(doc, 'play'):
                    return
                return _send_json(self, {'ok': True, 'play': doc})
            scenario_id = qs.get('scenario', [None])[0] or None
            tier = qs.get('tier', [None])[0] or None
            mine = (qs.get('mine', [''])[0] or '').strip().lower() in ('1', 'true', 'yes', 'on')
            user_id = None
            if mine:
                user = self._require_game_user()
                if not user:
                    return
                user_id = user['id']
            plays = list_plays(scenario_id=scenario_id, tier=tier, user_id=user_id)
            return _send_json(self, {'ok': True, 'plays': plays, 'count': len(plays)})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_play_delete(self, parsed):
        if not self._require_admin_for_destructive():
            return
        try:
            from python_mappo.human_play import delete_play
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if not path:
                return _send_json(self, {'ok': False, 'message': 'path query param required'}, 400)
            ok = delete_play(path)
            if not ok:
                return _send_json(self, {'ok': False, 'message': 'play not found or could not be deleted'}, 404)
            return _send_json(self, {'ok': True, 'path': path})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_preferences_get(self, parsed):
        try:
            from python_mappo.human_play import list_preferences, load_preference
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if path:
                doc = load_preference(path)
                if doc is None:
                    return _send_json(self, {'ok': False, 'message': 'preference not found'}, 404)
                if not self._require_doc_owner_or_admin(doc, 'preference'):
                    return
                return _send_json(self, {'ok': True, 'preference': doc})
            scenario_id = qs.get('scenario', [None])[0] or None
            tier = qs.get('tier', [None])[0] or None
            mine = (qs.get('mine', [''])[0] or '').strip().lower() in ('1', 'true', 'yes', 'on')
            user_id = None
            if mine:
                user = self._require_game_user()
                if not user:
                    return
                user_id = user['id']
            elif not self._require_admin_access():
                return
            prefs = list_preferences(scenario_id=scenario_id, tier=tier, user_id=user_id)
            return _send_json(self, {'ok': True, 'preferences': prefs, 'count': len(prefs)})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_preference_delete(self, parsed):
        if not self._require_admin_for_destructive():
            return
        try:
            from python_mappo.human_play import delete_preference
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if not path:
                return _send_json(self, {'ok': False, 'message': 'path query param required'}, 400)
            ok = delete_preference(path)
            if not ok:
                return _send_json(self, {'ok': False, 'message': 'preference not found or could not be deleted'}, 404)
            return _send_json(self, {'ok': True, 'path': path})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_artifact_get(self, parsed):
        if not self._require_admin_access():
            return
        try:
            from python_mappo.storage import load_irl_artifact
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if not path:
                return _send_json(self, {'ok': False, 'message': 'path query param required'}, 400)
            doc = load_irl_artifact(path)
            if doc is None:
                return _send_json(self, {'ok': False, 'message': 'irl artifact not found'}, 404)
            return _send_json(self, {'ok': True, 'artifact': doc, 'path': path})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_artifact_delete(self, parsed):
        if not self._require_admin_for_destructive():
            return
        try:
            from python_mappo.storage import delete_irl_artifact
            qs = urllib.parse.parse_qs(parsed.query)
            path = qs.get('path', [None])[0]
            if not path:
                return _send_json(self, {'ok': False, 'message': 'path query param required'}, 400)
            ok = delete_irl_artifact(path)
            if not ok:
                return _send_json(self, {'ok': False, 'message': 'artifact not found or could not be deleted'}, 404)
            return _send_json(self, {'ok': True, 'path': path})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_latest(self, parsed):
        if not self._require_admin_access():
            return
        try:
            from python_mappo.storage import latest_irl_artifact, IRL_KIND_PRIOR
            entry = latest_irl_artifact(IRL_KIND_PRIOR)
            if entry is None:
                return _send_json(self, {'ok': True, 'prior': None})
            return _send_json(self, {
                'ok': True,
                'prior': entry['doc'],
                'path': entry['summary']['path'],
            })
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_cross_validate(self, parsed):
        """Cross-validation report: rescore an auto_reward run under IRL
        weights and compare against DEFAULT_WEIGHTS. Read-only — no training,
        no auto_reward_opt invocation."""
        if not self._require_admin_access():
            return
        try:
            from python_mappo.cross_validate_irl import cross_validate, _load_irl_weights_from_doc
            from python_mappo.storage import load_irl_artifact, save_irl_artifact, IRL_KIND_CROSS_VALIDATE
            qs = urllib.parse.parse_qs(parsed.query)
            prior_rel = qs.get('prior', [None])[0]
            run_rel = qs.get('run', [None])[0]
            if not prior_rel or not run_rel:
                return _send_json(self, {'ok': False, 'message': 'prior= and run= query params required'}, 400)
            # Prior ref may be a Postgres key or a relative file path.
            if prior_rel.startswith('pg:'):
                prior_doc = load_irl_artifact(prior_rel)
                if prior_doc is None:
                    return _send_json(self, {'ok': False, 'message': f'prior not found: {prior_rel}'}, 404)
                prior_for_cv = prior_doc
            else:
                prior_path = (ROOT / prior_rel).resolve()
                allowed_prior_root = (ROOT / 'irl_priors').resolve()
                try:
                    prior_path.relative_to(allowed_prior_root)
                except ValueError:
                    return _send_json(self, {'ok': False, 'message': 'file priors must live under irl_priors/'}, 400)
                if not prior_path.exists():
                    return _send_json(self, {'ok': False, 'message': f'prior file not found: {prior_rel}'}, 404)
                prior_for_cv = prior_path
            run_path = (ROOT / run_rel).resolve()
            allowed_run_root = (ROOT / 'python_mappo' / 'auto_reward_runs').resolve()
            try:
                run_path.relative_to(allowed_run_root)
            except ValueError:
                return _send_json(self, {'ok': False, 'message': 'run dir must be under python_mappo/auto_reward_runs/'}, 400)
            if not run_path.exists():
                return _send_json(self, {'ok': False, 'message': f'auto_reward run dir not found: {run_rel}'}, 404)
            report = cross_validate(prior_for_cv, run_path)
            ref = save_irl_artifact(IRL_KIND_CROSS_VALIDATE, report,
                                     label=f"cross_validate:{prior_rel}_vs_{run_path.name}")
            return _send_json(self, {'ok': True, 'report': report, 'path': ref})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_auto_reward_runs(self, parsed):
        """List auto_reward_runs subdirs so the cross-validation panel can
        present a dropdown of available runs."""
        if not self._require_admin_access():
            return
        try:
            ar_root = ROOT / 'python_mappo' / 'auto_reward_runs'
            if not ar_root.exists():
                return _send_json(self, {'ok': True, 'runs': []})
            runs = []
            for d in sorted(ar_root.iterdir()):
                if not d.is_dir():
                    continue
                n_trials = len(list(d.glob('trial_*')))
                if n_trials == 0:
                    continue
                runs.append({
                    'path': str(d.relative_to(ROOT)),
                    'name': d.name,
                    'n_trials': n_trials,
                })
            return _send_json(self, {'ok': True, 'runs': runs})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_list(self, parsed):
        """List IRL prior artifacts (storage-routed: Postgres or file)."""
        if not self._require_admin_access():
            return
        try:
            from python_mappo.storage import list_irl_artifacts, IRL_KIND_PRIOR
            priors = list_irl_artifacts(kind=IRL_KIND_PRIOR)
            return _send_json(self, {'ok': True, 'priors': priors})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_ab_report(self, parsed):
        """Return either the latest ab_report or a freshly computed comparison
        between two auto_reward_runs subdirs (?baseline=...&with_prior=...)."""
        if not self._require_admin_access():
            return
        try:
            from python_mappo.compare_irl_runs import compare
            from python_mappo.storage import latest_irl_artifact, save_irl_artifact, IRL_KIND_AB_REPORT
            qs = urllib.parse.parse_qs(parsed.query)
            baseline_q = qs.get('baseline', [None])[0]
            with_prior_q = qs.get('with_prior', [None])[0]
            if baseline_q and with_prior_q:
                # Recompute on the fly. Paths are relative-to-ROOT for safety.
                base_path = (ROOT / baseline_q).resolve()
                wp_path = (ROOT / with_prior_q).resolve()
                ar_root = (ROOT / 'python_mappo' / 'auto_reward_runs').resolve()
                # Confine to auto_reward_runs subtree.
                try:
                    base_path.relative_to(ar_root)
                    wp_path.relative_to(ar_root)
                except ValueError:
                    return _send_json(self, {'ok': False, 'message': 'paths must be under python_mappo/auto_reward_runs/'}, 400)
                report = compare(base_path, wp_path)
                ref = save_irl_artifact(IRL_KIND_AB_REPORT, report,
                                         label=f"ab_report:{base_path.name}_vs_{wp_path.name}")
                return _send_json(self, {'ok': True, 'report': report, 'path': ref, 'on_the_fly': True})
            entry = latest_irl_artifact(IRL_KIND_AB_REPORT)
            if entry is None:
                return _send_json(self, {'ok': True, 'report': None})
            return _send_json(self, {'ok': True, 'report': entry['doc'], 'path': entry['summary']['path']})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_baseline_run(self):
        """Run an AI heuristic baseline on a fixed scenario so the user can
        compare against their just-submitted play. Phase 5 explicit-preference
        labeling."""
        try:
            from python_mappo.scenarios import get_scenario
            from python_mappo.env import CraneSchedulingEnv
            from python_mappo.scorer import score_schedule, DEFAULT_WEIGHTS
            payload = self._read_json_payload() or {}
            scenario_id = payload.get('scenario_id')
            policy = payload.get('policy') or 'nearest'
            if policy not in ('nearest', 'random', 'radiusPriority'):
                return _send_json(self, {'ok': False, 'message': f'unsupported policy: {policy}'}, 400)
            scen = get_scenario(scenario_id) if scenario_id else None
            if not scen:
                return _send_json(self, {'ok': False, 'message': f'unknown scenario: {scenario_id}'}, 404)
            cfg = dict(scen['config'])
            nL = len(scen['layout']['lifts'])
            cfg['num_cranes'] = len(scen['layout']['cranes'])
            cfg['num_lifts'] = nL
            cfg['candidate_k'] = max(int(cfg.get('candidate_k', nL)), nL)
            env = CraneSchedulingEnv(cfg)
            result = env.run_policy_layout(
                policy,
                scen['layout']['cranes'],
                scen['layout']['lifts'],
                restricted_zones=scen['layout'].get('restrictedZones') or [],
            )
            score = score_schedule(result, params={
                'fixed_duration': cfg.get('fixed_duration'),
                'setup_time': cfg.get('setup_time'),
                'teardown_time': cfg.get('teardown_time'),
                'num_cranes': cfg['num_cranes'],
                'num_lifts': cfg['num_lifts'],
            }, weights=dict(DEFAULT_WEIGHTS))
            return _send_json(self, {
                'ok': True,
                'policy': policy,
                'outcome': {
                    'events': result.get('events') or [],
                    'makespan': result.get('makespan'),
                    'done': result.get('done'),
                    'total': result.get('total'),
                    'softInter': result.get('softInter'),
                    'restrictedExecuted': result.get('restrictedExecuted'),
                    'cranes': result.get('cranes'),
                    'lifts': result.get('lifts'),
                },
                'score': score,
            })
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_preference_submit(self):
        try:
            from python_mappo.human_play import save_preference
            user = self._require_game_user()
            if not user:
                return
            payload = self._read_json_payload() or {}
            chosen = payload.get('chosen')
            scenario_id = payload.get('scenario_id')
            human_play_path = payload.get('human_play_path')
            ai_baseline = payload.get('ai_baseline') or {}
            tier = payload.get('tier') or 'general'
            nickname = user.get('display_name') or payload.get('nickname') or 'anon'
            role = payload.get('role') or user.get('role') or ''
            reason = payload.get('reason') or ''
            if chosen not in ('human', 'ai', 'tie'):
                return _send_json(self, {'ok': False, 'message': "chosen must be 'human', 'ai', or 'tie'"}, 400)
            if not scenario_id or not human_play_path or not ai_baseline:
                return _send_json(self, {'ok': False, 'message': 'scenario_id, human_play_path, ai_baseline required'}, 400)
            ref = save_preference(scenario_id, human_play_path, ai_baseline,
                                    chosen=chosen, reason=reason,
                                    nickname=nickname, tier=tier, role=role,
                                    user=user)
            return _send_json(self, {'ok': True, 'path': ref})
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_irl_run(self):
        if not self._require_admin_access():
            return
        try:
            from python_mappo.irl_from_plays import run_irl, PLAYS_DIR as IRL_PLAYS_DIR
            from python_mappo.human_play import PLAYS_DIR
            payload = self._read_json_payload() or {}
            tier = payload.get('tier') or None
            labeler = payload.get('labeler') or 'human_wins'
            bootstrap = int(payload.get('bootstrap') or 100)
            include_heuristic = payload.get('include_heuristic', True)
            heuristic_seeds = int(payload.get('heuristic_seeds') or 5)
            l2 = float(payload.get('l2') or 1.0)
            auto_reward_root = ROOT / 'python_mappo' / 'auto_reward_runs'
            result = run_irl(
                plays_dir=PLAYS_DIR,
                auto_reward_root=auto_reward_root if auto_reward_root.exists() else None,
                tier=tier,
                labeler=labeler,
                bootstrap=bootstrap,
                heuristic_seeds=heuristic_seeds,
                include_heuristic=bool(include_heuristic),
                l2=l2,
            )
            if not result.get('ok'):
                return _send_json(self, result, 400)
            # Persist via storage abstraction (Postgres when DATABASE_URL set, else file).
            from python_mappo.storage import save_irl_artifact, IRL_KIND_PRIOR
            ref = save_irl_artifact(IRL_KIND_PRIOR, result,
                                     label=f"prior:{labeler}:{tier or 'all'}")
            return _send_json(self, {
                'ok': True,
                'prior': result,
                'path': ref,
            })
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_leaderboard(self, parsed):
        try:
            from python_mappo.human_play import summary_by_scenario
            qs = urllib.parse.parse_qs(parsed.query)
            tier = qs.get('tier', [None])[0] or None
            mine = (qs.get('mine', [''])[0] or '').strip().lower() in ('1', 'true', 'yes', 'on')
            user_id = None
            if mine:
                user = self._require_game_user()
                if not user:
                    return
                user_id = user['id']
            entries = summary_by_scenario(tier=tier, user_id=user_id)
            return _send_json(self, {'ok': True, 'leaderboard': entries})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_start(self):
        try:
            from python_mappo.human_play import create_session
            user = self._require_game_user()
            if not user:
                return
            payload = self._read_json_payload()
            if payload is None:
                return _send_json(self, {'ok': False, 'message': 'invalid JSON'}, 400)
            scenario_id = payload.get('scenario_id') or payload.get('scenarioId')
            tier = payload.get('tier') or 'general'
            nickname = user.get('display_name') or payload.get('nickname') or 'anon'
            role = payload.get('role') or user.get('role') or ''
            if not scenario_id:
                return _send_json(self, {'ok': False, 'message': 'scenario_id required'}, 400)
            if tier not in ('general', 'expert'):
                return _send_json(self, {'ok': False, 'message': 'tier must be general or expert'}, 400)
            sess = create_session(scenario_id, tier, nickname, role, user=user)
            return _send_json(self, {'ok': True, 'state': sess.state(), 'scenario': sess.scenario})
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _resolve_session(self, payload):
        from python_mappo.human_play import get_session
        user = self._current_user()
        if not user:
            return None, ('로그인이 필요합니다.', 401)
        if payload is None:
            return None, ('invalid JSON', 400)
        sid = payload.get('session_id') or payload.get('sessionId')
        if not sid:
            return None, ('session_id required', 400)
        sess = get_session(sid)
        if not sess:
            return None, ('session not found (재시작이 필요할 수 있음)', 404)
        if getattr(sess, 'user_id', None) and str(sess.user_id) != str(user.get('id')):
            return None, ('다른 사용자의 세션입니다.', 403)
        return sess, None

    def _handle_game_session_step(self):
        try:
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            decisions = payload.get('decisions') or {}
            if not isinstance(decisions, dict):
                return _send_json(self, {'ok': False, 'message': 'decisions must be an object {crane_id: lift_id}'}, 400)
            state = sess.submit_step(decisions)
            return _send_json(self, {'ok': True, 'state': state})
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_undo(self):
        try:
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            return _send_json(self, {'ok': True, 'state': sess.undo()})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_restart(self):
        try:
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            return _send_json(self, {'ok': True, 'state': sess.restart()})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_state(self):
        try:
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            return _send_json(self, {'ok': True, 'state': sess.state()})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_submit(self):
        try:
            from python_mappo.human_play import drop_session
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            weights = payload.get('scorer_weights') if isinstance(payload.get('scorer_weights'), dict) else None
            doc, rel_path = sess.submit(scorer_weights=weights)
            drop_session(sess.session_id)
            return _send_json(self, {
                'ok': True,
                'path': rel_path,
                'meta': doc['meta'],
                'outcome': doc['outcome'],
                'scorer_snapshot': doc['scorer_snapshot'],
            })
        except ValueError as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 400)
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)

    def _handle_game_session_drop(self):
        try:
            from python_mappo.human_play import drop_session
            payload = self._read_json_payload()
            sess, err = self._resolve_session(payload)
            if err:
                return _send_json(self, {'ok': False, 'message': err[0]}, err[1])
            drop_session(sess.session_id)
            return _send_json(self, {'ok': True})
        except Exception as e:
            return _send_json(self, {'ok': False, 'message': str(e)}, 500)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8000'))
    host = os.environ.get('HOST', '127.0.0.1')
    print(f'Crane RL dashboard running at http://{host}:{port}')
    ThreadingHTTPServer((host, port), Handler).serve_forever()
