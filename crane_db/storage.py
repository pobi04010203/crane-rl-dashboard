"""Pluggable storage for plays and preferences.

When `DATABASE_URL` is set in the environment we write to Postgres (intended
for Render-style ephemeral-disk deployments backed by Supabase / Neon / any
free managed Postgres). When it is unset we keep the original file-based
layout under `human_plays/` and `human_preferences/`.

External callers use the module-level functions and never see psycopg or
pathlib directly. References returned by save_* / accepted by load_* are
opaque strings:

  • Postgres: ``pg:plays:<id>`` / ``pg:preferences:<id>``
  • File:     the path of the JSON file relative to repo root

list_* returns summary dicts (compatible with the original human_play.list_*
shape — keys include ``path`` for backward compat, even on Postgres rows).

Schema is auto-created on first use; safe to call repeatedly.
"""
from __future__ import annotations

import json
import hashlib
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
PLAYS_DIR = ROOT / "human_plays"
PREFERENCES_DIR = ROOT / "human_preferences"
SESSIONS_DIR = ROOT / "human_sessions"
IRL_DIR = ROOT / "irl_priors"
AUTH_DIR = ROOT / "auth_data"
AUTH_USERS_PATH = AUTH_DIR / "users.json"
AUTH_SESSIONS_PATH = AUTH_DIR / "sessions.json"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
AUTH_SESSION_DAYS = int(os.environ.get("CRANE_AUTH_SESSION_DAYS", "30") or 30)

PLAY_REF_PG_PREFIX = "pg:plays:"
PREF_REF_PG_PREFIX = "pg:preferences:"
IRL_REF_PG_PREFIX = "pg:irl:"

IRL_KIND_PRIOR = "prior"
IRL_KIND_CROSS_VALIDATE = "cross_validate"
IRL_KIND_AB_REPORT = "ab_report"
IRL_VALID_KINDS = (IRL_KIND_PRIOR, IRL_KIND_CROSS_VALIDATE, IRL_KIND_AB_REPORT)

# User-created scenarios (DB-only feature; falls back with a clear error when
# DATABASE_URL is unset because the whole point is cross-user sharing).
USER_SCEN_ID_PREFIX = "usr_"
USER_SCEN_SHARE_PREFIX = "shr_"
USER_SCEN_VISIBILITY_PUBLIC = "public"
USER_SCEN_VISIBILITY_PRIVATE = "private"
USER_SCEN_VALID_VISIBILITY = (USER_SCEN_VISIBILITY_PRIVATE, USER_SCEN_VISIBILITY_PUBLIC)
USER_SCEN_VALID_TIERS = ("tutorial", "standard", "expert", "custom")
USER_SCEN_PER_USER_LIMIT = 50
USER_SCEN_NAME_MAX = 80
USER_SCEN_DESC_MAX = 500
USER_SCEN_MAX_CRANES = 10
USER_SCEN_MAX_LIFTS = 100
USER_SCEN_MAX_RESTRICTED = 20

# File-mode artifact name → kind inference
_FILE_KIND_PREFIXES = {
    "irl_prior_": IRL_KIND_PRIOR,
    "cross_validate_": IRL_KIND_CROSS_VALIDATE,
    "ab_report_": IRL_KIND_AB_REPORT,
}

_pg_conn = None
_pg_lock = threading.Lock()
_auth_file_lock = threading.Lock()
_NICK_RE = re.compile(r"[^A-Za-z0-9가-힣_-]")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PBKDF2_ITERATIONS = 260_000

# Role categories — frontend sends a composed string like
#   '일반인' | '대학생·3학년' | '대학생·석사' | '전문가·10년차'
# We persist both the raw string (for display) and structured columns for
# direct SQL aggregation. Anything that doesn't match the documented format
# (e.g. legacy free-text 'ex) 양중계획 8년차') is stored as role_kind='other'
# with grade/years NULL, so old rows still group cleanly.
ROLE_KIND_GENERAL = "general"
ROLE_KIND_STUDENT = "student"
ROLE_KIND_EXPERT  = "expert"
ROLE_KIND_OTHER   = "other"
_ROLE_EXPERT_YEARS_RE = re.compile(r"전문가·(\d{1,3})년차")
_ROLE_STUDENT_GRADE_RE = re.compile(r"대학생·(.+)$")


def _parse_role(role):
    """Return (kind, grade, years) parsed from the composed role string.
    None inputs / empty strings → (None, None, None) so the columns stay
    NULL rather than carrying a misleading 'other' classification."""
    text = str(role or "").strip()
    if not text:
        return (None, None, None)
    if text == "일반인":
        return (ROLE_KIND_GENERAL, None, None)
    m = _ROLE_STUDENT_GRADE_RE.match(text)
    if m:
        grade = m.group(1).strip()[:32] or None
        return (ROLE_KIND_STUDENT, grade, None)
    m = _ROLE_EXPERT_YEARS_RE.match(text)
    if m:
        try:
            years = max(0, min(60, int(m.group(1))))
        except ValueError:
            years = None
        return (ROLE_KIND_EXPERT, None, years)
    return (ROLE_KIND_OTHER, None, None)


def storage_kind() -> str:
    """'postgres' if a database URL is configured, else 'file'."""
    return "postgres" if DATABASE_URL else "file"


def _safe_segment(value: str, fallback: str = "unknown") -> str:
    """Filesystem-safe folder/name segment."""
    if not value:
        return fallback
    cleaned = _NICK_RE.sub("", str(value))
    return cleaned[:48] or fallback


# ----------------------------------------------------------------------
# Postgres connection

def _get_pg_conn():
    """Lazy psycopg connection with stale-socket detection. Returns None when
    no DATABASE_URL is set (caller falls back to file storage).

    Why the health probe: Supabase's transaction pooler silently closes idle
    connections after a few minutes. psycopg keeps the cached connection
    object marked as not-closed, so the next query hangs trying to write to
    a dead socket (we hit a 30 s+ outage today exactly like this). The
    "SELECT 1" probe is bounded by ``statement_timeout`` baked into the
    connect string, so a dead connection fails in < 5 s instead of hanging.
    """
    global _pg_conn
    if not DATABASE_URL:
        return None
    try:
        import psycopg  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "DATABASE_URL is set but psycopg is not installed. "
            "Add psycopg[binary] to requirements.txt and redeploy."
        ) from e
    with _pg_lock:
        if _pg_conn is not None and not getattr(_pg_conn, "closed", False):
            try:
                with _pg_conn.cursor() as cur:
                    cur.execute("SELECT 1")
                return _pg_conn
            except Exception:
                # Stale / dead connection — drop it and reconnect below.
                try:
                    _pg_conn.close()
                except Exception:
                    pass
                _pg_conn = None
        # Bounded handshake + server-side statement timeout so we fail fast
        # instead of hanging the request thread on a flaky pooler.
        # prepare_threshold=None disables psycopg's prepared-statement cache
        # because Supabase's transaction pooler (:6543) rotates the underlying
        # connection between operations — a prepared statement created on
        # connection A vanishes when the next query lands on connection B,
        # surfacing as `prepared statement "_pg3_0" already exists` errors
        # after the threshold-th execution.
        _pg_conn = psycopg.connect(
            DATABASE_URL,
            autocommit=True,
            connect_timeout=10,
            prepare_threshold=None,
            options="-c statement_timeout=15000",
        )
        _init_pg_schema(_pg_conn)
        return _pg_conn


def _init_pg_schema(conn):
    """Create tables + indexes if missing. Idempotent."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS user_accounts (
                id             UUID PRIMARY KEY,
                email          TEXT NOT NULL UNIQUE,
                display_name   TEXT NOT NULL,
                role           TEXT,
                password_hash  TEXT NOT NULL,
                created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
                last_login_at  TIMESTAMPTZ
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_user_accounts_email_lower
                ON user_accounts (lower(email));

            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash  TEXT PRIMARY KEY,
                user_id     UUID NOT NULL REFERENCES user_accounts(id) ON DELETE CASCADE,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                expires_at  TIMESTAMPTZ NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires ON auth_sessions(expires_at);

            CREATE TABLE IF NOT EXISTS plays (
                id           BIGSERIAL PRIMARY KEY,
                user_id      UUID,
                scenario_id  TEXT NOT NULL,
                tier         TEXT NOT NULL,
                nickname     TEXT NOT NULL,
                role         TEXT,
                submitted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                doc          JSONB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_plays_scen_tier ON plays(scenario_id, tier);
            CREATE INDEX IF NOT EXISTS idx_plays_submitted ON plays(submitted_at DESC);

            CREATE TABLE IF NOT EXISTS preferences (
                id           BIGSERIAL PRIMARY KEY,
                user_id      UUID,
                scenario_id  TEXT NOT NULL,
                tier         TEXT NOT NULL,
                nickname     TEXT,
                chosen       TEXT NOT NULL,
                created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
                doc          JSONB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_prefs_scen_tier ON preferences(scenario_id, tier);

            CREATE TABLE IF NOT EXISTS irl_artifacts (
                id          BIGSERIAL PRIMARY KEY,
                kind        TEXT NOT NULL,
                label       TEXT,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                doc         JSONB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_irl_kind_created ON irl_artifacts(kind, created_at DESC);

            -- User-created (shareable) scenarios. owner_id is TEXT (not FK)
            -- because Supabase Auth users live in auth.users, not user_accounts.
            CREATE TABLE IF NOT EXISTS user_scenarios (
                id            TEXT PRIMARY KEY,
                owner_id      TEXT NOT NULL,
                name          TEXT NOT NULL,
                description   TEXT NOT NULL DEFAULT '',
                tier          TEXT NOT NULL DEFAULT 'custom',
                difficulty    SMALLINT NOT NULL DEFAULT 3,
                visibility    TEXT NOT NULL DEFAULT 'private',
                share_code    TEXT NOT NULL UNIQUE,
                layout        JSONB NOT NULL,
                config        JSONB NOT NULL,
                owner_display_name TEXT NOT NULL DEFAULT '',
                created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS idx_user_scenarios_owner      ON user_scenarios(owner_id);
            CREATE INDEX IF NOT EXISTS idx_user_scenarios_visibility ON user_scenarios(visibility);
            CREATE INDEX IF NOT EXISTS idx_user_scenarios_updated    ON user_scenarios(updated_at DESC);

            ALTER TABLE plays ADD COLUMN IF NOT EXISTS user_id UUID;
            ALTER TABLE preferences ADD COLUMN IF NOT EXISTS user_id UUID;
            CREATE INDEX IF NOT EXISTS idx_plays_user ON plays(user_id);
            CREATE INDEX IF NOT EXISTS idx_prefs_user ON preferences(user_id);

            -- Structured role columns (parsed from the role text). Added via
            -- IF NOT EXISTS so re-running on an existing DB is safe.
            ALTER TABLE user_accounts ADD COLUMN IF NOT EXISTS role_kind  TEXT;
            ALTER TABLE user_accounts ADD COLUMN IF NOT EXISTS role_grade TEXT;
            ALTER TABLE user_accounts ADD COLUMN IF NOT EXISTS role_years SMALLINT;
            ALTER TABLE plays          ADD COLUMN IF NOT EXISTS role_kind  TEXT;
            ALTER TABLE plays          ADD COLUMN IF NOT EXISTS role_grade TEXT;
            ALTER TABLE plays          ADD COLUMN IF NOT EXISTS role_years SMALLINT;
            ALTER TABLE preferences    ADD COLUMN IF NOT EXISTS role_kind  TEXT;
            ALTER TABLE preferences    ADD COLUMN IF NOT EXISTS role_grade TEXT;
            ALTER TABLE preferences    ADD COLUMN IF NOT EXISTS role_years SMALLINT;
            CREATE INDEX IF NOT EXISTS idx_user_role_kind  ON user_accounts(role_kind);
            CREATE INDEX IF NOT EXISTS idx_plays_role_kind ON plays(role_kind);
            CREATE INDEX IF NOT EXISTS idx_prefs_role_kind ON preferences(role_kind);

            -- Per-user profile holding what used to live in browser localStorage:
            -- nickname (leaderboard identity), tutorial-seen / admin-toggle flags,
            -- and the user's crane-type definitions + reward coefficients.
            -- user_id is UUID without FK: local-auth users live in user_accounts
            -- while Supabase Auth users live in auth.users — same pattern as plays.
            CREATE TABLE IF NOT EXISTS user_profile (
                user_id     UUID PRIMARY KEY,
                nickname    TEXT,
                flags       JSONB NOT NULL DEFAULT '{}'::jsonb,
                crane_types JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            );

            -- Trained model metadata. The .pt binary stays on disk for now
            -- (until/unless we move it to Supabase Storage); this table holds
            -- everything else that used to live as scattered sidecar JSON
            -- (.label.json + config.yaml + pytorch_mappo_validation_result.json
            -- + trial_summary.json), so user labels and validation metrics
            -- survive an ephemeral-disk redeploy. rel_path is the natural key
            -- the rest of the API already uses ("rl_trainer/dashboard_runs/...").
            CREATE TABLE IF NOT EXISTS models (
                rel_path    TEXT PRIMARY KEY,
                owner_id    UUID,
                kind        TEXT,            -- 'single' | 'curriculum' | 'auto_reward'
                name        TEXT,            -- user-supplied label
                memo        TEXT,            -- user-supplied memo
                size_bytes  BIGINT,
                file_mtime  TIMESTAMPTZ,     -- last known disk mtime, NULL once wiped
                hparams     JSONB NOT NULL DEFAULT '{}'::jsonb,
                metrics     JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS idx_models_owner   ON models(owner_id);
            CREATE INDEX IF NOT EXISTS idx_models_updated ON models(updated_at DESC);

            -- One row per auto-reward study (Optuna run). Individual trial
            -- folders are NOT mirrored — only the study-level inputs and the
            -- winning best_reward, since that's the research artifact worth
            -- accumulating long-term.
            CREATE TABLE IF NOT EXISTS auto_reward_runs (
                job_id        TEXT PRIMARY KEY,
                owner_id      UUID,
                status        TEXT NOT NULL DEFAULT 'running',  -- running | done | failed | stopped
                n_trials      INTEGER,
                episodes      INTEGER,
                best_score    DOUBLE PRECISION,
                best_trial    INTEGER,
                best_reward   JSONB,
                irl_prior_ref TEXT,
                layout        JSONB,
                search_space  JSONB,
                score_weights JSONB,
                started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
                finished_at   TIMESTAMPTZ
            );
            CREATE INDEX IF NOT EXISTS idx_arr_owner   ON auto_reward_runs(owner_id);
            CREATE INDEX IF NOT EXISTS idx_arr_started ON auto_reward_runs(started_at DESC);

            -- In-flight human play sessions. Persisted so Render redeploys
            -- (ephemeral filesystem + restart) don't wipe a user mid-puzzle.
            -- The env is NOT serialized: replay user_steps on hydration since
            -- scenarios are tiny (<=20 lifts). submitted=true rows are deleted
            -- by submit() once the row moves to the plays table.
            CREATE TABLE IF NOT EXISTS game_sessions (
                session_id     TEXT PRIMARY KEY,
                user_id        UUID,
                scenario_id    TEXT NOT NULL,
                tier           TEXT NOT NULL,
                nickname       TEXT,
                role           TEXT,
                started_at     TIMESTAMPTZ NOT NULL,
                last_active_at TIMESTAMPTZ NOT NULL,
                doc            JSONB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_game_sessions_user   ON game_sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_game_sessions_active ON game_sessions(last_active_at DESC);
            """
        )
        _backfill_structured_roles(conn)


def _backfill_structured_roles(conn):
    """Populate role_kind/role_grade/role_years on rows that pre-date the
    structured columns. Only touches rows where role_kind IS NULL — safe to
    re-run, becomes a no-op once everything is backfilled."""
    with conn.cursor() as cur:
        # user_accounts has a TEXT 'role' column we can read directly.
        cur.execute("SELECT id, role FROM user_accounts WHERE role_kind IS NULL")
        for uid, role in cur.fetchall():
            kind, grade, years = _parse_role(role)
            cur.execute(
                "UPDATE user_accounts SET role_kind=%s, role_grade=%s, role_years=%s WHERE id=%s",
                (kind, grade, years, uid),
            )
        # plays / preferences keep role inside doc->'meta'->>'role'.
        for table in ("plays", "preferences"):
            cur.execute(
                f"SELECT id, doc->'meta'->>'role' FROM {table} WHERE role_kind IS NULL"
            )
            for row_id, role in cur.fetchall():
                kind, grade, years = _parse_role(role)
                cur.execute(
                    f"UPDATE {table} SET role_kind=%s, role_grade=%s, role_years=%s WHERE id=%s",
                    (kind, grade, years, row_id),
                )


# ----------------------------------------------------------------------
# Auth users + sessions

def _normalize_email(email: str) -> str:
    email = str(email or "").strip().lower()
    if not _EMAIL_RE.match(email):
        raise ValueError("올바른 이메일 주소를 입력하세요. 예: user@example.com")
    return email


def _display_name(raw: str, fallback: str = "user") -> str:
    cleaned = _safe_segment(str(raw or "").strip(), fallback=fallback)
    return cleaned[:24] or fallback


def _hash_password(password: str) -> str:
    if len(str(password or "")) < 6:
        raise ValueError("password must be at least 6 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        alg, iter_s, salt_hex, digest_hex = str(encoded or "").split("$", 3)
        if alg != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            str(password or "").encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iter_s),
        )
        return secrets.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def _public_user(row_or_doc: Any) -> Dict:
    if isinstance(row_or_doc, dict):
        created = row_or_doc.get("created_at")
        role = row_or_doc.get("role") or ""
        # Prefer pre-parsed structured fields when present (DB row uses
        # _public_user via the tuple branch; file-fallback dicts go here).
        kind  = row_or_doc.get("role_kind")
        grade = row_or_doc.get("role_grade")
        years = row_or_doc.get("role_years")
        if kind is None and grade is None and years is None:
            kind, grade, years = _parse_role(role)
        return {
            "id": str(row_or_doc.get("id") or ""),
            "email": row_or_doc.get("email") or "",
            "display_name": row_or_doc.get("display_name") or "user",
            "role": role,
            "role_kind": kind,
            "role_grade": grade,
            "role_years": years,
            "created_at": created.isoformat() if isinstance(created, datetime) else created,
        }
    # Tuple form — produced by SELECT id, email, display_name, role, created_at[, role_kind, role_grade, role_years]
    if len(row_or_doc) >= 8:
        uid, email, display_name, role, created_at, kind, grade, years = row_or_doc[:8]
    else:
        uid, email, display_name, role, created_at = row_or_doc
        kind, grade, years = _parse_role(role)
    return {
        "id": str(uid),
        "email": email,
        "display_name": display_name,
        "role": role or "",
        "role_kind": kind,
        "role_grade": grade,
        "role_years": years,
        "created_at": created_at.isoformat() if isinstance(created_at, datetime) else created_at,
    }


def _read_auth_file(path: Path, fallback: Any) -> Any:
    try:
        if not path.exists():
            return fallback
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return fallback


def _write_auth_file(path: Path, data: Any):
    AUTH_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _token_hash(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()


def create_user(email: str, password: str, display_name: str = "", role: str = "") -> Dict:
    email_n = _normalize_email(email)
    name = _display_name(display_name, fallback=email_n.split("@", 1)[0])
    role_s = str(role or "")[:80]
    role_kind, role_grade, role_years = _parse_role(role_s)
    password_hash = _hash_password(password)
    user_id = str(uuid.uuid4())
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM user_accounts WHERE lower(email) = lower(%s)", (email_n,))
            if cur.fetchone():
                raise ValueError("이미 가입된 이메일입니다")
            cur.execute(
                "INSERT INTO user_accounts (id, email, display_name, role, password_hash, role_kind, role_grade, role_years) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING id, email, display_name, role, created_at, role_kind, role_grade, role_years",
                (user_id, email_n, name, role_s, password_hash, role_kind, role_grade, role_years),
            )
            return _public_user(cur.fetchone())
    with _auth_file_lock:
        users = _read_auth_file(AUTH_USERS_PATH, [])
        if any(str(u.get("email", "")).lower() == email_n for u in users):
            raise ValueError("이미 가입된 이메일입니다")
        doc = {
            "id": user_id,
            "email": email_n,
            "display_name": name,
            "role": role_s,
            "role_kind": role_kind,
            "role_grade": role_grade,
            "role_years": role_years,
            "password_hash": password_hash,
            "created_at": datetime.utcnow().isoformat(),
            "last_login_at": None,
        }
        users.append(doc)
        _write_auth_file(AUTH_USERS_PATH, users)
        return _public_user(doc)


def authenticate_user(email: str, password: str) -> Optional[Dict]:
    email_n = _normalize_email(email)
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, display_name, role, created_at, role_kind, role_grade, role_years, password_hash "
                "FROM user_accounts WHERE lower(email) = lower(%s)",
                (email_n,),
            )
            row = cur.fetchone()
            if not row or not _verify_password(password, row[8]):
                return None
            cur.execute("UPDATE user_accounts SET last_login_at = now() WHERE id = %s", (row[0],))
            return _public_user(row[:8])
    with _auth_file_lock:
        users = _read_auth_file(AUTH_USERS_PATH, [])
        for u in users:
            if str(u.get("email", "")).lower() == email_n and _verify_password(password, u.get("password_hash", "")):
                u["last_login_at"] = datetime.utcnow().isoformat()
                _write_auth_file(AUTH_USERS_PATH, users)
                return _public_user(u)
    return None


def create_auth_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    token_h = _token_hash(token)
    expires_at = datetime.utcnow() + timedelta(days=max(1, AUTH_SESSION_DAYS))
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM auth_sessions WHERE expires_at < now()")
            cur.execute(
                "INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (%s, %s, %s)",
                (token_h, user_id, expires_at),
            )
        return token
    with _auth_file_lock:
        sessions = _read_auth_file(AUTH_SESSIONS_PATH, {})
        now = time.time()
        sessions = {k: v for k, v in sessions.items() if float(v.get("expires_at", 0) or 0) > now}
        sessions[token_h] = {"user_id": user_id, "created_at": now, "expires_at": expires_at.timestamp()}
        _write_auth_file(AUTH_SESSIONS_PATH, sessions)
    return token


def load_auth_session(token: str) -> Optional[Dict]:
    if not token:
        return None
    token_h = _token_hash(token)
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT u.id, u.email, u.display_name, u.role, u.created_at, "
                "u.role_kind, u.role_grade, u.role_years "
                "FROM auth_sessions s JOIN user_accounts u ON u.id = s.user_id "
                "WHERE s.token_hash = %s AND s.expires_at > now()",
                (token_h,),
            )
            row = cur.fetchone()
            return _public_user(row) if row else None
    with _auth_file_lock:
        sessions = _read_auth_file(AUTH_SESSIONS_PATH, {})
        sess = sessions.get(token_h)
        if not sess or float(sess.get("expires_at", 0) or 0) <= time.time():
            return None
        users = _read_auth_file(AUTH_USERS_PATH, [])
        for u in users:
            if str(u.get("id")) == str(sess.get("user_id")):
                return _public_user(u)
    return None


def delete_auth_session(token: str) -> bool:
    if not token:
        return False
    token_h = _token_hash(token)
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (token_h,))
            return cur.rowcount > 0
    with _auth_file_lock:
        sessions = _read_auth_file(AUTH_SESSIONS_PATH, {})
        existed = token_h in sessions
        if existed:
            sessions.pop(token_h, None)
            _write_auth_file(AUTH_SESSIONS_PATH, sessions)
        return existed


# ----------------------------------------------------------------------
# User profile (formerly browser localStorage: nickname, flags, crane types)

_PROFILE_ALLOWED_FIELDS = ("nickname", "flags", "crane_types")


def _empty_profile() -> Dict:
    return {"nickname": None, "flags": {}, "crane_types": []}


def _normalize_profile_patch(patch: Dict) -> Dict:
    """Keep only known fields and coerce JSON-shaped ones to the right types,
    so callers can't accidentally widen the schema by POSTing extra keys."""
    out: Dict[str, Any] = {}
    if not isinstance(patch, dict):
        return out
    if "nickname" in patch:
        nick = patch.get("nickname")
        out["nickname"] = None if nick in (None, "") else str(nick)[:64]
    if "flags" in patch:
        flags = patch.get("flags")
        out["flags"] = flags if isinstance(flags, dict) else {}
    if "crane_types" in patch:
        ct = patch.get("crane_types")
        out["crane_types"] = ct if isinstance(ct, list) else []
    return out


def get_user_profile(user_id: str) -> Dict:
    """Return the stored profile or empty defaults. Never raises on missing row."""
    if not user_id:
        return _empty_profile()
    conn = _get_pg_conn()
    if conn is None:
        # File-mode dev: no server-side profile, client keeps using localStorage.
        return _empty_profile()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT nickname, flags, crane_types FROM user_profile WHERE user_id = %s",
            (str(user_id),),
        )
        row = cur.fetchone()
    if not row:
        return _empty_profile()
    nickname, flags, crane_types = row
    return {
        "nickname": nickname,
        "flags": flags if isinstance(flags, dict) else {},
        "crane_types": crane_types if isinstance(crane_types, list) else [],
    }


def upsert_user_profile(user_id: str, patch: Dict) -> Dict:
    """Patch the named fields on the profile row, inserting if needed.
    Unknown keys in `patch` are silently dropped. Returns the post-write row."""
    if not user_id:
        raise ValueError("user_id is required")
    fields = _normalize_profile_patch(patch)
    conn = _get_pg_conn()
    if conn is None:
        return _empty_profile()
    if not fields:
        return get_user_profile(user_id)
    cols = list(fields.keys())
    # Build INSERT ... ON CONFLICT (user_id) DO UPDATE SET col = EXCLUDED.col, ...
    # `flags` is shallow-merged (jsonb || jsonb) instead of replaced so that
    # PUT {flags:{tutorial_done:true}} doesn't wipe other future flag keys.
    # `crane_types` is a list — wholesale replace is the correct semantics.
    placeholders = []
    values: List[Any] = [str(user_id)]
    for col in cols:
        val = fields[col]
        if col in ("flags", "crane_types"):
            placeholders.append("%s::jsonb")
            values.append(json.dumps(val, ensure_ascii=False))
        else:
            placeholders.append("%s")
            values.append(val)
    col_list = ", ".join(cols)
    ph_list = ", ".join(placeholders)
    set_parts = []
    for c in cols:
        if c == "flags":
            set_parts.append("flags = COALESCE(user_profile.flags, '{}'::jsonb) || EXCLUDED.flags")
        else:
            set_parts.append(f"{c} = EXCLUDED.{c}")
    set_list = ", ".join(set_parts)
    sql = (
        f"INSERT INTO user_profile (user_id, {col_list}, updated_at) "
        f"VALUES (%s, {ph_list}, now()) "
        f"ON CONFLICT (user_id) DO UPDATE SET {set_list}, updated_at = now()"
    )
    with conn.cursor() as cur:
        cur.execute(sql, values)
    return get_user_profile(user_id)


def merge_user_profile_once(user_id: str, payload: Dict) -> Dict:
    """First-login migration of legacy localStorage values into user_profile.

    Idempotent and conservative: only fills fields that are currently empty
    on the server, so re-running the push from another browser (or after the
    user has already edited their profile server-side) never clobbers the
    canonical row. Empty-vs-set check:
      • nickname: NULL or empty string → fill
      • flags: missing keys are added, existing keys preserved
      • crane_types: empty list → replace; non-empty → keep server copy
    """
    if not user_id:
        raise ValueError("user_id is required")
    incoming = _normalize_profile_patch(payload)
    if not incoming:
        return get_user_profile(user_id)
    current = get_user_profile(user_id)
    merged: Dict[str, Any] = {}
    if "nickname" in incoming and not current.get("nickname"):
        merged["nickname"] = incoming["nickname"]
    if "flags" in incoming:
        cur_flags = dict(current.get("flags") or {})
        for k, v in (incoming["flags"] or {}).items():
            cur_flags.setdefault(k, v)
        merged["flags"] = cur_flags
    if "crane_types" in incoming and not (current.get("crane_types") or []):
        merged["crane_types"] = incoming["crane_types"]
    if not merged:
        return current
    return upsert_user_profile(user_id, merged)


# ----------------------------------------------------------------------
# Models metadata (formerly scattered .label.json / config.yaml sidecars)

_MODEL_PATCH_TEXT_FIELDS = ("kind", "name", "memo")
_MODEL_PATCH_INT_FIELDS = ("size_bytes",)
_MODEL_PATCH_TS_FIELDS = ("file_mtime",)
_MODEL_PATCH_JSON_FIELDS = ("hparams", "metrics")
_MODEL_PATCH_UUID_FIELDS = ("owner_id",)


def _normalize_model_patch(patch: Dict) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(patch, dict):
        return out
    for k in _MODEL_PATCH_TEXT_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = None if v in (None, "") else str(v)
    for k in _MODEL_PATCH_INT_FIELDS:
        if k in patch:
            v = patch.get(k)
            try:
                out[k] = None if v in (None, "") else int(v)
            except (TypeError, ValueError):
                out[k] = None
    for k in _MODEL_PATCH_TS_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = v  # caller passes datetime/None
    for k in _MODEL_PATCH_JSON_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = v if isinstance(v, dict) else {}
    for k in _MODEL_PATCH_UUID_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = None if v in (None, "") else str(v)
    return out


def upsert_model(rel_path: str, patch: Dict) -> Optional[Dict]:
    """Insert or update a models row keyed by rel_path. Unknown keys are
    silently dropped. Returns the post-write row or None when DB is unset.
    Designed to be called both from the label endpoint (partial patch) and
    from the training-completion hook (full metadata)."""
    if not rel_path:
        raise ValueError("rel_path is required")
    conn = _get_pg_conn()
    if conn is None:
        return None
    fields = _normalize_model_patch(patch)
    cols = list(fields.keys())
    if not cols:
        return get_model(rel_path)
    placeholders: List[str] = []
    values: List[Any] = [rel_path]
    for col in cols:
        val = fields[col]
        if col in _MODEL_PATCH_JSON_FIELDS:
            placeholders.append("%s::jsonb")
            values.append(json.dumps(val, ensure_ascii=False))
        else:
            placeholders.append("%s")
            values.append(val)
    col_list = ", ".join(cols)
    ph_list = ", ".join(placeholders)
    set_list = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols)
    sql = (
        f"INSERT INTO models (rel_path, {col_list}, updated_at) "
        f"VALUES (%s, {ph_list}, now()) "
        f"ON CONFLICT (rel_path) DO UPDATE SET {set_list}, updated_at = now()"
    )
    with conn.cursor() as cur:
        cur.execute(sql, values)
    return get_model(rel_path)


def _model_row_to_dict(row) -> Dict:
    (
        rel_path, owner_id, kind, name, memo, size_bytes, file_mtime,
        hparams, metrics, created_at, updated_at,
    ) = row
    return {
        "rel_path": rel_path,
        "owner_id": str(owner_id) if owner_id else None,
        "kind": kind,
        "name": name,
        "memo": memo,
        "size_bytes": size_bytes,
        "file_mtime": file_mtime.isoformat() if isinstance(file_mtime, datetime) else file_mtime,
        "hparams": hparams if isinstance(hparams, dict) else {},
        "metrics": metrics if isinstance(metrics, dict) else {},
        "created_at": created_at.isoformat() if isinstance(created_at, datetime) else created_at,
        "updated_at": updated_at.isoformat() if isinstance(updated_at, datetime) else updated_at,
    }


_MODEL_SELECT_COLS = (
    "rel_path, owner_id, kind, name, memo, size_bytes, file_mtime, "
    "hparams, metrics, created_at, updated_at"
)


def get_model(rel_path: str) -> Optional[Dict]:
    if not rel_path:
        return None
    conn = _get_pg_conn()
    if conn is None:
        return None
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {_MODEL_SELECT_COLS} FROM models WHERE rel_path = %s",
            (rel_path,),
        )
        row = cur.fetchone()
    return _model_row_to_dict(row) if row else None


def list_models_db(owner_id: Optional[str] = None) -> List[Dict]:
    """Return all model rows newest-first. owner_id filter is opt-in — the
    dashboard's model manager currently shows everyone's models, so the
    caller decides."""
    conn = _get_pg_conn()
    if conn is None:
        return []
    with conn.cursor() as cur:
        if owner_id:
            cur.execute(
                f"SELECT {_MODEL_SELECT_COLS} FROM models WHERE owner_id = %s "
                f"ORDER BY updated_at DESC",
                (str(owner_id),),
            )
        else:
            cur.execute(
                f"SELECT {_MODEL_SELECT_COLS} FROM models ORDER BY updated_at DESC"
            )
        rows = cur.fetchall()
    return [_model_row_to_dict(r) for r in rows]


def delete_model_db(rel_path: str) -> bool:
    """Drop the metadata row. Returns True if a row existed."""
    if not rel_path:
        return False
    conn = _get_pg_conn()
    if conn is None:
        return False
    with conn.cursor() as cur:
        cur.execute("DELETE FROM models WHERE rel_path = %s", (rel_path,))
        return cur.rowcount > 0


# ----------------------------------------------------------------------
# Auto-reward study runs

_ARR_TEXT_FIELDS = ("status", "irl_prior_ref")
_ARR_INT_FIELDS = ("n_trials", "episodes", "best_trial")
_ARR_FLOAT_FIELDS = ("best_score",)
_ARR_JSON_FIELDS = ("best_reward", "layout", "search_space", "score_weights")
_ARR_UUID_FIELDS = ("owner_id",)
_ARR_TS_FIELDS = ("finished_at",)


def _normalize_arr_patch(patch: Dict) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(patch, dict):
        return out
    for k in _ARR_TEXT_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = None if v in (None, "") else str(v)
    for k in _ARR_INT_FIELDS:
        if k in patch:
            v = patch.get(k)
            try:
                out[k] = None if v in (None, "") else int(v)
            except (TypeError, ValueError):
                out[k] = None
    for k in _ARR_FLOAT_FIELDS:
        if k in patch:
            v = patch.get(k)
            try:
                out[k] = None if v in (None, "") else float(v)
            except (TypeError, ValueError):
                out[k] = None
    for k in _ARR_JSON_FIELDS:
        if k in patch:
            v = patch.get(k)
            # Allow null (no result yet) vs dict/list (write the JSON).
            out[k] = v if isinstance(v, (dict, list)) else None
    for k in _ARR_UUID_FIELDS:
        if k in patch:
            v = patch.get(k)
            out[k] = None if v in (None, "") else str(v)
    for k in _ARR_TS_FIELDS:
        if k in patch:
            out[k] = patch.get(k)  # caller passes datetime/None
    return out


def upsert_auto_reward_run(job_id: str, patch: Dict) -> Optional[Dict]:
    """Insert or update a study row keyed by job_id. Called once at /start
    (with the inputs) and again from the reader thread at completion (with
    best_reward / status / finished_at)."""
    if not job_id:
        raise ValueError("job_id is required")
    conn = _get_pg_conn()
    if conn is None:
        return None
    fields = _normalize_arr_patch(patch)
    cols = list(fields.keys())
    if not cols:
        return get_auto_reward_run(job_id)
    placeholders: List[str] = []
    values: List[Any] = [job_id]
    for col in cols:
        val = fields[col]
        if col in _ARR_JSON_FIELDS:
            placeholders.append("%s::jsonb")
            values.append(json.dumps(val, ensure_ascii=False) if val is not None else None)
        else:
            placeholders.append("%s")
            values.append(val)
    col_list = ", ".join(cols)
    ph_list = ", ".join(placeholders)
    set_list = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols)
    sql = (
        f"INSERT INTO auto_reward_runs (job_id, {col_list}) "
        f"VALUES (%s, {ph_list}) "
        f"ON CONFLICT (job_id) DO UPDATE SET {set_list}"
    )
    with conn.cursor() as cur:
        cur.execute(sql, values)
    return get_auto_reward_run(job_id)


_ARR_SELECT_COLS = (
    "job_id, owner_id, status, n_trials, episodes, best_score, best_trial, "
    "best_reward, irl_prior_ref, layout, search_space, score_weights, "
    "started_at, finished_at"
)


def _arr_row_to_dict(row) -> Dict:
    (
        job_id, owner_id, status, n_trials, episodes, best_score, best_trial,
        best_reward, irl_prior_ref, layout, search_space, score_weights,
        started_at, finished_at,
    ) = row
    return {
        "job_id": job_id,
        "owner_id": str(owner_id) if owner_id else None,
        "status": status,
        "n_trials": n_trials,
        "episodes": episodes,
        "best_score": best_score,
        "best_trial": best_trial,
        "best_reward": best_reward,
        "irl_prior_ref": irl_prior_ref,
        "layout": layout,
        "search_space": search_space,
        "score_weights": score_weights,
        "started_at": started_at.isoformat() if isinstance(started_at, datetime) else started_at,
        "finished_at": finished_at.isoformat() if isinstance(finished_at, datetime) else finished_at,
    }


def get_auto_reward_run(job_id: str) -> Optional[Dict]:
    if not job_id:
        return None
    conn = _get_pg_conn()
    if conn is None:
        return None
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {_ARR_SELECT_COLS} FROM auto_reward_runs WHERE job_id = %s",
            (job_id,),
        )
        row = cur.fetchone()
    return _arr_row_to_dict(row) if row else None


def list_auto_reward_runs_db(owner_id: Optional[str] = None, limit: int = 100) -> List[Dict]:
    conn = _get_pg_conn()
    if conn is None:
        return []
    limit = max(1, min(int(limit or 100), 500))
    with conn.cursor() as cur:
        if owner_id:
            cur.execute(
                f"SELECT {_ARR_SELECT_COLS} FROM auto_reward_runs "
                f"WHERE owner_id = %s ORDER BY started_at DESC LIMIT %s",
                (str(owner_id), limit),
            )
        else:
            cur.execute(
                f"SELECT {_ARR_SELECT_COLS} FROM auto_reward_runs "
                f"ORDER BY started_at DESC LIMIT %s",
                (limit,),
            )
        rows = cur.fetchall()
    return [_arr_row_to_dict(r) for r in rows]


# ----------------------------------------------------------------------
# Plays

def save_play(doc: Dict) -> str:
    """Persist a play doc. Returns an opaque reference accepted by load_play.
    Falls back to file storage when no DATABASE_URL is configured."""
    # Parse role text into structured (kind, grade, years) and embed into
    # doc.meta so file-mode reads see the same fields as the DB columns.
    meta = doc.setdefault("meta", {})
    role_kind, role_grade, role_years = _parse_role(meta.get("role"))
    meta["role_kind"]  = role_kind
    meta["role_grade"] = role_grade
    meta["role_years"] = role_years
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO plays (user_id, scenario_id, tier, nickname, role, role_kind, role_grade, role_years, doc) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb) RETURNING id",
                (
                    meta.get("user_id") or None,
                    meta.get("scenario_id") or "unknown",
                    meta.get("tier") or "unknown",
                    meta.get("nickname") or "anon",
                    meta.get("role") or "",
                    role_kind,
                    role_grade,
                    role_years,
                    json.dumps(doc, ensure_ascii=False),
                ),
            )
            (new_id,) = cur.fetchone()
            return f"{PLAY_REF_PG_PREFIX}{new_id}"
    # File fallback — preserve the previous layout exactly.
    meta = doc.get("meta") or {}
    safe_scen = _safe_segment(meta.get("scenario_id"))
    safe_tier = _safe_segment(meta.get("tier"))
    safe_nick = _safe_segment(meta.get("nickname"), fallback="anon")
    dirpath = PLAYS_DIR / safe_scen / safe_tier
    dirpath.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = dirpath / f"{stamp}_{safe_nick}_{uuid.uuid4().hex[:10]}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path.relative_to(ROOT))


def _row_to_play_summary(row) -> Dict:
    # Postgres SELECT may be the 7-col legacy or the 10-col form that surfaces
    # the new structured-role columns. Accept either so existing callers don't
    # break and so we can move list_plays to the wider SELECT incrementally.
    if len(row) >= 10:
        pid, user_id, scen, tier, nick, submitted_at, role_kind, role_grade, role_years, doc = row
    else:
        pid, user_id, scen, tier, nick, submitted_at, doc = row
        role_kind = role_grade = role_years = None
    if isinstance(doc, str):
        doc = json.loads(doc)
    meta = doc.get("meta") or {}
    outcome = doc.get("outcome") or {}
    snap = doc.get("scorer_snapshot") or {}
    if role_kind is None and role_grade is None and role_years is None:
        role_kind  = meta.get("role_kind")
        role_grade = meta.get("role_grade")
        role_years = meta.get("role_years")
    return {
        "path": f"{PLAY_REF_PG_PREFIX}{pid}",
        "user_id": str(user_id) if user_id else meta.get("user_id"),
        "scenario_id": scen,
        "tier": tier,
        "nickname": nick,
        "display_name": meta.get("display_name") or nick,
        "role": meta.get("role"),
        "role_kind": role_kind,
        "role_grade": role_grade,
        "role_years": role_years,
        "submitted_at": submitted_at.isoformat() if isinstance(submitted_at, datetime) else submitted_at,
        "play_seconds": meta.get("play_seconds"),
        "undo_count": meta.get("undo_count"),
        "makespan": outcome.get("makespan"),
        "done": outcome.get("done"),
        "total": outcome.get("total"),
        "totalScore": snap.get("totalScore"),
        "grade": snap.get("grade"),
    }


def list_plays(scenario_id: Optional[str] = None, tier: Optional[str] = None,
               user_id: Optional[str] = None) -> List[Dict]:
    conn = _get_pg_conn()
    if conn is not None:
        sql = ("SELECT id, user_id, scenario_id, tier, nickname, submitted_at, "
               "role_kind, role_grade, role_years, doc "
               "FROM plays")
        params: List[Any] = []
        wheres = []
        if scenario_id:
            wheres.append("scenario_id = %s"); params.append(scenario_id)
        if tier:
            wheres.append("tier = %s"); params.append(tier)
        if user_id:
            wheres.append("user_id = %s"); params.append(user_id)
        if wheres:
            sql += " WHERE " + " AND ".join(wheres)
        sql += " ORDER BY id DESC"
        out: List[Dict] = []
        with conn.cursor() as cur:
            cur.execute(sql, params)
            for row in cur.fetchall():
                out.append(_row_to_play_summary(row))
        return out
    # File fallback
    out_f: List[Dict] = []
    if not PLAYS_DIR.exists():
        return out_f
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
                if user_id and str(meta.get("user_id") or "") != str(user_id):
                    continue
                outcome = doc.get("outcome") or {}
                snap = doc.get("scorer_snapshot") or {}
                # Older files may not have the structured role embedded yet;
                # parse on the fly so file-mode listings match DB-mode shape.
                rk = meta.get("role_kind"); rg = meta.get("role_grade"); ry = meta.get("role_years")
                if rk is None and rg is None and ry is None:
                    rk, rg, ry = _parse_role(meta.get("role"))
                out_f.append({
                    "path": str(f.relative_to(ROOT)),
                    "user_id": meta.get("user_id"),
                    "scenario_id": meta.get("scenario_id"),
                    "tier": meta.get("tier"),
                    "nickname": meta.get("nickname"),
                    "display_name": meta.get("display_name") or meta.get("nickname"),
                    "role": meta.get("role"),
                    "role_kind": rk,
                    "role_grade": rg,
                    "role_years": ry,
                    "submitted_at": meta.get("submitted_at"),
                    "play_seconds": meta.get("play_seconds"),
                    "undo_count": meta.get("undo_count"),
                    "makespan": outcome.get("makespan"),
                    "done": outcome.get("done"),
                    "total": outcome.get("total"),
                    "totalScore": snap.get("totalScore"),
                    "grade": snap.get("grade"),
                })
    return out_f


def load_play(ref: str) -> Optional[Dict]:
    """Load the full play doc. `ref` is whatever save_play returned (or what
    list_plays surfaces in the `path` field)."""
    if not ref:
        return None
    if ref.startswith(PLAY_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return None
        try:
            play_id = int(ref[len(PLAY_REF_PG_PREFIX):])
        except ValueError:
            return None
        with conn.cursor() as cur:
            cur.execute("SELECT doc FROM plays WHERE id = %s", (play_id,))
            row = cur.fetchone()
            if not row:
                return None
            doc = row[0]
            return json.loads(doc) if isinstance(doc, str) else doc
    # File ref
    target = (ROOT / ref).resolve()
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


def delete_play(ref: str) -> bool:
    """Delete a single play by opaque ref. Returns True if a row/file was
    removed, False if not found. Same sandboxing as load_play — file refs
    must resolve under PLAYS_DIR, anything outside is refused."""
    if not ref:
        return False
    if ref.startswith(PLAY_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return False
        try:
            play_id = int(ref[len(PLAY_REF_PG_PREFIX):])
        except ValueError:
            return False
        with conn.cursor() as cur:
            cur.execute("DELETE FROM plays WHERE id = %s", (play_id,))
            return cur.rowcount > 0
    target = (ROOT / ref).resolve()
    try:
        target.relative_to(PLAYS_DIR.resolve())
    except ValueError:
        return False
    if not target.exists() or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# Game sessions — in-flight human-play state (decisions only; env rebuilt
# from scenario on hydration). Survives server restarts and Render redeploys.

def save_game_session(doc: Dict) -> None:
    """Insert-or-update a session row keyed on session_id. The doc carries
    user_steps + undo_count + display_name + role + _last_step_events; meta
    columns (scenario_id, tier, ...) are mirrored for indexing."""
    session_id = str(doc.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("doc.session_id required")
    user_id = doc.get("user_id") or None
    scenario_id = doc.get("scenario_id") or "unknown"
    tier = doc.get("tier") or "unknown"
    nickname = doc.get("nickname") or "anon"
    role = doc.get("role") or ""
    started_at = float(doc.get("started_at") or time.time())
    last_active_at = float(doc.get("last_active_at") or started_at)
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO game_sessions "
                "(session_id, user_id, scenario_id, tier, nickname, role, started_at, last_active_at, doc) "
                "VALUES (%s, %s, %s, %s, %s, %s, to_timestamp(%s), to_timestamp(%s), %s::jsonb) "
                "ON CONFLICT (session_id) DO UPDATE SET "
                "  user_id = EXCLUDED.user_id, "
                "  last_active_at = EXCLUDED.last_active_at, "
                "  doc = EXCLUDED.doc",
                (
                    session_id, user_id, scenario_id, tier, nickname, role,
                    started_at, last_active_at,
                    json.dumps(doc, ensure_ascii=False),
                ),
            )
        return
    # File fallback — one JSON per session, keyed by session_id.
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SESSIONS_DIR / f"{_safe_segment(session_id)}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def load_game_session(session_id: str) -> Optional[Dict]:
    if not session_id:
        return None
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute("SELECT doc FROM game_sessions WHERE session_id = %s", (session_id,))
            row = cur.fetchone()
        if not row:
            return None
        doc = row[0]
        if isinstance(doc, str):
            doc = json.loads(doc)
        return doc
    path = SESSIONS_DIR / f"{_safe_segment(session_id)}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def delete_game_session(session_id: str) -> bool:
    if not session_id:
        return False
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM game_sessions WHERE session_id = %s", (session_id,))
            return cur.rowcount > 0
    path = SESSIONS_DIR / f"{_safe_segment(session_id)}.json"
    if not path.exists():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


def purge_expired_game_sessions(cutoff_ts: float) -> int:
    """Drop sessions whose last_active_at is older than cutoff_ts (epoch
    seconds). Best-effort cleanup so old rows don't accumulate indefinitely."""
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM game_sessions WHERE last_active_at < to_timestamp(%s)",
                (float(cutoff_ts),),
            )
            return cur.rowcount or 0
    if not SESSIONS_DIR.exists():
        return 0
    removed = 0
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if float(doc.get("last_active_at") or 0) < float(cutoff_ts):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed


# ----------------------------------------------------------------------
# Preferences

def save_preference(doc: Dict) -> str:
    """Persist a preference doc. `doc` must already include the standard
    keys ({meta, chosen, ai_baseline, human_play_path, reason}). Returns an
    opaque reference."""
    meta = doc.setdefault("meta", {})
    role_kind, role_grade, role_years = _parse_role(meta.get("role"))
    meta["role_kind"]  = role_kind
    meta["role_grade"] = role_grade
    meta["role_years"] = role_years
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO preferences (user_id, scenario_id, tier, nickname, chosen, role_kind, role_grade, role_years, doc) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb) RETURNING id",
                (
                    meta.get("user_id") or None,
                    meta.get("scenario_id") or "unknown",
                    meta.get("tier") or "unknown",
                    meta.get("nickname") or "anon",
                    doc.get("chosen") or "tie",
                    role_kind,
                    role_grade,
                    role_years,
                    json.dumps(doc, ensure_ascii=False),
                ),
            )
            (new_id,) = cur.fetchone()
            return f"{PREF_REF_PG_PREFIX}{new_id}"
    # File fallback
    meta = doc.get("meta") or {}
    safe_scen = _safe_segment(meta.get("scenario_id"))
    safe_tier = _safe_segment(meta.get("tier"))
    safe_nick = _safe_segment(meta.get("nickname"), fallback="anon")
    dirpath = PREFERENCES_DIR / safe_scen / safe_tier
    dirpath.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = dirpath / f"{stamp}_{safe_nick}_{uuid.uuid4().hex[:10]}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path.relative_to(ROOT))


def list_preferences(scenario_id: Optional[str] = None, tier: Optional[str] = None,
                     user_id: Optional[str] = None) -> List[Dict]:
    conn = _get_pg_conn()
    if conn is not None:
        sql = ("SELECT id, user_id, scenario_id, tier, nickname, chosen, created_at, "
               "role_kind, role_grade, role_years, doc FROM preferences")
        params: List[Any] = []
        wheres = []
        if scenario_id:
            wheres.append("scenario_id = %s"); params.append(scenario_id)
        if tier:
            wheres.append("tier = %s"); params.append(tier)
        if user_id:
            wheres.append("user_id = %s"); params.append(user_id)
        if wheres:
            sql += " WHERE " + " AND ".join(wheres)
        sql += " ORDER BY id DESC"
        out: List[Dict] = []
        with conn.cursor() as cur:
            cur.execute(sql, params)
            for row in cur.fetchall():
                if len(row) >= 11:
                    pid, uid, scen, tier_r, nick, chosen, ts, rk, rg, ry, doc = row
                else:
                    pid, uid, scen, tier_r, nick, chosen, ts, doc = row
                    rk = rg = ry = None
                if isinstance(doc, str):
                    doc = json.loads(doc)
                meta = doc.get("meta") or {}
                if rk is None and rg is None and ry is None:
                    rk = meta.get("role_kind"); rg = meta.get("role_grade"); ry = meta.get("role_years")
                out.append({
                    "path": f"{PREF_REF_PG_PREFIX}{pid}",
                    "user_id": str(uid) if uid else meta.get("user_id"),
                    "scenario_id": scen,
                    "tier": tier_r,
                    "nickname": nick,
                    "display_name": meta.get("display_name") or nick,
                    "role": meta.get("role"),
                    "role_kind": rk,
                    "role_grade": rg,
                    "role_years": ry,
                    "chosen": chosen,
                    "reason": doc.get("reason"),
                    "ts": ts.isoformat() if isinstance(ts, datetime) else ts,
                })
        return out
    # File fallback
    out_f: List[Dict] = []
    if not PREFERENCES_DIR.exists():
        return out_f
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
                meta = doc.get("meta") or {}
                if user_id and str(meta.get("user_id") or "") != str(user_id):
                    continue
                rk = meta.get("role_kind"); rg = meta.get("role_grade"); ry = meta.get("role_years")
                if rk is None and rg is None and ry is None:
                    rk, rg, ry = _parse_role(meta.get("role"))
                out_f.append({
                    "path": str(f.relative_to(ROOT)),
                    "user_id": meta.get("user_id"),
                    "scenario_id": meta.get("scenario_id"),
                    "tier": meta.get("tier"),
                    "nickname": meta.get("nickname"),
                    "display_name": meta.get("display_name") or meta.get("nickname"),
                    "role": meta.get("role"),
                    "role_kind": rk,
                    "role_grade": rg,
                    "role_years": ry,
                    "chosen": doc.get("chosen"),
                    "reason": doc.get("reason"),
                    "ts": meta.get("ts"),
                })
    return out_f


def load_preference(ref: str) -> Optional[Dict]:
    if not ref:
        return None
    if ref.startswith(PREF_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return None
        try:
            pref_id = int(ref[len(PREF_REF_PG_PREFIX):])
        except ValueError:
            return None
        with conn.cursor() as cur:
            cur.execute("SELECT doc FROM preferences WHERE id = %s", (pref_id,))
            row = cur.fetchone()
            if not row:
                return None
            doc = row[0]
            return json.loads(doc) if isinstance(doc, str) else doc
    # File ref
    target = (ROOT / ref).resolve()
    try:
        target.relative_to(PREFERENCES_DIR.resolve())
    except ValueError:
        return None
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_preference(ref: str) -> bool:
    """Delete a single explicit-preference doc by opaque ref. File refs are
    sandboxed under PREFERENCES_DIR. Returns True on success."""
    if not ref:
        return False
    if ref.startswith(PREF_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return False
        try:
            pref_id = int(ref[len(PREF_REF_PG_PREFIX):])
        except ValueError:
            return False
        with conn.cursor() as cur:
            cur.execute("DELETE FROM preferences WHERE id = %s", (pref_id,))
            return cur.rowcount > 0
    target = (ROOT / ref).resolve()
    try:
        target.relative_to(PREFERENCES_DIR.resolve())
    except ValueError:
        return False
    if not target.exists() or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# Summaries

def summary_by_scenario(tier: Optional[str] = None, user_id: Optional[str] = None) -> List[Dict]:
    """Aggregate per-(scenario, tier) stats. Used by the leaderboard view.
    Driven by the unified list_plays so DB and file modes share the path."""
    import statistics
    plays = list_plays(tier=tier, user_id=user_id)
    buckets: Dict[tuple, List[Dict]] = {}
    for p in plays:
        key = (p.get("scenario_id") or "unknown", p.get("tier") or "unknown")
        buckets.setdefault(key, []).append(p)
    out: List[Dict] = []
    for (scen, tr), bucket in buckets.items():
        scores = [p["totalScore"] for p in bucket if isinstance(p.get("totalScore"), (int, float))]
        scores.sort()
        makespans = [p["makespan"] for p in bucket if isinstance(p.get("makespan"), (int, float))]
        completion = sum(1 for p in bucket if p.get("done") == p.get("total")) / max(1, len(bucket))
        grade_dist: Dict[str, int] = {}
        for p in bucket:
            g = p.get("grade") or "?"
            grade_dist[g] = grade_dist.get(g, 0) + 1
        out.append({
            "scenario_id": scen,
            "tier": tr,
            "n_plays": len(bucket),
            "completion_rate": round(completion, 3),
            "score_min": round(min(scores), 2) if scores else None,
            "score_max": round(max(scores), 2) if scores else None,
            "score_avg": round(sum(scores) / len(scores), 2) if scores else None,
            "score_median": round(statistics.median(scores), 2) if scores else None,
            "makespan_avg": round(sum(makespans) / len(makespans), 2) if makespans else None,
            "grade_dist": grade_dist,
            "recent": sorted(bucket, key=lambda p: p.get("submitted_at") or "", reverse=True)[:5],
            "score_histogram": _histogram(scores, bins=10, lo=0, hi=100),
        })
    out.sort(key=lambda s: (s["scenario_id"], s["tier"]))
    return out


# ----------------------------------------------------------------------
# IRL artifacts (prior / cross_validate / ab_report)

def _kind_from_filename(name: str) -> str:
    for prefix, kind in _FILE_KIND_PREFIXES.items():
        if name.startswith(prefix):
            return kind
    return "unknown"


def _file_prefix_for_kind(kind: str) -> str:
    for prefix, k in _FILE_KIND_PREFIXES.items():
        if k == kind:
            return prefix
    raise ValueError(f"unknown irl artifact kind: {kind}")


def save_irl_artifact(kind: str, doc: Dict, label: Optional[str] = None) -> str:
    """Persist an IRL artifact (prior / cross_validate / ab_report). Returns
    an opaque reference. Falls back to file when DATABASE_URL is unset."""
    if kind not in IRL_VALID_KINDS:
        raise ValueError(f"kind must be one of {IRL_VALID_KINDS}, got {kind!r}")
    conn = _get_pg_conn()
    if conn is not None:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO irl_artifacts (kind, label, doc) VALUES (%s, %s, %s::jsonb) RETURNING id",
                (kind, label, json.dumps(doc, ensure_ascii=False)),
            )
            (new_id,) = cur.fetchone()
            return f"{IRL_REF_PG_PREFIX}{new_id}"
    # File fallback
    IRL_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    prefix = _file_prefix_for_kind(kind)
    path = IRL_DIR / f"{prefix}{stamp}_{uuid.uuid4().hex[:10]}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path.relative_to(ROOT))


def _row_to_irl_summary(row) -> Dict:
    aid, kind, label, created_at, doc = row
    if isinstance(doc, str):
        doc = json.loads(doc)
    # Best-effort fields shared by all kinds.
    ts = created_at.isoformat() if isinstance(created_at, datetime) else created_at
    mtime = created_at.timestamp() if isinstance(created_at, datetime) else None
    return {
        "path": f"{IRL_REF_PG_PREFIX}{aid}",
        "name": label or f"{kind}_{ts}",
        "kind": kind,
        "label": label,
        "created_at": ts,
        "mtime": mtime,
    }


def list_irl_artifacts(kind: Optional[str] = None) -> List[Dict]:
    """List IRL artifact summaries newest-first. Optionally filter by kind."""
    if kind is not None and kind not in IRL_VALID_KINDS:
        raise ValueError(f"kind must be one of {IRL_VALID_KINDS}, got {kind!r}")
    conn = _get_pg_conn()
    if conn is not None:
        sql = "SELECT id, kind, label, created_at, doc FROM irl_artifacts"
        params: List[Any] = []
        if kind:
            sql += " WHERE kind = %s"
            params.append(kind)
        sql += " ORDER BY id DESC"
        out: List[Dict] = []
        with conn.cursor() as cur:
            cur.execute(sql, params)
            for row in cur.fetchall():
                out.append(_row_to_irl_summary(row))
        return out
    # File fallback
    out_f: List[Dict] = []
    if not IRL_DIR.exists():
        return out_f
    for f in sorted(IRL_DIR.glob("*.json"), reverse=True):
        file_kind = _kind_from_filename(f.name)
        if kind and file_kind != kind:
            continue
        st = f.stat()
        out_f.append({
            "path": str(f.relative_to(ROOT)),
            "name": f.name,
            "kind": file_kind,
            "label": None,
            "created_at": datetime.fromtimestamp(st.st_mtime).isoformat(),
            "mtime": st.st_mtime,
        })
    return out_f


def load_irl_artifact(ref: str) -> Optional[Dict]:
    """Load the full IRL artifact doc by opaque ref."""
    if not ref:
        return None
    if ref.startswith(IRL_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return None
        try:
            aid = int(ref[len(IRL_REF_PG_PREFIX):])
        except ValueError:
            return None
        with conn.cursor() as cur:
            cur.execute("SELECT doc FROM irl_artifacts WHERE id = %s", (aid,))
            row = cur.fetchone()
            if not row:
                return None
            doc = row[0]
            return json.loads(doc) if isinstance(doc, str) else doc
    # File ref
    target = (ROOT / ref).resolve()
    try:
        target.relative_to(IRL_DIR.resolve())
    except ValueError:
        return None
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_irl_artifact(ref: str) -> bool:
    """Delete a single IRL artifact (prior / cross_validate / ab_report) by
    opaque ref. File refs are sandboxed under IRL_DIR. Returns True on success."""
    if not ref:
        return False
    if ref.startswith(IRL_REF_PG_PREFIX):
        conn = _get_pg_conn()
        if conn is None:
            return False
        try:
            aid = int(ref[len(IRL_REF_PG_PREFIX):])
        except ValueError:
            return False
        with conn.cursor() as cur:
            cur.execute("DELETE FROM irl_artifacts WHERE id = %s", (aid,))
            return cur.rowcount > 0
    target = (ROOT / ref).resolve()
    try:
        target.relative_to(IRL_DIR.resolve())
    except ValueError:
        return False
    if not target.exists() or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except Exception:
        return False


def latest_irl_artifact(kind: str) -> Optional[Dict]:
    """Return (summary, doc) for the most recent artifact of `kind`, or None."""
    artifacts = list_irl_artifacts(kind=kind)
    if not artifacts:
        return None
    top = artifacts[0]
    doc = load_irl_artifact(top["path"])
    if doc is None:
        return None
    return {"summary": top, "doc": doc}


# ----------------------------------------------------------------------
# User-created scenarios (shareable layouts)

def _user_scen_db_or_raise():
    conn = _get_pg_conn()
    if conn is None:
        raise RuntimeError(
            "user_scenarios requires DATABASE_URL — the feature is cross-user "
            "sharing and there is no file fallback. Configure DATABASE_URL "
            "(Supabase / Neon Postgres) on the deployment."
        )
    return conn


def _coerce_float(value, *, field: str, lo: Optional[float] = None,
                  hi: Optional[float] = None) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number (got {value!r})")
    if f != f:  # NaN
        raise ValueError(f"{field} must be finite (got NaN)")
    if lo is not None and f < lo:
        raise ValueError(f"{field} must be ≥ {lo} (got {f})")
    if hi is not None and f > hi:
        raise ValueError(f"{field} must be ≤ {hi} (got {f})")
    return f


def _coerce_int(value, *, field: str, lo: Optional[int] = None,
                hi: Optional[int] = None) -> int:
    try:
        i = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an integer (got {value!r})")
    if lo is not None and i < lo:
        raise ValueError(f"{field} must be ≥ {lo} (got {i})")
    if hi is not None and i > hi:
        raise ValueError(f"{field} must be ≤ {hi} (got {i})")
    return i


def _validate_user_scenario_layout(layout: Any, config: Dict) -> Dict:
    """Validate + normalize layout. Mirrors the structural assumptions
    CraneSchedulingEnv makes (cranes/lifts/restrictedZones lists). Coordinates
    are bounded by the site_width/height from config."""
    if not isinstance(layout, dict):
        raise ValueError("layout must be an object")
    cranes_in = layout.get("cranes") or []
    lifts_in = layout.get("lifts") or []
    zones_in = layout.get("restrictedZones") or []
    if not isinstance(cranes_in, list) or not isinstance(lifts_in, list) or not isinstance(zones_in, list):
        raise ValueError("layout.cranes / lifts / restrictedZones must each be arrays")
    if len(cranes_in) < 1 or len(cranes_in) > USER_SCEN_MAX_CRANES:
        raise ValueError(f"크레인은 1~{USER_SCEN_MAX_CRANES}대여야 합니다 (현재 {len(cranes_in)}대)")
    if len(lifts_in) < 1 or len(lifts_in) > USER_SCEN_MAX_LIFTS:
        raise ValueError(f"양중은 1~{USER_SCEN_MAX_LIFTS}개여야 합니다 (현재 {len(lifts_in)}개)")
    if len(zones_in) > USER_SCEN_MAX_RESTRICTED:
        raise ValueError(f"제한구역은 최대 {USER_SCEN_MAX_RESTRICTED}개입니다 (현재 {len(zones_in)}개)")
    site_w = float(config.get("site_width") or 100.0)
    site_h = float(config.get("site_height") or 100.0)
    cranes_out: List[Dict] = []
    for i, c in enumerate(cranes_in):
        if not isinstance(c, dict):
            raise ValueError(f"crane[{i}] must be an object")
        cx = _coerce_float(c.get("x"), field=f"crane[{i}].x", lo=0, hi=site_w)
        cy = _coerce_float(c.get("y"), field=f"crane[{i}].y", lo=0, hi=site_h)
        out = {"x": cx, "y": cy}
        if "setup_x" in c and c["setup_x"] is not None:
            out["setup_x"] = _coerce_float(c["setup_x"], field=f"crane[{i}].setup_x", lo=0, hi=site_w)
        if "setup_y" in c and c["setup_y"] is not None:
            out["setup_y"] = _coerce_float(c["setup_y"], field=f"crane[{i}].setup_y", lo=0, hi=site_h)
        # 2.5D: boom length (m); 0 = 2D mode
        boom_raw = c.get("boom_len") if c.get("boom_len") is not None else c.get("boomLen")
        if boom_raw is not None:
            out["boom_len"] = _coerce_float(boom_raw, field=f"crane[{i}].boom_len", lo=0, hi=500)
        cranes_out.append(out)
    lifts_out: List[Dict] = []
    lift_ids = set()
    for i, l in enumerate(lifts_in):
        if not isinstance(l, dict):
            raise ValueError(f"lift[{i}] must be an object")
        lx = _coerce_float(l.get("x"), field=f"lift[{i}].x", lo=0, hi=site_w)
        ly = _coerce_float(l.get("y"), field=f"lift[{i}].y", lo=0, hi=site_h)
        weight = _coerce_float(l.get("weight") if l.get("weight") is not None else 10.0,
                               field=f"lift[{i}].weight", lo=0, hi=200)
        lift_id = str(l.get("id") or f"L{i+1}")[:32]
        if lift_id in lift_ids:
            raise ValueError(f"lift id must be unique (duplicate: {lift_id})")
        lift_ids.add(lift_id)
        out = {"id": lift_id, "x": lx, "y": ly, "weight": weight}
        # 2.5D placement height (optional; default 0 = ground level). Accepts `z`/
        # `height`, and `z_to`/`zTo` for back-compat with older from→to data.
        z_raw = next((l.get(k) for k in ("z", "height", "z_to", "zTo") if l.get(k) is not None), None)
        if z_raw is not None:
            out["z"] = _coerce_float(z_raw, field=f"lift[{i}].z", lo=0, hi=200)
        lifts_out.append(out)
    zones_out: List[Dict] = []
    for i, z in enumerate(zones_in):
        if not isinstance(z, dict):
            raise ValueError(f"restrictedZones[{i}] must be an object")
        zx = _coerce_float(z.get("x"), field=f"restrictedZones[{i}].x", lo=0, hi=site_w)
        zy = _coerce_float(z.get("y"), field=f"restrictedZones[{i}].y", lo=0, hi=site_h)
        zw = _coerce_float(z.get("w"), field=f"restrictedZones[{i}].w", lo=0.5, hi=site_w)
        zh = _coerce_float(z.get("h"), field=f"restrictedZones[{i}].h", lo=0.5, hi=site_h)
        if zx + zw > site_w or zy + zh > site_h:
            raise ValueError(f"restrictedZones[{i}] must stay inside the site bounds")
        zones_out.append({"x": zx, "y": zy, "w": zw, "h": zh})
    return {"cranes": cranes_out, "lifts": lifts_out, "restrictedZones": zones_out}


def _validate_user_scenario_config(config_in: Any) -> Dict:
    if not isinstance(config_in, dict):
        raise ValueError("config must be an object")

    def value_or_default(key: str, default):
        value = config_in.get(key)
        return default if value is None or value == "" else value

    site_w = _coerce_float(value_or_default("site_width", 100.0), field="config.site_width", lo=20, hi=500)
    site_h = _coerce_float(value_or_default("site_height", 100.0), field="config.site_height", lo=20, hi=500)
    cfg = {
        "fixed_duration": _coerce_float(value_or_default("fixed_duration", 25.0),
                                        field="config.fixed_duration", lo=1, hi=200),
        "setup_time":     _coerce_float(value_or_default("setup_time", 10.0),
                                        field="config.setup_time", lo=0, hi=120),
        "teardown_time":  _coerce_float(value_or_default("teardown_time", 5.0),
                                        field="config.teardown_time", lo=0, hi=120),
        "crane_radius":   _coerce_float(value_or_default("crane_radius", 18.0),
                                        field="config.crane_radius", lo=3, hi=80),
        "site_width":  site_w,
        "site_height": site_h,
        "candidate_k": 999,  # human play: unrestricted
        "max_steps":   _coerce_int(value_or_default("max_steps", 220),
                                   field="config.max_steps", lo=20, hi=1000),
        "lift_weight_min_t": _coerce_float(value_or_default("lift_weight_min_t", 0.0),
                                           field="config.lift_weight_min_t", lo=0, hi=200),
        "lift_weight_max_t": _coerce_float(value_or_default("lift_weight_max_t", 50.0),
                                           field="config.lift_weight_max_t", lo=0, hi=200),
        "default_lift_weight_t": _coerce_float(value_or_default("default_lift_weight_t", 10.0),
                                               field="config.default_lift_weight_t", lo=0, hi=200),
        # 2.5D height parameters
        "crane_boom_len": _coerce_float(value_or_default("crane_boom_len", 0.0),
                                        field="config.crane_boom_len", lo=0, hi=500),
        "lift_z_min": _coerce_float(value_or_default("lift_z_min", 0.0),
                                    field="config.lift_z_min", lo=0, hi=300),
        "lift_z_max": _coerce_float(value_or_default("lift_z_max", 0.0),
                                    field="config.lift_z_max", lo=0, hi=300),
    }
    curve = config_in.get("crane_capacity_curve")
    if isinstance(curve, list) and curve:
        out_curve: List[List[float]] = []
        for i, pt in enumerate(curve):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"crane_capacity_curve[{i}] must be [radius, capacity]")
            r = _coerce_float(pt[0], field=f"crane_capacity_curve[{i}].radius", lo=0, hi=100)
            c = _coerce_float(pt[1], field=f"crane_capacity_curve[{i}].capacity", lo=0, hi=200)
            out_curve.append([r, c])
        cfg["crane_capacity_curve"] = out_curve
    # 2D rated-load chart (boom-length × radius): list of {boom_len, curve}.
    chart = config_in.get("crane_capacity_chart")
    if isinstance(chart, list) and chart:
        out_chart: List[Dict] = []
        for i, entry in enumerate(chart):
            if not isinstance(entry, dict):
                raise ValueError(f"crane_capacity_chart[{i}] must be an object {{boom_len, curve}}")
            bl = _coerce_float(entry.get("boom_len", entry.get("boomLen")),
                               field=f"crane_capacity_chart[{i}].boom_len", lo=1, hi=500)
            curve_in = entry.get("curve") or entry.get("points")
            if not isinstance(curve_in, list) or not curve_in:
                raise ValueError(f"crane_capacity_chart[{i}].curve must be a non-empty array")
            out_pts: List[List[float]] = []
            for j, pt in enumerate(curve_in):
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ValueError(f"crane_capacity_chart[{i}].curve[{j}] must be [radius, capacity]")
                r = _coerce_float(pt[0], field=f"crane_capacity_chart[{i}].curve[{j}].radius", lo=0, hi=100)
                c = _coerce_float(pt[1], field=f"crane_capacity_chart[{i}].curve[{j}].capacity", lo=0, hi=200)
                out_pts.append([r, c])
            out_chart.append({"boom_len": bl, "curve": out_pts})
        cfg["crane_capacity_chart"] = out_chart
    return cfg


def _validate_user_scenario_payload(payload: Any) -> Dict:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("이름(name)은 필수입니다")
    if len(name) > USER_SCEN_NAME_MAX:
        raise ValueError(f"이름은 최대 {USER_SCEN_NAME_MAX}자입니다")
    description = str(payload.get("description") or "").strip()
    if len(description) > USER_SCEN_DESC_MAX:
        raise ValueError(f"설명은 최대 {USER_SCEN_DESC_MAX}자입니다")
    tier = str(payload.get("tier") or "custom").strip().lower()
    if tier not in USER_SCEN_VALID_TIERS:
        raise ValueError(f"tier must be one of {USER_SCEN_VALID_TIERS}")
    difficulty = _coerce_int(payload.get("difficulty") or 3, field="difficulty", lo=1, hi=5)
    visibility = str(payload.get("visibility") or "private").strip().lower()
    if visibility not in USER_SCEN_VALID_VISIBILITY:
        raise ValueError(f"visibility must be one of {USER_SCEN_VALID_VISIBILITY}")
    config = _validate_user_scenario_config(payload.get("config") or {})
    layout = _validate_user_scenario_layout(payload.get("layout") or {}, config)
    return {
        "name": name,
        "description": description,
        "tier": tier,
        "difficulty": difficulty,
        "visibility": visibility,
        "layout": layout,
        "config": config,
    }


def _new_user_scenario_id() -> str:
    return USER_SCEN_ID_PREFIX + uuid.uuid4().hex[:12]


def _new_share_code() -> str:
    return USER_SCEN_SHARE_PREFIX + str(uuid.uuid4())


def _row_to_user_scenario(row, *, with_layout: bool = True) -> Dict:
    (sid, owner_id, name, description, tier, difficulty, visibility, share_code,
     layout, config, owner_display_name, created_at, updated_at) = row
    if isinstance(layout, str):
        layout = json.loads(layout)
    if isinstance(config, str):
        config = json.loads(config)
    out = {
        "id": sid,
        "owner_id": owner_id,
        "owner_display_name": owner_display_name or "",
        "name": name,
        "description": description or "",
        "tier": tier,
        "difficulty": difficulty,
        "visibility": visibility,
        "share_code": share_code,
        "num_cranes": len((layout or {}).get("cranes") or []),
        "num_lifts": len((layout or {}).get("lifts") or []),
        "num_restricted": len((layout or {}).get("restrictedZones") or []),
        "created_at": created_at.isoformat() if isinstance(created_at, datetime) else created_at,
        "updated_at": updated_at.isoformat() if isinstance(updated_at, datetime) else updated_at,
    }
    if with_layout:
        out["layout"] = layout
        out["config"] = config
    return out


def create_user_scenario(owner_id: str, owner_display_name: str, payload: Dict) -> Dict:
    """Insert a new user scenario. Raises ValueError on validation failure or
    quota exceeded."""
    if not owner_id:
        raise ValueError("owner_id required")
    clean = _validate_user_scenario_payload(payload)
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM user_scenarios WHERE owner_id = %s", (owner_id,))
        (count,) = cur.fetchone()
        if count >= USER_SCEN_PER_USER_LIMIT:
            raise ValueError(f"한 계정당 최대 {USER_SCEN_PER_USER_LIMIT}개까지 만들 수 있습니다 (현재 {count}개)")
        sid = _new_user_scenario_id()
        share_code = _new_share_code()
        cur.execute(
            "INSERT INTO user_scenarios "
            "(id, owner_id, name, description, tier, difficulty, visibility, share_code, "
            " layout, config, owner_display_name) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s) "
            "RETURNING id, owner_id, name, description, tier, difficulty, visibility, share_code, "
            "          layout, config, owner_display_name, created_at, updated_at",
            (sid, owner_id, clean["name"], clean["description"], clean["tier"],
             clean["difficulty"], clean["visibility"], share_code,
             json.dumps(clean["layout"], ensure_ascii=False),
             json.dumps(clean["config"], ensure_ascii=False),
             str(owner_display_name or "")[:64]),
        )
        return _row_to_user_scenario(cur.fetchone())


def update_user_scenario(scenario_id: str, owner_id: str, payload: Dict) -> Optional[Dict]:
    """Update fields on a user scenario the caller owns. Returns updated row
    or None if not found / not owner."""
    if not scenario_id or not owner_id:
        raise ValueError("scenario_id and owner_id required")
    clean = _validate_user_scenario_payload(payload)
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE user_scenarios SET "
            "  name=%s, description=%s, tier=%s, difficulty=%s, visibility=%s, "
            "  layout=%s::jsonb, config=%s::jsonb, updated_at=now() "
            "WHERE id=%s AND owner_id=%s "
            "RETURNING id, owner_id, name, description, tier, difficulty, visibility, share_code, "
            "          layout, config, owner_display_name, created_at, updated_at",
            (clean["name"], clean["description"], clean["tier"], clean["difficulty"],
             clean["visibility"],
             json.dumps(clean["layout"], ensure_ascii=False),
             json.dumps(clean["config"], ensure_ascii=False),
             scenario_id, owner_id),
        )
        row = cur.fetchone()
        return _row_to_user_scenario(row) if row else None


def delete_user_scenario(scenario_id: str, owner_id: str) -> bool:
    if not scenario_id or not owner_id:
        return False
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM user_scenarios WHERE id=%s AND owner_id=%s",
                    (scenario_id, owner_id))
        return cur.rowcount > 0


def get_user_scenario(scenario_id: str) -> Optional[Dict]:
    """Look up a single user scenario by id. No access control here — callers
    enforce owner / visibility / share-code checks."""
    if not scenario_id:
        return None
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, owner_id, name, description, tier, difficulty, visibility, share_code, "
            "       layout, config, owner_display_name, created_at, updated_at "
            "FROM user_scenarios WHERE id=%s",
            (scenario_id,),
        )
        row = cur.fetchone()
        return _row_to_user_scenario(row) if row else None


def get_user_scenario_by_share_code(share_code: str) -> Optional[Dict]:
    if not share_code:
        return None
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, owner_id, name, description, tier, difficulty, visibility, share_code, "
            "       layout, config, owner_display_name, created_at, updated_at "
            "FROM user_scenarios WHERE share_code=%s",
            (share_code,),
        )
        row = cur.fetchone()
        return _row_to_user_scenario(row) if row else None


def list_user_scenarios(
    *, owner_id: Optional[str] = None, visibility: Optional[str] = None,
    with_layout: bool = False, limit: int = 200,
) -> List[Dict]:
    """List user scenarios. Pass owner_id to filter to one user; pass
    visibility='public' to scope to public ones. Layout is omitted by default
    to keep payload small — pass with_layout=True for the session-start
    resolver / share-code lookup."""
    conn = _user_scen_db_or_raise()
    sql = ("SELECT id, owner_id, name, description, tier, difficulty, visibility, share_code, "
           "       layout, config, owner_display_name, created_at, updated_at "
           "FROM user_scenarios")
    params: List[Any] = []
    wheres = []
    if owner_id:
        wheres.append("owner_id = %s"); params.append(owner_id)
    if visibility:
        if visibility not in USER_SCEN_VALID_VISIBILITY:
            raise ValueError(f"visibility must be one of {USER_SCEN_VALID_VISIBILITY}")
        wheres.append("visibility = %s"); params.append(visibility)
    if wheres:
        sql += " WHERE " + " AND ".join(wheres)
    sql += " ORDER BY updated_at DESC LIMIT %s"
    params.append(max(1, min(500, int(limit or 200))))
    out: List[Dict] = []
    with conn.cursor() as cur:
        cur.execute(sql, params)
        for row in cur.fetchall():
            out.append(_row_to_user_scenario(row, with_layout=with_layout))
    return out


def user_scenario_to_play_format(custom: Dict) -> Dict:
    """Convert a user_scenarios row into the dict shape that
    python_mappo.scenarios.SCENARIOS uses (the human_play session reads
    layout/config off this directly)."""
    return {
        "id": custom["id"],
        "tier": custom.get("tier") or "custom",
        "name": custom["name"],
        "description": custom.get("description") or "",
        "difficulty": int(custom.get("difficulty") or 3),
        "layout": custom["layout"],
        "config": custom["config"],
    }


# ----------------------------------------------------------------------
# Admin live-monitor helpers — used by /api/admin/db/* endpoints in app.py.
# All of these are read-mostly aggregates over the existing tables so the
# Crane Hub's "실시간 모니터" panel can poll a single snapshot endpoint
# instead of fanning out to every per-table API.

def _iso(dt):
    if dt is None:
        return None
    return dt.isoformat() if isinstance(dt, datetime) else str(dt)


def admin_db_counts() -> Dict:
    """Row counts for the tables the live panel watches. Each value is
    {'count': N, 'ok': bool, 'error': str|None} so the UI can render the
    metric for tables that succeeded and a small badge for ones that
    failed (e.g. permission-denied on auth.users with restricted Supabase
    roles)."""
    conn = _get_pg_conn()
    if conn is None:
        return {
            "ok": False,
            "error": "DATABASE_URL이 설정되지 않았습니다. 파일 저장 모드입니다.",
            "tables": {},
        }
    out: Dict[str, Dict] = {}
    queries = [
        ("auth_users", "SELECT COUNT(*) FROM auth.users"),
        ("plays", "SELECT COUNT(*) FROM plays"),
        ("preferences", "SELECT COUNT(*) FROM preferences"),
        ("user_scenarios", "SELECT COUNT(*) FROM user_scenarios"),
        ("irl_artifacts", "SELECT COUNT(*) FROM irl_artifacts"),
        ("models", "SELECT COUNT(*) FROM models"),
        ("auto_reward_runs", "SELECT COUNT(*) FROM auto_reward_runs"),
        ("user_profile", "SELECT COUNT(*) FROM user_profile"),
    ]
    for key, sql in queries:
        try:
            with conn.cursor() as cur:
                cur.execute(sql)
                row = cur.fetchone()
                out[key] = {"count": int(row[0]) if row else 0, "ok": True, "error": None}
        except Exception as e:  # permission denied, table missing, etc.
            out[key] = {"count": None, "ok": False, "error": str(e)[:200]}
    return {"ok": True, "error": None, "tables": out}


def admin_auth_users(limit: int = 50, search: str = "") -> List[Dict]:
    """Read auth.users via the existing psycopg connection. Safe columns
    only — never returns password hashes or encrypted_password. Returns
    [] when the connection role can't read auth.users (older Supabase
    projects sometimes restrict it). Caller can show the error from
    admin_db_counts['tables']['auth_users']['error']."""
    conn = _get_pg_conn()
    if conn is None:
        return []
    limit = max(1, min(500, int(limit or 50)))
    params: List[Any] = []
    where = ""
    if search:
        where = " WHERE email ILIKE %s OR raw_user_meta_data::text ILIKE %s"
        like = f"%{search}%"
        params.extend([like, like])
    params.append(limit)
    sql = (
        "SELECT id::text, email, role, created_at, last_sign_in_at, "
        "       email_confirmed_at, raw_user_meta_data, banned_until "
        "FROM auth.users" + where +
        " ORDER BY created_at DESC LIMIT %s"
    )
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    except Exception:
        return []
    out: List[Dict] = []
    for r in rows:
        uid, email, role, created_at, last_sign_in_at, email_confirmed_at, meta, banned_until = r
        meta = meta or {}
        out.append({
            "id": uid,
            "email": email or "",
            "role": role or "",
            "display_name": (meta.get("display_name") if isinstance(meta, dict) else "") or "",
            "user_role": (meta.get("role") if isinstance(meta, dict) else "") or "",
            "created_at": _iso(created_at),
            "last_sign_in_at": _iso(last_sign_in_at),
            "email_confirmed_at": _iso(email_confirmed_at),
            "banned_until": _iso(banned_until),
            "confirmed": bool(email_confirmed_at),
        })
    return out


def admin_recent_activity(limit: int = 20) -> List[Dict]:
    """Combined feed across plays / preferences / user_scenarios sorted
    by timestamp DESC. Each row is annotated with 'kind' so the UI can
    badge it. Bounded by `limit` per type then merged."""
    conn = _get_pg_conn()
    if conn is None:
        return []
    cap = max(1, min(200, int(limit or 20)))
    out: List[Dict] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, scenario_id, tier, nickname, submitted_at, "
                "       (doc->'scorer_snapshot'->>'totalScore')::float, "
                "       doc->'scorer_snapshot'->>'grade' "
                "FROM plays ORDER BY submitted_at DESC LIMIT %s",
                (cap,),
            )
            for r in cur.fetchall():
                rid, scen, tier, nick, ts, score, grade = r
                out.append({
                    "kind": "play",
                    "id": f"pg:plays:{rid}",
                    "scenario_id": scen,
                    "tier": tier,
                    "actor": nick or "anon",
                    "ts": _iso(ts),
                    "summary": f"점수 {score:.1f} · {grade or '-'}" if score is not None else "제출",
                })
    except Exception:
        pass
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, scenario_id, tier, nickname, created_at, chosen "
                "FROM preferences ORDER BY created_at DESC LIMIT %s",
                (cap,),
            )
            for r in cur.fetchall():
                rid, scen, tier, nick, ts, chosen = r
                out.append({
                    "kind": "preference",
                    "id": f"pg:preferences:{rid}",
                    "scenario_id": scen,
                    "tier": tier,
                    "actor": nick or "anon",
                    "ts": _iso(ts),
                    "summary": f"chose: {chosen or '-'}",
                })
    except Exception:
        pass
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, tier, owner_display_name, visibility, "
                "       GREATEST(created_at, updated_at) AS ts "
                "FROM user_scenarios ORDER BY ts DESC LIMIT %s",
                (cap,),
            )
            for r in cur.fetchall():
                sid, name, tier, owner, vis, ts = r
                out.append({
                    "kind": "scenario",
                    "id": sid,
                    "scenario_id": sid,
                    "tier": tier,
                    "actor": owner or "anon",
                    "ts": _iso(ts),
                    "summary": f"{name} ({vis})",
                })
    except Exception:
        pass
    # auth.users (registration events)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id::text, email, created_at, "
                "       COALESCE(raw_user_meta_data->>'display_name', email) "
                "FROM auth.users ORDER BY created_at DESC LIMIT %s",
                (cap,),
            )
            for r in cur.fetchall():
                uid, email, ts, label = r
                out.append({
                    "kind": "signup",
                    "id": uid,
                    "actor": label or email or "anon",
                    "ts": _iso(ts),
                    "summary": email or "",
                })
    except Exception:
        pass
    # Merge + sort + truncate.
    def _sort_key(it: Dict) -> str:
        return it.get("ts") or ""
    out.sort(key=_sort_key, reverse=True)
    return out[:cap]


def admin_list_all_user_scenarios(*, search: str = "", limit: int = 200) -> List[Dict]:
    """All user scenarios regardless of visibility / owner. Lightweight —
    omits layout/config to keep the payload small for the admin table."""
    conn = _user_scen_db_or_raise()
    limit = max(1, min(500, int(limit or 200)))
    params: List[Any] = []
    where = ""
    if search:
        where = (" WHERE name ILIKE %s OR description ILIKE %s OR "
                 "       owner_display_name ILIKE %s OR id ILIKE %s ")
        like = f"%{search}%"
        params.extend([like, like, like, like])
    params.append(limit)
    sql = (
        "SELECT id, owner_id, name, description, tier, difficulty, visibility, share_code, "
        "       layout, config, owner_display_name, created_at, updated_at "
        "FROM user_scenarios" + where +
        " ORDER BY updated_at DESC LIMIT %s"
    )
    out: List[Dict] = []
    with conn.cursor() as cur:
        cur.execute(sql, params)
        for row in cur.fetchall():
            out.append(_row_to_user_scenario(row, with_layout=False))
    return out


def admin_update_user_scenario(scenario_id: str, *, name: Optional[str] = None,
                               description: Optional[str] = None,
                               visibility: Optional[str] = None,
                               tier: Optional[str] = None,
                               difficulty: Optional[int] = None) -> Optional[Dict]:
    """Admin patch — no owner check. Only the listed metadata fields can
    be edited; layout/config require the full validate-rewrite path
    (use update_user_scenario for that)."""
    if not scenario_id:
        return None
    conn = _user_scen_db_or_raise()
    sets: List[str] = []
    params: List[Any] = []
    if name is not None:
        nm = str(name).strip()[:USER_SCEN_NAME_MAX]
        if not nm:
            raise ValueError("name required")
        sets.append("name=%s"); params.append(nm)
    if description is not None:
        sets.append("description=%s"); params.append(str(description).strip()[:USER_SCEN_DESC_MAX])
    if visibility is not None:
        if visibility not in USER_SCEN_VALID_VISIBILITY:
            raise ValueError(f"visibility must be one of {USER_SCEN_VALID_VISIBILITY}")
        sets.append("visibility=%s"); params.append(visibility)
    if tier is not None:
        if tier not in USER_SCEN_VALID_TIERS:
            raise ValueError(f"tier must be one of {USER_SCEN_VALID_TIERS}")
        sets.append("tier=%s"); params.append(tier)
    if difficulty is not None:
        d = int(difficulty)
        if d < 1 or d > 5:
            raise ValueError("difficulty must be 1..5")
        sets.append("difficulty=%s"); params.append(d)
    if not sets:
        return get_user_scenario(scenario_id)
    sets.append("updated_at=now()")
    params.append(scenario_id)
    sql = (
        "UPDATE user_scenarios SET " + ", ".join(sets) +
        " WHERE id=%s "
        "RETURNING id, owner_id, name, description, tier, difficulty, visibility, share_code, "
        "          layout, config, owner_display_name, created_at, updated_at"
    )
    with conn.cursor() as cur:
        cur.execute(sql, params)
        row = cur.fetchone()
        return _row_to_user_scenario(row, with_layout=False) if row else None


def admin_delete_user_scenario(scenario_id: str) -> bool:
    """Admin delete — no owner check."""
    if not scenario_id:
        return False
    conn = _user_scen_db_or_raise()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM user_scenarios WHERE id=%s", (scenario_id,))
        return cur.rowcount > 0


# ----------------------------------------------------------------------
# Internal helpers

def _histogram(values, bins: int = 10, lo: float = 0, hi: float = 100) -> List[int]:
    if not values:
        return [0] * bins
    out = [0] * bins
    step = (hi - lo) / max(1, bins)
    for v in values:
        idx = int((v - lo) / step) if step else 0
        idx = max(0, min(bins - 1, idx))
        out[idx] += 1
    return out
