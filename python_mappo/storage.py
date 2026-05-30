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
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
PLAYS_DIR = ROOT / "human_plays"
PREFERENCES_DIR = ROOT / "human_preferences"
IRL_DIR = ROOT / "irl_priors"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

PLAY_REF_PG_PREFIX = "pg:plays:"
PREF_REF_PG_PREFIX = "pg:preferences:"
IRL_REF_PG_PREFIX = "pg:irl:"

IRL_KIND_PRIOR = "prior"
IRL_KIND_CROSS_VALIDATE = "cross_validate"
IRL_KIND_AB_REPORT = "ab_report"
IRL_VALID_KINDS = (IRL_KIND_PRIOR, IRL_KIND_CROSS_VALIDATE, IRL_KIND_AB_REPORT)

# File-mode artifact name → kind inference
_FILE_KIND_PREFIXES = {
    "irl_prior_": IRL_KIND_PRIOR,
    "cross_validate_": IRL_KIND_CROSS_VALIDATE,
    "ab_report_": IRL_KIND_AB_REPORT,
}

_pg_conn = None
_pg_lock = threading.Lock()
_NICK_RE = re.compile(r"[^A-Za-z0-9가-힣_-]")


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
    """Lazy psycopg connection. Returns None when no DATABASE_URL is set
    (in which case the caller falls back to file storage)."""
    global _pg_conn
    if not DATABASE_URL:
        return None
    with _pg_lock:
        if _pg_conn is not None and not getattr(_pg_conn, "closed", False):
            return _pg_conn
        try:
            import psycopg  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "DATABASE_URL is set but psycopg is not installed. "
                "Add psycopg[binary] to requirements.txt and redeploy."
            ) from e
        _pg_conn = psycopg.connect(DATABASE_URL, autocommit=True)
        _init_pg_schema(_pg_conn)
        return _pg_conn


def _init_pg_schema(conn):
    """Create tables + indexes if missing. Idempotent."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS plays (
                id           BIGSERIAL PRIMARY KEY,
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
            """
        )


# ----------------------------------------------------------------------
# Plays

def save_play(doc: Dict) -> str:
    """Persist a play doc. Returns an opaque reference accepted by load_play.
    Falls back to file storage when no DATABASE_URL is configured."""
    conn = _get_pg_conn()
    if conn is not None:
        meta = doc.get("meta") or {}
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO plays (scenario_id, tier, nickname, role, doc) "
                "VALUES (%s, %s, %s, %s, %s::jsonb) RETURNING id",
                (
                    meta.get("scenario_id") or "unknown",
                    meta.get("tier") or "unknown",
                    meta.get("nickname") or "anon",
                    meta.get("role") or "",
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
    path = dirpath / f"{stamp}_{safe_nick}.json"
    if path.exists():
        i = 1
        while True:
            cand = dirpath / f"{stamp}_{safe_nick}_{i}.json"
            if not cand.exists():
                path = cand
                break
            i += 1
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path.relative_to(ROOT))


def _row_to_play_summary(row) -> Dict:
    pid, scen, tier, nick, submitted_at, doc = row
    if isinstance(doc, str):
        doc = json.loads(doc)
    meta = doc.get("meta") or {}
    outcome = doc.get("outcome") or {}
    snap = doc.get("scorer_snapshot") or {}
    return {
        "path": f"{PLAY_REF_PG_PREFIX}{pid}",
        "scenario_id": scen,
        "tier": tier,
        "nickname": nick,
        "submitted_at": submitted_at.isoformat() if isinstance(submitted_at, datetime) else submitted_at,
        "play_seconds": meta.get("play_seconds"),
        "undo_count": meta.get("undo_count"),
        "makespan": outcome.get("makespan"),
        "done": outcome.get("done"),
        "total": outcome.get("total"),
        "totalScore": snap.get("totalScore"),
        "grade": snap.get("grade"),
    }


def list_plays(scenario_id: Optional[str] = None, tier: Optional[str] = None) -> List[Dict]:
    conn = _get_pg_conn()
    if conn is not None:
        sql = ("SELECT id, scenario_id, tier, nickname, submitted_at, doc "
               "FROM plays")
        params: List[Any] = []
        wheres = []
        if scenario_id:
            wheres.append("scenario_id = %s"); params.append(scenario_id)
        if tier:
            wheres.append("tier = %s"); params.append(tier)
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
                outcome = doc.get("outcome") or {}
                snap = doc.get("scorer_snapshot") or {}
                out_f.append({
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


# ----------------------------------------------------------------------
# Preferences

def save_preference(doc: Dict) -> str:
    """Persist a preference doc. `doc` must already include the standard
    keys ({meta, chosen, ai_baseline, human_play_path, reason}). Returns an
    opaque reference."""
    conn = _get_pg_conn()
    if conn is not None:
        meta = doc.get("meta") or {}
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO preferences (scenario_id, tier, nickname, chosen, doc) "
                "VALUES (%s, %s, %s, %s, %s::jsonb) RETURNING id",
                (
                    meta.get("scenario_id") or "unknown",
                    meta.get("tier") or "unknown",
                    meta.get("nickname") or "anon",
                    doc.get("chosen") or "tie",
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
    path = dirpath / f"{stamp}_{safe_nick}.json"
    if path.exists():
        i = 1
        while True:
            cand = dirpath / f"{stamp}_{safe_nick}_{i}.json"
            if not cand.exists():
                path = cand
                break
            i += 1
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path.relative_to(ROOT))


def list_preferences(scenario_id: Optional[str] = None, tier: Optional[str] = None) -> List[Dict]:
    conn = _get_pg_conn()
    if conn is not None:
        sql = "SELECT id, scenario_id, tier, nickname, chosen, created_at, doc FROM preferences"
        params: List[Any] = []
        wheres = []
        if scenario_id:
            wheres.append("scenario_id = %s"); params.append(scenario_id)
        if tier:
            wheres.append("tier = %s"); params.append(tier)
        if wheres:
            sql += " WHERE " + " AND ".join(wheres)
        sql += " ORDER BY id DESC"
        out: List[Dict] = []
        with conn.cursor() as cur:
            cur.execute(sql, params)
            for row in cur.fetchall():
                pid, scen, tier_r, nick, chosen, ts, doc = row
                if isinstance(doc, str):
                    doc = json.loads(doc)
                out.append({
                    "path": f"{PREF_REF_PG_PREFIX}{pid}",
                    "scenario_id": scen,
                    "tier": tier_r,
                    "nickname": nick,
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
                out_f.append({
                    "path": str(f.relative_to(ROOT)),
                    "scenario_id": meta.get("scenario_id"),
                    "tier": meta.get("tier"),
                    "nickname": meta.get("nickname"),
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


# ----------------------------------------------------------------------
# Summaries

def summary_by_scenario(tier: Optional[str] = None) -> List[Dict]:
    """Aggregate per-(scenario, tier) stats. Used by the leaderboard view.
    Driven by the unified list_plays so DB and file modes share the path."""
    import statistics
    plays = list_plays(tier=tier)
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
            "score_median": round(scores[len(scores) // 2], 2) if scores else None,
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
    path = IRL_DIR / f"{prefix}{stamp}.json"
    if path.exists():
        i = 1
        while True:
            cand = IRL_DIR / f"{prefix}{stamp}_{i}.json"
            if not cand.exists():
                path = cand
                break
            i += 1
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
