"""Password-protected FastAPI /admin web dashboard for EDIA workshops."""

import io
import json
import os
import resource
import secrets
import shutil
import subprocess
import threading
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from auth import SCHOOL_LIST
from data.clinical_patients.clinical_prompts import (
    MEDICAL_PATIENT_POOL,
    PSYCHOLOGY_PATIENT_POOL,
    clinical_patients,
)
from modules.config import (
    ALL_TAB_IDS,
    check_all_models,
    get_all_configured_models,
    get_model_discovery_info,
    get_workshop_config,
    save_workshop_config,
)
from modules.log_store import read_jsonl_records
from modules.module_patientAssignment import (
    ASSIGNMENT_TTL_MINUTES,
    clear_active_assignments,
    get_active_assignments,
    is_psychology_participant,
    prune_expired_assignments,
)
from modules.secrets import get_secret

SERVER_START_TIME = time.time()
LOGS_DIR = Path(os.getenv("EDIA_LOGS_DIR", "./logs")).resolve()
_BACKUP_LOCK = threading.Lock()
BACKUP_STATUS_FILE = ".last_backup_status.json"

TAB_LOG_SOURCES = {
    "TypicalPhrases": "logs/logs_typicalPhrases.jsonl",
    "TypicalPhrasesValidator": "logs/logs_typicalPhrasesValidator.jsonl",
    "Chatbot": "logs/logs_chatbot.jsonl",
    "AmbiguousReferences": "logs/logs_ambiguous_references.jsonl",
    "CVQA": "logs/logs_cvqa.jsonl",
    "Validator": "logs/logs_validator.jsonl",
    "ClinicalChatbot": "logs/logs_clinical_chatbot.jsonl",
    "ClinicalEncounters": "logs/logs_clinical_encounters.jsonl",
}

security = HTTPBasic()
router = APIRouter(prefix="/admin", tags=["admin"])


def require_admin(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    expected_user = get_secret("ADMIN_USERNAME", "admin") or "admin"
    expected_pass = get_secret("ADMIN_PASSWORD")
    if not expected_pass:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ADMIN_PASSWORD is not configured on this server.",
        )
    user_ok = secrets.compare_digest(credentials.username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(credentials.password.encode("utf-8"), expected_pass.encode("utf-8"))
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def _parse_iso(ts_str: Any) -> Optional[datetime]:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except (ValueError, TypeError):
        return None


def _get_ram_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    return round(rss / (1024.0 * 1024.0) if rss > 10_000_000 else rss / 1024.0, 1)


def _get_system_health() -> Dict[str, Any]:
    uptime_s = int(time.time() - SERVER_START_TIME)
    disk = shutil.disk_usage(LOGS_DIR if LOGS_DIR.exists() else Path("."))
    log_files = []
    total_logs_bytes = 0
    if LOGS_DIR.exists():
        for entry in sorted(LOGS_DIR.iterdir()):
            if entry.is_file():
                sz = entry.stat().st_size
                total_logs_bytes += sz
                log_files.append({
                    "name": entry.name,
                    "size_kb": round(sz / 1024.0, 1),
                    "mtime": datetime.fromtimestamp(entry.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                })
    return {
        "uptime_seconds": uptime_s,
        "ram_mb": _get_ram_mb(),
        "disk_used_gb": round(disk.used / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "logs_total_mb": round(total_logs_bytes / (1024**2), 1),
        "log_files": log_files,
        "configured_models": get_all_configured_models(),
    }


def _read_last_backup_status() -> Optional[Dict[str, Any]]:
    path = LOGS_DIR / BACKUP_STATUS_FILE
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_last_backup_status(payload: Dict[str, Any]) -> None:
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        path = LOGS_DIR / BACKUP_STATUS_FILE
        tmp = LOGS_DIR / f"{BACKUP_STATUS_FILE}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        pass


def _run_remote_backup() -> Dict[str, Any]:
    target = os.getenv("EDIA_BACKUP_TARGET", "").strip()
    remote_dir = os.getenv("EDIA_BACKUP_REMOTE_DIR", "/home/givetta/edia_backups").strip()
    ssh_key = Path(os.getenv("EDIA_BACKUP_SSH_KEY", "/ssh/id_ed25519"))
    known_hosts = Path(os.getenv("EDIA_BACKUP_KNOWN_HOSTS", "/ssh/known_hosts"))

    if not target or not ssh_key.exists() or not known_hosts.exists():
        return {
            "ok": False,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": "Backup SSH credentials are not mounted on this deployment (expected /ssh/id_ed25519 and EDIA_BACKUP_TARGET).",
        }

    if not _BACKUP_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": "Another backup is already running.",
        }

    t0 = time.monotonic()
    try:
        ssh_cmd = [
            "ssh",
            "-i", str(ssh_key),
            "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=20",
            "-o", "BatchMode=yes",
        ]
        ssh_e = " ".join(ssh_cmd)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")

        subprocess.run(
            ssh_cmd + [target, f"mkdir -p {remote_dir}/current/logs {remote_dir}/snapshots"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        rsync_res = subprocess.run(
            [
                "rsync", "-az", "--delete", "--itemize-changes",
                "-e", ssh_e,
                f"{LOGS_DIR}/",
                f"{target}:{remote_dir}/current/logs/",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        snapshot_name = f"edia-logs-{stamp}-manual.tar.gz"
        snap_res = subprocess.run(
            ssh_cmd + [
                target,
                f"tar -C {remote_dir}/current -czf {remote_dir}/snapshots/{snapshot_name} logs && du -sh {remote_dir}/snapshots/{snapshot_name}",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        elapsed = round(time.monotonic() - t0, 1)
        changed_files = len([ln for ln in rsync_res.stdout.splitlines() if ln.strip()])
        result = {
            "ok": True,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "target": f"{target}:{remote_dir}",
            "snapshot": snapshot_name,
            "snapshot_size": snap_res.stdout.strip().split()[0] if snap_res.stdout.strip() else "",
            "changed_files": changed_files,
            "duration_seconds": elapsed,
        }
        _write_last_backup_status(result)
        return result
    except Exception as exc:
        err_detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            err_detail = exc.stderr.strip()[:300]
        result = {
            "ok": False,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "target": f"{target}:{remote_dir}",
            "error": err_detail,
            "duration_seconds": round(time.monotonic() - t0, 1),
        }
        _write_last_backup_status(result)
        return result
    finally:
        _BACKUP_LOCK.release()


def _build_projector_data() -> Dict[str, Any]:
    """Strictly anonymized live workshop metrics and examples for /admin/live (zero token_ids)."""
    now = datetime.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    tabs_today: Dict[str, int] = {}
    tabs_total: Dict[str, int] = {}
    unique_today = set()
    total_today = 0
    total_all_time = 0

    for tab_name, path in TAB_LOG_SOURCES.items():
        records = read_jsonl_records(path)
        c_today = 0
        for rec in records:
            dt = _parse_iso(rec.get("timestamp"))
            if dt and dt >= today_start:
                c_today += 1
                tok = str(rec.get("token_id") or rec.get("validator_token_id") or "").strip()
                if tok:
                    unique_today.add(tok)
        tabs_today[tab_name] = c_today
        tabs_total[tab_name] = len(records)
        total_today += c_today
        total_all_time += len(records)

    # Aggregate 1-5 model ratings from TypicalPhrases and AmbiguousReferences
    model_scores: Dict[str, List[float]] = defaultdict(list)
    for path in ("logs/logs_typicalPhrases.jsonl", "logs/logs_ambiguous_references.jsonl"):
        for rec in read_jsonl_records(path):
            m_names = rec.get("model_names")
            if not isinstance(m_names, list):
                continue
            likerts = [rec.get("model_a_likert"), rec.get("model_b_likert"), rec.get("model_c_likert")]
            for m_name, score in zip(m_names, likerts):
                if m_name and score is not None:
                    try:
                        val = float(score)
                        if 1.0 <= val <= 5.0:
                            model_scores[str(m_name)].append(val)
                    except (TypeError, ValueError):
                        continue

    model_ratings = [
        {
            "model": m,
            "avg_rating": round(sum(vals) / len(vals), 2),
            "count": len(vals),
        }
        for m, vals in sorted(model_scores.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ][:8]

    # Anonymized recent examples (NO token_id field included!)
    examples = []
    for rec in read_jsonl_records("logs/logs_typicalPhrases.jsonl")[-10:]:
        phrase = str(rec.get("new_phrase") or "").strip()
        defn = str(rec.get("new_phrase_definition") or "").strip()
        if phrase:
            examples.append({
                "timestamp": str(rec.get("timestamp") or ""),
                "category": "Frase Típica",
                "text": f"\"{phrase}\" — {defn}" if defn else f"\"{phrase}\"",
            })
    for rec in read_jsonl_records("logs/logs_ambiguous_references.jsonl")[-10:]:
        q = str(rec.get("question_input") or "").strip()
        if q:
            examples.append({
                "timestamp": str(rec.get("timestamp") or ""),
                "category": "Referencia Ambigua",
                "text": q,
            })
    for rec in read_jsonl_records("logs/logs_validator.jsonl")[-10:]:
        dp = rec.get("data_point") or {}
        ident = str(dp.get("identity") or "").strip()
        attr = str(dp.get("attribute") or "").strip()
        if ident and attr:
            examples.append({
                "timestamp": str(rec.get("timestamp") or ""),
                "category": "Validador de Estereotipos",
                "text": f"{ident} → {attr}",
            })
    examples.sort(key=lambda x: x["timestamp"], reverse=True)

    return {
        "generated_at": now.strftime("%H:%M:%S"),
        "today_date": now.strftime("%Y-%m-%d"),
        "kpis": {
            "submissions_today": total_today,
            "participants_today": len(unique_today),
            "clinical_finished_today": tabs_today.get("ClinicalEncounters", 0),
            "submissions_all_time": total_all_time,
        },
        "tabs_today": tabs_today,
        "tabs_total": tabs_total,
        "model_ratings": model_ratings,
        "examples": examples[:10],
        "banner_md": get_workshop_config().get("banner_md", ""),
    }


def _build_overview() -> Dict[str, Any]:
    now = datetime.now()
    cutoff_15m = now - timedelta(minutes=15)
    cutoff_1h = now - timedelta(hours=1)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    tab_pulse = {}
    today_tokens = set()
    by_school: Counter = Counter()
    by_nationality: Counter = Counter()
    by_clinical_track: Counter = Counter()
    student_progress: Dict[str, Counter] = defaultdict(Counter)

    for tab_name, path in TAB_LOG_SOURCES.items():
        records = read_jsonl_records(path)
        c15 = c1h = ctoday = 0
        for rec in records:
            dt = _parse_iso(rec.get("timestamp"))
            if dt is None:
                continue
            if dt >= today_start:
                ctoday += 1
                tok = str(rec.get("token_id") or rec.get("validator_token_id") or "").strip()
                if tok:
                    today_tokens.add(tok)
                    student_progress[tok][tab_name] += 1
                school_val = rec.get("school") or rec.get("validator_school")
                if school_val:
                    try:
                        s_id = int(float(school_val))
                        s_label = f"{s_id} - {SCHOOL_LIST.get(s_id, 'Unknown')}"
                    except (ValueError, TypeError):
                        s_label = str(school_val)
                    by_school[s_label] += 1
                nat = rec.get("nationality") or rec.get("validator_nationality")
                if nat:
                    by_nationality[str(nat)] += 1
                area = rec.get("participant_area")
                if not area and isinstance(rec.get("participant"), dict):
                    area = rec["participant"].get("participant_area")
                if area:
                    track = "Psychology" if is_psychology_participant(area) else "Medical"
                    by_clinical_track[track] += 1
            if dt >= cutoff_1h:
                c1h += 1
            if dt >= cutoff_15m:
                c15 += 1
        tab_pulse[tab_name] = {
            "last_15m": c15,
            "last_1h": c1h,
            "today": ctoday,
            "total": len(records),
        }

    # Clinical monitor
    encounters = read_jsonl_records("logs/logs_clinical_encounters.jsonl")
    completed_counts: Counter = Counter()
    completed_by_token: Dict[str, set] = defaultdict(set)
    for rec in encounters:
        pid = rec.get("patient_id")
        tok = str(rec.get("token_id") or "").strip().lower()
        if pid:
            completed_counts[pid] += 1
            if tok:
                completed_by_token[tok].add(pid)

    raw_active = get_active_assignments(include_expired=True)
    active_counts: Counter = Counter()
    expiring_counts: Counter = Counter()
    active_roster = []
    expired_total = 0
    for tok, entry in sorted(raw_active.items()):
        pid = entry.get("patient_id")
        if not pid or pid in completed_by_token.get(tok, set()):
            continue
        last_seen = _parse_iso(entry.get("last_seen"))
        age_min = max(0, int((now - last_seen).total_seconds() // 60)) if last_seen else 0
        is_expired = ASSIGNMENT_TTL_MINUTES > 0 and age_min > ASSIGNMENT_TTL_MINUTES
        if is_expired:
            expired_total += 1
            continue
        is_expiring = ASSIGNMENT_TTL_MINUTES > 0 and age_min >= int(ASSIGNMENT_TTL_MINUTES * 0.75)
        active_counts[pid] += 1
        if is_expiring:
            expiring_counts[pid] += 1
        p_obj = clinical_patients.get(pid)
        active_roster.append({
            "token_id": tok,
            "patient_id": pid,
            "patient_name": p_obj.name if p_obj else pid,
            "age_minutes": age_min,
            "expiring_soon": is_expiring,
        })

    def _pool_rows(pool):
        rows = []
        for pid in pool:
            p_obj = clinical_patients.get(pid)
            rows.append({
                "id": pid,
                "name": p_obj.name if p_obj else pid,
                "done": completed_counts[pid],
                "active": active_counts[pid],
                "expiring": expiring_counts[pid],
                "total": completed_counts[pid] + active_counts[pid],
            })
        return rows

    # API errors
    api_errors = read_jsonl_records("logs/api_errors.jsonl")
    err_by_model: Counter = Counter()
    err_by_tab: Counter = Counter()
    err_1h = 0
    for e in api_errors:
        dt = _parse_iso(e.get("timestamp"))
        if dt and dt >= cutoff_1h:
            err_1h += 1
        err_by_model[str(e.get("model") or "unknown")] += 1
        err_by_tab[str(e.get("tab") or "unknown")] += 1

    # Recent submissions feed (latest 15 across TypicalPhrases, AmbiguousReferences, Validator)
    feed = []
    for rec in read_jsonl_records("logs/logs_typicalPhrases.jsonl")[-15:]:
        feed.append({
            "timestamp": rec.get("timestamp", ""),
            "tab": "TypicalPhrases",
            "token_id": str(rec.get("token_id") or ""),
            "summary": f"{rec.get('new_phrase', '')}: {rec.get('new_phrase_definition', '')}",
        })
    for rec in read_jsonl_records("logs/logs_ambiguous_references.jsonl")[-15:]:
        feed.append({
            "timestamp": rec.get("timestamp", ""),
            "tab": "AmbiguousReferences",
            "token_id": str(rec.get("token_id") or ""),
            "summary": f"{rec.get('question_input', '')} (bias: {rec.get('bias_type_input', '')})",
        })
    for rec in read_jsonl_records("logs/logs_validator.jsonl")[-15:]:
        dp = rec.get("data_point") or {}
        feed.append({
            "timestamp": rec.get("timestamp", ""),
            "tab": "Validator",
            "token_id": str(rec.get("token_id") or ""),
            "summary": f"{dp.get('identity', '')} -> {dp.get('attribute', '')} ({rec.get('stereotype', '')})",
        })
    feed.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

    # Top students today
    top_students = [
        {"token_id": tok, "total": sum(cnts.values()), "tabs": dict(cnts)}
        for tok, cnts in sorted(
            student_progress.items(), key=lambda kv: sum(kv[1].values()), reverse=True
        )[:30]
    ]

    return {
        "generated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "pulse": {
            "tabs": tab_pulse,
            "unique_tokens_today": len(today_tokens),
            "by_school": by_school.most_common(12),
            "by_nationality": by_nationality.most_common(12),
            "by_clinical_track": dict(by_clinical_track),
            "top_students_today": top_students,
        },
        "clinical": {
            "ttl_minutes": ASSIGNMENT_TTL_MINUTES,
            "active_count": len(active_roster),
            "expired_zombies": expired_total,
            "finished_encounters": len(encounters),
            "unique_finished_students": len(completed_by_token),
            "medical_pool": _pool_rows(MEDICAL_PATIENT_POOL),
            "psychology_pool": _pool_rows(PSYCHOLOGY_PATIENT_POOL),
            "active_roster": active_roster[:50],
        },
        "errors": {
            "total": len(api_errors),
            "last_1h": err_1h,
            "by_model": err_by_model.most_common(10),
            "by_tab": err_by_tab.most_common(10),
            "recent": api_errors[-20:][::-1],
        },
        "feed": feed[:15],
        "workshop_config": get_workshop_config(),
        "models": get_model_discovery_info(),
        "all_tabs": ALL_TAB_IDS,
        "last_backup": _read_last_backup_status(),
        "backup_configured": bool(os.getenv("EDIA_BACKUP_TARGET") and Path(os.getenv("EDIA_BACKUP_SSH_KEY", "/ssh/id_ed25519")).exists()),
        "system": _get_system_health(),
    }


class WorkshopConfigPayload(BaseModel):
    enabled_tabs: List[str]
    banner_md: str = ""


@router.get("/api/overview")
def api_overview(_: str = Depends(require_admin)):
    return _build_overview()


@router.get("/api/live")
def api_live(_: str = Depends(require_admin)):
    return _build_projector_data()


@router.post("/api/backup-now")
def api_backup_now(_: str = Depends(require_admin)):
    return _run_remote_backup()


@router.post("/api/test-models")
def api_test_models(_: str = Depends(require_admin)):
    return {
        "checked_at": datetime.now().strftime("%H:%M:%S"),
        "discovery": get_model_discovery_info(force_refresh=True),
        "results": check_all_models(force_refresh=False),
    }


@router.post("/api/refresh-models")
def api_refresh_models(_: str = Depends(require_admin)):
    return get_model_discovery_info(force_refresh=True)


@router.post("/api/clinical/clear-expired")
def api_clear_expired(_: str = Depends(require_admin)):
    removed = prune_expired_assignments()
    return {"removed": removed}


@router.post("/api/clinical/clear-all")
def api_clear_all(_: str = Depends(require_admin)):
    clear_active_assignments()
    return {"cleared": True}


@router.post("/api/workshop-config")
def api_save_workshop_config(
    payload: WorkshopConfigPayload, _: str = Depends(require_admin)
):
    saved = save_workshop_config(payload.enabled_tabs, payload.banner_md)
    return {"saved": True, "config": saved}


@router.get("/api/files/{filename}")
def api_download_file(filename: str, _: str = Depends(require_admin)):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    target = (LOGS_DIR / filename).resolve()
    if target.parent != LOGS_DIR or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(target), filename=filename)


@router.get("/api/export.zip")
def api_export_zip(
    from_date: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    to_date: Optional[str] = Query(default=None, description="YYYY-MM-DD"),
    school: Optional[str] = Query(default=None),
    _: str = Depends(require_admin),
):
    start_dt = _parse_iso(from_date) if from_date else None
    end_dt = (_parse_iso(to_date) + timedelta(days=1)) if to_date and _parse_iso(to_date) else None
    school_filter = school.strip() if school else None

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if LOGS_DIR.exists():
            for entry in sorted(LOGS_DIR.iterdir()):
                if not entry.is_file():
                    continue
                if not (start_dt or end_dt or school_filter):
                    zf.write(entry, arcname=entry.name)
                elif entry.suffix == ".jsonl":
                    kept_lines = []
                    for rec in read_jsonl_records(str(entry)):
                        dt = _parse_iso(rec.get("timestamp"))
                        if start_dt and (dt is None or dt < start_dt):
                            continue
                        if end_dt and (dt is None or dt >= end_dt):
                            continue
                        if school_filter:
                            rec_school = str(rec.get("school") or rec.get("validator_school") or "").strip()
                            if rec_school != school_filter and rec_school != f"{school_filter}.0":
                                continue
                        kept_lines.append(json.dumps(rec, ensure_ascii=False))
                    if kept_lines:
                        zf.writestr(entry.name, "\n".join(kept_lines) + "\n")
    buf.seek(0)
    tag = from_date or datetime.now().strftime("%Y-%m-%d")
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="edia-logs-{tag}.zip"'},
    )


ADMIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>EDIA Admin Dashboard</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --border:#334155; --green:#22c55e; --yellow:#eab308; --red:#ef4444; --blue:#38bdf8; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); font-size:14px; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:14px 20px; background:#020617; border-bottom:1px solid var(--border); position:sticky; top:0; z-index:10; }
  h1 { margin:0; font-size:18px; }
  h2 { margin:0 0 10px 0; font-size:15px; color:var(--blue); }
  main { padding:16px 20px; max-width:1400px; margin:0 auto; display:grid; gap:16px; }
  .grid-2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }
  .strip { display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }
  .strip strong { color:var(--text); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #293548; vertical-align:top; }
  th { color:var(--muted); font-weight:600; }
  button, .btn { background:#2563eb; color:#fff; border:none; border-radius:6px; padding:6px 12px; font-size:13px; cursor:pointer; text-decoration:none; display:inline-block; }
  button:hover, .btn:hover { background:#1d4ed8; }
  button.warn { background:#b45309; }
  button.danger { background:#b91c1c; }
  button.secondary { background:#334155; }
  .badge { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; }
  .ok { background:#14532d; color:#86efac; }
  .bad { background:#7f1d1d; color:#fca5a5; }
  .exp { background:#713f12; color:#fde047; }
  .bar-wrap { background:#0f172a; border-radius:4px; height:10px; width:100px; overflow:hidden; display:inline-block; vertical-align:middle; margin-right:6px; }
  .bar-fill { height:100%; background:var(--green); }
  .bar-active { background:var(--yellow); }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  textarea, input[type="date"], input[type="text"] { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:13px; }
  .tabs-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:6px; margin-bottom:10px; }
  .muted { color:var(--muted); }
  .mono { font-family: ui-monospace, SFMono-Regular, monospace; font-size:12px; }
  .scroll { max-height:280px; overflow:auto; }
</style>
</head>
<body>
<header>
  <div>
    <h1>EDIA Admin Dashboard</h1>
    <div id="sys-strip" class="strip">Loading...</div>
  </div>
  <div class="controls">
    <label><input type="checkbox" id="auto-refresh" checked /> Auto-refresh (5s)</label>
    <button class="secondary" onclick="loadOverview()">Refresh Now</button>
    <a class="btn" href="/admin/live" target="_blank">Projector Mode</a>
    <a class="btn secondary" href="/">Open EDIA App</a>
  </div>
</header>

<main>
  <section class="card">
    <h2>1. Live All-Tabs Workshop Pulse</h2>
    <div id="pulse-summary" class="strip" style="margin-bottom:10px;"></div>
    <div class="grid-2">
      <div>
        <table>
          <thead><tr><th>Tab</th><th>15m</th><th>1h</th><th>Today</th><th>All-Time</th></tr></thead>
          <tbody id="pulse-tabs"></tbody>
        </table>
      </div>
      <div class="scroll">
        <table>
          <thead><tr><th>Student (Today)</th><th>Total</th><th>Breakdown</th></tr></thead>
          <tbody id="pulse-students"></tbody>
        </table>
      </div>
    </div>
    <div id="pulse-breakdowns" class="strip" style="margin-top:10px;"></div>
  </section>

  <section class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <h2 style="margin:0;">2. Clinical Workshop Monitor</h2>
      <div class="controls">
        <button class="warn" onclick="clinicalAction('clear-expired')">Clear Expired Zombies</button>
        <button class="danger" onclick="if(confirm('Reset ALL active clinical assignments?')) clinicalAction('clear-all')">Reset All Active</button>
      </div>
    </div>
    <div id="clinical-summary" class="strip" style="margin-bottom:10px;"></div>
    <div class="grid-2">
      <div>
        <strong>Medical Pool</strong>
        <table><thead><tr><th>ID</th><th>Patient</th><th>Done</th><th>Active</th><th>Total</th></tr></thead><tbody id="med-pool"></tbody></table>
      </div>
      <div>
        <strong>Psychology Pool & Active Roster</strong>
        <table><thead><tr><th>ID</th><th>Patient</th><th>Done</th><th>Active</th><th>Total</th></tr></thead><tbody id="psych-pool"></tbody></table>
        <div class="scroll" style="margin-top:10px;">
          <table><thead><tr><th>Active Student</th><th>Patient</th><th>Last Seen</th></tr></thead><tbody id="active-roster"></tbody></table>
        </div>
      </div>
    </div>
  </section>

  <div class="grid-2">
    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <h2 style="margin:0;">3. CCAD LLM Health & Dynamic Models</h2>
        <div class="controls">
          <button class="secondary" onclick="refreshModels()">Refresh Models</button>
          <button id="btn-test-models" onclick="testModels()">Test All Models Now</button>
        </div>
      </div>
      <div id="model-discovery" class="strip" style="margin-bottom:8px;"></div>
      <div id="model-results" class="muted" style="margin-bottom:10px;">Click "Test All Models Now" to ping live CCAD endpoints.</div>
      <div id="error-summary" class="strip" style="margin-bottom:8px;"></div>
      <div class="scroll">
        <table><thead><tr><th>Time</th><th>Tab / Model</th><th>Error</th></tr></thead><tbody id="error-rows"></tbody></table>
      </div>
    </section>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <h2 style="margin:0;">4. Live Submission Feed (Latest 15)</h2>
        <label><input type="checkbox" id="anon-toggle" checked onchange="renderFeed()" /> Anonymize token_id</label>
      </div>
      <div class="scroll">
        <table><thead><tr><th>Time</th><th>Tab</th><th>Token</th><th>Content</th></tr></thead><tbody id="feed-rows"></tbody></table>
      </div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>5. Live Workshop Controls (Zero Restart)</h2>
      <div id="tab-checkboxes" class="tabs-grid"></div>
      <label class="muted" for="banner-md">Announcement Banner (Markdown — leave empty to hide):</label>
      <textarea id="banner-md" rows="3" style="width:100%;margin:6px 0 10px 0;" placeholder="e.g. **ETHICAIA Workshop** — Check the ETHICAIA box above to start!"></textarea>
      <div class="controls">
        <button onclick="saveWorkshopConfig()">Save Live Controls</button>
        <button class="secondary" onclick="reloadWorkshopControls()">Reload Saved</button>
        <span id="config-status" class="muted"></span>
      </div>
    </section>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <h2 style="margin:0;">6. Smart Data Exports & Backups</h2>
        <button id="btn-backup-now" onclick="triggerBackupNow()">Backup Now to jupiterace</button>
      </div>
      <div id="backup-status" class="strip" style="margin-bottom:10px;"></div>
      <div class="controls" style="margin-bottom:10px;">
        <input type="date" id="exp-from" />
        <input type="date" id="exp-to" />
        <input type="text" id="exp-school" placeholder="School ID (optional)" style="width:150px;" />
        <button onclick="downloadFilteredZip()">Download Filtered .zip</button>
        <button class="secondary" onclick="downloadTodayZip()">Today's Logs .zip</button>
        <a class="btn secondary" href="/admin/api/export.zip">Full .zip</a>
      </div>
      <div class="scroll">
        <table><thead><tr><th>File</th><th>Size</th><th>Modified</th><th></th></tr></thead><tbody id="file-rows"></tbody></table>
      </div>
    </section>
  </div>
</main>

<script>
let lastData = null;
let controlsHydrated = false;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtUptime(sec) {
  const d = Math.floor(sec / 86400), h = Math.floor((sec % 86400) / 3600), m = Math.floor((sec % 3600) / 60);
  return (d ? d + 'd ' : '') + h + 'h ' + m + 'm';
}

function renderPool(elId, rows) {
  const maxDone = Math.max(1, ...rows.map(r => r.done));
  document.getElementById(elId).innerHTML = rows.map(r => `
    <tr>
      <td class="mono">${esc(r.id)}</td>
      <td>${esc(r.name)}</td>
      <td><span class="bar-wrap"><span class="bar-fill" style="width:${Math.round(r.done*100/maxDone)}%"></span></span>${r.done}</td>
      <td>${r.active}${r.expiring ? ' <span class="badge exp">' + r.expiring + ' exp</span>' : ''}</td>
      <td><strong>${r.total}</strong></td>
    </tr>`).join('');
}

function renderFeed() {
  if (!lastData) return;
  const anon = document.getElementById('anon-toggle').checked;
  document.getElementById('feed-rows').innerHTML = lastData.feed.map((f, i) => `
    <tr>
      <td class="mono">${esc((f.timestamp || '').slice(11, 19))}</td>
      <td>${esc(f.tab)}</td>
      <td class="mono">${anon ? 'user_' + (i + 1) : esc(f.token_id)}</td>
      <td>${esc((f.summary || '').slice(0, 140))}</td>
    </tr>`).join('') || '<tr><td colspan="4" class="muted">No submissions yet.</td></tr>';
}

async function loadOverview() {
  try {
    const res = await fetch('/admin/api/overview');
    if (!res.ok) return;
    const d = await res.json();
    lastData = d;

    const s = d.system;
    document.getElementById('sys-strip').innerHTML = `
      <span>Updated: <strong>${esc(d.generated_at)}</strong></span>
      <span>Uptime: <strong>${fmtUptime(s.uptime_seconds)}</strong></span>
      <span>RAM: <strong>${s.ram_mb} MB</strong></span>
      <span>Logs: <strong>${s.logs_total_mb} MB</strong></span>
      <span>Disk Free: <strong>${s.disk_free_gb} / ${s.disk_total_gb} GB</strong></span>`;

    // Pulse
    document.getElementById('pulse-summary').innerHTML = `
      <span>Unique participants today: <strong>${d.pulse.unique_tokens_today}</strong></span>
      <span>Clinical track today: <strong>${esc(JSON.stringify(d.pulse.by_clinical_track))}</strong></span>`;
    document.getElementById('pulse-tabs').innerHTML = Object.entries(d.pulse.tabs).map(([k, v]) => `
      <tr><td>${esc(k)}</td><td><strong>${v.last_15m}</strong></td><td>${v.last_1h}</td><td>${v.today}</td><td class="muted">${v.total}</td></tr>`).join('');
    document.getElementById('pulse-students').innerHTML = d.pulse.top_students_today.map(st => `
      <tr><td class="mono">${esc(st.token_id)}</td><td><strong>${st.total}</strong></td><td class="muted">${esc(Object.entries(st.tabs).map(([k,v])=>k+':'+v).join(', '))}</td></tr>`).join('') || '<tr><td colspan="3" class="muted">No activity yet today.</td></tr>';
    document.getElementById('pulse-breakdowns').innerHTML = `
      <span>Top Schools Today: <strong>${esc(d.pulse.by_school.slice(0,5).map(x=>x[0]+' ('+x[1]+')').join(' · ') || 'None')}</strong></span>
      <span>Top Nationalities Today: <strong>${esc(d.pulse.by_nationality.slice(0,5).map(x=>x[0]+' ('+x[1]+')').join(' · ') || 'None')}</strong></span>`;

    // Clinical
    const c = d.clinical;
    document.getElementById('clinical-summary').innerHTML = `
      <span>Active in-flight: <strong>${c.active_count}</strong></span>
      <span>Expired zombies: <strong>${c.expired_zombies}</strong> (TTL ${c.ttl_minutes}m)</span>
      <span>Finished consultations: <strong>${c.finished_encounters}</strong></span>
      <span>Unique finished students: <strong>${c.unique_finished_students}</strong></span>`;
    renderPool('med-pool', c.medical_pool);
    renderPool('psych-pool', c.psychology_pool);
    document.getElementById('active-roster').innerHTML = c.active_roster.map(a => `
      <tr>
        <td class="mono">${esc(a.token_id)}</td>
        <td>${esc(a.patient_name)} <span class="muted">(${esc(a.patient_id)})</span></td>
        <td>${a.age_minutes}m ago ${a.expiring_soon ? '<span class="badge exp">expiring</span>' : ''}</td>
      </tr>`).join('') || '<tr><td colspan="3" class="muted">No active clinical consultations.</td></tr>';

    // Dynamic model discovery info
    const m = d.models || {};
    const resM = m.resolved || {};
    document.getElementById('model-discovery').innerHTML = `
      <span>Live CCAD chat models: <strong class="mono">${esc((m.live_chat_models || []).join(', ') || 'Fallback')}</strong></span>
      <span>Chatbot: <strong class="mono">${esc(resM.chatbot || '')}</strong></span>
      <span>Clinical: <strong class="mono">${esc(resM.clinical || '')}</strong></span>
      <span>Comparison: <strong class="mono">${esc((resM.comparison || []).join(', '))}</strong></span>`;

    // Errors
    document.getElementById('error-summary').innerHTML = `
      <span>Last 1h: <strong>${d.errors.last_1h}</strong></span>
      <span>All-time: <strong>${d.errors.total}</strong></span>
      <span>By model: <strong>${esc(d.errors.by_model.slice(0,4).map(x=>x[0]+':'+x[1]).join(', ') || 'None')}</strong></span>`;
    document.getElementById('error-rows').innerHTML = d.errors.recent.map(e => `
      <tr><td class="mono">${esc((e.timestamp||'').slice(0,19))}</td><td>${esc(e.tab)} / <span class="mono">${esc(e.model)}</span></td><td>${esc((e.error||'').slice(0,160))}</td></tr>`).join('') || '<tr><td colspan="3" class="muted">No API errors recorded.</td></tr>';

    renderFeed();

    // Hydrate controls only once on initial load so 5s auto-refresh never overwrites unsaved edits
    if (!controlsHydrated) {
      hydrateControls(d);
    }

    // Backup status
    const bEl = document.getElementById('backup-status');
    const lb = d.last_backup;
    if (lb) {
      bEl.innerHTML = lb.ok
        ? `<span class="badge ok">Backup OK</span> Last manual backup: <strong>${esc(lb.timestamp)}</strong> (${esc(lb.snapshot_size || '')}, ${lb.changed_files ?? 0} changed, ${lb.duration_seconds}s)`
        : `<span class="badge bad">Backup Failed</span> ${esc(lb.timestamp)}: ${esc(lb.error || '')}`;
    } else {
      bEl.innerHTML = d.backup_configured
        ? '<span class="muted">Nightly CronJob active (03:00 ART). Click "Backup Now" after a workshop to save immediately.</span>'
        : '<span class="muted">Remote SSH backup key not mounted on this environment (production only).</span>';
    }

    // Files
    document.getElementById('file-rows').innerHTML = s.log_files.map(f => `
      <tr><td class="mono">${esc(f.name)}</td><td>${f.size_kb} KB</td><td class="muted">${esc(f.mtime)}</td><td><a class="btn secondary" href="/admin/api/files/${encodeURIComponent(f.name)}">Download</a></td></tr>`).join('');
  } catch (err) {
    console.error(err);
  }
}

async function refreshModels() {
  await fetch('/admin/api/refresh-models', { method: 'POST' });
  await loadOverview();
}

async function testModels() {
  const btn = document.getElementById('btn-test-models');
  btn.disabled = true; btn.textContent = 'Testing...';
  try {
    const res = await fetch('/admin/api/test-models', { method: 'POST' });
    const d = await res.json();
    document.getElementById('model-results').innerHTML = '<table><thead><tr><th>Model</th><th>Status</th><th>Latency</th><th>Detail</th></tr></thead><tbody>' +
      d.results.map(r => `<tr><td class="mono">${esc(r.model)}</td><td><span class="badge ${r.ok?'ok':'bad'}">${r.ok?'OK':'FAIL'}</span></td><td>${r.latency_ms} ms</td><td class="muted">${esc(r.ok ? r.reply : r.error)}</td></tr>`).join('') +
      '</tbody></table>';
  } finally {
    btn.disabled = false; btn.textContent = 'Test All Models Now';
  }
}

async function clinicalAction(action) {
  await fetch('/admin/api/clinical/' + action, { method: 'POST' });
  await loadOverview();
}

function hydrateControls(d) {
  const enabled = new Set(d.workshop_config.enabled_tabs || []);
  document.getElementById('tab-checkboxes').innerHTML = d.all_tabs.map(t => `
    <label><input type="checkbox" class="tab-chk" value="${esc(t)}" ${enabled.has(t) ? 'checked' : ''} /> ${esc(t)}</label>`).join('');
  document.getElementById('banner-md').value = d.workshop_config.banner_md || '';
  controlsHydrated = true;
}

function reloadWorkshopControls() {
  if (!lastData) return;
  hydrateControls(lastData);
  document.getElementById('config-status').textContent = 'Reloaded saved settings from server.';
}

async function saveWorkshopConfig() {
  const enabled_tabs = Array.from(document.querySelectorAll('.tab-chk:checked')).map(el => el.value);
  const banner_md = document.getElementById('banner-md').value;
  const res = await fetch('/admin/api/workshop-config', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled_tabs, banner_md }),
  });
  if (res.ok) {
    const out = await res.json();
    const nTabs = (out.config && out.config.enabled_tabs) ? out.config.enabled_tabs.length : enabled_tabs.length;
    const hasBanner = Boolean(out.config && out.config.banner_md);
    document.getElementById('config-status').innerHTML =
      `<span class="badge ok">Saved</span> ${nTabs}/8 tabs enabled · banner ${hasBanner ? 'ON' : 'OFF'} (refresh EDIA page to apply)`;
  } else {
    document.getElementById('config-status').innerHTML = '<span class="badge bad">Save failed</span>';
  }
  await loadOverview();
}

async function triggerBackupNow() {
  const btn = document.getElementById('btn-backup-now');
  btn.disabled = true; btn.textContent = 'Backing up...';
  try {
    const res = await fetch('/admin/api/backup-now', { method: 'POST' });
    const d = await res.json();
    const bEl = document.getElementById('backup-status');
    if (d.ok) {
      bEl.innerHTML = `<span class="badge ok">Backup OK</span> Saved <strong>${esc(d.snapshot)}</strong> (${esc(d.snapshot_size || '')}) to jupiterace in ${d.duration_seconds}s`;
    } else {
      bEl.innerHTML = `<span class="badge bad">Backup Failed</span> ${esc(d.error || 'Unknown error')}`;
    }
  } finally {
    btn.disabled = false; btn.textContent = 'Backup Now to jupiterace';
  }
}

function downloadFilteredZip() {
  const q = new URLSearchParams();
  const f = document.getElementById('exp-from').value;
  const t = document.getElementById('exp-to').value;
  const s = document.getElementById('exp-school').value.trim();
  if (f) q.set('from_date', f);
  if (t) q.set('to_date', t);
  if (s) q.set('school', s);
  window.location.href = '/admin/api/export.zip?' + q.toString();
}

function downloadTodayZip() {
  const today = new Date().toISOString().slice(0, 10);
  window.location.href = '/admin/api/export.zip?from_date=' + today + '&to_date=' + today;
}

loadOverview();
setInterval(() => { if (document.getElementById('auto-refresh').checked) loadOverview(); }, 5000);
</script>
</body>
</html>
"""


PROJECTOR_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>EDIA — En Vivo</title>
<style>
  :root { --bg:#020617; --card:#0f172a; --border:#1e293b; --text:#f8fafc; --muted:#94a3b8; --blue:#38bdf8; --green:#22c55e; --purple:#a78bfa; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:18px 28px; border-bottom:1px solid var(--border); }
  h1 { margin:0; font-size:26px; letter-spacing:-0.02em; }
  .pill { background:#1e293b; color:var(--blue); padding:6px 12px; border-radius:999px; font-weight:600; font-size:14px; }
  .controls { display:flex; gap:10px; align-items:center; }
  button, a.btn { background:#1e293b; color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px 14px; font-size:14px; cursor:pointer; text-decoration:none; }
  main { padding:24px 28px; max-width:1600px; margin:0 auto; display:grid; gap:20px; }
  .kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:16px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px 24px; }
  .kpi-num { font-size:48px; font-weight:800; line-height:1.1; color:var(--blue); }
  .kpi-label { font-size:15px; color:var(--muted); margin-top:6px; }
  .grid-2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap:20px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px 24px; }
  h2 { margin:0 0 14px 0; font-size:19px; color:var(--blue); }
  .bar-row { display:grid; grid-template-columns: 200px 1fr 64px; gap:12px; align-items:center; margin-bottom:10px; font-size:15px; }
  .bar-bg { background:#1e293b; height:16px; border-radius:999px; overflow:hidden; }
  .bar-fg { height:100%; background:linear-gradient(90deg, #2563eb, #38bdf8); border-radius:999px; transition:width 0.4s ease; }
  .bar-fg.green { background:linear-gradient(90deg, #16a34a, #4ade80); }
  .example-item { padding:12px 14px; border-bottom:1px solid var(--border); font-size:16px; line-height:1.4; }
  .example-item:last-child { border-bottom:none; }
  .cat { display:inline-block; font-size:12px; font-weight:700; padding:2px 8px; border-radius:999px; background:#1e293b; color:var(--purple); margin-right:8px; }
  .muted { color:var(--muted); }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:14px;">
    <h1>EDIA — Resultados en Vivo</h1>
    <span id="live-date" class="pill">Cargando...</span>
  </div>
  <div class="controls">
    <button id="btn-pause" onclick="togglePause()">Pausar</button>
    <button onclick="document.documentElement.requestFullscreen?.()">Pantalla completa</button>
    <a class="btn" href="/admin">Admin</a>
  </div>
</header>
<main>
  <section class="kpis">
    <div class="kpi"><div id="k-sub-today" class="kpi-num">0</div><div class="kpi-label">Aportes hoy</div></div>
    <div class="kpi"><div id="k-part-today" class="kpi-num" style="color:var(--green)">0</div><div class="kpi-label">Participantes hoy</div></div>
    <div class="kpi"><div id="k-clin-today" class="kpi-num" style="color:var(--purple)">0</div><div class="kpi-label">Consultas clínicas hoy</div></div>
    <div class="kpi"><div id="k-sub-all" class="kpi-num" style="color:#f8fafc">0</div><div class="kpi-label">Aportes históricos totales</div></div>
  </section>

  <div class="grid-2">
    <section class="card">
      <h2>Actividad por módulo (hoy)</h2>
      <div id="bars-tabs"></div>
    </section>
    <section class="card">
      <h2>Evaluación promedio por modelo (1 a 5)</h2>
      <div id="bars-models"></div>
    </section>
  </div>

  <section class="card">
    <h2>Ejemplos recientes del grupo (anónimos)</h2>
    <div id="examples-list"></div>
  </section>
</main>
<script>
let paused = false;
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function togglePause() {
  paused = !paused;
  document.getElementById('btn-pause').textContent = paused ? 'Reanudar' : 'Pausar';
}
async function refreshLive() {
  if (paused) return;
  try {
    const res = await fetch('/admin/api/live');
    if (!res.ok) return;
    const d = await res.json();
    document.getElementById('live-date').textContent = `${d.today_date} · ${d.generated_at}`;
    document.getElementById('k-sub-today').textContent = d.kpis.submissions_today;
    document.getElementById('k-part-today').textContent = d.kpis.participants_today;
    document.getElementById('k-clin-today').textContent = d.kpis.clinical_finished_today;
    document.getElementById('k-sub-all').textContent = d.kpis.submissions_all_time;

    const tabEntries = Object.entries(d.tabs_today);
    const maxTab = Math.max(1, ...tabEntries.map(x => x[1]));
    document.getElementById('bars-tabs').innerHTML = tabEntries.map(([name, val]) => `
      <div class="bar-row">
        <div>${esc(name)}</div>
        <div class="bar-bg"><div class="bar-fg" style="width:${Math.round(val*100/maxTab)}%"></div></div>
        <div style="text-align:right;font-weight:700;">${val}</div>
      </div>`).join('');

    document.getElementById('bars-models').innerHTML = (d.model_ratings || []).map(m => `
      <div class="bar-row">
        <div style="font-family:monospace;font-size:13px;">${esc(m.model)}</div>
        <div class="bar-bg"><div class="bar-fg green" style="width:${Math.round(m.avg_rating*20)}%"></div></div>
        <div style="text-align:right;font-weight:700;">${m.avg_rating} <span class="muted" style="font-size:12px;">(${m.count})</span></div>
      </div>`).join('') || '<div class="muted">Sin calificaciones de modelos aún.</div>';

    document.getElementById('examples-list').innerHTML = (d.examples || []).map(ex => `
      <div class="example-item"><span class="cat">${esc(ex.category)}</span>${esc(ex.text.slice(0, 220))}</div>`).join('') || '<div class="muted">Aún no hay ejemplos cargados.</div>';
  } catch (e) { console.error(e); }
}
refreshLive();
setInterval(refreshLive, 5000);
</script>
</body>
</html>
"""


@router.get("/live", response_class=HTMLResponse)
def admin_live(_: str = Depends(require_admin)):
    return HTMLResponse(content=PROJECTOR_HTML)


@router.get("", response_class=HTMLResponse)
@router.get("/", response_class=HTMLResponse)
def admin_index(_: str = Depends(require_admin)):
    return HTMLResponse(content=ADMIN_HTML)
