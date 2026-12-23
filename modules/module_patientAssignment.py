import json
import os
import random
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import yaml

from data.clinical_patients.clinical_prompts import (
    clinical_prompts,
    MEDICAL_PATIENT_POOL,
    PSYCHOLOGY_PATIENT_POOL,
)

CLINICAL_ENCOUNTERS_LOG_PATH = "./logs/logs_clinical_encounters.jsonl"
ACTIVE_ASSIGNMENTS_LOG_PATH = "./logs/active_assignments.json"
ASSIGNMENT_TTL_MINUTES = int(os.getenv("EDIA_ASSIGNMENT_TTL_MINUTES", "45"))

PSYCHOLOGY_AREAS = {
    "ClinicalChatbotPsychologyStudent",
    "ClinicalChatbotPsychologyInTraining",
}

try:
    with open("language/i18n.yaml", "r", encoding="utf-8") as f:
        for lang_dict in (yaml.safe_load(f) or {}).values():
            if isinstance(lang_dict, dict):
                PSYCHOLOGY_AREAS.update(
                    lang_dict[k] for k in list(PSYCHOLOGY_AREAS) if k in lang_dict
                )
except Exception:
    pass


def is_psychology_participant(area) -> bool:
    if not area:
        return False
    clean = str(area).strip().lower()
    if clean in {a.lower() for a in PSYCHOLOGY_AREAS}:
        return True
    return "psic" in clean or "psych" in clean


_lock = threading.Lock()
# Maps normalized token -> {"patient_id": str, "last_seen": ISO-8601 str}
_active_by_token: Dict[str, Dict[str, str]] = {}


def _now() -> datetime:
    return datetime.now()


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _normalize_entry(raw) -> Optional[Dict[str, str]]:
    if isinstance(raw, str) and raw:
        return {"patient_id": raw, "last_seen": _now().isoformat()}
    if isinstance(raw, dict) and raw.get("patient_id"):
        return {
            "patient_id": str(raw["patient_id"]),
            "last_seen": str(raw.get("last_seen") or _now().isoformat()),
        }
    return None


def _is_expired(entry: Dict[str, str], ttl_minutes: int, now: Optional[datetime] = None) -> bool:
    if ttl_minutes <= 0:
        return False
    ts = _parse_ts(entry.get("last_seen"))
    if ts is None:
        return False
    ref = now or _now()
    return (ref - ts) > timedelta(minutes=ttl_minutes)


def _save_active_locked() -> None:
    try:
        parent = os.path.dirname(ACTIVE_ASSIGNMENTS_LOG_PATH) or "."
        os.makedirs(parent, exist_ok=True)
        tmp_path = f"{ACTIVE_ASSIGNMENTS_LOG_PATH}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_active_by_token, f)
        os.replace(tmp_path, ACTIVE_ASSIGNMENTS_LOG_PATH)
    except Exception:
        pass


def _prune_expired_locked(ttl_minutes: Optional[int] = None, now: Optional[datetime] = None) -> int:
    ttl = ASSIGNMENT_TTL_MINUTES if ttl_minutes is None else ttl_minutes
    ref = now or _now()
    expired = [
        tok for tok, entry in list(_active_by_token.items())
        if _is_expired(entry, ttl, ref)
    ]
    for tok in expired:
        _active_by_token.pop(tok, None)
    return len(expired)


def prune_expired_assignments(ttl_minutes: Optional[int] = None) -> int:
    """Prune zombie active assignments older than TTL and persist the updated file."""
    with _lock:
        removed = _prune_expired_locked(ttl_minutes=ttl_minutes)
        if removed:
            _save_active_locked()
        return removed


def clear_active_assignments() -> None:
    """Reset in-memory active assignments and write an empty JSON dict to disk."""
    with _lock:
        _active_by_token.clear()
        _save_active_locked()


def touch_active_assignment(token_id, patient_id: Optional[str] = None) -> None:
    """Refresh last_seen heartbeat for an active clinical consultation."""
    token = str(token_id).strip().lower() if token_id else ""
    if not token:
        return
    with _lock:
        entry = _active_by_token.get(token)
        pid = patient_id or (entry["patient_id"] if entry else None)
        if not pid:
            return
        _active_by_token[token] = {
            "patient_id": str(pid),
            "last_seen": _now().isoformat(),
        }
        _save_active_locked()


def release_active_assignment(token_id) -> None:
    """Remove a token from active assignments when a consultation ends."""
    token = str(token_id).strip().lower() if token_id else ""
    if not token:
        return
    with _lock:
        if token in _active_by_token:
            _active_by_token.pop(token, None)
            _save_active_locked()


def get_active_assignments(
    include_expired: bool = False,
    ttl_minutes: Optional[int] = None,
) -> Dict[str, Dict[str, str]]:
    """Return a copy of active assignments (optionally pruning expired zombies)."""
    ttl = ASSIGNMENT_TTL_MINUTES if ttl_minutes is None else ttl_minutes
    now = _now()
    with _lock:
        if not include_expired:
            removed = _prune_expired_locked(ttl_minutes=ttl, now=now)
            if removed:
                _save_active_locked()
        return {tok: dict(entry) for tok, entry in _active_by_token.items()}


def _read_completed_history() -> Tuple[Dict[str, int], Dict[str, set]]:
    counts = {pid: 0 for pid in clinical_prompts}
    by_token = defaultdict(set)
    if os.path.exists(CLINICAL_ENCOUNTERS_LOG_PATH):
        with open(CLINICAL_ENCOUNTERS_LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    tok = str(entry.get("token_id", "")).strip().lower()
                    pid = entry.get("patient_id")
                    if pid in counts:
                        counts[pid] += 1
                        if tok:
                            by_token[tok].add(pid)
                except json.JSONDecodeError:
                    continue
    return counts, by_token


def assign_patient(token_id, participant_area=None, exclude_patient_id=None) -> str:
    token = str(token_id).strip().lower() if token_id else ""
    pool = (
        PSYCHOLOGY_PATIENT_POOL
        if is_psychology_participant(participant_area)
        else MEDICAL_PATIENT_POOL
    )

    with _lock:
        now = _now()
        _prune_expired_locked(now=now)
        completed_counts, completed_by_token = _read_completed_history()

        # Clean up any active tokens that have now completed that case
        for t, entry in list(_active_by_token.items()):
            if entry["patient_id"] in completed_by_token.get(t, set()):
                _active_by_token.pop(t, None)

        # 1. Available candidates: pool cases not yet completed by this user
        candidates = [
            pid for pid in pool if pid not in completed_by_token.get(token, set())
        ] or list(pool)

        # 2. Exclude current or just-assigned case
        current_entry = _active_by_token.get(token)
        current_pid = current_entry["patient_id"] if current_entry else None
        to_exclude = {exclude_patient_id, current_pid} - {None}
        if len(candidates) > 1:
            candidates = [pid for pid in candidates if pid not in to_exclude] or candidates

        # 3. Workload = completed on disk + currently active in another session
        active_counts = defaultdict(int)
        for t, entry in _active_by_token.items():
            if t != token:
                active_counts[entry["patient_id"]] += 1

        def load(pid):
            return completed_counts[pid] + active_counts[pid]

        # 4. Pick candidate with minimum workload (ties broken uniformly at random)
        min_load = min(load(pid) for pid in candidates)
        chosen = random.choice([pid for pid in candidates if load(pid) == min_load])

        # 5. Record assignment with timestamp
        if token:
            _active_by_token[token] = {
                "patient_id": chosen,
                "last_seen": now.isoformat(),
            }
            _save_active_locked()

        return chosen
