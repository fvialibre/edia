"""Thread-safe log appenders and mtime-invalidated in-memory caches for EDIA."""

import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, threading.Lock] = {}

# Maps normalized path -> (mtime_ns, size, list_of_dicts)
_JSONL_CACHE: Dict[str, Tuple[int, int, List[Dict[str, Any]]]] = {}

_ADMIN_DIV_LOCK = threading.Lock()
_ADMIN_DIV_BY_COUNTRY: Optional[Dict[str, List[str]]] = None


def _get_lock(path: str) -> threading.Lock:
    norm = os.path.abspath(path)
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(norm)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[norm] = lock
        return lock


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Thread-safely append one JSON object line and keep the in-memory cache warm."""
    norm = os.path.abspath(path)
    lock = _get_lock(norm)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        parent = os.path.dirname(norm)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(norm, "a+", encoding="utf-8") as f:
            f.write(line)
        try:
            st = os.stat(norm)
            cached = _JSONL_CACHE.get(norm)
            if cached is not None:
                cached[2].append(record)
                _JSONL_CACHE[norm] = (st.st_mtime_ns, st.st_size, cached[2])
        except OSError:
            _JSONL_CACHE.pop(norm, None)


def append_csv_row(path: str, row: Dict[str, Any]) -> None:
    """Thread-safely append one row to a CSV file (creating header if missing)."""
    norm = os.path.abspath(path)
    lock = _get_lock(norm)
    with lock:
        parent = os.path.dirname(norm)
        if parent:
            os.makedirs(parent, exist_ok=True)
        write_header = not os.path.exists(norm) or os.path.getsize(norm) == 0
        pd.DataFrame([row]).to_csv(norm, mode="a", header=write_header, index=False)


def read_jsonl_records(path: str) -> List[Dict[str, Any]]:
    """Return parsed dicts from a JSONL file using an mtime+size validated cache."""
    norm = os.path.abspath(path)
    lock = _get_lock(norm)
    with lock:
        if not os.path.exists(norm):
            _JSONL_CACHE.pop(norm, None)
            return []
        try:
            st = os.stat(norm)
        except OSError:
            return []
        if st.st_size == 0:
            _JSONL_CACHE[norm] = (st.st_mtime_ns, 0, [])
            return []

        cached = _JSONL_CACHE.get(norm)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return list(cached[2])

        records: List[Dict[str, Any]] = []
        with open(norm, "r", encoding="utf-8") as f:
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                    if isinstance(obj, dict):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue

        _JSONL_CACHE[norm] = (st.st_mtime_ns, st.st_size, records)
        return list(records)


def read_jsonl_df(path: str) -> pd.DataFrame:
    """Return a DataFrame backed by read_jsonl_records (empty DataFrame if missing)."""
    records = read_jsonl_records(path)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def get_administrative_divisions(countries, json_path: str = "data/global_administrative_division.json") -> List[str]:
    """Cached lookup of administrative divisions for one country string or a list of countries."""
    global _ADMIN_DIV_BY_COUNTRY
    if not countries:
        return []
    country_list = [countries] if isinstance(countries, str) else list(countries)

    with _ADMIN_DIV_LOCK:
        if _ADMIN_DIV_BY_COUNTRY is None:
            mapping: Dict[str, List[str]] = {}
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for row in raw:
                    name = row.get("name")
                    if not name:
                        continue
                    divs = sorted({
                        f"{d['name']} ({name})"
                        for d in (row.get("AD") or [])
                        if isinstance(d, dict) and d.get("name")
                    })
                    mapping[name] = divs
            except Exception as e:
                print(f"Error reading administrative divisions from {json_path}: {e}")
            _ADMIN_DIV_BY_COUNTRY = mapping
        index = _ADMIN_DIV_BY_COUNTRY

    if len(country_list) == 1:
        return list(index.get(country_list[0], []))

    combined = set()
    for c in country_list:
        combined.update(index.get(c, []))
    return sorted(combined)
