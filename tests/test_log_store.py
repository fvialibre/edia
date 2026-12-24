"""Unit and concurrency tests for modules/log_store.py."""

import json
import os
import threading
import time

import pandas as pd

from modules.log_store import (
    append_csv_row,
    append_jsonl,
    get_administrative_divisions,
    read_jsonl_df,
    read_jsonl_records,
)


def test_concurrent_append_jsonl_and_cache(tmp_path):
    log_file = tmp_path / "concurrent.jsonl"

    def worker(wid: int):
        for i in range(25):
            append_jsonl(str(log_file), {"worker": wid, "seq": i, "text": f"ñáé-{wid}-{i}"})

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    records = read_jsonl_records(str(log_file))
    assert len(records) == 250
    pairs = {(r["worker"], r["seq"]) for r in records}
    assert len(pairs) == 250

    df = read_jsonl_df(str(log_file))
    assert len(df) == 250


def test_read_jsonl_invalidates_cache_on_external_modification(tmp_path):
    log_file = tmp_path / "ext.jsonl"
    append_jsonl(str(log_file), {"v": 1})
    assert [r["v"] for r in read_jsonl_records(str(log_file))] == [1]

    # Modify externally (bypassing append_jsonl)
    time.sleep(0.02)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"v": 2}) + "\n")
    os.utime(log_file, None)

    assert [r["v"] for r in read_jsonl_records(str(log_file))] == [1, 2]


def test_read_jsonl_handles_missing_and_corrupt_lines(tmp_path):
    missing = tmp_path / "does_not_exist.jsonl"
    assert read_jsonl_records(str(missing)) == []
    assert read_jsonl_df(str(missing)).empty

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"ok": 1}\nnot-json\n\n{"ok": 2}\n', encoding="utf-8")
    assert read_jsonl_records(str(corrupt)) == [{"ok": 1}, {"ok": 2}]


def test_concurrent_append_csv_row(tmp_path):
    csv_file = tmp_path / "ws.csv"

    def worker(wid: int):
        for i in range(15):
            append_csv_row(str(csv_file), {"identity": f"id-{wid}", "attribute": f"attr-{i}"})

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    df = pd.read_csv(csv_file)
    assert len(df) == 90
    assert list(df.columns) == ["identity", "attribute"]


def test_get_administrative_divisions_cached():
    ar = get_administrative_divisions("Argentina")
    assert len(ar) >= 20
    assert any("Córdoba" in d or "Cordoba" in d for d in ar)

    multi = get_administrative_divisions(["Argentina", "Uruguay"])
    assert len(multi) > len(ar)
    assert get_administrative_divisions("") == []
