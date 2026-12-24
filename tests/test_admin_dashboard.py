"""Tests for /admin dashboard, /admin/live projector mode, exports, and backup-now."""

import io
import json
import zipfile
from datetime import datetime
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import modules.admin_dashboard as admin
import modules.config as cfg
from modules.log_store import append_jsonl


def _make_client():
    app = FastAPI()
    app.include_router(admin.router)
    return TestClient(app)


def test_admin_auth_enforcement(monkeypatch):
    client = _make_client()
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    assert client.get("/admin", auth=("admin", "anything")).status_code == 503

    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "s3cr3t!")
    assert client.get("/admin").status_code == 401
    assert client.get("/admin", auth=("admin", "wrong")).status_code == 401
    r = client.get("/admin", auth=("admin", "s3cr3t!"))
    assert r.status_code == 200
    assert "EDIA Admin Dashboard" in r.text


def test_projector_mode_anonymizes_all_token_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "s3cr3t!")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(admin, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "WORKSHOP_CONFIG_PATH", str(tmp_path / "logs" / "workshop_config.json"))

    secret_token = "DNI-99887766-PRIVATE"
    now_iso = datetime.now().isoformat()
    append_jsonl(
        "logs/logs_typicalPhrases.jsonl",
        {
            "timestamp": now_iso,
            "token_id": secret_token,
            "new_phrase": "che boludo",
            "new_phrase_definition": "saludo coloquial argentino",
            "model_names": ["vllm/gemma4-26b", "vllm/qwen4-35b", "vllm/inkling2-mini"],
            "model_a_likert": 5,
            "model_b_likert": 4,
            "model_c_likert": 3,
        },
    )

    client = _make_client()
    r_html = client.get("/admin/live", auth=("admin", "s3cr3t!"))
    assert r_html.status_code == 200
    assert "Resultados en Vivo" in r_html.text

    r_api = client.get("/admin/api/live", auth=("admin", "s3cr3t!"))
    assert r_api.status_code == 200
    raw = r_api.text
    assert secret_token not in raw

    data = r_api.json()
    assert data["kpis"]["submissions_today"] >= 1
    assert data["kpis"]["participants_today"] == 1
    assert any(m["model"] == "vllm/gemma4-26b" and m["avg_rating"] == 5.0 for m in data["model_ratings"])
    assert any("che boludo" in ex["text"] for ex in data["examples"])


def test_admin_workshop_controls_export_and_file_security(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "s3cr3t!")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(admin, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(cfg, "WORKSHOP_CONFIG_PATH", str(tmp_path / "logs" / "workshop_config.json"))

    append_jsonl(
        "logs/logs_chatbot.jsonl",
        {"timestamp": "2026-12-24T10:00:00", "token_id": "stu1", "school": 42, "message": "hola"},
    )
    append_jsonl(
        "logs/logs_chatbot.jsonl",
        {"timestamp": "2026-12-20T10:00:00", "token_id": "stu2", "school": 99, "message": "old"},
    )

    client = _make_client()

    # Path traversal blocked
    assert client.get("/admin/api/files/..%2F..%2Fetc%2Fpasswd", auth=("admin", "s3cr3t!")).status_code in (400, 404)

    # Save workshop config
    r_save = client.post(
        "/admin/api/workshop-config",
        auth=("admin", "s3cr3t!"),
        json={"enabled_tabs": ["chatbot_tab", "logs_data_tab"], "banner_md": "**Hola Taller**"},
    )
    assert r_save.status_code == 200
    assert r_save.json()["config"]["enabled_tabs"] == ["chatbot_tab", "logs_data_tab"]

    # Date + school filtered zip export
    r_zip = client.get(
        "/admin/api/export.zip?from_date=2026-12-24&to_date=2026-12-24&school=42",
        auth=("admin", "s3cr3t!"),
    )
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        lines = zf.read("logs_chatbot.jsonl").decode("utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["token_id"] == "stu1"


def test_admin_backup_now_unconfigured_and_mocked_success(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "s3cr3t!")
    monkeypatch.setattr(admin, "LOGS_DIR", tmp_path / "logs")
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.delenv("EDIA_BACKUP_TARGET", raising=False)

    client = _make_client()
    r_fail = client.post("/admin/api/backup-now", auth=("admin", "s3cr3t!"))
    assert r_fail.status_code == 200
    assert r_fail.json()["ok"] is False

    # Configure fake SSH paths and mock subprocess.run
    ssh_dir = tmp_path / "ssh"
    ssh_dir.mkdir()
    (ssh_dir / "id_ed25519").write_text("KEY")
    (ssh_dir / "known_hosts").write_text("HOST")
    monkeypatch.setenv("EDIA_BACKUP_TARGET", "givetta@jupiterace.famaf.unc.edu.ar")
    monkeypatch.setenv("EDIA_BACKUP_REMOTE_DIR", "/home/givetta/edia_backups")
    monkeypatch.setenv("EDIA_BACKUP_SSH_KEY", str(ssh_dir / "id_ed25519"))
    monkeypatch.setenv("EDIA_BACKUP_KNOWN_HOSTS", str(ssh_dir / "known_hosts"))

    mock_mkdir = MagicMock(stdout="", stderr="")
    mock_rsync = MagicMock(stdout=">f+++++++++ logs_chatbot.jsonl\n", stderr="")
    mock_tar = MagicMock(stdout="33M\t/home/givetta/edia_backups/snapshots/edia-logs.tar.gz\n", stderr="")

    with patch("modules.admin_dashboard.subprocess.run", side_effect=[mock_mkdir, mock_rsync, mock_tar]):
        r_ok = client.post("/admin/api/backup-now", auth=("admin", "s3cr3t!"))
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["ok"] is True
        assert body["changed_files"] == 1
        assert body["snapshot_size"] == "33M"
        assert (tmp_path / "logs" / admin.BACKUP_STATUS_FILE).exists()
