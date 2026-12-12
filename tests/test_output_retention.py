"""Output retention: redacted PDFs and reports (the report contains PII
spans by design) are deleted after OUTPUT_TTL_SECONDS; downloads work
before that and return a clear expiry message afterwards."""
import os
import time

import app.api as api_module
from app.api import sweep_outputs


def _make_file(path, age_seconds):
    with open(path, "wb") as f:
        f.write(b"x")
    old = time.time() - age_seconds
    os.utime(path, (old, old))


def test_sweeper_deletes_only_expired_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(api_module, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 3600)
    os.makedirs(tmp_path / "uploads")

    fresh = tmp_path / "doc_redacted.pdf"
    old_pdf = tmp_path / "old_redacted.pdf"
    old_report = tmp_path / "old_report.md"  # the PII-containing human-review report
    for p, age in ((fresh, 100), (old_pdf, 7200), (old_report, 7200)):
        _make_file(str(p), age)

    deleted = sweep_outputs()
    assert os.path.isfile(fresh), "fresh output must survive"
    assert not os.path.exists(old_pdf), "expired redacted pdf must be deleted"
    assert not os.path.exists(old_report), "expired report (PII spans) must be deleted"
    assert len(deleted) == 2


def test_download_expired_message(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api_module, "OUTPUT_DIR", str(tmp_path))
    client = TestClient(api_module.app)
    r = client.get("/download/definitely_missing.pdf")
    assert r.status_code == 410
    assert "expired" in r.json()["detail"].lower()
