"""Upload lifecycle: the uploaded original (which contains the very PII the
tool exists to remove) must be deleted after the response is sent, while the
redacted output stays downloadable. Tests mock the pipeline itself - what is
under test is the retention behaviour, not detection."""
import os
from unittest.mock import patch

import pymupdf
import pytest
from fastapi.testclient import TestClient

import app.api as api_module


@pytest.fixture
def client():
    return TestClient(api_module.app)


def _tiny_pdf_bytes():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), "test document", fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_upload_deleted_and_output_downloadable(client, tmp_path, monkeypatch):
    """run_pipeline is faked to produce a real output file; the test then
    checks the two retention rules: upload gone, output served."""
    out_pdf = tmp_path / "out_redacted.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(out_pdf))
    doc.close()

    created_outputs = []

    def fake_run_pipeline(input_path):
        # emulate the pipeline writing its redacted output into OUTPUT_DIR
        output_path = os.path.join(api_module.OUTPUT_DIR, "fake_redacted.pdf")
        with open(str(out_pdf), "rb") as src, open(output_path, "wb") as dst:
            dst.write(src.read())
        created_outputs.append(output_path)
        return {"report": {"output_path": output_path, "status": "done"}}

    monkeypatch.setattr("app.api.run_pipeline", fake_run_pipeline)
    # run_in_threadpool is imported into app.api's namespace at module level;
    # make it synchronous for the test.

    async def sync_threadpool(fn, *args):
        return fn(*args)

    monkeypatch.setattr(api_module, "run_in_threadpool", sync_threadpool)

    response = client.post("/redact", files={"file": ("doc.pdf", _tiny_pdf_bytes(), "application/pdf")})
    assert response.status_code == 200

    download_url = response.json()["download_url"]

    # uploads dir must not retain the original - background task has run by
    # the time the TestClient returns the response.
    uploads = os.listdir(api_module.UPLOAD_DIR) if os.path.isdir(api_module.UPLOAD_DIR) else []
    leftover_uploads = [f for f in uploads if f.endswith(".pdf")]
    assert leftover_uploads == [], f"uploaded original still on disk: {leftover_uploads}"

    dl = client.get(download_url)
    assert dl.status_code == 200
    assert dl.content[:5] == b"%PDF-"

    for p in created_outputs:
        os.remove(p)
