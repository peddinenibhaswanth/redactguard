"""Runtime guard: redaction must refuse pymupdf >= 2 (layout regression -
text shifts into redaction rectangles), with a diagnostics-only env override."""
import pymupdf
import pytest

from app.redaction import redactor
from app.redaction.redactor import UnsupportedPymupdfVersion, assert_supported_pymupdf


def test_current_pinned_version_passes():
    assert_supported_pymupdf()  # must not raise in the pinned environment


def test_major_version_2_refused(monkeypatch):
    monkeypatch.setattr(pymupdf, "__version__", "2.2.0", raising=False)
    monkeypatch.delenv("REDACTGUARD_ALLOW_UNSUPPORTED_PYMUPDF", raising=False)
    with pytest.raises(UnsupportedPymupdfVersion, match="not supported"):
        assert_supported_pymupdf()


def test_major_version_2_override_allows(monkeypatch):
    monkeypatch.setattr(pymupdf, "__version__", "2.2.0", raising=False)
    monkeypatch.setenv("REDACTGUARD_ALLOW_UNSUPPORTED_PYMUPDF", "1")
    assert_supported_pymupdf()  # override path must not raise


def test_redact_pdf_calls_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(pymupdf, "__version__", "2.2.0", raising=False)
    monkeypatch.delenv("REDACTGUARD_ALLOW_UNSUPPORTED_PYMUPDF", raising=False)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), "some text", fontsize=11)
    src = str(tmp_path / "in.pdf")
    doc.save(src)
    doc.close()
    with pytest.raises(UnsupportedPymupdfVersion):
        redactor.redact_pdf(src, str(tmp_path / "out.pdf"), [])
