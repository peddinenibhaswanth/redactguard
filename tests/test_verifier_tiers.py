"""v2 verification tiers: geometric leftover audit (Tier 2) and channel audit
(Tier 3: metadata / XMP / embedded files). Each test injects one leak class
and asserts the verifier catches it; the clean-document test asserts no tier
false-alarms on a properly redacted file."""
import pymupdf
import pytest

from app.detection.base import FlaggedSpan, build_page_text_index, merge_bbox, spans_covering_range
from app.extraction.pdf_extractor import extract_pdf
from app.redaction.redactor import redact_pdf
from app.verification.verifier import verify_redaction

PII_TEXT = "Rajesh Mehta"


def _pdf_with_pii(tmp_path, name="in.pdf"):
    path = tmp_path / name
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), f"The loan was approved by {PII_TEXT} on behalf of the board.", fontsize=11)
    doc.set_metadata({"author": "test-suite", "title": "test"})
    doc.save(str(path))
    doc.close()
    return str(path)


def _redact_pii(tmp_path):
    """Properly redact the PII string; returns (out_path, rects, span)."""
    in_path = _pdf_with_pii(tmp_path)
    extracted = extract_pdf(in_path)
    page_text, ranges = build_page_text_index(extracted.spans, 0)
    idx = page_text.find(PII_TEXT)
    covering = spans_covering_range(ranges, idx, idx + len(PII_TEXT))
    span = FlaggedSpan(
        text=PII_TEXT, page_num=0, bbox=merge_bbox(covering), span_id="t1",
        category="name", confidence=1.0, source="test",
    )
    out_path = str(tmp_path / "redacted.pdf")
    rects = redact_pdf(in_path, out_path, [span])
    return out_path, rects


def test_clean_redaction_produces_no_alarm_any_tier(tmp_path):
    out_path, rects = _redact_pii(tmp_path)
    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)

    assert result["passed"] is True
    assert result["leftover_spans"] == []
    assert result["geometric_leaks"] == []
    assert result["metadata_leaks"] == []


def test_tier2_catches_partial_leftover_that_tier1_misses(tmp_path):
    """The documented blind spot of whole-string verification: redaction
    removed 'Mehta' but 'Rajesh' survives. The full string no longer matches
    so Tier 1 passes it - the geometric audit must not."""
    out_path, rects = _redact_pii(tmp_path)

    # Simulate a partial leftover: write 'Rajesh' back inside the redaction
    # rectangle (as if the glyph stripping had missed it).
    doc = pymupdf.open(out_path)
    page = doc[0]
    rect = pymupdf.Rect(rects[0]["bbox"])
    page.insert_text((rect.x0 + 1, rect.y1 - 2), "Rajesh", fontsize=11)
    doc.save(str(tmp_path / "partial.pdf"))
    doc.close()

    result = verify_redaction(str(tmp_path / "partial.pdf"), [PII_TEXT], redaction_rects=rects)

    assert result["leftover_spans"] == [], "full string must NOT match - this is the Tier-1 blind spot"
    assert result["passed"] is False
    assert len(result["geometric_leaks"]) > 0
    assert any(ch["char"] == "R" for ch in result["geometric_leaks"])


def test_tier3_catches_metadata_leak(tmp_path):
    out_path, rects = _redact_pii(tmp_path)

    doc = pymupdf.open(out_path)
    meta = doc.metadata
    meta["author"] = PII_TEXT
    doc.set_metadata(meta)
    doc.saveIncr()
    doc.close()

    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)
    assert result["passed"] is False
    assert "metadata[author]" in result["metadata_leaks"]


def test_tier3_catches_xmp_leak(tmp_path):
    out_path, rects = _redact_pii(tmp_path)

    doc = pymupdf.open(out_path)
    doc.set_xml_metadata(f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description><dc:creator xmlns:dc="http://purl.org/dc/elements/1.1/">{PII_TEXT}</dc:creator></rdf:Description></rdf:RDF></x:xmpmeta>')
    doc.saveIncr()
    doc.close()

    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)
    assert result["passed"] is False
    assert "xmp_metadata" in result["metadata_leaks"]


def test_tier3_catches_embedded_file(tmp_path):
    out_path, rects = _redact_pii(tmp_path)

    doc = pymupdf.open(out_path)
    doc.embfile_add("secret.txt", PII_TEXT.encode())
    doc.saveIncr()
    doc.close()

    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)
    assert result["passed"] is False
    assert "embedded_files" in result["metadata_leaks"]


def test_redactor_scrubs_metadata_and_embedded_files(tmp_path):
    """The scrub half of the fix: what goes in dirty must come out clean
    even before verification."""
    in_path = _pdf_with_pii(tmp_path)
    dirty = pymupdf.open(in_path)
    dirty.set_metadata({"author": PII_TEXT, "title": f"Loan of {PII_TEXT}", "producer": "test"})
    dirty.embfile_add("notes.txt", b"internal notes")
    dirty.save(str(tmp_path / "dirty.pdf"))
    dirty.close()

    extracted = extract_pdf(str(tmp_path / "dirty.pdf"))
    page_text, ranges = build_page_text_index(extracted.spans, 0)
    idx = page_text.find(PII_TEXT)
    covering = spans_covering_range(ranges, idx, idx + len(PII_TEXT))
    span = FlaggedSpan(
        text=PII_TEXT, page_num=0, bbox=merge_bbox(covering), span_id="t1",
        category="name", confidence=1.0, source="test",
    )
    out_path = str(tmp_path / "scrubbed.pdf")
    redact_pdf(str(tmp_path / "dirty.pdf"), out_path, [span])

    doc = pymupdf.open(out_path)
    meta = doc.metadata or {}
    assert not (meta.get("author") or "").strip()
    assert not (meta.get("title") or "").strip()
    assert doc.embfile_count() == 0
    doc.close()
