"""Regression test for the pymupdf 2.x redaction edge behaviour: characters
of non-redacted neighbouring words can survive with their boxes clipping the
edge of the redaction rectangle. They must not be reported as geometric
leaks, while genuinely surviving span characters (fully inside) must."""
import pymupdf

from app.detection.base import FlaggedSpan, build_page_text_index, merge_bbox, spans_covering_range
from app.extraction.pdf_extractor import extract_pdf
from app.redaction.redactor import redact_pdf
from app.verification.verifier import verify_redaction

PII_TEXT = "Rajesh Mehta"


def _redact(tmp_path):
    in_path = str(tmp_path / "in.pdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), f"The loan was approved by {PII_TEXT} on behalf of the board.", fontsize=11)
    doc.save(in_path)
    doc.close()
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


def test_edge_clipping_neighbor_fragment_is_not_a_leak(tmp_path):
    """A character mostly outside the rectangle, only clipping its edge, is a
    neighbour fragment (the pymupdf 2.x artifact) - not a leak."""
    out_path, rects = _redact(tmp_path)
    rect = pymupdf.Rect(rects[0]["bbox"])
    doc = pymupdf.open(out_path)
    page = doc[rects[0]["page_num"]]
    page.insert_text((rect.x1 - 0.5, rect.y1 - 2), "x", fontsize=11)
    doc.saveIncr()
    doc.close()
    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)
    edge_leaks = [leak for leak in result["geometric_leaks"] if leak["char"] == "x"]
    assert edge_leaks == [], f"edge-clipping fragment falsely flagged: {edge_leaks}"


def test_fully_contained_leftover_is_still_caught(tmp_path):
    """Characters genuinely surviving inside the rectangle (overlap ~1.0)
    must still be flagged - the leak class Tier 2 exists for."""
    out_path, rects = _redact(tmp_path)
    rect = pymupdf.Rect(rects[0]["bbox"])
    doc = pymupdf.open(out_path)
    page = doc[rects[0]["page_num"]]
    page.insert_text((rect.x0 + 1, rect.y1 - 2), "Rajesh", fontsize=11)
    doc.saveIncr()
    doc.close()
    result = verify_redaction(out_path, [PII_TEXT], redaction_rects=rects)
    assert result["geometric_leaks"], "fully-contained leftover NOT caught - audit too loose"
    assert all(leak.get("overlap", 1.0) >= 0.9 for leak in result["geometric_leaks"])
