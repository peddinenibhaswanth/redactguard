"""The safety net. Re-examines the OUTPUT file (not the input) through three
independent tiers, strongest evidence first:

Tier 1 - flagged-string diff: none of the originally-flagged sensitive
  strings survive in the re-extracted text layer (the original design).
Tier 2 - geometric audit: any character whose centre lies inside a redaction
  rectangle is a definite leftover, regardless of what was flagged. This
  catches partial leftovers ("Rajesh" surviving without "Mehta") that the
  whole-string check is blind to, without the false positives a token
  substring search would produce from natural reuse of common words.
Tier 3 - channel audit: document metadata, XMP packets and embedded files
  must be empty. Professional redaction-leak checkers all audit these
  channels; text-layer-only verification leaves them invisible.

If passed=False, the graph (graph/pipeline_graph.py) routes back to
redaction, capped at MAX_REDACT_RETRIES - a genuinely unredactable document
must stop and get flagged for manual handling, not loop forever.
"""
import re
from typing import List

import pymupdf as fitz

from app.extraction.pdf_extractor import extract_pdf

# Metadata keys whose content can carry PII (author names, titles quoting
# parties, keywords). producer/format are tool identifiers, not user data,
# and PyMuPDF rewrites them on save - auditing them would false-alarm.
_CONTENT_METADATA_KEYS = ("title", "author", "subject", "keywords", "creator")


def _normalize(text: str) -> str:
    """Collapses runs of whitespace so re-extraction artefacts cannot hide a
    leftover.

    An exact substring test compares the flagged string against text
    re-extracted from a different file, and PDF extraction does not guarantee
    identical spacing - a name that comes back as "Rajesh  Mehta" or split
    across a line break would not match "Rajesh Mehta", and the verifier would
    report PASSED while the PII sat there readable. Normalising errs toward
    detecting leftovers, which is the correct direction for a safety net: a
    false alarm costs one capped retry, a miss ships unredacted PII.
    """
    return re.sub(r"\s+", " ", text).strip()


def _audit_redaction_regions(output_path: str, redaction_rects: List[dict]) -> List[dict]:
    """Geometric leftover audit. For every redaction rectangle, any character
    in the output whose centre point lies inside the rectangle is reported.

    Centre-point testing is what makes this false-positive-free: characters
    merely clipped by a widened retry box were either stripped by
    apply_redactions themselves or legitimately survive with their centre
    outside the rectangle."""
    by_page = {}
    for r in redaction_rects:
        by_page.setdefault(r["page_num"], []).append(fitz.Rect(r["bbox"]))

    leaks = []
    doc = fitz.open(output_path)
    try:
        for page_num, rects in by_page.items():
            if page_num >= len(doc):
                continue
            page = doc[page_num]
            for block in page.get_text("rawdict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        for ch in span.get("chars", []):
                            c = fitz.Rect(ch["bbox"])
                            centre = fitz.Point((c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2)
                            for rect in rects:
                                if rect.contains(centre):
                                    leaks.append(
                                        {"page_num": page_num, "char": ch["c"], "bbox": tuple(round(v, 2) for v in ch["bbox"])}
                                    )
                                    break
    finally:
        doc.close()
    return leaks


def _audit_metadata(output_path: str) -> List[str]:
    leaks = []
    doc = fitz.open(output_path)
    try:
        for key in _CONTENT_METADATA_KEYS:
            value = (doc.metadata or {}).get(key)
            if value and str(value).strip():
                leaks.append(f"metadata[{key}]")
        try:
            if doc.xref_xml_metadata() not in (0, -1):
                leaks.append("xmp_metadata")
        except Exception:
            pass
        try:
            if doc.embfile_count() > 0:
                leaks.append("embedded_files")
        except Exception:
            pass
    finally:
        doc.close()
    return leaks


def verify_redaction(
    output_path: str,
    originally_redacted_texts: List[str],
    redaction_rects: List[dict] | None = None,
) -> dict:
    re_extracted = extract_pdf(output_path)
    haystack = _normalize(re_extracted.raw_text)
    leftover = [t for t in originally_redacted_texts if t and _normalize(t) in haystack]

    geometric_leaks = _audit_redaction_regions(output_path, redaction_rects) if redaction_rects else []
    metadata_leaks = _audit_metadata(output_path)

    passed = not leftover and not geometric_leaks and not metadata_leaks
    return {
        "passed": passed,
        "leftover_spans": leftover,
        "geometric_leaks": geometric_leaks,
        "metadata_leaks": metadata_leaks,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m app.verification.verifier <redacted.pdf> <text1> [text2 ...]")
        sys.exit(1)

    result = verify_redaction(sys.argv[1], sys.argv[2:])
    print(result)
