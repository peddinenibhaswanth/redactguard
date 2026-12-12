"""v2 regex validation layer: checksum validators and date-of-birth context
gating. The invariant under test is fail-safe degradation: a checksum failure
or missing context must NEVER drop a match - it is still redacted, just at
low confidence with needs_human_review=True."""
import pymupdf
import pytest

from app.detection.regex_detector import (
    detect_regex_spans,
    has_dob_context,
    luhn_checksum,
    validate_match,
    verhoeff_checksum,
)
from app.extraction.pdf_extractor import extract_pdf


# ---- pure validator tests ---------------------------------------------------

def test_verhoeff_accepts_canonical_valid_number():
    # Wikipedia's canonical Verhoeff example: 2363 is valid.
    assert verhoeff_checksum("2363") is True


def test_verhoeff_rejects_single_digit_corruption():
    assert verhoeff_checksum("2364") is False


def test_verhoeff_rejects_typical_random_12digit():
    # A random 12-digit string passes Verhoeff with probability ~1/10 - this
    # specific one does not pass, which is what makes it useful as a negative
    # test.
    assert verhoeff_checksum("123456789012") is False


def test_luhn_accepts_known_valid_card():
    # Standard test card number used across payment documentation.
    assert luhn_checksum("4539148803436467") is True


def test_luhn_rejects_single_digit_corruption():
    assert luhn_checksum("4539148803436468") is False


def test_validate_match_returns_none_for_unvalidated_categories():
    assert validate_match("email", "a@b.com") is None
    assert validate_match("pan", "ABCDE1234F") is None


def test_validate_match_rejects_wrong_length_aadhaar():
    assert validate_match("aadhaar", "12345") is False


# ---- detector-level fail-safe behaviour -------------------------------------

def _pdf_with_text(tmp_path, text):
    path = tmp_path / "doc.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text, fontsize=12)
    doc.save(str(path))
    doc.close()
    return str(path)


def test_checksum_failure_still_redacted_but_flagged_for_review(tmp_path):
    # 1234 5678 9012 is aadhaar-shaped but fails Verhoeff - it must still be
    # redacted (a mistyped digit must not unredact a real identifier), only
    # stripped of unearned certainty.
    path = _pdf_with_text(tmp_path, "Aadhaar number 1234 5678 9012 was submitted.")
    flagged = detect_regex_spans(extract_pdf(path))
    aadhaar = [s for s in flagged if s.category == "aadhaar"]

    assert len(aadhaar) == 1, "checksum-failed match must NOT be dropped"
    assert aadhaar[0].confidence < 0.7
    assert aadhaar[0].needs_human_review is True


def test_confident_match_keeps_full_confidence(tmp_path):
    path = _pdf_with_text(tmp_path, "Email ramesh.kumar@example.com today.")
    flagged = detect_regex_spans(extract_pdf(path))
    emails = [s for s in flagged if s.category == "email"]

    assert len(emails) == 1
    assert emails[0].confidence == 1.0
    assert emails[0].needs_human_review is False


# ---- date-of-birth context gating -------------------------------------------
# Decision (per reviewer's standing instruction): a date WITHOUT birth context
# is still redacted, but at low confidence with needs_human_review=True - it
# is never dropped. The gate strips unearned certainty, never redaction.

def test_dob_with_context_gets_full_confidence(tmp_path):
    path = _pdf_with_text(tmp_path, "The applicant, born on 15/06/1985, signed.")
    flagged = detect_regex_spans(extract_pdf(path))
    dobs = [s for s in flagged if s.category == "date_of_birth"]

    assert len(dobs) == 1
    assert dobs[0].confidence == 1.0
    assert dobs[0].needs_human_review is False


def test_date_without_context_still_redacted_at_low_confidence(tmp_path):
    path = _pdf_with_text(tmp_path, "Payment shall be made by 15/06/1985 herein.")
    flagged = detect_regex_spans(extract_pdf(path))
    dobs = [s for s in flagged if s.category == "date_of_birth"]

    assert len(dobs) == 1, "no-context date must NOT be dropped - fail-safe redaction"
    assert dobs[0].confidence == 0.6
    assert dobs[0].needs_human_review is True


def test_has_dob_context_window():
    assert has_dob_context("born on 15/06/1985", 8, 18) is True
    assert has_dob_context("payment due 15/06/1985", 12, 22) is False
    assert has_dob_context("Date of Birth: 15/06/1985", 15, 25) is True
