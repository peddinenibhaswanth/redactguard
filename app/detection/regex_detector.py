"""Fast, cheap, first detection pass. Structured identifiers only - anything
regex can't reliably shape-match (names, indirect references, addresses) is
explicitly left for the LLM pass in llm_detector.py.

Every hit gets confidence=1.0, source="regex" - regex matches are exact by
construction, there's no ambiguity to flag for human review.

Patterns are checked in a fixed priority order and a character range already
claimed by an earlier (more specific) pattern is not re-claimed by a later,
more generic one - e.g. a PAN-shaped match wins over the generic alnum ID
pattern it might otherwise also satisfy.
"""
import re
from typing import Dict, List, Pattern

from app.detection.base import (
    FlaggedSpan,
    build_page_text_index,
    merge_bbox,
    spans_covering_range,
)
from app.config import REGEX_CHECKSUM_VALIDATION, REGEX_DOB_CONTEXT_GATING
from app.extraction.base import ExtractedDocument

# Order matters: most-specific first so generic digit patterns don't steal
# characters a more specific pattern already claimed.
PATTERNS: Dict[str, Pattern] = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "pan": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "ifsc": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "din": re.compile(r"\bDIN[:\s]*\d{8}\b", re.IGNORECASE),
    "credit_card": re.compile(r"\b(?:\d[ -]?){16}\b"),
    "aadhaar": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "phone_indian": re.compile(r"(?<!\d)(?:\+91[-\s]?|0)?[6-9]\d{9}(?!\d)"),
    "phone_intl": re.compile(r"\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}"),
    "date_of_birth": re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
}


# ---- Validation layer -------------------------------------------------------
# Regex shape-matching is necessary but not sufficient: a 12-digit string is
# not necessarily an Aadhaar number, and a date-shaped string in a contract is
# usually just a date. Microsoft Presidio (the industry-reference PII
# framework) treats checksum validation and context words as first-class
# recognizer techniques for exactly this reason - these are minimal
# reimplementations of the same two ideas.
#
# Design rule: a match that FAILS validation is not dropped (fail-safe - a
# redactor must never silently keep a real identifier because a digit was
# mistyped) but is downgraded to confidence 0.6 so it is redacted AND flagged
# for human review, instead of claiming unearned certainty.


def verhoeff_checksum(num: str) -> bool:
    """Aadhaar numbers carry a Verhoeff check digit - the same validation
    Presidio's IN_AADHAAR recognizer performs."""
    d = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
         [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 6, 7, 0, 4, 3, 2, 1],
         [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
         [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
    p = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
         [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
         [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = d[c][p[i % 8][int(ch)]]
    return c == 0 if num else False


def luhn_checksum(num: str) -> bool:
    """Credit/debit card numbers carry a Luhn check digit."""
    digits = [int(ch) for ch in num]
    if len(digits) < 2:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def validate_match(category: str, text: str) -> bool | None:
    """True = checksum passed, False = checksum failed, None = no validator
    applies to this category."""
    digits = re.sub(r"\D", "", text)
    if category == "aadhaar":
        return len(digits) == 12 and verhoeff_checksum(digits)
    if category == "credit_card":
        return len(digits) >= 13 and luhn_checksum(digits)
    return None


# Words that make a date-shaped string plausibly a birth date. Without one of
# these nearby, "15/06/1985" in a contract is far more likely a payment or
# execution date - redacting every date in a legal document destroys it.
DOB_CONTEXT_WORDS = ("dob", "born", "birth", "date of birth", "birthday")
DOB_CONTEXT_WINDOW = 60


def has_dob_context(text: str, start: int, end: int) -> bool:
    window = text[max(0, start - DOB_CONTEXT_WINDOW): end + DOB_CONTEXT_WINDOW].lower()
    return any(w in window for w in DOB_CONTEXT_WORDS)


def detect_regex_spans(doc: ExtractedDocument) -> List[FlaggedSpan]:
    flagged: List[FlaggedSpan] = []
    page_nums = sorted({s.page_num for s in doc.spans})

    for page_num in page_nums:
        page_text, ranges = build_page_text_index(doc.spans, page_num)
        claimed = [False] * len(page_text)

        for category, pattern in PATTERNS.items():
            for m in pattern.finditer(page_text):
                start, end = m.start(), m.end()
                if any(claimed[start:end]):
                    continue

                covering = spans_covering_range(ranges, start, end)
                if not covering:
                    continue

                # A date is not inherently sensitive - only a BIRTH date is.
                # Without birth-context nearby the shape match means nothing,
                # and legal documents are saturated with execution/payment
                # dates. Fail-safe still applies though: an uncontextualised
                # date is redacted at low confidence and flagged for review,
                # never silently skipped - the context gate only strips the
                # unearned certainty, it never un-redacts.
                dob_uncertain = (
                    category == "date_of_birth"
                    and REGEX_DOB_CONTEXT_GATING
                    and not has_dob_context(page_text, start, end)
                )

                for i in range(start, end):
                    claimed[i] = True

                # Checksum validation: a failed checksum does not drop the
                # match (fail-safe - a mistyped digit must not unredact a
                # real identifier) but strips its unearned certainty, so a
                # human reviews what regex guessed at.
                confidence = 1.0
                if REGEX_CHECKSUM_VALIDATION and validate_match(category, m.group(0)) is False:
                    confidence = 0.6
                if dob_uncertain:
                    confidence = min(confidence, 0.6)

                bbox = merge_bbox(covering)
                flagged.append(
                    FlaggedSpan(
                        text=m.group(0),
                        page_num=page_num,
                        bbox=bbox,
                        span_id=f"regex_{page_num}_{start}_{category}",
                        category=category,
                        confidence=confidence,
                        source="regex",
                        needs_human_review=confidence < 0.7,
                    )
                )
    return flagged


if __name__ == "__main__":
    from app.extraction.base import ExtractedDocument, TextSpan

    sample = ExtractedDocument(
        file_path="sample.pdf",
        file_type="pdf",
        spans=[
            TextSpan("Contact", 0, (0, 0, 10, 10), "s0"),
            TextSpan("ramesh.kumar@example.com", 0, (10, 0, 30, 10), "s1"),
            TextSpan("or", 0, (30, 0, 35, 10), "s2"),
            TextSpan("9876543210", 0, (35, 0, 50, 10), "s3"),
            TextSpan("PAN:", 0, (50, 0, 55, 10), "s4"),
            TextSpan("ABCDE1234F", 0, (55, 0, 70, 10), "s5"),
        ],
        raw_text="Contact ramesh.kumar@example.com or 9876543210 PAN: ABCDE1234F",
    )
    for f in detect_regex_spans(sample):
        print(f.category, f.text, f.bbox)
