"""Phase 1's core detector - the component Phase 3 replaces with a fine-tuned
local model. `detect_sensitive_spans()` is the exact interface Phase 3's
`local_model_detector.py` must also implement, so the swap in the LangGraph
node is a one-line change, not a rewrite.

Calls Gemini as primary, Groq (Llama 3.3 70B) as fallback on API failure.

Long documents are chunked per page into overlapping windows before being
sent to the LLM - a single call over a 50-page filing would blow past
context limits and rate limits, so pages beyond a size threshold are split
rather than sent whole.
"""
import json
from typing import List

from app.config import CONFIDENCE_THRESHOLD, LLM_DETECTOR_PROVIDER, LLM_STRUCTURED_OUTPUT
from app.detection.base import FlaggedSpan, build_page_text_index, map_results_to_flagged
from app.extraction.base import ExtractedDocument, TextSpan
from app.llm_client import call_llm, strip_fences

SYSTEM_PROMPT = """You are a PII detection specialist reviewing a legal/financial document
for redaction. Regex has already caught structured identifiers (emails, ID
numbers). Your job is to find CONTEXTUAL sensitive information regex would
miss: full names, indirect references to people ("the promoter's spouse"),
addresses, and any domain-specific identifiers.

Rule: if you are not confident whether something is sensitive, mark it
sensitive with confidence < 0.7 rather than omitting it. Missing real PII is
worse than over-flagging - a human will review low-confidence flags.

Examples:
Text: "The loan was approved by Rajesh Mehta on behalf of the board."
Output: {"items": [{"text": "Rajesh Mehta", "category": "name", "confidence": 0.95}]}

Text: "The property was transferred to the promoter's spouse last year."
Output: {"items": [{"text": "the promoter's spouse", "category": "indirect_reference", "confidence": 0.6}]}

Text: "Payment is due within 30 days of invoice."
Output: {"items": []}

Return the detected spans as JSON conforming to the required schema.
Categories: name | address | indirect_reference | other. Confidence: 0.0-1.0.
"""

# Schema passed to providers for constrained decoding. Both Gemini
# (response_json_schema) and Groq (strict json_schema mode) guarantee the
# response conforms - which is what deletes the malformed-JSON failure class
# outright rather than retrying it. Object root with an "items" array
# because OpenAI-style structured outputs require an object root.
PII_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "category": {"type": "string", "enum": ["name", "address", "indirect_reference", "other"]},
                    "confidence": {"type": "number"},
                },
                "required": ["text", "category", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def _extract_items(parsed) -> list | None:
    """Unwraps the schema-enforced object shape; tolerates a bare array so
    providers without schema enforcement (openai_compat) keep working."""
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        return parsed["items"]
    if isinstance(parsed, list):
        return parsed
    return None

MAX_CHUNK_CHARS = 3000
CHUNK_OVERLAP = 200


def _chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= max_chars:
        return [text] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _parse_json_with_retry(raw: str, prompt: str, provider: str) -> list:
    """Safety net beneath schema-constrained decoding. With constrained
    output this should never fire - the print statements doubling as
    evidence: any appearance in eval logs means a provider broke its
    schema guarantee, which is itself a finding worth measuring."""
    cleaned = strip_fences(raw)
    try:
        items = _extract_items(json.loads(cleaned))
        if items is not None:
            return items
    except json.JSONDecodeError:
        pass

    retry_prompt = prompt + "\n\nYour previous response was not valid JSON. Return valid JSON only."
    try:
        retry_raw = call_llm(retry_prompt, SYSTEM_PROMPT, provider, json_schema=PII_RESPONSE_SCHEMA if LLM_STRUCTURED_OUTPUT else None)
        items = _extract_items(json.loads(strip_fences(retry_raw)))
        if items is not None:
            return items
        # NOTE: response content is deliberately NOT logged - it is the
        # model's list of detected PII, and writing PII into logs recreates
        # the leak this tool exists to prevent. Length and shape only.
        print(f"[llm_detector] schema-shaped but unexpected JSON after retry (len={len(retry_raw)})")
        return []
    except json.JSONDecodeError:
        # Log it. Returning [] silently makes a chunk with unparseable output
        # indistinguishable from a chunk that genuinely contained no PII - a
        # 67-document eval scored recall 0.43 on one batch before this was
        # visible, and the cause looked like bad data rather than a failed
        # API call.
        print(f"[llm_detector] unparseable JSON after retry, treating chunk as empty (len={len(retry_raw)})")
        return []
    except Exception as e:
        print(f"[llm_detector] retry call failed, treating chunk as empty: {e}")
        return []


def detect_sensitive_spans(
    text: str, already_found: List[TextSpan], provider: str = LLM_DETECTOR_PROVIDER
) -> List[dict]:
    """Returns list of {text, category, confidence} for spans the regex pass
    missed. Must NOT re-flag anything already in already_found."""
    if not text.strip():
        return []

    already_texts = {s.text.lower() for s in already_found}
    results = []
    chunks = _chunk_text(text)
    failed_chunks = 0

    for chunk in chunks:
        prompt = f'Document excerpt:\n"""\n{chunk}\n"""'
        try:
            raw = call_llm(prompt, SYSTEM_PROMPT, provider, json_schema=PII_RESPONSE_SCHEMA if LLM_STRUCTURED_OUTPUT else None)
        except Exception as e:
            failed_chunks += 1
            print(f"[llm_detector] every provider failed on a chunk: {e}")
            continue

        parsed = _parse_json_with_retry(raw, prompt, provider)

        for item in parsed:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
                continue
            if item["text"].strip().lower() in already_texts:
                continue
            results.append(
                {
                    "text": item["text"],
                    "category": item.get("category", "other"),
                    "confidence": float(item.get("confidence", 0.5)),
                }
            )

    # Raise rather than return [] when nothing got through. An empty list
    # makes total provider exhaustion look identical to a document that
    # genuinely contains no PII - which is how a 67-document eval came to
    # report recall 0.43 on one batch and look like a detection problem
    # rather than exhausted API quota.
    if chunks and failed_chunks == len(chunks):
        raise RuntimeError(
            f"LLM detection failed on all {len(chunks)} chunk(s) - every provider exhausted. "
            f"Output would be regex-only and must not be scored as detection results."
        )

    return results


def detect_llm_spans(
    doc: ExtractedDocument, already_found: List[FlaggedSpan], provider: str = LLM_DETECTOR_PROVIDER
) -> List[FlaggedSpan]:
    """Runs detect_sensitive_spans() per page and matches the returned text
    strings back to coordinates by substring search within that page. If a
    string appears multiple times on a page, all occurrences are flagged -
    a missed duplicate is worse than an extra redaction."""
    flagged: List[FlaggedSpan] = []
    page_nums = sorted({s.page_num for s in doc.spans})

    for page_num in page_nums:
        page_text, ranges = build_page_text_index(doc.spans, page_num)
        page_already_found = [s for s in already_found if s.page_num == page_num]

        llm_results = detect_sensitive_spans(page_text, page_already_found, provider)
        flagged.extend(
            map_results_to_flagged(
                llm_results, page_text, ranges, page_num, "llm", CONFIDENCE_THRESHOLD
            )
        )

    return flagged


if __name__ == "__main__":
    import sys

    sample_text = sys.argv[1] if len(sys.argv) > 1 else (
        "The loan was approved by Rajesh Mehta on behalf of the board. "
        "The property was later transferred to the promoter's spouse."
    )
    print(detect_sensitive_spans(sample_text, already_found=[]))
