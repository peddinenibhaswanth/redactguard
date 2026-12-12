"""Zero-shot GLiNER detector - the v2 answer to Phase 3's local-model problem.

Phase 3 fine-tuned a generative classifier (Qwen2.5-0.5B) that scored recall
0.446 at 160-190 s/doc on CPU. Industry practice for PII detection is encoder
token classification, not generative classification: GLiNER emits character
offsets natively (no substring-search mapping, no candidate generation), runs
on CPU in seconds, and accepts arbitrary inference-time labels - which is what
makes the "indirect reference to a person" experiment below possible at zero
training cost.

Model: urchade/gliner_multi_pii-v1 (Apache-2.0, purpose-built for PII).
Loaded once per process (lazy singleton) because CPU RAM is the binding
constraint on this machine - a second copy would not fit.
"""
import threading
from typing import List

from app.config import CONFIDENCE_THRESHOLD
from app.detection.base import FlaggedSpan, build_page_text_index, merge_bbox, spans_covering_range
from app.extraction.base import ExtractedDocument

import os

GLINER_MODEL = os.getenv("GLINER_MODEL", "urchade/gliner_multi_pii-v1")
# GLiNER's own score is better calibrated than the generative model's
# self-report, but the same fail-safe philosophy applies: low-confidence
# hits are still redacted, just flagged for human review.
GLINER_THRESHOLD = float(os.getenv("GLINER_THRESHOLD", "0.4"))

# gliner_multi_pii-v1 is trained on a wide PII label set; we request the
# person-centric ones regex cannot see, plus the experimental custom label
# for the project's signature category. Zero-shot custom labels are the
# point of the GLiNER architecture - no dataset anywhere contains
# "indirect reference to a person" annotations, so this is a genuine
# measurement of whether label-only supervision can cover it.
GLINER_LABELS = [
    lbl.strip()
    for lbl in os.getenv(
        "GLINER_LABELS",
        "person,address,indirect reference to a person",
    ).split(",")
    if lbl.strip()
]

_LABEL_TO_CATEGORY = {
    "person": "name",
    "address": "address",
    "indirect reference to a person": "indirect_reference",
}

# GLiNER truncates at its max sequence length, so long pages are windowed.
# 1500 chars is comfortably inside the model's receptive field while large
# enough to preserve sentence context.
MAX_CHUNK_CHARS = 1500

_model = None
_model_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from gliner import GLiNER

                _model = GLiNER.from_pretrained(GLINER_MODEL)
    return _model


def _chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[tuple]:
    """Returns (offset, chunk) pairs so entity positions can be mapped back
    to page-text coordinates. Chunks split at whitespace to avoid cutting
    entities in half."""
    if len(text) <= max_chars:
        return [(0, text)] if text.strip() else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            space = text.rfind(" ", start + max_chars // 2, end)
            if space > start:
                end = space
        chunks.append((start, text[start:end]))
        start = end
        while start < len(text) and text[start] == " ":
            start += 1
    return chunks


def detect_gliner_spans(doc: ExtractedDocument, already_found: List[FlaggedSpan]) -> List[FlaggedSpan]:
    """Same (doc, already_found) -> List[FlaggedSpan] contract as the API and
    fine-tuned detectors - the swap point designed in Phase 1."""
    model = _get_model()
    flagged: List[FlaggedSpan] = []
    page_nums = sorted({s.page_num for s in doc.spans})

    for page_num in page_nums:
        page_text, ranges = build_page_text_index(doc.spans, page_num)
        already_texts = {s.text.lower() for s in already_found if s.page_num == page_num}
        if not page_text.strip():
            continue

        entities = []
        for offset, chunk in _chunk_text(page_text):
            for ent in model.predict_entities(chunk, GLINER_LABELS, threshold=GLINER_THRESHOLD):
                entities.append(
                    {
                        "start": ent["start"] + offset,
                        "end": ent["end"] + offset,
                        "label": ent["label"],
                        "score": float(ent["score"]),
                        "text": chunk[ent["start"] : ent["end"]],
                    }
                )

        seen_ranges = []
        for ent in entities:
            if ent["text"].strip().lower() in already_texts:
                continue  # regex already claimed it - do not double-flag
            covering = spans_covering_range(ranges, ent["start"], ent["end"])
            if not covering:
                continue
            if any(not (ent["end"] <= s or ent["start"] >= e) for s, e in seen_ranges):
                continue  # overlapping windows must not double-flag one occurrence
            seen_ranges.append((ent["start"], ent["end"]))

            confidence = ent["score"]
            flagged.append(
                FlaggedSpan(
                    text=ent["text"],
                    page_num=page_num,
                    bbox=merge_bbox(covering),
                    span_id=f"gliner_{page_num}_{ent['start']}",
                    category=_LABEL_TO_CATEGORY.get(ent["label"], "other"),
                    confidence=confidence,
                    source="gliner",
                    needs_human_review=confidence < CONFIDENCE_THRESHOLD,
                )
            )

    return flagged


if __name__ == "__main__":
    import sys

    sample = sys.argv[1] if len(sys.argv) > 1 else (
        "The loan was approved by Rajesh Mehta on behalf of the board. "
        "The property was later transferred to the promoter's spouse."
    )
    from app.extraction.base import TextSpan, ExtractedDocument
    import re as _re

    spans = [
        TextSpan(text=m.group(0), page_num=0, bbox=(m.start(), 0, m.end(), 0), span_id=f"w{i}")
        for i, m in enumerate(_re.finditer(r"\S+", sample))
    ]
    doc = ExtractedDocument(file_path="sample", file_type="text", spans=spans, raw_text=sample)
    for s in detect_gliner_spans(doc, already_found=[]):
        print(f"{s.text!r} -> {s.category} ({s.confidence:.2f})")
