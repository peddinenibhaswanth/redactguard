"""GLiNER detector contract tests. The model is mocked - these tests never
download weights. One optional slow test exercises the real model and is
skipped unless GLINER_SLOW_TESTS=1 is set in the environment."""
import os
import re

import pytest

import app.detection.gliner_detector as gd
from app.extraction.base import ExtractedDocument, TextSpan


def _fake_doc(text: str) -> ExtractedDocument:
    spans = [
        TextSpan(text=m.group(0), page_num=0, bbox=(float(m.start()), 0.0, float(m.end()), 0.0), span_id=f"w{i}")
        for i, m in enumerate(re.finditer(r"\S+", text))
    ]
    return ExtractedDocument(file_path="t", file_type="text", spans=spans, raw_text=text)


class _FakeModel:
    """Returns fixed entities as the real GLiNER predict_entities does:
    dicts with start/end char offsets in the input chunk, label, score."""
    def __init__(self, entities):
        self._entities = entities
        self.calls = []

    def predict_entities(self, chunk, labels, threshold=0.4):
        self.calls.append({"chunk": chunk, "labels": labels, "threshold": threshold})
        return list(self._entities)


@pytest.fixture
def patch_model(monkeypatch):
    def _patch(entities):
        fake = _FakeModel(entities)
        monkeypatch.setattr(gd, "_get_model", lambda: fake)
        return fake
    return _patch


def test_contract_offsets_categories_confidence(patch_model):
    text = "The loan was approved by Rajesh Mehta on Monday."
    start = text.index("Rajesh Mehta")
    fake = patch_model([{"start": start, "end": start + len("Rajesh Mehta"), "label": "person", "score": 0.97}])

    flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=[])

    assert len(flagged) == 1
    span = flagged[0]
    assert span.text == "Rajesh Mehta"
    assert span.category == "name"  # 'person' maps to the project's 'name'
    assert span.confidence == pytest.approx(0.97)
    assert span.source == "gliner"
    # bbox x-coordinates must locate the entity in the ORIGINAL text - this
    # is the whole point of native offsets vs substring searching.
    assert int(span.bbox[0]) == start
    assert int(span.bbox[2]) == start + len("Rajesh Mehta")


def test_indirect_reference_label_maps_to_project_category(patch_model):
    text = "Transferred to the promoter's spouse last year."
    start = text.index("the promoter's spouse")
    patch_model([{"start": start, "end": start + len("the promoter's spouse"),
                  "label": "indirect reference to a person", "score": 0.55}])

    flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=[])
    assert len(flagged) == 1
    assert flagged[0].category == "indirect_reference"
    # 0.55 < CONFIDENCE_THRESHOLD 0.7 -> fail-safe review flag
    assert flagged[0].needs_human_review is True


def test_already_found_entities_are_not_double_flagged(patch_model):
    text = "Contact 9876543210 for details."
    start = text.index("9876543210")
    patch_model([{"start": start, "end": start + 10, "label": "person", "score": 0.9}])
    from app.detection.base import FlaggedSpan
    already = [FlaggedSpan(text="9876543210", page_num=0, bbox=(8.0, 0, 18.0, 0), span_id="r1")]

    flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=already)
    assert flagged == []


def test_unknown_label_falls_back_to_other(patch_model):
    text = "Meeting at Bengaluru office."
    start = text.index("Bengaluru")
    patch_model([{"start": start, "end": start + 9, "label": "some_unseen_label", "score": 0.8}])

    flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=[])
    assert len(flagged) == 1
    assert flagged[0].category == "other"


def test_chunking_offsets_map_back_to_page_coordinates(patch_model):
    # Entity in the SECOND chunk: its start/end are chunk-relative, and the
    # detector must add the chunk offset or the bbox lands on the wrong text.
    text = ("x " * 900) + "Rajesh Mehta signed."
    joined_len = len(text)
    assert joined_len > gd.MAX_CHUNK_CHARS
    person_start = text.index("Rajesh Mehta")
    # fake model computes chunk-relative position honestly, like the real one
    class HonestFake:
        def predict_entities(self, chunk, labels, threshold=0.4):
            idx = chunk.find("Rajesh Mehta")
            if idx == -1:
                return []
            return [{"start": idx, "end": idx + len("Rajesh Mehta"), "label": "person", "score": 0.9}]
    monkeypatch_model = HonestFake()
    import app.detection.gliner_detector as gdm
    # patch via fixture machinery not available here - direct monkeypatch
    orig = gdm._get_model
    gdm._get_model = lambda: monkeypatch_model
    try:
        flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=[])
    finally:
        gdm._get_model = orig

    assert len(flagged) == 1
    assert int(flagged[0].bbox[0]) == person_start


@pytest.mark.skipif(os.getenv("GLINER_SLOW_TESTS") != "1", reason="slow: downloads and runs the real GLiNER model")
def test_real_model_detects_person():
    text = "The loan was approved by Rajesh Mehta on behalf of the board."
    flagged = gd.detect_gliner_spans(_fake_doc(text), already_found=[])
    assert any("Rajesh" in s.text for s in flagged)
