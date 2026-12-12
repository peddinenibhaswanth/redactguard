"""Fault-injection evaluation of the three-tier verifier, with raw counts.

For each document, ground-truth spans are redacted for real (the same code
path the pipeline uses), then exactly one leak class is injected - or nothing
for the clean control cases. Leak classes:

- full_leftover:    visual-only overlay redaction (text survives intact)
- partial_leftover: proper redaction, then the first token of a multi-word
                    span is re-inserted inside the redaction rectangle -
                    the Tier-1 whole-string blind spot Tier 2 exists to close
- metadata_leak:    proper redaction, then PII written into document metadata
- xmp_leak:         proper redaction, then PII written into the XMP packet
- embedded_file:    proper redaction, then PII embedded as a file attachment
- clean:            proper redaction, nothing injected - any alarm is a
                    false alarm

Output: eval/results_v2_verification_injection.json with per-class raw
counts (n injected, n caught) and clean-case false alarms, including which
tier caught each case - so a claim like "the geometric audit catches what
string matching cannot" is backed by counts, not adjectives.
"""
import glob
import json
import os
import sys
import time

import pymupdf as fitz

from app.detection.base import FlaggedSpan, build_page_text_index, merge_bbox, spans_covering_range
from app.extraction.pdf_extractor import extract_pdf
from app.redaction.redactor import redact_pdf
from app.verification.verifier import verify_redaction
from eval.run_eval import _normalize_punct, _render_text_to_pdf

DATA_DOCS_DIR = "data/synthetic_docs"
DATA_LABELS_DIR = "data/labels"
OUT_DIR = "eval/_tmp_injection"
RESULTS_PATH = "eval/results_v2_verification_injection.json"

LEAK_CLASSES = ["full_leftover", "partial_leftover", "metadata_leak", "xmp_leak", "embedded_file"]


def _build_redact_targets(text, label, doc_id, page_text, ranges):
    targets = []
    for gt in label["ground_truth_spans"]:
        needle = _normalize_punct(gt["text"])
        if not needle:
            continue
        search_start = 0
        while True:
            idx = page_text.find(needle, search_start)
            if idx == -1:
                break
            match_end = idx + len(needle)
            covering = spans_covering_range(ranges, idx, match_end)
            if covering:
                targets.append(
                    FlaggedSpan(
                        text=needle, page_num=0, bbox=merge_bbox(covering), span_id=f"{doc_id}_gt_{idx}",
                        category=gt.get("category", "other"), confidence=1.0, source="ground_truth",
                    )
                )
            search_start = match_end
    return targets


def _multiword_target(targets):
    for t in targets:
        tokens = t.text.split()
        if len(tokens) >= 2 and len(tokens[0]) >= 3:
            return t, tokens[0]
    return None, None


def run_case(doc_id, text, label, leak_class, out_dir):
    """Runs one injection case. Returns a dict describing what was injected
    and what each verifier tier reported."""
    pdf_path = os.path.join(out_dir, f"{doc_id}_{leak_class}.pdf")
    _render_text_to_pdf(text, pdf_path)

    extracted = extract_pdf(pdf_path)
    page_text, ranges = build_page_text_index(extracted.spans, page_num=0)
    targets = _build_redact_targets(text, label, doc_id, page_text, ranges)
    if not targets:
        return None

    redacted_path = os.path.join(out_dir, f"{doc_id}_{leak_class}_redacted.pdf")

    injected_detail = ""
    if leak_class == "full_leftover":
        rects = redact_pdf(pdf_path, redacted_path, targets, simulate_failure=True)
        injected_detail = "visual-only overlay for all ground-truth spans"
    else:
        rects = redact_pdf(pdf_path, redacted_path, targets)
        target, first_token = _multiword_target(targets)
        if leak_class == "partial_leftover":
            if target is None:
                return None  # doc has no multi-word span - cannot inject this class
            rect_entry = next(r for r in rects if r["bbox"] == target.bbox or pymupdf.Rect(r["bbox"]).intersects(pymupdf.Rect(target.bbox)))
            doc = fitz.open(redacted_path)
            page = doc[rect_entry["page_num"]]
            rect = fitz.Rect(rect_entry["bbox"])
            page.insert_text((rect.x0 + 1, rect.y1 - 2), first_token, fontsize=11)
            doc.saveIncr()
            doc.close()
            injected_detail = f"re-inserted {first_token!r} inside the redaction rectangle"
        elif leak_class == "metadata_leak":
            leak_text = target.text if target else targets[0].text
            doc = fitz.open(redacted_path)
            meta = doc.metadata or {}
            meta["author"] = leak_text
            doc.set_metadata(meta)
            doc.saveIncr()
            doc.close()
            injected_detail = f"author metadata set to {leak_text!r}"
        elif leak_class == "xmp_leak":
            leak_text = target.text if target else targets[0].text
            doc = fitz.open(redacted_path)
            doc.set_xml_metadata(
                '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                f'<rdf:Description><dc:creator xmlns:dc="http://purl.org/dc/elements/1.1/">{leak_text}</dc:creator>'
                "</rdf:Description></rdf:RDF></x:xmpmeta>"
            )
            doc.saveIncr()
            doc.close()
            injected_detail = f"XMP creator set to {leak_text!r}"
        elif leak_class == "embedded_file":
            leak_text = target.text if target else targets[0].text
            doc = fitz.open(redacted_path)
            doc.embfile_add("attachment.txt", leak_text.encode())
            doc.saveIncr()
            doc.close()
            injected_detail = f"embedded file containing {leak_text!r}"

    result = verify_redaction(redacted_path, [s.text for s in targets], redaction_rects=rects)

    tiers_caught = []
    if result["leftover_spans"]:
        tiers_caught.append("tier1_string_diff")
    if result["geometric_leaks"]:
        tiers_caught.append("tier2_geometric")
    if result["metadata_leaks"]:
        tiers_caught.append("tier3_channel")

    return {
        "doc_id": doc_id,
        "leak_class": leak_class,
        "injected": injected_detail,
        "passed": result["passed"],
        "caught": not result["passed"],
        "tiers_caught": tiers_caught,
        "geometric_leak_count": len(result["geometric_leaks"]),
        "metadata_leak_kinds": result["metadata_leaks"],
        "leftover_count": len(result["leftover_spans"]),
    }


def main():
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DOCS_DIR
    labels_dir = sys.argv[2] if len(sys.argv) > 2 else DATA_LABELS_DIR
    os.makedirs(OUT_DIR, exist_ok=True)

    doc_ids = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(docs_dir, "*.txt")))
    print(f"Fault-injection eval over {len(doc_ids)} documents x {len(LEAK_CLASSES)} leak classes + clean controls...")

    cases = []
    t0 = time.time()
    for i, doc_id in enumerate(doc_ids):
        with open(os.path.join(docs_dir, f"{doc_id}.txt"), encoding="utf-8") as f:
            text = f.read()
        with open(os.path.join(labels_dir, f"{doc_id}.json"), encoding="utf-8") as f:
            label = json.load(f)

        for leak_class in LEAK_CLASSES:
            case = run_case(doc_id, text, label, leak_class, OUT_DIR)
            if case:
                cases.append(case)
        clean = run_case(doc_id, text, label, "clean", OUT_DIR)
        if clean:
            cases.append(clean)
        print(f"  [{i + 1}/{len(doc_ids)}] {doc_id} done", flush=True)

    summary = {}
    for leak_class in LEAK_CLASSES:
        class_cases = [c for c in cases if c["leak_class"] == leak_class]
        caught = [c for c in class_cases if c["caught"]]
        summary[leak_class] = {
            "n_injected": len(class_cases),
            "n_caught": len(caught),
            "n_missed": len(class_cases) - len(caught),
            "missed_cases": [{"doc_id": c["doc_id"], "injected": c["injected"]} for c in class_cases if not c["caught"]],
        }

    clean_cases = [c for c in cases if c["leak_class"] == "clean"]
    false_alarms = [c for c in clean_cases if c["caught"]]
    summary["clean"] = {
        "n_clean": len(clean_cases),
        "n_false_alarms": len(false_alarms),
        "false_alarm_details": [
            {"doc_id": c["doc_id"], "tiers_caught": c["tiers_caught"], "metadata_leak_kinds": c["metadata_leak_kinds"],
             "geometric_leak_count": c["geometric_leak_count"], "leftover_count": c["leftover_count"]}
            for c in false_alarms
        ],
    }

    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "docs_dir": docs_dir,
        "n_documents": len(doc_ids),
        "seconds_total": round(time.time() - t0, 1),
        "summary": summary,
        "cases": cases,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n{'class':<20} {'injected':>8} {'caught':>8} {'missed':>8}")
    for leak_class in LEAK_CLASSES:
        s = summary[leak_class]
        print(f"{leak_class:<20} {s['n_injected']:>8} {s['n_caught']:>8} {s['n_missed']:>8}")
    print(f"{'clean (false alarms)':<20} {summary['clean']['n_clean']:>8} {'-':>8} {summary['clean']['n_false_alarms']:>8}")
    print(f"\nSaved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
