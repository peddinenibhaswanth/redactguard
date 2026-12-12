"""Minimal reproducible example for the pymupdf 2.x redaction question.

Builds a one-page PDF containing 'The loan was approved by Rajesh Mehta on
behalf of the board.', redacts 'Rajesh Mehta' exactly the way the project
does (redact annot on the word bbox + apply_redactions), then checks what
survives in the text layer:

  1. pymupdf rawdict extraction - characters geometrically inside the rect
  2. pymupdf plain text extraction - does 'Rajesh'/'Mehta' appear?
  3. INDEPENDENT extraction with pypdf - same question, no pymupdf involved

Run with either interpreter:
  venv pinned 1.28.2:  python scripts/repro_pymupdf2_redaction.py
  venv 2.x:            python scripts/repro_pymupdf2_redaction.py

Prints a JSON summary to stdout so both runs can be compared/diffed.
"""
import json
import sys

import pymupdf

SENTENCE = "The loan was approved by Rajesh Mehta on behalf of the board."
TARGET = "Rajesh Mehta"


def build_pdf(path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), SENTENCE, fontsize=11)
    doc.save(path)
    doc.close()


def redact(src, dst, explicit_flags=False):
    doc = pymupdf.open(src)
    page = doc[0]
    found = page.search_for(TARGET)
    rect = found[0]
    page.add_redact_annot(rect)
    if explicit_flags:
        # explicitly request text removal the way 1.x behaved by default
        kwargs = {}
        for name, val in (("text", 0), ("images", 2), ("graphics", 1)):
            try:
                page.apply_redactions(**{name: val})
                kwargs[name] = val
                break
            except TypeError:
                kwargs = {}
                break
        else:
            pass
        if not kwargs:
            try:
                page.apply_redactions(text=pymupdf.PDF_REDACT_TEXT_REMOVE)
                kwargs["text"] = "PDF_REDACT_TEXT_REMOVE"
            except Exception as e:
                kwargs["error"] = str(e)
    else:
        page.apply_redactions()
        kwargs = {}
    doc.save(dst)
    doc.close()
    return rect, kwargs


def chars_in_rect(path, rect):
    doc = pymupdf.open(path)
    page = doc[0]
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    c = pymupdf.Rect(ch["bbox"])
                    inter = pymupdf.Rect(c) & rect
                    area = max((c.x1 - c.x0) * (c.y1 - c.y0), 1e-9)
                    ov = 0.0 if inter.is_empty else (inter.width * inter.height) / area
                    if ov > 0.3 and ch["c"].strip():
                        out.append({"char": ch["c"], "overlap": round(ov, 3),
                                    "x0": round(c.x0, 1), "x1": round(c.x1, 1),
                                    "origin": [round(v, 1) for v in ch.get("origin", (0, 0))]})
    full_text = page.get_text()
    doc.close()
    return out, full_text


def pypdf_text(path):
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        return reader.pages[0].extract_text()
    except Exception as e:
        return f"<pypdf failed: {e}>"


def main():
    explicit = "--explicit" in sys.argv
    src, dst = "eval/_tmp_diag/repro_in.pdf", "eval/_tmp_diag/repro_out.pdf"
    build_pdf(src)
    rect, flags_used = redact(src, dst, explicit_flags=explicit)
    chars, pm_text = chars_in_rect(dst, rect)
    pp_text = pypdf_text(dst)

    surviving = "".join(c["char"] for c in sorted(chars, key=lambda c: c["x0"]))
    summary = {
        "pymupdf_version": pymupdf.__version__,
        "explicit_flags": explicit,
        "flags_used": flags_used,
        "rect": [round(v, 1) for v in rect],
        "target_present_in_pymupdf_text": TARGET in pm_text,
        "target_parts_in_pymupdf_text": [t for t in ("Rajesh", "Mehta") if t in pm_text],
        "target_parts_in_pypdf_text": [t for t in ("Rajesh", "Mehta") if isinstance(pp_text, str) and t in pp_text],
        "chars_geometrically_inside_rect": chars,
        "surviving_char_sequence": surviving,
        "pymupdf_full_text": pm_text.strip()[:200],
        "pypdf_full_text": pp_text.strip()[:200] if isinstance(pp_text, str) else pp_text,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
