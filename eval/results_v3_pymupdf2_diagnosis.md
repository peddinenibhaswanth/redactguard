# pymupdf 2.x redaction diagnosis (Task A1 evidence)

Verdict: **conclusion (2) with a layout-regression twist — there is NO PII leak
under pymupdf 2.x, but 2.x rewrites content streams with a smaller positioning
gap, so text following a redaction shifts left into the rectangle zone. The
Tier-2 alarms were geometric artifacts of that shift, not leaked PII.**
Conclusion (3) ruled out: explicit flags change nothing. Conclusion (1) ruled
out by independent extraction.

## Evidence chain

1. Minimal repro (`scripts/repro_pymupdf2_redaction.py`): one-page PDF,
   "The loan was approved by Rajesh Mehta on behalf of the board.", redact
   "Rajesh Mehta".
   - pymupdf 1.28.2: zero chars inside the rect; text gone.
   - pymupdf 2.2: the 'o' of the FOLLOWING word "on" appears at 0.799 overlap
     inside the rect edge.
   - Independent extraction (pypdf): "Rajesh"/"Mehta" absent in BOTH versions.
2. Five corpus docs redacted with the real project code under 2.2
   (eval/_tmp_diag/realdoc_2x.json, regenerable): independent extractor finds
   **0 of 33 PII strings** (0/7, 0/6, 0/5, 0/8, 0/9 per doc) in the outputs.
   Surviving geometric fragments are 1-3 char pieces of NEIGHBORING words
   ('o', 'ha', 'wh', 'Th', 'D', '5'...), all clustered at 85-95% across the
   rect width — i.e. at the rect's right edge, where the next word starts.
3. Mechanism — raw content streams of the same redacted repro:
   - 1.28.2: `[(The loan was approved by )-6169.001( on behalf ...)]TJ`
   - 2.2:    `[(The loan was approved by )-5446.998( on behalf ...)]TJ`
   Both remove the target and insert a positioning gap, but 2.x computes the
   gap ~722 units (about 7.94 pt at 11 pt font) SHORTER. Following text really
   does move left into the rectangle zone — visually it is partially covered
   by the black box. This is a layout-fidelity regression in 2.x output, not
   an extraction-only artifact and not a security leak.
4. `apply_redactions` signature and defaults are IDENTICAL in both versions
   (images=2, graphics=1, text=0). Passing `text=0` explicitly under 2.x does
   not change the behavior — conclusion (3) ruled out.

## Consequences for the project

- The `pymupdf>=1.24,<2.0` pin stays: 2.x output is visually degraded (text
  encroaches under redaction boxes) and trips the geometric audit. Not a leak,
  but not acceptable output either.
- The Tier-2 geometric audit is NOT loosened (hard rule) — it correctly
  identifies that characters intrude into redaction rectangles; under the
  pinned version it measures 0/67 false alarms on clean documents.
- Runtime guard added (Task A2): pipeline refuses pymupdf >= 2.
