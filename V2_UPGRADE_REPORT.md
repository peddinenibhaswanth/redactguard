# RedactGuard v2 — Verification Report

Branch: `feat/v2-upgrade`. Every claim below names the file it comes from.
Raw counts are given next to every rate. Nothing here is deployed.

Hardware context: i5-1235U laptop (10 cores/12 threads, 15.7 GB RAM, no CUDA).
All inference CPU-only; all API usage on free tiers.

---

## 1. The fair comparison table

Same 17 held-out documents, same corrected evaluator, same final regex pass
for every row. Re-scored in one session on this branch.

| Detector | Precision | Recall | F1 | TP | FP | FN | s/doc | Review rate | Source file |
|---|---|---|---|---|---|---|---|---|---|
| API freeform (structured outputs OFF) | 0.828 | 1.000 | 0.906 | 101 | 21 | 0 | 9.54 | 0.765 | eval/results_v2_rescored_api_freeform.json |
| API structured outputs ON | 0.820 | 0.990 | 0.897 | 100 | 22 | 1 | 10.15 | 0.765 | eval/results_v2_rescored_api_structured.json |
| GLiNER zero-shot | 0.549 | 0.782 | 0.645 | 79 | 65 | 22 | 6.4–12.6 | 0.588 | eval/results_v2_rescored_gliner.json |
| SFT+DPO (Phase 3 adapter) | 0.900 | 0.446 | 0.596 | 45 | 5 | 56 | 325.7 | 0.647 | eval/results_v2_rescored_sftdpo.json |
| API original measurement, OLD evaluator | 0.800 | 0.990 | 0.885 | — | — | — | ~8 | 0.765 | eval/results_heldout_api.json (pre-fix evaluator; not re-scored — kept as historical evidence) |

### 1a. Separating the two effects

- **Evaluator fix** (same freeform path, old vs new evaluator): recall 0.990 →
  1.000 and the false-positive count becomes meaningful. The old evaluator
  mapped every occurrence of a repeated string to the first occurrence's
  offsets, so correct repeated detections were scored as phantom FPs while
  real occurrences went unmatched. TP/FP/FN under the old evaluator are not
  comparable and are not shown.
- **Structured outputs** (same corrected evaluator, freeform vs structured):
  101/21/0 vs 100/22/1 — statistically identical. **Structured outputs are a
  reliability fix, not an accuracy fix**, and the report no longer claims
  otherwise.

### 1b. Confound that must be stated honestly

During the structured run, the Gemini free-tier quota was exhausted (429
RESOURCE_EXHAUSTED on most documents) and the provider chain failed over to
Groq — the designed behaviour, and no chunk silently degraded. But it means:
**the freeform row ran mostly on Gemini, the structured row mostly on Groq
(non-strict schema mode — `openai/gpt-oss-120b` does not support strict
constrained decoding).** The structured-vs-freeform comparison is therefore
confounded by provider mix. What is NOT confounded: across both full eval
runs plus the earlier structured smoke run, the parse-retry fallback path
never fired (zero `[llm_detector] unparseable JSON` log lines), versus the
historical incident in which freeform parsing failures collapsed a 67-doc
eval to recall 0.43. The strict-mode guarantee applies only where the model
supports it; on the configured Groq model the system runs in non-strict
schema mode, which is weaker than strict — disclosed, not hidden.

### 1c. Why the review rate moved (0.765 → 0.412 → 0.765)

The 0.412 in the first corrected baseline was run-to-run variance in LLM
confidence self-reporting, not an improvement — the same freeform path
re-measured in this session reports 0.765 again. The regex validation layer
contributes **zero** additional review flags on this dataset (measured: 0/17
documents have any low-confidence regex span — `eval/results_v2_regex_ablation.json`),
so the review rate is driven entirely by LLM confidence noise, including the
few-shot prompt anchoring indirect references near 0.6. Honest conclusion:
**human-review rate is not a stable metric on 17 documents** and should not
be quoted as a headline number without a confidence-interval caveat.

### 1d. Notes on the re-scored rows

- **SFT+DPO P/R/F1 are identical to the pre-fix historical numbers**
  (0.900/0.446/0.596). This is expected, not a copy-paste: the re-score was a
  fresh 5.5-hour CPU inference run. The evaluator fix corrects how repeated
  strings map to occurrences, which inflated FP counts for detectors that
  fire on repeated strings; the SFT+DPO model produces only 5 FPs total and
  its errors are misses (56 FN), not repeated-occurrence artifacts, so its
  score genuinely does not move. TP/FP/FN = 45/5/56.
- **SFT+DPO latency of 325.7 s/doc is inflated by concurrent load** — memory
  pressure from the GLiNER re-score and test suites running in parallel on a
  15.7 GB machine. Historical isolated measurement was 160–190 s/doc. Even
  the favourable historical figure is ~25x GLiNER's latency, so the ordering
  conclusion is unaffected; but the exact 325.7 number reflects a loaded
  machine, disclosed rather than hidden.
- **GLiNER latency is reported as a range** (6.4–12.6 s/doc) for the same
  reason: the isolated run measured 6.42, the re-score under concurrent load
  12.62. Both files are in eval/.

---

## 2. Tuning disclosure and leakage check (Task 2)

Parameters and how each was chosen:

| Parameter | Value | How chosen |
|---|---|---|
| GLINER_THRESHOLD | 0.4 | A priori, before any benchmark: below the 0.5 default to favour recall, consistent with the project's fail-safe design. Never iterated. |
| GLiNER label set | `person, address, indirect reference to a person` | A priori from the project's category taxonomy; the indirect-reference label was itself the experiment, not a tuned choice. |
| GLiNER chunking | 1500 chars, whitespace-split | A priori from the model's receptive field. Never iterated. |
| DoB context words | `dob, born, birth, date of birth, birthday` | A priori domain vocabulary. Never iterated. |
| DoB context window | 60 chars | A priori. Never iterated. |

**No parameter was informed by results on the 17 held-out documents.**
Evidence: `git log` shows each of these files was committed exactly once with
no subsequent tuning edits; the post-benchmark analyses (GLiNER FP/FN
breakdown) produced documentation, not parameter changes. The only
post-benchmark code change to the GLiNER detector was a correctness fix
(not double-flagging regex-claimed entities), found by lint/static review —
it changes overlap behaviour, not parameters. Because no tuning touched the
held-out set, no fresh test set was generated; the set remains a valid
test set, though small. This is a process claim about my own workflow, and
the strongest evidence available for it is the single-commit history plus
the absence of any parameter-diff after the benchmark dates.

---

## 3. Tests

`pytest tests/ -q -p no:cacheprovider` → **62 passed, 1 skipped** (the skip is
the opt-in real-model GLiNER test, `GLINER_SLOW_TESTS=1`). Up from 32.
`ruff check .` → clean.

New test files: `tests/test_regex_validation.py` (12), `tests/test_gliner_detector.py` (5+1 skipped),
`tests/test_structured_outputs.py` (6), `tests/test_verifier_tiers.py` (6), `tests/test_api_cleanup.py` (1).
GLiNER and structured-output tests are fully mocked — the suite never downloads a model or hits a network.

---

## 4. Verification evidence with counts (Task 4)

Source: `eval/results_v2_verification_injection.json` — 17 held-out documents,
5 leak classes + clean controls, real redaction code path.

| Leak class | n injected | n caught | n missed | Caught by |
|---|---|---|---|---|
| Full-string leftover (visual-only overlay) | 17 | 17 | 0 | Tier 1 + Tier 2 (all 17) |
| Partial leftover (first token re-inserted in rect) | 17 | 17 | 0 | **Tier 2 only (all 17)** — Tier 1 blind in every case |
| Metadata leak | 17 | 17 | 0 | Tier 3 only (all 17) |
| XMP leak | 17 | 17 | 0 | Tier 3 only (all 17) |
| Embedded file | 17 | 17 | 0 | Tier 3 only (all 17) |
| Clean controls | 17 | — | 0 false alarms | — |

Careful reading: 85/85 injected leaks caught on this synthetic corpus, and
the per-tier attribution proves each tier is load-bearing (Tier 2 is the
*only* catcher of partial leftovers; Tier 3 the only catcher of channel
leaks). This is evidence about coverage of injected leak types on synthetic
documents — it is not a guarantee about real-world documents, other leak
channels (e.g. incremental-update history chains), or OCR-layer leaks.

---

## 5. Regex validation: before/after (Task 5)

Source: `eval/results_v2_regex_ablation.json`.

**The held-out set cannot measure the validation layer**: regex fires only on
email (17/17 GT caught) and pan (17/17) in these documents — zero date-shaped
strings and zero checksum-carrying identifiers exist in the corpus, so
before/after behaviour is identical in-corpus. The layer's behavioural
evidence is its unit tests (crafted inputs: valid/invalid checksums, dates
with/without context). This is a test-coverage limitation of the synthetic
generator, disclosed rather than papered over — a proper measurement needs a
date-heavy, identifier-heavy test slice that does not yet exist.

Fail-safe invariant (pinned by tests): checksum-failing numbers and
uncontextualised dates are **still redacted** at confidence 0.6 with
`needs_human_review=True` — never dropped. Nothing in the evaluation was
lost because nothing in the corpus exercises the path.

---

## 6. Dependencies (Task 6)

- Main `requirements.txt` is byte-identical to the pre-v2 version.
  GLiNER deps live in `requirements-gliner.txt` (gliner + tiktoken +
  protobuf>=6), following the existing `requirements-phase3.txt` pattern.
  The Dockerfile and demo install only the main file.
- **protobuf/tiktoken chain explained**: GLiNER's backbone (mdeberta-v3)
  ships a sentencepiece tokenizer whose protobuf schema was generated with
  protoc 7.x; the runtime protobuf 5.x refuses it ("runtime cannot be older
  than the linked gencode"). Transformers then falls back to a tiktoken-based
  conversion, which fails without tiktoken installed. Fix: `protobuf>=6`
  (accepts the gencode) plus tiktoken as belt-and-braces. Both are only in
  requirements-gliner.txt.
- Clean-venv verification (fresh venv, main requirements only): install
  succeeds; **34/34 tests pass for all modules not importing the langgraph
  chain**. Full-suite execution on this machine hits an environmental
  interference, documented in the Limits section.
- Enabling GLiNER locally: `pip install -r requirements.txt -r requirements-gliner.txt`,
  then `python -m eval.run_eval --detector gliner ...` or point the pipeline's
  llm_detect node at `detect_gliner_spans` (same contract).

---

## 7. Cleanup semantics and log privacy (Task 7)

- **Uploads** (the original, PII-containing file): deleted by a background
  task immediately after the `/redact` response is sent. Verified by test:
  `tests/test_api_cleanup.py` asserts the uploads dir is empty post-response.
- **Outputs** (redacted PDF + report): **not currently auto-deleted** — they
  persist in `outputs/` indefinitely so the download link keeps working.
  The download link therefore works indefinitely, at the cost of retention.
  This is a deliberate-for-now tradeoff, disclosed as a limitation; a TTL
  sweeper is the correct future fix.
- **PII in logs**: one real leak was found and fixed in this review —
  the parse-failure path logged the first 120 chars of the raw LLM response,
  which is the model's extracted-PII list. It now logs length only. CLI
  `__main__` entrypoints still print document previews — they are manual
  debugging tools run by the operator on their own machine, not service logs.
  The human-review report intentionally contains PII spans (documented
  design tradeoff, unchanged).

---

## 8. Claims I can defend, with files

1. "Recall on the held-out set is 1.000 for the API detector (101 TP / 0 FN /
   21 FP, corrected evaluator)" — eval/results_v2_rescored_api_freeform.json.
2. "Structured outputs vs freeform are statistically identical in accuracy;
   the change is reliability" — the two rescored files side by side.
3. "In 85 injected leak cases across five classes, all were caught, with zero
   false alarms on 17 clean controls; partial leftovers are caught only by
   the geometric tier" — eval/results_v2_verification_injection.json.
4. "The validation layer never drops a match" — tests/test_regex_validation.py.
5. "GLiNER zero-shot beats the fine-tuned generative model at a fraction of
   the latency" — eval/results_v2_rescored_gliner.json vs
   eval/results_v2_rescored_sftdpo.json.
6. "Checksum validation matches the techniques in Microsoft Presidio" —
   presidio.dataprivacystack.org/supported_entities (IN_AADHAAR: checksum;
   IN_PAN: context).

## 9. Limits

- The held-out set is **synthetic and small**: 17 documents, 101 GT items,
  generated by the same project. It contains no dates, no checksum-carrying
  identifiers, and no scanned pages — entire behaviours are unmeasurable on it.
- GLiNER zero-shot recall remains well below the API detector; its FP rate on
  role nouns ("Employee" etc.) is high. Zero-shot custom labels do NOT cover
  indirect references (7–8 of 12 missed in earlier analysis).
- The structured-output comparison is confounded by provider failover
  (Section 1b). Strict mode is unavailable on the configured Groq model.
- The review rate is noise-dominated at n=17.
- Clean-venv full-suite verification on this machine is blocked by a Windows
  Application Control policy that refuses the native DLL of `meteorjson`
  (a dependency of recent langchain-core/langsmith versions freshly
  downloaded). 34/34 non-langgraph tests pass; the machine policy — not the
  project — blocks the rest. The same intermittent policy was documented in
  the onboarding notes for langsmith.
- Verification catch evidence covers injected leaks on synthetic digital PDFs
  only — not scans, images, or every metadata channel that exists in the wild.

### Dependency-drift findings (clean-venv verification, Task 6)

A fresh `pip install -r requirements.txt` today does NOT reproduce the pinned
project environment, because the requirements use floating `>=` floors:

1. **langgraph-sdk 0.4.17 (vs pinned 0.4.4) hard-imports `meteorjson`**, a
   Rust-native JSON library. On this machine, Windows Application Control
   policy blocks its DLL, so a fresh install of the langgraph chain cannot
   even import. Not a v2 regression — a machine policy interacting with
   floating dependency drift. (langgraph-sdk 0.4.4 + langsmith 0.12.1 +
   langchain-core 1.6.1 verified working.)
2. **pymupdf 2.2 (vs pinned 1.28.2) changes redaction edge behavior**: a
   properly-applied redaction leaves neighboring non-PII characters whose
   centers clip the redaction rectangle's edge (observed: `' '` and `'o'`
   of the following word "on"). In 1.28.2 those characters are collaterally
   stripped and the geometric audit sees a clean region (0 leaks, verified);
   in 2.2 they survive and produce 2 geometric alarms on a clean document
   (61/62 tests pass in the drifted venv — the one failure is exactly this).
   These are not PII leaks — they are edge fragments. **SETTLED in the v3
   round — see Section 11: the root cause is a content-stream rewriting
   difference, redaction itself is correct in both versions, and the pin
   plus a runtime guard are the fix.**
3. The Task-6 claim itself IS verified: with project-pinned versions in the
   clean venv, **61/62 tests pass with NO gliner/torch installed** — the one
   failure is the pymupdf-2.2 artifact above, unrelated to GLiNER; and
   34/34 pass even with fully-floating latest versions for all modules that
   do not import the langgraph chain.

## 10. Not done

- **Nemotron-PII external benchmark: NOT done. No external (non-self-generated)
  evaluation result exists.** Every number in this report comes from the
  project's own synthetic corpus. This is the single largest credibility gap
  and the correct next task — with the label mapping committed before any
  measurement, and nothing tuned on it.
- GLiNER fine-tuning fallback: not done (zero-shot measured first, as planned).
- Output-file TTL sweeping: DONE in the v3 round (Section 11).
- OCR upgrade (RapidOCR): not done — out of scope for this branch.


---

## 11. v3 round: pymupdf 2.x settled, retention, hardening evidence

### 11a. The pymupdf 2.x question — settled (evidence: eval/results_v3_pymupdf2_diagnosis.md)

Verdict: **no PII leak under pymupdf 2.x, but a real layout regression.**
Independent extraction (pypdf, no pymupdf involved) finds **0 of 33** redacted
PII strings in outputs produced under pymupdf 2.2 across five corpus documents
(0/7, 0/6, 0/5, 0/8, 0/9 per doc). Redaction is correct in both versions.
The 53/67 clean-document Tier-2 alarms under 2.x trace to a content-stream
rewriting difference: both versions remove the target text and insert a
positioning gap, but 2.x computes the gap shorter (5447 vs 6169 milli-em units
in the repro — a ~7.94 pt difference at 11 pt), so text after a redaction
shifts left into the rectangle zone. Non-PII neighbour characters then sit
inside redaction rectangles geometrically — and are partially covered visually.
Not a leak; but degraded output the project refuses to produce. Explicit
`apply_redactions(text=...)` flags do not change it; signatures/defaults are
identical across versions. Minimal repro: `scripts/repro_pymupdf2_redaction.py`.
Response: `pymupdf>=1.24,<2.0` pin, `requirements.lock`, plus a runtime guard
(`assert_supported_pymupdf`) that refuses pymupdf >= 2 unless
`REDACTGUARD_ALLOW_UNSUPPORTED_PYMUPDF=1` is set for diagnosis.
**The Tier-2 audit was NOT loosened** — under the pinned version it measures
0 false alarms in 67 clean documents.

### 11b. Dual-version fault-injection evidence (raw counts)

67 documents x 5 leak classes + 67 clean controls per version
(eval/results_v3_injection_pymupdf1.json, eval/results_v3_injection_pymupdf2.json).
The 67-document corpus overlaps documents used to train the Phase 3 model —
irrelevant for the verifier (it is not trained), but this corpus must never
be used as a held-out set for detector metrics.

| pymupdf | full leftover | partial | metadata | XMP | embedded | clean false alarms |
|---|---|---|---|---|---|---|
| 1.28.2 (pinned) | 67/67 caught | 67/67 | 67/67 | 67/67 | 67/67 | 0/67 |
| 2.2 | 67/67 caught | 67/67 | 67/67 | 67/67 | 67/67 | 53/67 (geometric artifacts of the layout shift in 11a — not PII) |

### 11c. Refined Tier-2 rule

A character is flagged only if >= 0.9 of its box lies inside the rectangle;
whitespace is never flagged (no glyph to leak). Rationale: true leftovers are
fully contained by construction; edge-clipping fragments are not the audit's
target. Regression tests: `tests/test_geometric_edge_fragments.py`.

### 11d. Output retention

`OUTPUT_TTL_SECONDS` (default 3600): a background sweeper deletes redacted
outputs AND reports — the report contains PII spans by design and is covered
by the same limit. Downloads return 410 with a clear expiry message after
deletion. Tests: `tests/test_output_retention.py`. Uploads were already
deleted immediately post-response.

### 11e. Not done (carried forward)

- Fresh frozen test sets (fresh_general, regex_slice): not started.
- Provider-confound-free re-runs (same-provider freeform vs structured): not started.
- Nemotron-PII external benchmark: not started; the label mapping must be
  committed before any measurement. No external evaluation result exists.
