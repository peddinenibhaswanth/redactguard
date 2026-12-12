# Dependency pinning

`requirements.txt` uses floating floors with one hard cap (`pymupdf>=1.24,<2.0`,
because pymupdf 2.x changes redaction edge behaviour). Fresh installs can still
drift: in December 2025 a fresh resolve pulled langgraph 1.3.3 + langgraph-sdk
0.4.17 (which hard-requires the Rust-native `meteorjson`) and ormsgpack 1.13.1 -
both native DLLs blocked by some Windows Application Control policies, breaking
import entirely.

`requirements.lock` is the exact freeze of a clean venv that passes the full
test suite (66 passed, 1 skipped) **without GLiNER/torch installed**. Use it for
reproduction:

    python -m venv .venv
    .venv/Scripts/pip install -r requirements.lock      # exact reproduction
    # or floating within pins:
    .venv/Scripts/pip install -r requirements.txt

GLiNER remains optional: `pip install -r requirements-gliner.txt`.
