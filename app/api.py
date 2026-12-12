"""FastAPI wrapper around the same graph the CLI uses. Added once the CLI
pipeline was stable, per the guide's own sequencing (CLI first, API once
proven).

Validates uploads before they touch the pipeline: extension AND magic-byte
sniffing (not just trusting the client-supplied extension/content-type),
plus a size cap - a project about handling sensitive documents safely should
not itself accept arbitrary unchecked file uploads.
"""
import asyncio
import os
import time
import uuid

import filetype
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.config import OUTPUT_DIR
from app.main import run_pipeline

app = FastAPI(title="RedactGuard", description="PII detection, redaction, and verification for PDF/DOCX.")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20MB
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
ALLOWED_MIME_KINDS = {
    ".pdf": {"pdf"},
    ".docx": {"docx", "zip"},  # docx files are zip containers; filetype often reports "zip"
}
UPLOAD_DIR = os.path.join(OUTPUT_DIR, "uploads")

# Output retention: redacted PDFs and reports (the report intentionally
# contains PII spans for human review) must not accumulate on disk either.
# Files older than OUTPUT_TTL_SECONDS are deleted by a background sweeper;
# the download link works until then and returns 410 with a clear expiry
# message afterwards.
OUTPUT_TTL_SECONDS = int(os.getenv("OUTPUT_TTL_SECONDS", "3600"))
SWEEP_INTERVAL_SECONDS = int(os.getenv("SWEEP_INTERVAL_SECONDS", "300"))


def sweep_outputs(now: float = None) -> list:
    """Delete files in OUTPUT_DIR (and orphaned uploads) older than the TTL.
    Returns the list of deleted paths. Exposed for tests; the running server
    calls it on a timer."""
    now = now if now is not None else time.time()
    deleted = []
    for root in (OUTPUT_DIR, UPLOAD_DIR):
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                continue
            if now - os.path.getmtime(path) > OUTPUT_TTL_SECONDS:
                os.remove(path)
                deleted.append(path)
    return deleted


async def _sweeper_loop():
    while True:
        await asyncio.sleep(SWEEP_INTERVAL_SECONDS)
        try:
            sweep_outputs()
        except OSError:
            pass  # a file being written right now - next pass will get it


@app.on_event("startup")
async def _start_sweeper():
    asyncio.create_task(_sweeper_loop())


def _validate_upload(filename: str, content: bytes) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file extension '{ext}'. Only .pdf and .docx are accepted.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"File too large ({len(content)} bytes). Max is {MAX_UPLOAD_BYTES} bytes.")
    if len(content) == 0:
        raise HTTPException(400, "Empty file.")

    kind = filetype.guess(content)
    detected = kind.extension if kind else None
    if detected not in ALLOWED_MIME_KINDS[ext]:
        raise HTTPException(
            400,
            f"File content doesn't match its extension (claimed {ext}, detected {detected}). Refusing to process.",
        )
    return ext


@app.post("/redact")
async def redact_endpoint(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    content = await file.read()
    ext = _validate_upload(file.filename, content)

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = os.path.join(UPLOAD_DIR, safe_name)
    with open(saved_path, "wb") as f:
        f.write(content)

    # run_pipeline is synchronous and takes minutes - calling it directly in
    # the async handler blocks the event loop, so one in-flight redaction
    # froze every other request including /health. The threadpool keeps the
    # loop responsive; a real deployment would graduate to a task queue.
    final_state = await run_in_threadpool(run_pipeline, saved_path)
    report = final_state["report"]

    # Uploaded originals contain the very PII the tool exists to remove -
    # they must not accumulate on disk. The redacted output stays available
    # for download; the upload is deleted once the response is sent.
    background_tasks.add_task(os.remove, saved_path)

    return {
        "report": report,
        "download_url": f"/download/{os.path.basename(report['output_path'])}",
    }


@app.get("/download/{filename}")
async def download_endpoint(filename: str):
    safe_name = os.path.basename(filename)  # strip any path traversal attempt
    path = os.path.join(OUTPUT_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(
            410,
            f"File expired or never existed. Redacted outputs and reports are deleted "
            f"{OUTPUT_TTL_SECONDS} seconds after creation; please re-submit the document.",
        )
    return FileResponse(path, media_type="application/pdf", filename=safe_name)


@app.get("/health")
async def health():
    return {"status": "ok"}
