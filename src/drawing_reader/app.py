"""The live app's web service: a person uploads a drawing PDF and gets its review (`review.review`
of `reader.read_selectable`), served with the app's pages from one origin. Nothing is stored.

Each control below answers a threat to the drawings, the service or its visitors:
- an upload must declare its length, at most `MAX_REQUEST` bytes, before any of it is received
  (else 411 or 413); its file is read to at most `limits.MAX_BYTES` and must be a PDF (413, 415);
- the read runs in a child process under a time budget and is killed when it overruns (503);
- one read at a time, with at most WAITING more queued; any further request is told to retry (429);
- logs hold a drawing's SHA-256 and the outcome, never its content or file name;
- no API documentation routes, every error is the app's own page or a plain message (a built-in
  page when the interface is not built), and every response carries the security headers.

    uv run --no-sync uvicorn drawing_reader.app:app --host 127.0.0.1 --port 8000
"""

import asyncio
import hashlib
import json
import logging
import multiprocessing
import os
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from drawing_reader import limits

ROOT = Path(__file__).resolve().parents[2]
UI = Path(os.environ.get("DRAWING_READER_UI", ROOT / "web/dist"))
CATALOGUE = Path(
    os.environ.get("DRAWING_READER_CATALOGUE", Path(__file__).with_name("export-catalogue.json"))
)
INDEX = os.environ.get("DRAWING_READER_INDEX")  # a specification index, if the site has one
READ_SECONDS = 90.0
WAITING = 2
# The upload's file plus room for the multipart form around it.
MAX_REQUEST = limits.MAX_BYTES + 64_000
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
}
MESSAGES = {
    400: "Upload a PDF drawing.",
    411: "The upload did not say how large it is. Try again from the reader's page.",
    413: "The file is larger than 25 MB. Upload a smaller drawing.",
    415: "Upload a PDF drawing.",
    429: "The service is reading other drawings. Try again in a minute.",
    503: "The drawing took too long to read. Try a smaller or simpler drawing.",
}

# A page for when the interface is not built: the service still never shows the framework's.
FALLBACK = (
    '<!doctype html><html lang="en"><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
    "<title>{title} - Engineering Drawing Intelligence</title><main><h1>{title}</h1>"
    '<p>{text}</p><p><a href="/">Back to Engineering Drawing Intelligence</a></p></main></html>'
)

log = logging.getLogger("drawing_reader.app")
log.setLevel(logging.INFO)
if not log.handlers:
    log.addHandler(logging.StreamHandler())
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
reading = asyncio.Semaphore(1)
queued = 0


def child_read(data: bytes, catalogue_path: str, index_path: str | None, out: Connection) -> None:
    """Read one drawing in a child process and send back its review."""
    from drawing_reader import reader, review

    catalogue = json.loads(Path(catalogue_path).read_text(encoding="utf-8"))
    index = json.loads(Path(index_path).read_text(encoding="utf-8")) if index_path else {}
    out.send(review.review(data, reader.read_selectable(data, index, catalogue)))
    out.close()


async def read_in_child(data: bytes) -> dict[str, Any] | None:
    """The review of `data`, or None when the read overruns READ_SECONDS (the child is killed)."""
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=child_read, args=(data, str(CATALOGUE), INDEX, send))
    child.start()
    send.close()
    try:
        ready = await asyncio.to_thread(receive.poll, READ_SECONDS)
        if not ready:
            return None
        result: dict[str, Any] = receive.recv()
        return result
    except EOFError:
        raise RuntimeError("the read stopped without a result") from None
    finally:
        receive.close()
        if child.is_alive():
            child.kill()
        child.join()


def plain(status: int) -> JSONResponse:
    return JSONResponse({"error": MESSAGES[status]}, status_code=status, headers=HEADERS)


def page(path: Path, status: int) -> Response:
    """The interface's own page, or a plain built-in one when the interface is not built."""
    if path.is_file():
        return FileResponse(path, status_code=status, headers=HEADERS)
    if status == 404:
        title, text = "Page not found", "There is no page at that address."
    else:
        title, text = "Not available", "The reader could not answer that. Try again."
    html = FALLBACK.format(title=title, text=text)
    return HTMLResponse(html, status_code=status, headers=HEADERS)


@app.middleware("http")
async def headers(request: Request, call_next: Any) -> Response:
    if request.method == "POST":
        # Refused on its headers, so an oversized body is never received or spooled to disk.
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return plain(411)
        if int(length) > MAX_REQUEST:
            return plain(413)
    response: Response = await call_next(request)
    for name, value in HEADERS.items():
        response.headers.setdefault(name, value)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/read")
async def read(file: UploadFile) -> JSONResponse:
    global queued
    data = await file.read(limits.MAX_BYTES + 1)
    await file.close()
    if len(data) > limits.MAX_BYTES:
        return plain(413)
    if not data.startswith(b"%PDF-"):
        return plain(415)
    if queued >= WAITING + 1:
        return plain(429)
    queued += 1
    try:
        async with reading:
            started = time.monotonic()
            result = await read_in_child(data)
    finally:
        queued -= 1
    digest = hashlib.sha256(data).hexdigest()
    if result is None:
        log.info("read %s timed out after %.0f s", digest, READ_SECONDS)
        return plain(503)
    log.info(
        "read %s: %s, %d pages, %d items in %.1f s",
        digest,
        result["status"],
        len(result["pages"]),
        len(result["items"]),
        time.monotonic() - started,
    )
    return JSONResponse(result, headers=HEADERS)


@app.api_route("/api/{rest:path}", methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"])
async def unknown_api(request: Request, rest: str) -> Response:
    """An API address or method the routes above do not answer. Without this the interface's
    pages would answer it, as an HTML page where a caller expects data."""
    known = {route.path for route in app.routes if isinstance(route, APIRoute)}
    raise HTTPException(405 if request.url.path in known else 404)


@app.exception_handler(HTTPException)
async def error_page(request: Request, error: HTTPException) -> Response:
    """Every other error is the app's own page (or a plain message on the API), never the
    framework's."""
    if request.url.path.startswith("/api/"):
        message = "That request is not available." if error.status_code != 404 else "Not found."
        return JSONResponse({"error": message}, status_code=error.status_code, headers=HEADERS)
    path = UI / "404.html" if error.status_code == 404 else UI / "unavailable/index.html"
    return page(path, error.status_code)


@app.exception_handler(RequestValidationError)
async def refused_form(request: Request, error: RequestValidationError) -> Response:
    """A form without its file is refused in plain words, never with the framework's details."""
    return plain(400)


@app.exception_handler(Exception)
async def fault_page(request: Request, error: Exception) -> Response:
    log.error("fault on %s: %s", request.url.path, type(error).__name__)
    if request.url.path.startswith("/api/"):
        message = "The drawing could not be read. Try again or use another file."
        return JSONResponse({"error": message}, status_code=500, headers=HEADERS)
    return page(UI / "unavailable/index.html", 500)


if UI.is_dir():
    app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
