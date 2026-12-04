"""Attacks on the web service. Each test performs one attack and passes only when it fails.

Routes are attacked through a real server (uvicorn in a child process, with its own interface
pages and its own temporary folder); the queue, the time budget and the fault handler are
attacked by calling the service's own functions with a stand-in for the slow part."""

import asyncio
import hashlib
import http.client
import io
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import UploadFile
from starlette.requests import Request

from drawing_reader import app as service
from drawing_reader import limits, reader, review
from pdf_pages import add_text, blank_pdf, locked_pdf, saved, text_pdf

SECRET_NAME = "customer-part-7731.pdf"
SECRET_TEXT = "PROPRIETARY BRACKET 4471"
MARKUP = "<script>alert(1)</script>"
INTERFACE = {
    "index.html": "<!doctype html><title>Reader</title><p>reader page</p>",
    "404.html": "<!doctype html><title>Not found</title><p>own not-found page</p>",
    "unavailable/index.html": "<!doctype html><title>Unavailable</title><p>own fault page</p>",
}
NEEDED = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
}


class Server:
    def __init__(self, port: int, log: Path, temp: Path) -> None:
        self.port, self.log, self.temp = port, log, temp

    def request(
        self, method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            connection.request(method, path, body=body or None, headers=headers or {})
            response = connection.getresponse()
            found = {name.lower(): value for name, value in response.getheaders()}
            return response.status, found, response.read()
        finally:
            connection.close()

    def upload(self, data: bytes, name: str = "drawing.pdf") -> tuple[int, dict[str, str], bytes]:
        boundary = "drawingreaderboundary"
        body = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
                "Content-Type: application/pdf\r\n\r\n"
            ).encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        kind = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        return self.request("POST", "/api/read", body, kind)


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port: int = listener.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    root = tmp_path_factory.mktemp("service")
    interface = root / "interface"
    for name, text in INTERFACE.items():
        (interface / name).parent.mkdir(parents=True, exist_ok=True)
        (interface / name).write_text(text, encoding="utf-8")
    temp = root / "temp"
    temp.mkdir()
    log = root / "server.log"
    port = free_port()
    env = os.environ | {
        "DRAWING_READER_UI": str(interface),
        "TMP": str(temp),
        "TEMP": str(temp),
        "TMPDIR": str(temp),
    }
    command = [sys.executable, "-m", "uvicorn", "drawing_reader.app:app", "--port", str(port)]
    with log.open("wb") as output:
        child = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        running = Server(port, log, temp)
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    if running.request("GET", "/api/health")[0] == 200:
                        break
                except OSError:
                    pass
                assert time.monotonic() < deadline, log.read_text(errors="replace")
                time.sleep(0.2)
            yield running
        finally:
            child.terminate()
            child.wait(timeout=30)


def answer(body: bytes) -> Any:
    return json.loads(body.decode("utf-8"))


def test_every_response_carries_the_security_headers(server: Server) -> None:
    for method, path in [
        ("GET", "/"),
        ("GET", "/api/health"),
        ("GET", "/missing"),
        ("GET", "/api/missing"),
        ("GET", "/api/read"),
    ]:
        status, headers, _ = server.request(method, path)
        for name, value in NEEDED.items():
            assert headers.get(name.lower()) == value, (path, status, name)
        if path.startswith("/api/"):
            assert headers.get("cache-control") == "no-store", path


def test_no_api_documentation_route_is_served(server: Server) -> None:
    for path in ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"]:
        status, _, body = server.request("GET", path)
        assert status == 404, path
        assert b"own not-found page" in body
        assert b"openapi" not in body.lower() and b"swagger" not in body.lower()


def test_unknown_addresses_answer_the_apps_own_words(server: Server) -> None:
    status, headers, body = server.request("GET", "/no/such/page")
    assert status == 404 and b"own not-found page" in body
    assert headers["content-type"].startswith("text/html")
    status, headers, body = server.request("GET", "/api/no-such-route")
    assert status == 404 and answer(body) == {"error": "Not found."}


def test_wrong_methods_answer_plain_words(server: Server) -> None:
    status, _, body = server.request("GET", "/api/read")
    assert status == 405 and answer(body) == {"error": "That request is not available."}
    status, _, body = server.request("PUT", "/api/health", b"x", {"Content-Length": "1"})
    assert status == 405 and set(answer(body)) == {"error"}


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        (
            b'--b\r\nContent-Disposition: form-data; name="other"\r\n\r\nx\r\n--b--\r\n',
            "multipart/form-data; boundary=b",
        ),
        (b"file=drawing.pdf", "application/x-www-form-urlencoded"),
        (b'{"file": 1}', "application/json"),
    ],
)
def test_a_form_without_its_file_is_refused_without_framework_details(
    server: Server, body: bytes, kind: str
) -> None:
    status, _, reply = server.request("POST", "/api/read", body, {"Content-Type": kind})
    assert status == 400 and answer(reply) == {"error": "Upload a PDF drawing."}


def test_an_upload_declaring_more_than_the_limit_is_refused_before_it_is_received(
    server: Server,
) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    try:
        connection.putrequest("POST", "/api/read")
        connection.putheader("Content-Type", "multipart/form-data; boundary=b")
        connection.putheader("Content-Length", str(service.MAX_REQUEST + 1))
        connection.endheaders()  # no body is sent: the answer must not wait for one
        response = connection.getresponse()
        assert response.status == 413
        assert set(answer(response.read())) == {"error"}
    finally:
        connection.close()


def test_an_upload_that_does_not_declare_its_length_is_refused(server: Server) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    try:
        connection.putrequest("POST", "/api/read")
        connection.putheader("Content-Type", "multipart/form-data; boundary=b")
        connection.putheader("Transfer-Encoding", "chunked")
        connection.endheaders()
        connection.send(b"5\r\n%PDF-\r\n0\r\n\r\n")
        response = connection.getresponse()
        assert response.status == 411
        assert set(answer(response.read())) == {"error"}
    finally:
        connection.close()


def test_a_file_that_is_not_a_pdf_is_refused(server: Server) -> None:
    status, _, body = server.upload(b"PK\x03\x04 not a drawing", "drawing.zip")
    assert status == 415 and answer(body) == {"error": "Upload a PDF drawing."}


@pytest.mark.parametrize("data", [b"%PDF-1.7\n garbage that is no PDF", locked_pdf()])
def test_malformed_and_locked_pdfs_are_refused_in_plain_words(server: Server, data: bytes) -> None:
    status, headers, body = server.upload(data)
    result = answer(body)
    assert status == 200 and headers["content-type"] == "application/json"
    assert result["status"] == "Not read" and result["items"] == []
    text = body.decode("utf-8").lower()
    assert "traceback" not in text and "pdfium" not in text and "error" not in result


def test_drawing_text_comes_back_as_data_with_its_evidence(server: Server) -> None:
    drawing = text_pdf(
        [
            {"text": "NOTES:", "x": 40, "y": 250, "size": 10},
            {"text": "1.", "x": 40, "y": 232, "size": 10},
            {"text": "BREAK ALL SHARP EDGES.", "x": 55, "y": 232, "size": 10},
            {"text": "2.", "x": 40, "y": 214, "size": 10},
            {"text": MARKUP, "x": 55, "y": 214, "size": 10},
        ]
    )
    status, headers, body = server.upload(drawing)
    assert status == 200
    # The API answers data only: a browser told not to sniff never runs it as a page.
    assert headers["content-type"] == "application/json"
    assert headers["x-content-type-options"] == "nosniff"
    result = answer(body)
    texts = [item["text"] for item in result["items"]]
    assert "BREAK ALL SHARP EDGES." in texts
    assert MARKUP in texts  # returned exactly as printed, for the page to show as text
    assert all(item["evidence"].startswith("data:image/png;base64,") for item in result["items"])
    assert result["pages"][0]["status"].startswith("Read")


def test_no_drawing_content_or_name_is_logged_and_no_temporary_file_is_left(
    server: Server,
) -> None:
    # Over a megabyte, so the form parser spools the upload to a temporary file.
    drawing = text_pdf([{"text": SECRET_TEXT, "x": 40, "y": 150, "size": 12}])
    padded = drawing + b"\n%" + b"0" * 1_500_000 + b"\n"
    status, _, _ = server.upload(padded, SECRET_NAME)
    assert status == 200
    deadline = time.monotonic() + 10
    digest = hashlib.sha256(padded).hexdigest()
    while digest not in server.log.read_text(errors="replace") and time.monotonic() < deadline:
        time.sleep(0.1)
    log = server.log.read_text(errors="replace")
    assert digest in log
    assert SECRET_NAME not in log and "7731" not in log
    assert "PROPRIETARY" not in log and "4471" not in log
    assert list(server.temp.iterdir()) == []


def upload_of(data: bytes) -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename="drawing.pdf")


def test_a_full_queue_is_told_to_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def attack() -> list[int]:
        release = asyncio.Event()

        async def slow(data: bytes) -> dict[str, Any]:
            await release.wait()
            return {"status": "Read", "pages": [], "items": []}

        monkeypatch.setattr(service, "read_in_child", slow)
        monkeypatch.setattr(service, "reading", asyncio.Semaphore(1))
        monkeypatch.setattr(service, "queued", 0)
        drawing = blank_pdf(1)
        tasks = [asyncio.create_task(service.read(upload_of(drawing))) for _ in range(3)]
        await asyncio.sleep(0.3)
        # Bounded, so a missing queue limit fails here instead of waiting behind the others.
        refused = await asyncio.wait_for(service.read(upload_of(drawing)), 5)
        release.set()
        answered = [await task for task in tasks]
        return [refused.status_code] + [response.status_code for response in answered]

    assert asyncio.run(attack()) == [429, 200, 200, 200]
    assert service.queued == 0


def test_a_read_over_its_time_budget_is_stopped_and_its_process_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Starting a reading process takes longer than this budget, so the read must overrun.
    monkeypatch.setattr(service, "READ_SECONDS", 0.05)
    assert asyncio.run(service.read_in_child(blank_pdf(1))) is None
    assert multiprocessing.active_children() == []
    monkeypatch.setattr(service, "read_in_child", lambda data: asyncio.sleep(0, None))
    monkeypatch.setattr(service, "reading", asyncio.Semaphore(1))
    response = asyncio.run(service.read(upload_of(blank_pdf(1))))
    assert response.status_code == 503 and b"too long" in response.body


def test_a_fault_answers_plain_words_without_its_details() -> None:
    fault = RuntimeError("C:\\private\\path secret detail")

    def at(path: str) -> Request:
        return Request({"type": "http", "method": "POST", "path": path, "headers": []})

    response = asyncio.run(service.fault_page(at("/api/read"), fault))
    assert response.status_code == 500
    assert b"secret" not in response.body and b"private" not in response.body
    assert set(json.loads(bytes(response.body))) == {"error"}
    page = asyncio.run(service.fault_page(at("/somewhere"), fault))
    assert page.status_code == 500 and page.headers["content-type"].startswith("text/html")


def test_error_pages_still_answer_when_the_interface_is_not_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(service, "UI", tmp_path / "not-built")
    response = service.page(service.UI / "404.html", 404)
    assert response.status_code == 404 and b"Page not found" in response.body
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_the_shipped_catalogue_is_the_default_and_holds_both_lists() -> None:
    assert service.CATALOGUE == Path(service.__file__).with_name("export-catalogue.json")
    catalogue = json.loads(service.CATALOGUE.read_text(encoding="utf-8"))
    assert len(catalogue["eccn_headings"]) > 600 and len(catalogue["uk_dual_use_entries"]) > 300
    assert limits.MAX_BYTES < service.MAX_REQUEST


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_rotated_pages_produce_valid_evidence_crops(angle: int) -> None:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument.new()
    page = document.new_page(612.0, 792.0)
    add_text(
        document, page, {"text": "1. BREAK ALL SHARP EDGES.", "x": 40.0, "y": 720.0, "size": 12.0}
    )
    page.gen_content()
    page.set_rotation(angle)
    data = saved(document)
    index: dict[str, Any] = {"airbus": {}, "jsc": {}}
    catalogue = json.loads(service.CATALOGUE.read_text(encoding="utf-8"))
    report = reader.read_selectable(data, index, catalogue)
    shown = review.review(data, report)
    assert len(shown["items"]) >= 1
    assert all(item["evidence"].startswith("data:image/png;base64,") for item in shown["items"])
    # Clamping prevents invalid PIL crop coordinates even on out-of-bounds boxes.
    box = review.crop_box((700.0, -50.0, 720.0, -40.0), (612.0, 792.0), (1224, 1584))
    assert 0 <= box[0] < box[2] <= 1224 and 0 <= box[1] < box[3] <= 1584
