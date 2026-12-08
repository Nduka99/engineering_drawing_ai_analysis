"""The local models, listed in models.json: each file's source, revision, size, SHA-256,
licence, role and the llama-server options it runs with.

Copied from the author's care-inspection-reader (github.com/Nduka99/care-inspection-reader,
`models.py`, MIT), itself from the author's homecare_intelligence
(github.com/Nduka99/homecare_intelligence). The files live in the git-ignored `models/` folder,
which this repository does not include: fetch each from its source and the pin is checked. A model
is served only after its SHA-256 matches. The llama-server program is found on PATH, or at the path
in the `LLAMA_SERVER` environment variable. Changed from the copy: a missing file's message asks for
a hardlink first, then a download from the source the manifest names.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MANIFEST = Path("models.json")
FOLDER = Path("models")
START_TIMEOUT_SECONDS = 600


def read(manifest: Path = MANIFEST) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = json.loads(manifest.read_text(encoding="utf-8"))
    return entries


# The manifest also pins files that are not language models (the OCR detector and reader).
LABELLER = "role and topic labeller candidate"


def labellers(manifest: Path = MANIFEST) -> list[str]:
    """The names of the labeller candidates, in manifest order."""
    return [item["name"] for item in read(manifest) if item["role"] == LABELLER]


def entry(name: str, manifest: Path = MANIFEST) -> dict[str, Any]:
    for item in read(manifest):
        if item["name"] == name:
            return item
    raise SystemExit(f"no model named {name!r} in {manifest}")


def sha256(path: Path) -> str:
    """The file's SHA-256, read in chunks (model files run to tens of gigabytes)."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def problems(entries: list[dict[str, Any]], folder: Path, quick: bool) -> list[str]:
    """What is missing or changed: every file's size, and its SHA-256 unless `quick`."""
    found = []
    for item in entries:
        path = folder / item["file"]
        if not path.is_file():
            found.append(
                f"missing: {path}; hardlink {item['file']} from an existing copy, or "
                f"download it from https://huggingface.co/{item['source']} into {folder}"
            )
        elif path.stat().st_size != item["bytes"]:
            found.append(f"size differs: {item['file']}")
        elif not quick and sha256(path) != item["sha256"]:
            found.append(f"SHA-256 differs: {item['file']}")
    return found


def check_ocr_assets() -> None:
    """Verify the exact files the detector and local line reader will load."""
    from drawing_reader import boxes, crops

    paths = {boxes.MODEL, crops.MODEL, crops.CONFIG}
    pinned = [item for item in read() if FOLDER / item["file"] in paths]
    if {FOLDER / item["file"] for item in pinned} != paths:
        raise SystemExit("the OCR detector, reader and character configuration need manifest pins")
    found = problems(pinned, FOLDER, quick=False)
    if found:
        raise SystemExit("; ".join(found))


def server_program() -> str:
    """The llama-server program to run, or a plain message saying how to provide it (without
    this check, a missing program surfaces as a bare operating-system error)."""
    program = os.environ.get("LLAMA_SERVER", "llama-server")
    found = shutil.which(program)
    if found is None:
        raise SystemExit(
            f"llama-server not found ({program}): put llama.cpp's llama-server on PATH, or set "
            "LLAMA_SERVER to its full path"
        )
    return found


def server_version() -> str:
    """llama-server's own version line, such as "version: 10298 (15586e2d7)"."""
    done = subprocess.run(
        [server_program(), "--version"], capture_output=True, text=True, check=False
    )
    for line in (done.stdout + done.stderr).splitlines():
        if line.startswith("version:"):
            return line
    raise SystemExit("llama-server printed no version line")


def pinned_files(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The entries a model needs served: itself, any extra shards, and its vision projector."""
    items = [item]
    for shard_name in item.get("shards", []):
        items.append(entry(shard_name))
    if "projector" in item:
        items.append(entry(item["projector"]))
    return items


def server_command(item: dict[str, Any], port: int) -> list[str]:
    program = server_program()
    model = str(FOLDER / item["file"])
    projector = []
    if "projector" in item:
        projector = ["--mmproj", str(FOLDER / entry(item["projector"])["file"])]
    host = ["--host", "127.0.0.1", "--port", str(port)]
    return [program, "-m", model, *projector, *item["server_args"], *host]


def healthy(url: str) -> bool:
    """Whether llama-server has loaded its model: /health answers 200 when ready."""
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, OSError):
        return False


@contextmanager
def served(name: str, port: int, log: Path, *, program_sha256: str | None = None) -> Iterator[str]:
    """Run llama-server with the named model, after checking its SHA-256 and its projector's;
    check the executable when a deployment pin is provided, then stop the service afterwards."""
    item = entry(name)
    # The program is checked first: hashing a model file takes a while.
    command = server_command(item, port)
    if program_sha256 is not None:
        pin = program_sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", pin):
            raise SystemExit("the server pin must be a SHA-256 hex digest")
        if sha256(Path(command[0])) != pin:
            raise SystemExit("llama-server executable SHA-256 differs from its pin")
    found = problems(pinned_files(item), FOLDER, quick=False)
    if found:
        raise SystemExit("; ".join(found))
    url = f"http://127.0.0.1:{port}"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + START_TIMEOUT_SECONDS
            while not healthy(url):
                if server.poll() is not None or time.monotonic() > deadline:
                    raise SystemExit(f"llama-server did not start; see {log}")
                time.sleep(2)
            yield url
        finally:
            server.terminate()
            server.wait(timeout=60)
