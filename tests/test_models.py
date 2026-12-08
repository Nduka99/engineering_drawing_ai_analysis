"""What someone running a model is told when the server program or the model file is missing,
and a model file that is not the pinned one is refused before it is served; every model is
served with its reasoning ended at once.

Copied from the author's care-inspection-reader (`tests/test_models.py`, MIT), with the pin
test added."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from drawing_reader import models

ITEM = {"file": "model.gguf", "source": "someone/model-GGUF", "bytes": 3, "sha256": "x"}


def test_a_missing_server_program_says_how_to_provide_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLAMA_SERVER", str(tmp_path / "no-such-llama-server"))
    with pytest.raises(SystemExit, match="put llama.cpp's llama-server on PATH, or set"):
        models.server_program()


def test_a_server_program_given_by_its_path_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_SERVER", sys.executable)
    assert Path(models.server_program()) == Path(sys.executable)


def test_a_missing_model_file_says_to_hardlink_it_first(tmp_path: Path) -> None:
    (problem,) = models.problems([ITEM], tmp_path, quick=True)
    assert "missing:" in problem and "hardlink" in problem
    assert "https://huggingface.co/someone/model-GGUF" in problem


def test_a_model_file_of_the_wrong_size_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model.gguf").write_bytes(b"four")
    assert models.problems([ITEM], tmp_path, quick=True) == ["size differs: model.gguf"]


def test_a_model_file_of_the_right_size_but_other_bytes_is_refused(tmp_path: Path) -> None:
    pinned = {**ITEM, "sha256": hashlib.sha256(b"abc").hexdigest()}
    (tmp_path / "model.gguf").write_bytes(b"abd")
    assert models.problems([pinned], tmp_path, quick=False) == ["SHA-256 differs: model.gguf"]
    (tmp_path / "model.gguf").write_bytes(b"abc")
    assert models.problems([pinned], tmp_path, quick=False) == []


def test_every_model_is_served_with_reasoning_ended_at_once() -> None:
    for item in models.read(Path(__file__).resolve().parent.parent / "models.json"):
        if not item["file"].endswith(".gguf") or "server_args" not in item:
            continue  # not served by llama-server (the ONNX files), or served with its model
        arguments = item["server_args"]
        place = arguments.index("--reasoning-budget")
        assert arguments[place + 1] == "0", item["name"]


def test_only_the_labeller_candidates_are_listed_as_labellers(tmp_path: Path) -> None:
    manifest = tmp_path / "models.json"
    manifest.write_text(
        '[{"name": "a", "role": "role and topic labeller candidate"},'
        ' {"name": "det", "role": "text detector candidate"},'
        ' {"name": "b", "role": "role and topic labeller candidate"}]',
        encoding="utf-8",
    )
    assert models.labellers(manifest) == ["a", "b"]


def test_a_changed_vision_projector_is_refused_before_the_server_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "reader.gguf").write_bytes(b"abc")
    (tmp_path / "models" / "projector.gguf").write_bytes(b"xyz")
    pin = hashlib.sha256(b"abc").hexdigest()
    reader = {**ITEM, "name": "reader", "file": "reader.gguf", "sha256": pin, "server_args": []}
    reader["projector"] = "projector"
    projector = {**ITEM, "name": "projector", "file": "projector.gguf", "sha256": pin}
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps([reader, projector]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLAMA_SERVER", sys.executable)

    def no_start(*_: object, **__: object) -> None:
        raise AssertionError("a server was started")

    monkeypatch.setattr(subprocess, "Popen", no_start)
    with pytest.raises(SystemExit, match="SHA-256 differs: projector.gguf"):
        with models.served("reader", 8099, tmp_path / "server.log"):
            pass
    assert "--mmproj" in models.server_command(reader, 8099)


def test_a_changed_model_shard_is_refused_before_the_server_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "shard1.gguf").write_bytes(b"abc")
    (tmp_path / "models" / "shard2.gguf").write_bytes(b"xyz")
    pin1 = hashlib.sha256(b"abc").hexdigest()
    pin2 = hashlib.sha256(b"def").hexdigest()
    shard1 = {
        **ITEM,
        "name": "qwen4",
        "file": "shard1.gguf",
        "sha256": pin1,
        "shards": ["qwen4-shard2"],
        "server_args": [],
    }
    shard2 = {**ITEM, "name": "qwen4-shard2", "file": "shard2.gguf", "sha256": pin2}
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps([shard1, shard2]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLAMA_SERVER", sys.executable)

    def no_start(*_: object, **__: object) -> None:
        raise AssertionError("a server was started")

    monkeypatch.setattr(subprocess, "Popen", no_start)
    with pytest.raises(SystemExit, match="SHA-256 differs: shard2.gguf"):
        with models.served("qwen4", 8099, tmp_path / "server.log"):
            pass

    (tmp_path / "models" / "shard2.gguf").write_bytes(b"def")
    assert models.problems(models.pinned_files(shard1), tmp_path / "models", quick=False) == []


def test_a_changed_server_executable_is_refused_before_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pin = hashlib.sha256(b"approved").hexdigest()
    server = tmp_path / "server.exe"
    server.write_bytes(b"modified")
    monkeypatch.setattr(models, "server_program", lambda: str(server))
    monkeypatch.setattr(models, "entry", lambda _name: {"file": "model.gguf", "server_args": []})
    monkeypatch.setattr(models, "problems", lambda *_args, **_kwargs: [])

    def no_start(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a server was started")

    monkeypatch.setattr(subprocess, "Popen", no_start)
    with pytest.raises(SystemExit, match="executable SHA-256 differs"):
        with models.served("reader", 8099, tmp_path / "server.log", program_sha256=pin):
            pass

    server.write_bytes(b"approved")
    process = Mock()
    start = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr(models, "healthy", lambda _url: True)
    with models.served("reader", 8099, tmp_path / "server.log", program_sha256=pin) as url:
        assert url == "http://127.0.0.1:8099"
        start.assert_called_once()
    process.terminate.assert_called_once()


def test_ocr_assets_must_match_before_they_can_be_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from drawing_reader import boxes, crops

    monkeypatch.chdir(tmp_path)
    assets = []
    for path in (boxes.MODEL, crops.MODEL, crops.CONFIG):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"abc")
        assets.append({**ITEM, "file": path.relative_to(models.FOLDER).as_posix()})
    for item in assets:
        item["sha256"] = hashlib.sha256(b"abc").hexdigest()
    monkeypatch.setattr(models, "read", lambda: assets)
    models.check_ocr_assets()
    crops.CONFIG.write_bytes(b"abd")
    with pytest.raises(SystemExit, match="SHA-256 differs: .*inference.yml"):
        models.check_ocr_assets()
