"""レイヤー分離の生成画像と再開情報をリグのローカル領域へ保存する。"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .constants import MAX_IMAGE_BYTES

TOKEN = re.compile(r"[0-9a-f]{32}")
ASSETS = re.compile(r"[0-9]{2}\.(png|jpg|webp)")


def read_record(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_record(path: Path, value: dict) -> None:
    temp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=4), encoding="utf-8", newline="\r\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def open_checkpoints(
    rig_dir: Path, fingerprint: str, model: str, *, source_png: bytes, face: dict,
    require_existing: bool = False, family: str = "gemini",
) -> tuple[Path, bool]:
    root = rig_dir / "layer_attempts"
    pointer = root / ("active.json" if family == "gemini" else f"active-{family}.json")
    active = read_record(pointer)
    session_id = str(active.get("id", ""))
    published = read_record(rig_dir / "layers/layers_manifest.json").get("quality") or {}
    if (
        TOKEN.fullmatch(session_id) and active.get("fingerprint") == fingerprint
        and published.get("attemptId") != session_id and (root / session_id).is_dir()
        and not read_record(root / session_id / "session.json").get("published")
    ):
        folder = root / session_id
        if not (folder / "source.png").is_file():
            _write_source(folder, source_png)
        metadata = read_record(folder / "session.json")
        if "face" not in metadata:
            _write_record(folder / "session.json", {**metadata, "family": family, "face": face})
        return folder, True
    if require_existing:
        return root, False
    folder = root / uuid.uuid4().hex
    folder.mkdir(parents=True)
    _write_source(folder, source_png)
    _write_record(folder / "session.json", {"id": folder.name, "model": model, "createdAt": _now(), "family": family, "face": face})
    _write_record(pointer, {"id": folder.name, "fingerprint": fingerprint})
    return folder, False


def _write_source(folder: Path, source_png: bytes) -> None:
    temp = folder / f".{uuid.uuid4().hex}.tmp"
    try:
        temp.write_bytes(source_png)
        os.replace(temp, folder / "source.png")
    finally:
        temp.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def mark_published(rig_dir: Path, session_id: str) -> None:
    path = rig_dir / "layer_attempts" / session_id / "session.json"
    _write_record(path, {**read_record(path), "published": True})


def latest_attempt(session: Path, phase: str) -> tuple[Path, dict] | None:
    parent = session / phase
    attempt_id = str(read_record(parent / "latest.json").get("id", ""))
    if not TOKEN.fullmatch(attempt_id):
        return None
    folder = parent / attempt_id
    return folder, read_record(folder / "attempt.json")


def read_images(folder: Path, record: dict) -> list[tuple[str | None, str]]:
    return [
        (entry.get("label"), base64.b64encode((folder / entry["file"]).read_bytes()).decode("ascii"))
        for entry in record.get("images", [])
        if entry.get("reusable") and ASSETS.fullmatch(entry.get("file", ""))
    ]


class LayerAttempt:
    def __init__(self, session: Path, phase: str) -> None:
        parent = session / phase
        self.folder = parent / uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.record = {"id": self.folder.name, "createdAt": _now(), "status": "running", "images": []}
        self.image_index = 0
        self.finish("running")
        _write_record(parent / "latest.json", {"id": self.folder.name})

    def store_images(self, images: list[tuple[str | None, str]], *, reusable: bool = True) -> None:
        """既知の画像形式だけを保存し、ラベル不明や重複も一覧に含める。"""
        for label, encoded in images[:32]:
            index = self.image_index
            self.image_index += 1
            if not isinstance(encoded, str) or len(encoded) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
                continue
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                continue
            if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                extension = "png"
            elif raw.startswith(b"\xff\xd8\xff"):
                extension = "jpg"
            elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
                extension = "webp"
            else:
                continue
            filename = f"{index:02d}.{extension}"
            (self.folder / filename).write_bytes(raw)
            self.record["images"].append({"label": label, "file": filename, "reusable": reusable})
        self.finish("running")

    def finish(self, status: str, error: str | None = None, **metadata) -> None:
        self.record.update(status=status, error=error, **metadata)
        _write_record(self.folder / "attempt.json", self.record)
