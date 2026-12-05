"""Gemini 生画像をリグ内に保存し、同じ素体に対して再利用する。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .errors import InvalidInputError, SecurityPathError
from .image_io import save_png_atomic
from .slot_rig_editor import _write_text_atomic, validate_slot_id

COMMON_EYE_CLOSE = "common_eyeClose"
BASE_NOFACE = "base_noface"


def cache_path(rig_dir: Path, *parts: str) -> Path:
    root = rig_dir.resolve()
    candidate = root.joinpath("ai_raw", *parts)
    if not candidate.is_relative_to(root / "ai_raw") or candidate.resolve() != candidate:
        raise SecurityPathError("AI 生画像の保存先がリグの許可範囲外です。")
    return candidate


def emotion_cache_id(emotion_id: str) -> str:
    validated = validate_slot_id(emotion_id, "emotionId")
    if validated.casefold() == COMMON_EYE_CLOSE.casefold():
        raise InvalidInputError("共通の閉じ目に使う予約済みの感情 ID です。")
    return validated


def _cache_files(rig_dir: Path, name: str, *, base: bool = False) -> tuple[Path, Path]:
    name = validate_slot_id(name, "キャッシュ ID")
    directory = () if base else ("emotions",)
    return (
        cache_path(rig_dir, *directory, f"{name}_raw.png"),
        cache_path(rig_dir, *directory, f"{name}_meta.json"),
    )


def source_digest(source: np.ndarray) -> str:
    digest = hashlib.sha256(str(source.shape).encode("ascii"))
    digest.update(source.tobytes())
    return digest.hexdigest()


def save_raw_edit(
    rig_dir: Path,
    name: str,
    image_bytes: bytes,
    *,
    geom: dict[str, int],
    face_rect: dict[str, int],
    model: str,
    source_sha: str,
    emotion_id: str | None = None,
    label: str = "",
    prompt: str = "",
    base: bool = False,
) -> None:
    image_path, meta_path = _cache_files(rig_dir, name, base=base)
    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise InvalidInputError("Gemini の生画像をデコードできませんでした。")

    # ピクセルを保存し、画像に付随する外部のメタデータは引き継がない。
    image_sha = save_png_atomic(image_path, decoded)
    meta: dict[str, Any] = {
        "geom": geom,
        "faceRect": face_rect,
        "model": model,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "sourceSha256": source_sha,
        "imageSha256": image_sha,
    }
    if emotion_id is not None:
        meta.update(emotionId=emotion_id, label=label, prompt=prompt)
    _write_text_atomic(meta_path, json.dumps(meta, ensure_ascii=False, indent=4) + "\n")


def list_cached_emotion_ids(rig_dir: Path) -> list[str]:
    directory = cache_path(rig_dir, "emotions")
    ids = [
        emotion_cache_id(path.name.removesuffix("_meta.json"))
        for path in directory.glob("*_meta.json")
        if path.name.casefold() != f"{COMMON_EYE_CLOSE}_meta.json".casefold()
    ]
    priority = {"normal": 0, "neutral": 1}
    return sorted(ids, key=lambda eid: (priority.get(eid, 2), eid))


def load_raw_edit(
    rig_dir: Path,
    name: str,
    *,
    source_sha: str,
    source_size: tuple[int, int],
    base: bool = False,
    expected_emotion: str | None = None,
) -> tuple[bytes, dict[str, Any]] | None:
    image_path, meta_path = _cache_files(rig_dir, name, base=base)
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError
        if meta.get("sourceSha256") != source_sha:
            return None
        if expected_emotion is not None and meta.get("emotionId") != expected_emotion:
            return None
        image = image_path.read_bytes()
        if hashlib.sha256(image).hexdigest() != meta.get("imageSha256"):
            raise ValueError
        _validate_geometry(meta["geom"], meta["faceRect"], source_size)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise InvalidInputError(f"保存済み AI 画像とメタデータが読み込めません: {name}") from exc
    return image, meta


def _validate_geometry(geom: dict[str, int], face: dict[str, int], size: tuple[int, int]) -> None:
    h, w = size
    keys = ("x1", "y1", "x2", "y2", "cropW", "cropH", "sqSide", "offX", "offY")
    if not isinstance(geom, dict) or any(type(geom.get(key)) is not int for key in keys):
        raise ValueError
    if not isinstance(face, dict) or any(type(face.get(key)) is not int for key in ("x", "y", "width", "height")):
        raise ValueError
    x1, y1, x2, y2, cw, ch, side, ox, oy = (geom[key] for key in keys)
    if not (
        0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        and cw == x2 - x1 and ch == y2 - y1 and side == max(cw, ch)
        and 0 <= ox <= side - cw and 0 <= oy <= side - ch
        and 0 <= face["x"] < face["x"] + face["width"] <= w
        and 0 <= face["y"] < face["y"] + face["height"] <= h
    ):
        raise ValueError
