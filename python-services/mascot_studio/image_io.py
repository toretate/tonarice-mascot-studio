"""検証付き画像読み込みおよび原子的 PNG 書き出しユーティリティ。"""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .constants import (
    ALLOWED_IMAGE_FORMATS,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_DIM,
    MAX_IMAGE_PIXELS,
)
from .errors import InvalidInputError


@dataclass(frozen=True)
class LoadedImage:
    """検証済み読み込み画像の BGRA 配列とメタデータ。"""

    bgra: np.ndarray
    width: int
    height: int
    image_format: str
    sha256: str
    has_transparency: bool


def load_validated_rgba(path: Path | str) -> LoadedImage:
    """ファイル容量・実フォーマット・寸法・総画素数を検証して BGRA 配列を返す。"""
    target = Path(path)
    if not target.is_file():
        raise InvalidInputError(f"画像ファイルが存在しません: {target}")

    size_bytes = target.stat().st_size
    if size_bytes <= 0:
        raise InvalidInputError("空の画像ファイルは読み込めません。")
    if size_bytes > MAX_IMAGE_BYTES:
        raise InvalidInputError(
            f"画像サイズが上限 ({MAX_IMAGE_BYTES} bytes) を超えています。",
            {"sizeBytes": size_bytes, "limitBytes": MAX_IMAGE_BYTES},
        )

    raw = target.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()

    # DecompressionBomb 対策として Pillow 側の上限も合わせる
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            fmt = (pil_img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise InvalidInputError(
                    f"未対応の画像形式です: {fmt or 'UNKNOWN'}（PNG / WEBP / JPEG のみ許可）"
                )
            width, height = pil_img.size
            if width <= 0 or height <= 0 or width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                raise InvalidInputError(
                    f"画像寸法が許容範囲外です: {width}x{height}（各辺 {MAX_IMAGE_DIM}px 以下）"
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidInputError(
                    f"総画素数が上限を超えています: {width * height}（上限 {MAX_IMAGE_PIXELS}）"
                )
            rgba_pil = pil_img.convert("RGBA")
            rgba = np.array(rgba_pil, dtype=np.uint8)
    except InvalidInputError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidInputError(f"画像のデコードに失敗しました: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    # OpenCV 処理向けに RGBA -> BGRA 変換する
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    has_transparency = bool(np.any(bgra[:, :, 3] < 255))

    return LoadedImage(
        bgra=bgra,
        width=width,
        height=height,
        image_format=fmt,
        sha256=sha256_hex,
        has_transparency=has_transparency,
    )


def save_png_atomic(path: Path | str, bgra: np.ndarray) -> str:
    """非 ASCII パス対応の PNG エンコードと一時ファイル経由の原子保存を行う。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if bgra.ndim == 2:
        out_img = cv2.cvtColor(bgra, cv2.COLOR_GRAY2BGRA)
    elif bgra.shape[2] == 3:
        out_img = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)
    else:
        out_img = bgra

    ok, encoded = cv2.imencode(".png", out_img)
    if not ok:
        raise InvalidInputError(f"PNG エンコードに失敗しました: {target}")

    payload = encoded.tobytes()
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return hashlib.sha256(payload).hexdigest()
