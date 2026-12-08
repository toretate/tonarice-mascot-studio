"""動画コマごとの背景除去結果をアルファ PNG として再利用する。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

import cv2
import numpy as np

from .action_background import get_background_cache_signature
from .motion_action import is_transparent_motion_frame, motion_frame_digest, remove_frame_backgrounds
from .motion_mask_reuse import remove_motion_backgrounds_with_reuse

# 背景除去や出力形式に変更が入ったら更新する。
_CACHE_VERSION = b"1"
_CACHE_MAX_FRAMES = 256


def _mask_path(cache_dir: Path, signature: str, digest: bytes) -> Path:
    key = hashlib.sha256(_CACHE_VERSION + signature.encode() + digest).hexdigest()[:32]
    return cache_dir / f"{key}.png"


def _read_mask(path: Path, shape: tuple[int, ...]) -> np.ndarray | None:
    try:
        mask = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error):
        return None
    return mask if mask is not None and mask.shape == shape and mask.dtype == np.uint8 else None


def _write_mask(path: Path, alpha: np.ndarray) -> None:
    temporary = None
    try:
        ok, png = cv2.imencode(".png", alpha)
        if not ok:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="mask-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(png.tobytes())
        os.replace(temporary, path)
    except (OSError, cv2.error):
        # キャッシュの失敗でモーション登録を中断しない。
        pass
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _prune_masks(cache_dir: Path) -> None:
    entries = []
    with suppress(OSError):
        for path in cache_dir.glob("*.png"):
            with suppress(OSError):
                entries.append((path.stat().st_mtime_ns, path))
    for _, path in sorted(entries)[:max(0, len(entries) - _CACHE_MAX_FRAMES)]:
        with suppress(OSError):
            path.unlink(missing_ok=True)


def remove_video_backgrounds(
    frames: list[np.ndarray],
    cache_path: Path | None,
    *,
    progress_cb: Callable[[int, int], None],
    on_cache_hit: Callable[[], None],
    batch_remover=None,
    model_signature: str | None = None,
    reuse_similar_masks: bool = False,
    on_mask_reuse: Callable[[int], None] | None = None,
) -> list[np.ndarray]:
    """キャッシュに無いコマだけ推論し、元の順序へ組み戻す。"""
    if not frames:
        return remove_frame_backgrounds(frames)
    signature = model_signature or get_background_cache_signature()
    cache_dir = cache_path.with_suffix("") if cache_path is not None else None
    keys = [motion_frame_digest(frame) for frame in frames]
    unique = dict(zip(keys, frames))
    cleaned = {}
    missing = {}
    from_cache = False
    for key, frame in unique.items():
        mask = None
        if cache_dir is not None and not is_transparent_motion_frame(frame):
            mask = _read_mask(_mask_path(cache_dir, signature, key), frame.shape[:2])
        if mask is None:
            missing[key] = frame
        else:
            bgra = np.dstack((frame[:, :, :3], mask))
            bgra[mask == 0] = 0
            cleaned[key] = bgra
            from_cache = True
    if from_cache:
        on_cache_hit()

    if missing:
        reuse_similar = reuse_similar_masks and batch_remover is not None
        if reuse_similar:
            first_index = {key: index for index, key in reversed(list(enumerate(keys)))}
            output, reused = remove_motion_backgrounds_with_reuse(
                list(missing.values()), batch_remover=batch_remover, progress_cb=progress_cb,
                positions=[first_index[key] for key in missing],
            )
            if reused and on_mask_reuse is not None:
                on_mask_reuse(len(reused))
        else:
            output = remove_frame_backgrounds(list(missing.values()), batch_remover=batch_remover, progress_cb=progress_cb)
            reused = set()
        effective_signature = getattr(batch_remover, "signature", signature)
        # フォールバック時は、複数回の推論に異なるバックエンドが混在し得る。
        can_write = not reuse_similar or effective_signature == signature
        for index, ((key, frame), bgra) in enumerate(zip(missing.items(), output)):
            cleaned[key] = bgra
            if cache_dir is not None and can_write and index not in reused and not is_transparent_motion_frame(frame):
                _write_mask(_mask_path(cache_dir, effective_signature, key), bgra[:, :, 3])
        if cache_dir is not None:
            _prune_masks(cache_dir)

    seen = set()
    result = []
    for key in keys:
        result.append(cleaned[key].copy() if key in seen else cleaned[key])
        seen.add(key)
    return result
