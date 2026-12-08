"""隣接する動画コマの輪郭が静止している場合だけ背景マスクを共有する。"""

from collections.abc import Callable

import cv2
import numpy as np

from .motion_action import _build_frame_signature, is_transparent_motion_frame, remove_frame_backgrounds

_MAX_REUSED_PER_ANCHOR = 2
_SIGNATURE_DISTANCE = 0.012
_EDGE_DELTA = 2
_INTERIOR_KERNEL = np.ones((7, 7), dtype=np.uint8)


def _mask_with_unchanged_boundary(anchor: np.ndarray, frame: np.ndarray, alpha: np.ndarray) -> np.ndarray | None:
    # ほぼ完全不透明な前景を縮め、境界の内側にも再利用禁止の余白を取る。
    interior = cv2.erode((alpha >= 250).astype(np.uint8), _INTERIOR_KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not np.any(interior) or not np.any(alpha == 0):
        return None
    bgr = frame[:, :, :3]
    difference = cv2.absdiff(anchor[:, :, :3], bgr)
    stable = cv2.inRange(difference, (0, 0, 0), (_EDGE_DELTA,) * 3)
    if np.any((interior == 0) & (stable == 0)):
        return None
    output = np.dstack((bgr, alpha))
    output[alpha == 0] = 0
    return output


def remove_motion_backgrounds_with_reuse(
    frames: list[np.ndarray],
    *,
    batch_remover,
    progress_cb: Callable[[int, int], None],
    positions: list[int],
) -> tuple[list[np.ndarray], set[int]]:
    """近い特徴量のコマを候補にし、元解像度で輪郭を照合してからマスクを再利用する。"""
    anchors = []
    candidates = {}
    reference_index = -1
    reference_signature = None

    for index, frame in enumerate(frames):
        eligible = frame.dtype == np.uint8 and frame.ndim == 3 and not is_transparent_motion_frame(frame)
        signature = _build_frame_signature(frame[:, :, :3]) if eligible else None
        if (
            reference_signature is not None and signature is not None
            and 0 < positions[index] - positions[reference_index] <= _MAX_REUSED_PER_ANCHOR
            and frame.shape == frames[reference_index].shape
            and np.mean(np.abs(signature - reference_signature)) <= _SIGNATURE_DISTANCE
        ):
            candidates[index] = reference_index
        else:
            anchors.append(index)
            reference_index = index
            reference_signature = signature

    def infer(indices: list[int], completed: int = 0) -> dict[int, np.ndarray]:
        output = remove_frame_backgrounds(
            [frames[index] for index in indices],
            batch_remover=batch_remover,
            progress_cb=lambda count, _total: progress_cb(completed + count, len(frames)),
        )
        return dict(zip(indices, output))

    cleaned = infer(anchors)
    reused = set()
    rejected = []
    for index, anchor in candidates.items():
        output = _mask_with_unchanged_boundary(frames[anchor], frames[index], cleaned[anchor][:, :, 3])
        if output is None:
            rejected.append(index)
        else:
            cleaned[index] = output
            reused.add(index)

    if rejected:
        cleaned.update(infer(rejected, len(anchors) + len(reused)))
    if candidates:
        progress_cb(len(frames), len(frames))
    return [cleaned[index] for index in range(len(frames))], reused
