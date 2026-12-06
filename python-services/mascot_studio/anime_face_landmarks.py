"""本家 hysts/anime-face-detector の ONNX 版によるアニメ顔検出・28点ランドマーク推定。"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .errors import ModelMissingError, StudioError

if TYPE_CHECKING:
    import onnxruntime as ort

_DETECTOR_MODEL_NAME = "anime-face-detector-yolov3.onnx"
_LANDMARK_MODEL_NAME = "anime-face-detector-hrnetv2.onnx"

_YOLO_IMG_SCALE = (608, 608)
_YOLO_STRIDE_PAD = 32
_YOLO_STRIDES = (32, 16, 8)
_YOLO_BASE_SIZES = (
    ((116, 90), (156, 198), (373, 326)),
    ((30, 61), (62, 45), (59, 119)),
    ((10, 13), (16, 30), (33, 23)),
)
_YOLO_CONF_THR = 0.005
_YOLO_SCORE_THR = 0.05
_YOLO_NMS_IOU_THR = 0.45
_YOLO_MAX_PER_IMG = 100
_BOX_SCALE_FACTOR = 1.1

_LANDMARK_IMAGE_SIZE = (256, 256)
_LANDMARK_HEATMAP_SIZE = (64, 64)
_LANDMARK_BBOX_PADDING = 1.25
_LANDMARK_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_LANDMARK_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_LANDMARK_MODULATE_KERNEL = 11

# mmpose の dataset_info に合わせた左右反転時のランドマーク対応ペア
_FLIP_PAIRS = (
    (0, 4),
    (1, 3),
    (5, 10),
    (6, 9),
    (7, 8),
    (11, 19),
    (12, 18),
    (13, 17),
    (14, 22),
    (15, 21),
    (16, 20),
    (24, 26),
)

# 28点ランドマークの部位インデックス定義
JAW_INDICES = (0, 1, 2, 3, 4)
LEFT_EYEBROW_INDICES = (5, 6, 7)
RIGHT_EYEBROW_INDICES = (8, 9, 10)
LEFT_EYE_INDICES = (11, 12, 13, 14, 15, 16)
RIGHT_EYE_INDICES = (17, 18, 19, 20, 21, 22)
NOSE_INDEX = 23
MOUTH_INDICES = (24, 25, 26, 27)
# 表情変化の大きい眉 (5..10) と口 (24..27) を除いた頭部整列用インデックス
ALIGNMENT_KEYPOINT_INDICES = (*JAW_INDICES, *LEFT_EYE_INDICES, *RIGHT_EYE_INDICES, NOSE_INDEX)


@dataclass(frozen=True)
class AnimeFaceLandmarks:
    """アニメ顔検出結果と 28 点ランドマーク座標。"""

    bbox: np.ndarray
    raw_bbox: np.ndarray
    keypoints: np.ndarray


def _resolve_model_paths() -> tuple[Path, Path]:
    default_dir = Path.home() / ".u2net"
    det_env = os.environ.get("MASCOT_STUDIO_ANIME_FACE_DETECTOR_MODEL")
    lm_env = os.environ.get("MASCOT_STUDIO_ANIME_FACE_LANDMARK_MODEL")
    det_path = Path(det_env).expanduser() if det_env else default_dir / _DETECTOR_MODEL_NAME
    lm_path = Path(lm_env).expanduser() if lm_env else default_dir / _LANDMARK_MODEL_NAME
    return det_path, lm_path


@lru_cache(maxsize=1)
def _load_sessions(detector_path: Path, landmark_path: Path) -> tuple[ort.InferenceSession, ort.InferenceSession]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(6, os.cpu_count() or 1)
    options.log_severity_level = 3
    try:
        det_session = ort.InferenceSession(
            str(detector_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        lm_session = ort.InferenceSession(
            str(landmark_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        return det_session, lm_session
    except Exception as exc:
        raise StudioError("ANIME_FACE_LOAD_ERROR", "アニメ顔ランドマークモデルの読み込みに失敗しました。") from exc


def load_anime_face_detector(*, required: bool = False) -> Callable[[np.ndarray], AnimeFaceLandmarks | None] | None:
    """アニメ顔ランドマーク検出器を準備し、同一プロセスではセッションを再利用する。"""
    det_path, lm_path = _resolve_model_paths()
    missing = [
        (label, path)
        for label, path in (
            ("Anime Face Detector YOLOv3 ONNX", det_path),
            ("Anime Face Landmark HRNetV2 ONNX", lm_path),
        )
        if not path.is_file()
    ]
    if missing:
        if not required:
            return None
        label, path = missing[0]
        raise ModelMissingError(label, str(path))
    det_session, lm_session = _load_sessions(det_path.resolve(), lm_path.resolve())
    return partial(detect_primary_anime_face, detector_session=det_session, landmark_session=lm_session)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _rescale_size(width: int, height: int, max_long_edge: int, max_short_edge: int) -> tuple[int, int]:
    """mmcv.rescale_size と同じ等比リサイズ後の整数サイズを返す。"""
    scale_factor = min(max_long_edge / max(height, width), max_short_edge / min(height, width))
    return int(width * scale_factor + 0.5), int(height * scale_factor + 0.5)


def _preprocess_yolov3(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """YOLOv3 用の等比リサイズ・RGB 化・0-1 正規化・32 の倍数パディングを行う。"""
    height, width = bgr.shape[:2]
    new_w, new_h = _rescale_size(width, height, *_YOLO_IMG_SCALE)
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    scale_factor = np.array([new_w / width, new_h / height, new_w / width, new_h / height], dtype=np.float32)

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    pad_h = (new_h + _YOLO_STRIDE_PAD - 1) // _YOLO_STRIDE_PAD * _YOLO_STRIDE_PAD
    pad_w = (new_w + _YOLO_STRIDE_PAD - 1) // _YOLO_STRIDE_PAD * _YOLO_STRIDE_PAD
    padded = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
    padded[:new_h, :new_w] = rgb
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None])
    return tensor, scale_factor


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_num: int) -> np.ndarray:
    """標準的な貪欲 NMS（IoU > iou_thr を抑制）を純 NumPy で実行する。"""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")
    keep: list[int] = []
    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(keep) >= max_num or len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def _decode_yolov3_outputs(
    pred_maps: list[np.ndarray],
    scale_factor: np.ndarray,
    *,
    conf_thr: float = _YOLO_CONF_THR,
    score_thr: float = _YOLO_SCORE_THR,
    iou_thr: float = _YOLO_NMS_IOU_THR,
    max_per_img: int = _YOLO_MAX_PER_IMG,
) -> np.ndarray:
    """mmdet YOLOV3Head.get_bboxes と一致するデコードと NMS を実行する。"""
    all_bboxes: list[np.ndarray] = []
    all_obj: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []

    for pred, stride, anchors in zip(pred_maps, _YOLO_STRIDES, _YOLO_BASE_SIZES, strict=True):
        _, _, gh, gw = pred.shape
        # (1, 3*6, gh, gw) -> (gh, gw, 3, 6)
        reshaped = pred[0].transpose(1, 2, 0).reshape(gh, gw, len(anchors), 6)
        gx, gy = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        cx = (gx[:, :, None] + _sigmoid(reshaped[:, :, :, 0])) * float(stride)
        cy = (gy[:, :, None] + _sigmoid(reshaped[:, :, :, 1])) * float(stride)

        anchor_arr = np.asarray(anchors, dtype=np.float32).reshape(1, 1, len(anchors), 2)
        bw = anchor_arr[:, :, :, 0] * np.exp(np.clip(reshaped[:, :, :, 2], -20.0, 20.0))
        bh = anchor_arr[:, :, :, 1] * np.exp(np.clip(reshaped[:, :, :, 3], -20.0, 20.0))

        bboxes = np.stack((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh), axis=-1)
        obj = _sigmoid(reshaped[:, :, :, 4])
        cls_score = _sigmoid(reshaped[:, :, :, 5])

        all_bboxes.append(bboxes.reshape(-1, 4))
        all_obj.append(obj.reshape(-1))
        all_cls.append(cls_score.reshape(-1))

    bboxes_cat = np.concatenate(all_bboxes, axis=0) / scale_factor[None, :]
    obj_cat = np.concatenate(all_obj, axis=0)
    cls_cat = np.concatenate(all_cls, axis=0)

    if conf_thr > 0.0:
        conf_mask = obj_cat >= conf_thr
        bboxes_cat = bboxes_cat[conf_mask]
        obj_cat = obj_cat[conf_mask]
        cls_cat = cls_cat[conf_mask]

    # mmdet multiclass_nms と同様に score_thr 判定の後に objectness を乗じる
    valid_mask = cls_cat > score_thr
    bboxes_cat = bboxes_cat[valid_mask]
    scores_cat = cls_cat[valid_mask] * obj_cat[valid_mask]
    if len(bboxes_cat) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    keep = _nms_boxes(bboxes_cat, scores_cat, iou_thr, max_per_img)
    return np.concatenate((bboxes_cat[keep], scores_cat[keep, None]), axis=-1).astype(np.float32)


def _scale_face_box(raw_box: np.ndarray, scale_factor: float = _BOX_SCALE_FACTOR) -> np.ndarray:
    """hysts/anime-face-detector の _update_pred_box と一致する +1 込みの枠拡張。"""
    box = raw_box[:4].astype(np.float32)
    size = box[2:] - box[:2] + 1.0
    new_size = size * float(scale_factor)
    center = (box[:2] + box[2:]) * 0.5
    tl = center - new_size * 0.5
    br = tl + new_size
    out = raw_box.copy().astype(np.float32)
    out[:4] = np.concatenate((tl, br))
    return out


def _bbox_xyxy2xywh(box: np.ndarray) -> np.ndarray:
    xywh = box[:4].astype(np.float32).copy()
    xywh[2] = xywh[2] - xywh[0]
    xywh[3] = xywh[3] - xywh[1]
    return xywh


def _bbox_xywh2cs(
    bbox_xywh: np.ndarray,
    aspect_ratio: float = 1.0,
    padding: float = _LANDMARK_BBOX_PADDING,
    pixel_std: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = bbox_xywh[:4]
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    scale = (np.array([w, h], dtype=np.float32) / pixel_std) * float(padding)
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def _get_affine_transform(
    center: np.ndarray,
    scale: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray:
    """mmpose の rot=0 時の get_affine_transform と一致するアフィン行列を返す。"""
    scale_tmp = scale * 200.0
    src_w = float(scale_tmp[0])
    dst_w, dst_h = float(output_size[0]), float(output_size[1])

    src = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + np.array([0.0, src_w * -0.5], dtype=np.float32)
    src[2, :] = _get_3rd_point(src[0, :], src[1, :])

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = [dst_w * 0.5, dst_h * 0.5 - dst_w * 0.5]
    dst[2, :] = _get_3rd_point(dst[0, :], dst[1, :])
    return cv2.getAffineTransform(src, dst)


def _flip_back(output_flipped: np.ndarray, flip_pairs: tuple[tuple[int, int], ...]) -> np.ndarray:
    flipped_back = output_flipped.copy()
    for left, right in flip_pairs:
        flipped_back[:, left, ...] = output_flipped[:, right, ...]
        flipped_back[:, right, ...] = output_flipped[:, left, ...]
    flipped_back = flipped_back[..., ::-1].copy()
    # mmpose TopdownHeatmapSimpleHead.inference_model の shift_heatmap=True と同等の 1px 右シフト
    flipped_back[:, :, :, 1:] = flipped_back[:, :, :, :-1]
    return flipped_back


def _gaussian_blur_heatmaps(heatmaps: np.ndarray, kernel: int) -> np.ndarray:
    border = (kernel - 1) // 2
    n, k, h, w = heatmaps.shape
    out = heatmaps.copy()
    for i in range(n):
        for j in range(k):
            origin_max = float(np.max(out[i, j]))
            padded = np.zeros((h + 2 * border, w + 2 * border), dtype=np.float32)
            padded[border:-border, border:-border] = out[i, j]
            blurred = cv2.GaussianBlur(padded, (kernel, kernel), 0)
            cropped = blurred[border:-border, border:-border]
            cropped_max = float(np.max(cropped))
            if cropped_max > 0.0:
                cropped = cropped * (origin_max / cropped_max)
            out[i, j] = cropped
    return out


def _taylor(heatmap: np.ndarray, coord: np.ndarray) -> np.ndarray:
    h, w = heatmap.shape[:2]
    px, py = int(coord[0]), int(coord[1])
    if 1 < px < w - 2 and 1 < py < h - 2:
        dx = 0.5 * (heatmap[py, px + 1] - heatmap[py, px - 1])
        dy = 0.5 * (heatmap[py + 1, px] - heatmap[py - 1, px])
        dxx = 0.25 * (heatmap[py, px + 2] - 2.0 * heatmap[py, px] + heatmap[py, px - 2])
        dxy = 0.25 * (
            heatmap[py + 1, px + 1]
            - heatmap[py - 1, px + 1]
            - heatmap[py + 1, px - 1]
            + heatmap[py - 1, px - 1]
        )
        dyy = 0.25 * (heatmap[py + 2, px] - 2.0 * heatmap[py, px] + heatmap[py - 2, px])
        det = dxx * dyy - dxy * dxy
        if det != 0.0:
            hessian_inv = np.linalg.inv(np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64))
            offset = -hessian_inv @ np.array([dx, dy], dtype=np.float64)
            coord = coord + offset.astype(np.float32)
    return coord


def _decode_hrnet_heatmaps(
    heatmaps: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
    *,
    modulate_kernel: int = _LANDMARK_MODULATE_KERNEL,
) -> np.ndarray:
    """DARK (unbiased) ヒートマップデコードで元画像座標上の (28, 3) ランドマークを復元する。"""
    n, k, h, w = heatmaps.shape
    reshaped = heatmaps.reshape((n, k, -1))
    idx = np.argmax(reshaped, axis=2).reshape((n, k, 1))
    maxvals = np.amax(reshaped, axis=2).reshape((n, k, 1))

    preds = np.tile(idx, (1, 1, 2)).astype(np.float32)
    preds[:, :, 0] = preds[:, :, 0] % w
    preds[:, :, 1] = preds[:, :, 1] // w
    preds = np.where(np.tile(maxvals, (1, 1, 2)) > 0.0, preds, -1.0)

    modulated = np.log(np.maximum(_gaussian_blur_heatmaps(heatmaps, modulate_kernel), 1e-10))
    for i in range(n):
        for j in range(k):
            preds[i, j] = _taylor(modulated[i, j], preds[i, j])

    scale_px = scale * 200.0
    scale_x = scale_px[0] / float(w)
    scale_y = scale_px[1] / float(h)
    coords = preds[0].copy()
    coords[:, 0] = coords[:, 0] * scale_x + center[0] - scale_px[0] * 0.5
    coords[:, 1] = coords[:, 1] * scale_y + center[1] - scale_px[1] * 0.5
    return np.concatenate((coords, maxvals[0]), axis=-1).astype(np.float32)


def _preprocess_hrnet_crop(bgr: np.ndarray, face_box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    center, scale = _bbox_xywh2cs(_bbox_xyxy2xywh(face_box), aspect_ratio=1.0, padding=_LANDMARK_BBOX_PADDING)
    trans = _get_affine_transform(center, scale, _LANDMARK_IMAGE_SIZE)
    crop = cv2.warpAffine(rgb, trans, _LANDMARK_IMAGE_SIZE, flags=cv2.INTER_LINEAR)
    norm = (crop.astype(np.float32) / 255.0 - _LANDMARK_MEAN) / _LANDMARK_STD
    tensor = np.ascontiguousarray(norm.transpose(2, 0, 1)[None])
    return tensor, center, scale


def detect_primary_anime_face(
    bgr: np.ndarray,
    *,
    detector_session: ort.InferenceSession,
    landmark_session: ort.InferenceSession,
    score_threshold: float = 0.5,
    flip_test: bool = True,
) -> AnimeFaceLandmarks | None:
    """BGR 画像から最もスコアの高いアニメ顔を検出し、28 点ランドマークを返す。"""
    if bgr.ndim != 3 or bgr.shape[2] < 3:
        return None
    bgr_3ch = bgr[:, :, :3]
    yolo_in, scale_factor = _preprocess_yolov3(bgr_3ch)
    try:
        pred_maps = detector_session.run(["pred_p32", "pred_p16", "pred_p8"], {"image": yolo_in})
    except Exception as exc:
        raise StudioError("ANIME_FACE_INFERENCE_ERROR", "アニメ顔検出モデルの推論に失敗しました。") from exc

    raw_boxes = _decode_yolov3_outputs(pred_maps, scale_factor)
    candidates = raw_boxes[raw_boxes[:, 4] >= float(score_threshold)]
    if len(candidates) == 0:
        return None

    best_raw = candidates[int(np.argmax(candidates[:, 4]))]
    scaled_box = _scale_face_box(best_raw, _BOX_SCALE_FACTOR)

    crop_tensor, center, scale = _preprocess_hrnet_crop(bgr_3ch, scaled_box)
    if flip_test:
        batch_in = np.ascontiguousarray(np.concatenate((crop_tensor, crop_tensor[:, :, :, ::-1]), axis=0))
    else:
        batch_in = crop_tensor

    try:
        heatmaps = landmark_session.run(["heatmaps"], {"image": batch_in})[0]
    except Exception as exc:
        raise StudioError("ANIME_FACE_INFERENCE_ERROR", "アニメ顔ランドマークモデルの推論に失敗しました。") from exc

    if flip_test:
        hm_orig = heatmaps[0:1]
        hm_flip = _flip_back(heatmaps[1:2], _FLIP_PAIRS)
        merged_hm = (hm_orig + hm_flip) * 0.5
    else:
        merged_hm = heatmaps[0:1]

    keypoints = _decode_hrnet_heatmaps(merged_hm, center, scale)
    return AnimeFaceLandmarks(bbox=scaled_box, raw_bbox=best_raw, keypoints=keypoints)
