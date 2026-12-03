"""Step 4 Lite モード（原画固定＋局所 4 枚透過差分・独立 2 トラック）画像処理モジュール。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .errors import InvalidInputError
from .image_io import load_validated_rgba


@dataclass
class LiteDiffResult:
    """Lite モードで抽出した 4 枚の局所差分画像とメタデータ。"""

    eyes_half_bgra: np.ndarray
    eyes_closed_bgra: np.ndarray
    mouth_small_bgra: np.ndarray
    mouth_wide_bgra: np.ndarray
    eye_mask_u8: np.ndarray
    mouth_mask_u8: np.ndarray
    track_bounds: dict[str, dict[str, int]]
    align_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _rgba_to_white_bgr(bgra: np.ndarray) -> np.ndarray:
    """透過 BGRA を白背景 BGR へ変換する。"""
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    white = np.full_like(fg, 255.0)
    return np.clip(fg * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)


def _compute_union_bbox(arrays: list[np.ndarray], pad: int = 0) -> dict[str, int]:
    """複数 BGRA 配列の非透明領域をすべて含む共通の外接矩形を返す。"""
    h, w = arrays[0].shape[:2]
    union = np.zeros((h, w), dtype=bool)
    for arr in arrays:
        union |= arr[:, :, 3] > 0
    ys, xs = np.where(union)
    if len(xs) == 0 or len(ys) == 0:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    return {"x": x1, "y": y1, "width": int(x2 - x1), "height": int(y2 - y1)}


def _ellipse_soft_mask(h: int, w: int, rect: dict[str, int], feather_px: float = 2.0) -> np.ndarray:
    """指定矩形に内接する楕円から滑らかなフェザーマスク (0..1) を作る。"""
    rx = int(rect["x"])
    ry = int(rect["y"])
    rw = max(2, int(rect["width"]))
    rh = max(2, int(rect["height"]))
    cx = rx + rw / 2.0
    cy = ry + rh / 2.0
    ax = max(1.0, rw / 2.0)
    ay = max(1.0, rh / 2.0)

    yy, xx = np.ogrid[:h, :w]
    norm_d = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
    hard = (norm_d <= 1.0).astype(np.float32)
    if feather_px > 0:
        soft = cv2.GaussianBlur(hard, (0, 0), sigmaX=feather_px)
        soft[soft < 0.03] = 0.0
        return np.clip(soft, 0.0, 1.0)
    return hard


def detect_chin_protect_mask(
    orig_bgra: np.ndarray,
    face_rect: dict[str, int],
) -> np.ndarray:
    """原画の face_rect 下部から顎の輪郭線を列走査で検出し、保護マスク (bool) を返す。"""
    h, w = orig_bgra.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    orig_white = _rgba_to_white_bgr(orig_bgra)
    gray = cv2.cvtColor(orig_white, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 口〜頬の非透明領域から肌基準輝度を推定
    sy1 = max(0, fy + int(round(fh * 0.45)))
    sy2 = min(h, fy + int(round(fh * 0.85)))
    sx1 = max(0, fx + int(round(fw * 0.25)))
    sx2 = min(w, fx + int(round(fw * 0.75)))
    skin_vals = gray[sy1:sy2, sx1:sx2][orig_bgra[sy1:sy2, sx1:sx2, 3] >= 128]
    skin_luma = float(np.percentile(skin_vals, 75)) if skin_vals.size >= 16 else 230.0

    x1 = max(0, fx)
    x2 = min(w, fx + fw)
    y_scan_start = max(0, fy + int(round(fh * 0.72)))
    y_scan_end = min(h, fy + int(round(fh * 1.18)))

    cols_w = max(1, x2 - x1)
    chin_y = np.full(cols_w, -1, dtype=np.int32)
    skin_thresh = skin_luma - 22.0
    line_thresh = skin_luma - 42.0

    if y_scan_end > y_scan_start + 3:
        for idx, x in enumerate(range(x1, x2)):
            skin_run = 0
            for y in range(y_scan_start, y_scan_end):
                is_opaque = orig_bgra[y, x, 3] >= 128
                lum = float(gray[y, x])
                if is_opaque and lum >= skin_thresh:
                    skin_run += 1
                    continue
                if skin_run >= 2 and ((not is_opaque) or lum < line_thresh):
                    chin_y[idx] = y
                    break

    valid = np.where(chin_y >= 0)[0]
    margin = max(3, int(round(fh * 0.035)))
    protect = np.zeros((h, w), dtype=bool)
    yy_col = np.arange(h, dtype=np.int32)[:, None]

    if valid.size >= max(6, cols_w // 6):
        # 未検出列を最近傍で補完し、1D メディアンフィルタで滑らかな顎カーブを作る
        interp_y = np.interp(np.arange(cols_w, dtype=np.float32), valid.astype(np.float32), chin_y[valid].astype(np.float32))
        k_half = min(4, max(1, (cols_w - 1) // 2))
        smoothed = np.empty(cols_w, dtype=np.int32)
        for i in range(cols_w):
            lo = max(0, i - k_half)
            hi = min(cols_w, i + k_half + 1)
            smoothed[i] = int(round(float(np.median(interp_y[lo:hi]))))

        # 端の延長用に顔左右外余白にも同じ閾値を展開する
        ex1 = max(0, x1 - max(8, fw // 4))
        ex2 = min(w, x2 + max(8, fw // 4))
        row_thresh = np.empty(ex2 - ex1, dtype=np.int32)
        if x1 > ex1:
            row_thresh[: x1 - ex1] = smoothed[0] - margin
        row_thresh[x1 - ex1 : x2 - ex1] = smoothed - margin
        if ex2 > x2:
            row_thresh[x2 - ex1 :] = smoothed[-1] - margin
        protect[:, ex1:ex2] = yy_col >= row_thresh[None, :]
    else:
        fallback_y = fy + int(round(fh * 0.94))
        ex1 = max(0, x1 - max(8, fw // 4))
        ex2 = min(w, x2 + max(8, fw // 4))
        protect[fallback_y:, ex1:ex2] = True

    return protect


def _apply_chin_soft_fade(mask_f: np.ndarray, chin_protect: np.ndarray, fade_px: int = 2) -> np.ndarray:
    """顎保護境界を厳格に 0 にし、境界直前 fade_px のみ滑らかに減衰させる。"""
    out = mask_f.copy()
    if not np.any(chin_protect):
        return out
    out[chin_protect] = 0.0
    if fade_px <= 0:
        return out
    # chin_protect から上方向への距離に応じて減衰
    dist_u8 = cv2.distanceTransform((~chin_protect).astype(np.uint8), cv2.DIST_L2, 3)
    near = (~chin_protect) & (dist_u8 > 0.0) & (dist_u8 <= float(fade_px))
    out[near] *= np.clip(dist_u8[near] / float(fade_px + 0.5), 0.0, 1.0)
    out[out < 0.03] = 0.0
    return out


def build_default_face_masks(
    h: int,
    w: int,
    face_rect: dict[str, int],
    *,
    left_eye_rect: dict[str, int] | None = None,
    right_eye_rect: dict[str, int] | None = None,
    mouth_rect: dict[str, int] | None = None,
    feather_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """face_rect 基準で左右目 2 島マスク・口マスク・鼻保護マスクを生成する（相互排他保証）。"""
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    l_rect = left_eye_rect or {
        "x": fx + int(round(fw * 0.07)),
        "y": fy + int(round(fh * 0.04)),
        "width": max(8, int(round(fw * 0.36))),
        "height": max(8, int(round(fh * 0.44))),
    }
    r_rect = right_eye_rect or {
        "x": fx + int(round(fw * 0.56)),
        "y": fy + int(round(fh * 0.06)),
        "width": max(8, int(round(fw * 0.36))),
        "height": max(8, int(round(fh * 0.44))),
    }
    m_rect = mouth_rect or {
        "x": fx + int(round(fw * 0.34)),
        "y": fy + int(round(fh * 0.58)),
        "width": max(8, int(round(fw * 0.32))),
        "height": max(8, int(round(fh * 0.32))),
    }

    eye_mask_f = np.maximum(
        _ellipse_soft_mask(h, w, l_rect, feather_px=feather_px),
        _ellipse_soft_mask(h, w, r_rect, feather_px=feather_px),
    )
    mouth_mask_f = _ellipse_soft_mask(h, w, m_rect, feather_px=feather_px)

    # 鼻保護領域（眉間〜鼻先を保護し目・口マスクに入れない）
    yy, xx = np.ogrid[:h, :w]
    nose_cx = fx + fw * 0.495
    nose_cy = fy + fh * 0.41
    nose_r = max(4.0, fw * 0.065)
    nose_protect = ((xx - nose_cx) ** 2 + (yy - nose_cy) ** 2) <= (nose_r**2)

    eye_mask_f[nose_protect] = 0.0
    mouth_mask_f[nose_protect] = 0.0
    # 目マスクと口マスクは必ず相互排他にする
    mouth_mask_f[eye_mask_f > 0.0] = 0.0
    eye_mask_f[eye_mask_f < 0.03] = 0.0
    mouth_mask_f[mouth_mask_f < 0.03] = 0.0
    return eye_mask_f, mouth_mask_f, nose_protect


def _make_static_face_mask(
    orig_bgra: np.ndarray,
    face_rect: dict[str, int],
    eye_mask_f: np.ndarray,
    mouth_mask_f: np.ndarray,
) -> np.ndarray:
    """ECC 整列用の固定領域マスク（目・口可動部と完全透明外縁を除外）を生成する。"""
    h, w = orig_bgra.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    mask = np.zeros((h, w), dtype=np.uint8)
    rx1 = max(0, fx - int(round(fw * 0.55)))
    ry1 = max(0, fy - int(round(fh * 0.65)))
    rx2 = min(w, fx + int(round(fw * 1.55)))
    ry2 = min(h, fy + int(round(fh * 1.65)))
    mask[ry1:ry2, rx1:rx2] = 255

    # 完全透明領域は位置合わせ参照外にする
    mask[orig_bgra[:, :, 3] < 64] = 0

    # 動く目・口を余裕を持って除外
    dil = np.ones((9, 9), dtype=np.uint8)
    active_move = cv2.dilate(((eye_mask_f > 0.0) | (mouth_mask_f > 0.0)).astype(np.uint8), dil) > 0
    mask[active_move] = 0
    return mask


def _align_single_panel(
    orig_white_bgr: np.ndarray,
    panel_bgr: np.ndarray,
    face_rect: dict[str, int],
    static_mask_orig: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """単一パネルを SIFT(AKAZE Fallback) ＋ 固定マスク ECC で原画座標へ整列する。"""
    oh, ow = orig_white_bgr.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    # 特徴点検出用の頭〜肩探索 ROI
    roi_x1 = max(0, fx - int(round(fw * 1.35)))
    roi_y1 = max(0, fy - int(round(fh * 2.20)))
    roi_x2 = min(ow, fx + fw + int(round(fw * 1.35)))
    roi_y2 = min(oh, fy + fh + int(round(fh * 2.20)))
    orig_roi_gray = cv2.cvtColor(orig_white_bgr[roi_y1:roi_y2, roi_x1:roi_x2], cv2.COLOR_BGR2GRAY)
    panel_gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)

    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    kp1, des1 = detector.detectAndCompute(panel_gray, None)
    kp2, des2 = detector.detectAndCompute(orig_roi_gray, None)

    m_p2o: np.ndarray | None = None
    inlier_count = 0
    if des1 is not None and des2 is not None and len(kp1) >= 6 and len(kp2) >= 6:
        norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type)
        knn = matcher.knnMatch(des1, des2, k=2)
        good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance]
        if len(good) < 8:
            singles = [pair[0] for pair in knn if len(pair) >= 1]
            good = sorted(singles, key=lambda x: x.distance)[:40]
        if len(good) >= 4:
            pts_panel = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_orig = np.float32(
                [[kp2[m.trainIdx].pt[0] + roi_x1, kp2[m.trainIdx].pt[1] + roi_y1] for m in good]
            ).reshape(-1, 1, 2)
            m_p2o, inliers = cv2.estimateAffinePartial2D(
                pts_panel,
                pts_orig,
                method=cv2.RANSAC,
                ransacReprojThreshold=4.5,
                maxIters=4000,
            )
            if inliers is not None:
                inlier_count = int(inliers.sum())

    # 特徴点不足時（単純図形テスト等）はパネル領域と探索 ROI の中心・幅合わせへフォールバック
    if m_p2o is None:
        ph, pw = panel_bgr.shape[:2]
        rw = max(1, roi_x2 - roi_x1)
        rh = max(1, roi_y2 - roi_y1)
        sc = min(rw / max(1, pw), rh / max(1, ph))
        tx = roi_x1 + (rw - pw * sc) * 0.5
        ty = roi_y1 + (rh - ph * sc) * 0.5
        m_p2o = np.array([[sc, 0.0, tx], [0.0, sc, ty]], dtype=np.float64)

    # ECC 精密化 ROI（input / template / inputMask を厳密に同一寸法に揃える）
    ex1 = max(0, fx - int(round(fw * 0.55)))
    ey1 = max(0, fy - int(round(fh * 0.65)))
    ex2 = min(ow, fx + int(round(fw * 1.55)))
    ey2 = min(oh, fy + int(round(fh * 1.65)))
    sw = max(8, ex2 - ex1)
    sh = max(8, ey2 - ey1)

    orig_sub_gray = cv2.cvtColor(orig_white_bgr[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    sub_mask = static_mask_orig[ey1:ey2, ex1:ex2]

    t_inv_shift = np.array([[1.0, 0.0, float(-ex1)], [0.0, 1.0, float(-ey1)], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_shift = np.array([[1.0, 0.0, float(ex1)], [0.0, 1.0, float(ey1)], [0.0, 0.0, 1.0]], dtype=np.float64)
    m_p2o_3x3 = np.vstack([m_p2o, [0.0, 0.0, 1.0]])
    m_panel_to_sub = (t_inv_shift @ m_p2o_3x3)[:2, :]

    panel_init_sub = cv2.warpAffine(
        panel_bgr,
        m_panel_to_sub,
        (sw, sh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    panel_init_sub_gray = cv2.cvtColor(panel_init_sub, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    cc = 0.0
    m_panel_to_orig = m_p2o
    if int(np.sum(sub_mask > 0)) >= 24:
        warp_delta = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
        try:
            cc_val, refined_inv = cv2.findTransformECC(
                orig_sub_gray,
                panel_init_sub_gray,
                warp_delta,
                cv2.MOTION_AFFINE,
                criteria,
                inputMask=sub_mask,
                gaussFiltSize=5,
            )
            m_delta = cv2.invertAffineTransform(refined_inv.astype(np.float64))
            m_delta_3x3 = np.vstack([m_delta, [0.0, 0.0, 1.0]])
            m_panel_to_orig = (t_shift @ m_delta_3x3 @ t_inv_shift @ m_p2o_3x3)[:2, :]
            cc = float(cc_val)
        except cv2.error:
            cc = 0.0
            m_panel_to_orig = m_p2o

    warped = cv2.warpAffine(
        panel_bgr,
        m_panel_to_orig,
        (ow, oh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return warped, m_panel_to_orig, {"ecc": cc, "inliers": inlier_count}


def align_triptych_panels(
    orig_bgra: np.ndarray,
    triptych_bgr: np.ndarray,
    face_rect: dict[str, int],
    *,
    left_eye_rect: dict[str, int] | None = None,
    right_eye_rect: dict[str, int] | None = None,
    mouth_rect: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, list[list[float]]], dict[str, dict[str, float]]]:
    """横並び 3 コマ画像を left/middle/right に分割し、原画座標へ整列して返す。"""
    oh, ow = orig_bgra.shape[:2]
    tw = triptych_bgr.shape[1]
    pw = tw // 3
    if pw < 32:
        raise InvalidInputError("3 コマ画像の横幅が小さすぎます。")

    panels = {
        "left": triptych_bgr[:, 0:pw],
        "middle": triptych_bgr[:, pw : pw * 2],
        "right": triptych_bgr[:, pw * 2 : tw],
    }

    orig_white = _rgba_to_white_bgr(orig_bgra)
    def_eye_f, def_mouth_f, _ = build_default_face_masks(
        oh,
        ow,
        face_rect,
        left_eye_rect=left_eye_rect,
        right_eye_rect=right_eye_rect,
        mouth_rect=mouth_rect,
    )
    static_mask = _make_static_face_mask(orig_bgra, face_rect, def_eye_f, def_mouth_f)

    aligned: dict[str, np.ndarray] = {}
    transforms: dict[str, list[list[float]]] = {}
    metrics: dict[str, dict[str, float]] = {}
    for key, p_bgr in panels.items():
        w_img, mat, m_info = _align_single_panel(orig_white, p_bgr, face_rect, static_mask)
        aligned[key] = w_img
        transforms[key] = mat.tolist()
        metrics[key] = m_info
    return aligned, transforms, metrics


def refine_masks_from_triptych(
    aligned: dict[str, np.ndarray],
    orig_bgra: np.ndarray,
    face_rect: dict[str, int],
    default_eye_f: np.ndarray,
    default_mouth_f: np.ndarray,
    nose_protect: np.ndarray,
    *,
    chin_protect: np.ndarray | None = None,
    feather_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """3 コマの Lab 色差から左右目 2 島および口マスクを自動精密化する（顎・鼻保護・相互排他厳守）。"""
    h, w = orig_bgra.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    active_chin = chin_protect if chin_protect is not None else detect_chin_protect_mask(orig_bgra, face_rect)

    orig_white = _rgba_to_white_bgr(orig_bgra)
    lab_left = cv2.cvtColor(aligned["left"], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_mid = cv2.cvtColor(aligned["middle"], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_right = cv2.cvtColor(aligned["right"], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_orig = cv2.cvtColor(orig_white, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. 目マスク精密化: 中パネル（閉じ目）と左パネル（開眼）の変化領域 + 既定ゲート内の暗部線画
    diff_eye = np.linalg.norm(lab_mid - lab_left, axis=2)
    diff_eye_orig = np.linalg.norm(lab_mid - lab_orig, axis=2)
    eye_score = np.maximum(diff_eye, diff_eye_orig * 0.85)

    # 眉・前髪上端・頬への侵入を防ぐ安全ゲート（既定 2 島をやや緩く膨張）
    dil_eye_gate = cv2.dilate((default_eye_f > 0.05).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    eye_band = np.zeros((h, w), dtype=bool)
    ey_top = max(0, fy + int(round(fh * 0.02)))
    ey_bot = min(h, fy + int(round(fh * 0.58)))
    ex_left = max(0, fx + int(round(fw * 0.02)))
    ex_right = min(w, fx + int(round(fw * 0.98)))
    eye_band[ey_top:ey_bot, ex_left:ex_right] = True
    eye_gate = dil_eye_gate & eye_band & (~nose_protect)

    changed_eye = (eye_score > 14.0) & eye_gate
    if int(np.sum(changed_eye)) >= 24:
        # 変化画素を軽く膨張＋穴埋めし、既定目マスクとの緩い結合で安定化
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        eye_bin = cv2.morphologyEx(changed_eye.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close)
        eye_bin = cv2.dilate(eye_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        combined = np.maximum(eye_bin.astype(np.float32) / 255.0, (default_eye_f > 0.35).astype(np.float32))
        combined[~eye_gate] = 0.0
        eye_mask_f = cv2.GaussianBlur(combined, (0, 0), sigmaX=feather_px)
    else:
        eye_mask_f = default_eye_f.copy()

    # 2. 口マスク精密化: 顎輪郭ズレの誤検出を防ぐため同一 3 コマ間の diff_mouth (right vs left) を主軸にする
    diff_mouth = np.linalg.norm(lab_right - lab_left, axis=2)

    dil_mouth_gate = cv2.dilate((default_mouth_f > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    mouth_band = np.zeros((h, w), dtype=bool)
    my_top = max(0, fy + int(round(fh * 0.50)))
    my_bot = min(h, fy + int(round(fh * 0.98)))
    mx_left = max(0, fx + int(round(fw * 0.24)))
    mx_right = min(w, fx + int(round(fw * 0.76)))
    mouth_band[my_top:my_bot, mx_left:mx_right] = True
    mouth_gate = dil_mouth_gate & mouth_band & (~nose_protect) & (~active_chin)

    changed_mouth = (diff_mouth > 13.0) & mouth_gate
    if int(np.sum(changed_mouth)) >= 12:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        m_bin = cv2.morphologyEx(changed_mouth.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close)
        m_bin = cv2.dilate(m_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        combined_m = np.maximum(m_bin.astype(np.float32) / 255.0, (default_mouth_f > 0.35).astype(np.float32))
        combined_m[~mouth_gate] = 0.0
        mouth_mask_f = cv2.GaussianBlur(combined_m, (0, 0), sigmaX=min(1.8, feather_px))
    else:
        mouth_mask_f = default_mouth_f.copy()

    # 顎輪郭の保護（境界手前 2px 減衰＋顎線上は厳密に 0）
    mouth_mask_f = _apply_chin_soft_fade(mouth_mask_f, active_chin, fade_px=2)

    # 鼻保護および厳格な相互排他を適用
    eye_mask_f[nose_protect] = 0.0
    mouth_mask_f[nose_protect] = 0.0
    eye_mask_f[eye_mask_f < 0.03] = 0.0
    mouth_mask_f[mouth_mask_f < 0.03] = 0.0
    mouth_mask_f[eye_mask_f > 0.0] = 0.0
    return np.clip(eye_mask_f, 0.0, 1.0), np.clip(mouth_mask_f, 0.0, 1.0)


def match_lab_tone(patch_bgr: np.ndarray, target_bgr: np.ndarray, ring_mask: np.ndarray) -> np.ndarray:
    """マスク外周リング（肌領域）を基準に Lab 平均・標準偏差を軽量補正する。"""
    if int(np.sum(ring_mask)) < 24:
        return patch_bgr
    src_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[:, :, ch][ring_mask]
        d_vals = dst_lab[:, :, ch][ring_mask]
        s_mean = float(np.mean(s_vals))
        s_std = max(1.0, float(np.std(s_vals)))
        d_mean = float(np.mean(d_vals))
        d_std = max(1.0, float(np.std(d_vals)))
        gain = float(np.clip(d_std / s_std, 0.75, 1.35))
        out_lab[:, :, ch] = np.clip((src_lab[:, :, ch] - s_mean) * gain + d_mean, 0.0, 255.0)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def extract_masked_diff_bgra(
    source_bgr: np.ndarray,
    orig_white_bgr: np.ndarray,
    alpha_mask_f: np.ndarray,
) -> np.ndarray:
    """マスク外周リングで Lab 色調を揃えた上で透過差分 BGRA を切り出す（alpha==0 は RGB=0）。"""
    bin_mask = alpha_mask_f > 0.35
    dil = cv2.dilate(bin_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ring = dil & (~(alpha_mask_f > 0.08))
    toned_bgr = match_lab_tone(source_bgr, orig_white_bgr, ring)

    h, w = source_bgr.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = toned_bgr
    out[:, :, 3] = np.clip(alpha_mask_f * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out


def synthesize_half_eye_from_closed(
    orig_white_bgr: np.ndarray,
    closed_eye_bgra: np.ndarray,
    eye_mask_f: np.ndarray,
) -> np.ndarray:
    """閉じ目差分の連結成分（左右各目）から上半分遮蔽＋中間上まぶた線の半目差分を自動生成する。"""
    h, w = orig_white_bgr.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    comp_bin = (eye_mask_f > 0.15).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(comp_bin, connectivity=8)

    # 非透明域外でも肌色参照できるよう元画像と補完合成した作業 BGR を作る
    comp_full_bgr = orig_white_bgr.copy()
    alpha_c = closed_eye_bgra[:, :, 3:4].astype(np.float32) / 255.0
    comp_full_bgr = np.clip(
        closed_eye_bgra[:, :, :3].astype(np.float32) * alpha_c + orig_white_bgr.astype(np.float32) * (1.0 - alpha_c),
        0,
        255,
    ).astype(np.uint8)

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        x1 = int(stats[label_id, cv2.CC_STAT_LEFT])
        y1 = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        x2 = min(w, x1 + bw)
        y2 = min(h, y1 + bh)
        if bh < 4 or bw < 4:
            continue

        lid_y = y1 + int(round(bh * 0.48))
        island_mask = np.where(labels == label_id, eye_mask_f, 0.0).astype(np.float32)

        # 1. 上半分の肌・まぶた遮蔽
        cover_m = np.zeros((h, w), dtype=np.float32)
        end_y = min(h, lid_y + 2)
        cover_m[y1:end_y, x1:x2] = island_mask[y1:end_y, x1:x2]
        fade = np.clip((lid_y + 2 - np.arange(h, dtype=np.float32)) / 2.5, 0.0, 1.0)[:, None]
        cover_m *= fade

        sub_end = min(h, lid_y + 4)
        out[y1:sub_end, x1:x2, :3] = comp_full_bgr[y1:sub_end, x1:x2]
        out[:, :, 3] = np.maximum(out[:, :, 3], np.clip(cover_m * 255.0, 0, 255).astype(np.uint8))

        # 2. 半目の上まつ毛ライン（閉じ目の最暗行周辺を lid_y へ配置）
        search_top = max(y1, y1 + int(round(bh * 0.25)))
        search_bot = min(y2, y1 + int(round(bh * 0.92)))
        if search_bot <= search_top + 1:
            continue
        dark_band = comp_full_bgr[search_top:search_bot, x1:x2]
        luma = cv2.cvtColor(dark_band, cv2.COLOR_BGR2GRAY)
        row_min = int(np.argmin(np.mean(luma, axis=1)))
        src_line_y = search_top + row_min

        half_strip_r = max(2, min(5, bh // 6))
        src_y1 = max(y1, src_line_y - half_strip_r)
        src_y2 = min(y2, src_line_y + half_strip_r)
        lash_strip = comp_full_bgr[src_y1:src_y2, x1:x2]
        lh = lash_strip.shape[0]
        if lh <= 0:
            continue

        dst_y1 = max(0, lid_y - lh // 2)
        dst_y2 = min(h, dst_y1 + lh)
        actual_lh = dst_y2 - dst_y1
        if actual_lh <= 0:
            continue
        lash_strip = lash_strip[:actual_lh]

        strip_luma = cv2.cvtColor(lash_strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
        line_w = np.clip((185.0 - strip_luma) / 70.0, 0.0, 1.0) * island_mask[dst_y1:dst_y2, x1:x2]
        for ch in range(3):
            cur = out[dst_y1:dst_y2, x1:x2, ch].astype(np.float32)
            lval = lash_strip[:, :, ch].astype(np.float32)
            out[dst_y1:dst_y2, x1:x2, ch] = np.clip(cur * (1.0 - line_w) + lval * line_w, 0, 255).astype(np.uint8)
        cur_a = out[dst_y1:dst_y2, x1:x2, 3].astype(np.float32)
        out[dst_y1:dst_y2, x1:x2, 3] = np.maximum(cur_a, np.clip(line_w * 255.0, 0, 255)).astype(np.uint8)

    out[out[:, :, 3] == 0] = 0
    return out


def synthesize_wide_mouth_from_small(
    source_bgr: np.ndarray,
    orig_white_bgr: np.ndarray,
    mouth_mask_f: np.ndarray,
    eye_mask_f: np.ndarray,
    *,
    chin_protect: np.ndarray | None = None,
    scale_y: float = 1.44,
) -> np.ndarray:
    """小開口（肌色付き source_bgr）を下方向へ縦拡大して大開口差分（mouth_wide）を生成する。"""
    h, w = source_bgr.shape[:2]
    ys, xs = np.where(mouth_mask_f > 0.35)
    if len(ys) == 0 or len(xs) == 0:
        ys, xs = np.where(mouth_mask_f > 0.0)
    if len(ys) == 0 or len(xs) == 0:
        return np.zeros((h, w, 4), dtype=np.uint8)

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    mh = max(4, y_max - y_min + 1)
    pivot_y = y_min + mh * 0.25

    eff_scale_y = float(scale_y)
    if chin_protect is not None:
        chin_slice = chin_protect[:, x_min : x_max + 1]
        chin_ys = np.where(chin_slice)[0]
        if len(chin_ys) > 0:
            chin_top_y = int(chin_ys.min())
            avail = max(4.0, float(chin_top_y) - 3.0 - pivot_y)
            cur_down = max(4.0, float(y_max) - pivot_y)
            eff_scale_y = min(eff_scale_y, max(1.08, avail / cur_down))

    roi_y1 = max(0, y_min - 8)
    roi_y2 = min(h, y_max + max(16, int(round(mh * 0.8))))
    roi_x1 = max(0, x_min - 8)
    roi_x2 = min(w, x_max + 8)

    bin_mask = mouth_mask_f > 0.35
    dil = cv2.dilate(bin_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ring = dil & (~(mouth_mask_f > 0.08))
    if chin_protect is not None:
        ring &= (~chin_protect)
    toned = match_lab_tone(source_bgr, orig_white_bgr, ring)

    patch = toned[roi_y1:roi_y2, roi_x1:roi_x2].copy()
    ph, pw = patch.shape[:2]
    map_x, map_y = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    local_pivot = float(pivot_y - roi_y1)
    below = map_y > local_pivot
    map_y[below] = local_pivot + (map_y[below] - local_pivot) / eff_scale_y

    warped_patch = cv2.remap(patch, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out_bgr = toned.copy()
    out_bgr[roi_y1:roi_y2, roi_x1:roi_x2] = warped_patch

    down_len = max(7, int(round(mh * 0.35)) | 1)
    kernel_down = np.zeros((down_len, 5), dtype=np.uint8)
    kernel_down[down_len // 2 :, :] = 1
    down_dil = cv2.dilate((mouth_mask_f > 0.4).astype(np.uint8) * 255, kernel_down)
    ext_f = np.maximum(mouth_mask_f, cv2.GaussianBlur(down_dil.astype(np.float32) / 255.0, (0, 0), sigmaX=1.6))

    # 目領域・顎保護領域とは絶対に重複させない
    ext_f[eye_mask_f > 0.0] = 0.0
    if chin_protect is not None:
        ext_f = _apply_chin_soft_fade(ext_f, chin_protect, fade_px=3)
    ext_f[ext_f < 0.03] = 0.0

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = out_bgr
    out[:, :, 3] = np.clip(ext_f * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out


def _load_optional_mask_f(mask_path: str | Path, target_w: int, target_h: int) -> np.ndarray:
    """外部マスク PNG を 0..1 の float32 (target_h x target_w) として読み込む。"""
    loaded = load_validated_rgba(mask_path)
    bgra = loaded.bgra
    if bgra.shape[1] != target_w or bgra.shape[0] != target_h:
        bgra = cv2.resize(bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)
    # 透過アルファがあればアルファ優先、完全不透明グレースケールなら輝度を使う
    if np.any(bgra[:, :, 3] < 250):
        arr = bgra[:, :, 3].astype(np.float32) / 255.0
    else:
        gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
        arr = gray.astype(np.float32) / 255.0
    arr[arr < 0.03] = 0.0
    return np.clip(arr, 0.0, 1.0)


def _resize_overlay_to_canvas(img_path: str | Path, target_w: int, target_h: int) -> np.ndarray:
    """外部画像をターゲットキャンバスサイズへリサイズして BGRA で返す。"""
    loaded = load_validated_rgba(img_path)
    bgra = loaded.bgra
    if bgra.shape[1] != target_w or bgra.shape[0] != target_h:
        bgra = cv2.resize(bgra, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return bgra


def _apply_mask_to_manual_overlay(
    overlay_bgra: np.ndarray,
    orig_white_bgr: np.ndarray,
    mask_f: np.ndarray,
) -> np.ndarray:
    """手動入力差分に対し、既に透過済みなら透過領域×mask_f、不透明画像なら mask_f で切り抜く。"""
    has_own_alpha = bool(np.any(overlay_bgra[:, :, 3] == 0))
    if not has_own_alpha:
        return extract_masked_diff_bgra(overlay_bgra[:, :, :3], orig_white_bgr, mask_f)

    out = overlay_bgra.copy()
    eff_a = (out[:, :, 3].astype(np.float32) / 255.0) * mask_f
    out[:, :, 3] = np.clip(eff_a * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out


def build_lite_diff_from_triptych(
    orig_bgra: np.ndarray,
    triptych_path: str | Path,
    face_rect: dict[str, int],
    *,
    eye_mask_path: str | Path | None = None,
    mouth_mask_path: str | Path | None = None,
    left_eye_rect: dict[str, int] | None = None,
    right_eye_rect: dict[str, int] | None = None,
    mouth_rect: dict[str, int] | None = None,
) -> LiteDiffResult:
    """3 コマ画像から自動位置合わせ・Lab 色調補正・局所 4 枚透過差分を生成する。"""
    triptych_path_obj = Path(triptych_path)
    if not triptych_path_obj.is_file():
        raise InvalidInputError(f"3 コマ画像が存在しません: {triptych_path_obj}")
    triptych_bgr = cv2.imdecode(np.frombuffer(triptych_path_obj.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if triptych_bgr is None:
        raise InvalidInputError(f"3 コマ画像をデコードできませんでした: {triptych_path_obj}")

    h, w = orig_bgra.shape[:2]
    orig_white = _rgba_to_white_bgr(orig_bgra)
    aligned, transforms, align_metrics = align_triptych_panels(
        orig_bgra,
        triptych_bgr,
        face_rect,
        left_eye_rect=left_eye_rect,
        right_eye_rect=right_eye_rect,
        mouth_rect=mouth_rect,
    )

    def_eye_f, def_mouth_f, nose_protect = build_default_face_masks(
        h,
        w,
        face_rect,
        left_eye_rect=left_eye_rect,
        right_eye_rect=right_eye_rect,
        mouth_rect=mouth_rect,
    )
    chin_protect = detect_chin_protect_mask(orig_bgra, face_rect)

    if eye_mask_path or mouth_mask_path or left_eye_rect or right_eye_rect or mouth_rect:
        eye_mask_f = _load_optional_mask_f(eye_mask_path, w, h) if eye_mask_path else def_eye_f
        mouth_mask_f = _load_optional_mask_f(mouth_mask_path, w, h) if mouth_mask_path else _apply_chin_soft_fade(def_mouth_f, chin_protect, fade_px=2)
        eye_mask_f[nose_protect] = 0.0
        mouth_mask_f[nose_protect] = 0.0
        mouth_mask_f[eye_mask_f > 0.0] = 0.0
        mask_source = "explicit"
    else:
        eye_mask_f, mouth_mask_f = refine_masks_from_triptych(
            aligned,
            orig_bgra,
            face_rect,
            def_eye_f,
            def_mouth_f,
            nose_protect,
            chin_protect=chin_protect,
        )
        mask_source = "auto_triptych_diff"

    eyes_closed = extract_masked_diff_bgra(aligned["middle"], orig_white, eye_mask_f)
    eyes_half = synthesize_half_eye_from_closed(orig_white, eyes_closed, eye_mask_f)
    mouth_small = extract_masked_diff_bgra(aligned["right"], orig_white, mouth_mask_f)
    mouth_wide = synthesize_wide_mouth_from_small(
        aligned["right"],
        orig_white,
        mouth_mask_f,
        eye_mask_f,
        chin_protect=chin_protect,
    )

    # mouth_wide 下拡張を含めた最終口マスクへ更新し、相互排他を保持
    final_mouth_f = np.maximum(mouth_mask_f, mouth_wide[:, :, 3].astype(np.float32) / 255.0)
    final_mouth_f[eye_mask_f > 0.0] = 0.0

    track_bounds = {
        "eyes": _compute_union_bbox([eyes_half, eyes_closed]),
        "mouth": _compute_union_bbox([mouth_small, mouth_wide]),
    }

    return LiteDiffResult(
        eyes_half_bgra=eyes_half,
        eyes_closed_bgra=eyes_closed,
        mouth_small_bgra=mouth_small,
        mouth_wide_bgra=mouth_wide,
        eye_mask_u8=np.clip(eye_mask_f * 255.0, 0, 255).astype(np.uint8),
        mouth_mask_u8=np.clip(final_mouth_f * 255.0, 0, 255).astype(np.uint8),
        track_bounds=track_bounds,
        align_metrics=align_metrics,
        metadata={
            "provider": "triptych",
            "maskSource": mask_source,
            "transformsPanelToCanvas": transforms,
        },
    )


def build_lite_diff_from_manual(
    orig_bgra: np.ndarray,
    face_rect: dict[str, int],
    *,
    eyes_closed_image: str | Path,
    mouth_small_image: str | Path,
    eyes_half_image: str | Path | None = None,
    mouth_wide_image: str | Path | None = None,
    eye_mask_path: str | Path | None = None,
    mouth_mask_path: str | Path | None = None,
    left_eye_rect: dict[str, int] | None = None,
    right_eye_rect: dict[str, int] | None = None,
    mouth_rect: dict[str, int] | None = None,
) -> LiteDiffResult:
    """外部で用意した差分 PNG（半目・大開口は省略時自動合成）から Lite 4 枚差分セットを構築する。"""
    h, w = orig_bgra.shape[:2]
    orig_white = _rgba_to_white_bgr(orig_bgra)
    def_eye_f, def_mouth_f, nose_protect = build_default_face_masks(
        h,
        w,
        face_rect,
        left_eye_rect=left_eye_rect,
        right_eye_rect=right_eye_rect,
        mouth_rect=mouth_rect,
    )
    chin_protect = detect_chin_protect_mask(orig_bgra, face_rect)
    eye_mask_f = _load_optional_mask_f(eye_mask_path, w, h) if eye_mask_path else def_eye_f
    mouth_mask_f = (
        _load_optional_mask_f(mouth_mask_path, w, h)
        if mouth_mask_path
        else _apply_chin_soft_fade(def_mouth_f, chin_protect, fade_px=2)
    )
    eye_mask_f[nose_protect] = 0.0
    mouth_mask_f[nose_protect] = 0.0
    mouth_mask_f[eye_mask_f > 0.0] = 0.0

    ec_raw = _resize_overlay_to_canvas(eyes_closed_image, w, h)
    eyes_closed = _apply_mask_to_manual_overlay(ec_raw, orig_white, eye_mask_f)

    if eyes_half_image:
        eh_raw = _resize_overlay_to_canvas(eyes_half_image, w, h)
        eyes_half = _apply_mask_to_manual_overlay(eh_raw, orig_white, eye_mask_f)
    else:
        eyes_half = synthesize_half_eye_from_closed(orig_white, eyes_closed, eye_mask_f)

    ms_raw = _resize_overlay_to_canvas(mouth_small_image, w, h)
    mouth_small = _apply_mask_to_manual_overlay(ms_raw, orig_white, mouth_mask_f)

    if mouth_wide_image:
        mw_raw = _resize_overlay_to_canvas(mouth_wide_image, w, h)
        mouth_wide = _apply_mask_to_manual_overlay(mw_raw, orig_white, mouth_mask_f)
        final_mouth_f = mouth_mask_f
    else:
        ms_white = _rgba_to_white_bgr(
            compose_lite_frame(orig_bgra, None, mouth_small),
        )
        mouth_wide = synthesize_wide_mouth_from_small(
            ms_white,
            orig_white,
            mouth_mask_f,
            eye_mask_f,
            chin_protect=chin_protect,
        )
        final_mouth_f = np.maximum(mouth_mask_f, mouth_wide[:, :, 3].astype(np.float32) / 255.0)
        final_mouth_f[eye_mask_f > 0.0] = 0.0

    track_bounds = {
        "eyes": _compute_union_bbox([eyes_half, eyes_closed]),
        "mouth": _compute_union_bbox([mouth_small, mouth_wide]),
    }

    return LiteDiffResult(
        eyes_half_bgra=eyes_half,
        eyes_closed_bgra=eyes_closed,
        mouth_small_bgra=mouth_small,
        mouth_wide_bgra=mouth_wide,
        eye_mask_u8=np.clip(eye_mask_f * 255.0, 0, 255).astype(np.uint8),
        mouth_mask_u8=np.clip(final_mouth_f * 255.0, 0, 255).astype(np.uint8),
        track_bounds=track_bounds,
        align_metrics={},
        metadata={
            "provider": "manual",
            "synthesizedHalfEye": eyes_half_image is None,
            "synthesizedWideMouth": mouth_wide_image is None,
        },
    )


def compose_lite_frame(
    base_bgra: np.ndarray,
    eye_overlay: np.ndarray | None = None,
    mouth_overlay: np.ndarray | None = None,
) -> np.ndarray:
    """原画を台紙として目差分・口差分のみを合成する（alpha==0 画素は原画 RGBA を 100% 保持）。"""
    out = base_bgra.copy()
    for ov in (eye_overlay, mouth_overlay):
        if ov is None:
            continue
        sa_full = ov[:, :, 3:4].astype(np.float32) / 255.0
        active = sa_full[:, :, 0] > 0.0
        if not np.any(active):
            continue
        sa = sa_full[active]
        da = out[:, :, 3:4].astype(np.float32)[active] / 255.0
        oa = sa + da * (1.0 - sa)
        safe = np.maximum(oa, 1e-6)
        orgb = (
            ov[:, :, :3].astype(np.float32)[active] * sa
            + out[:, :, :3].astype(np.float32)[active] * da * (1.0 - sa)
        ) / safe
        out_rgb = out[:, :, :3].copy()
        out_a = out[:, :, 3].copy()
        out_rgb[active] = np.clip(np.round(orgb), 0, 255).astype(np.uint8)
        out_a[active] = np.clip(np.round(oa[:, 0] * 255.0), 0, 255).astype(np.uint8)
        out[:, :, :3] = out_rgb
        out[:, :, 3] = out_a
    return out


def verify_lite_3x3_independence(
    base_bgra: np.ndarray,
    lite_result: LiteDiffResult,
) -> tuple[dict[str, Any], list[list[np.ndarray]]]:
    """目 3 状態 × 口 3 状態の全 9 枚を合成し、編集領域外の RGBA 完全一致と独立性を検証する。"""
    eye_states = [None, lite_result.eyes_half_bgra, lite_result.eyes_closed_bgra]
    mouth_states = [None, lite_result.mouth_small_bgra, lite_result.mouth_wide_bgra]

    eye_active = (lite_result.eyes_half_bgra[:, :, 3] > 0) | (lite_result.eyes_closed_bgra[:, :, 3] > 0)
    mouth_active = (lite_result.mouth_small_bgra[:, :, 3] > 0) | (lite_result.mouth_wide_bgra[:, :, 3] > 0)
    neither = (~eye_active) & (~mouth_active)
    overlap_pixels = int(np.sum(eye_active & mouth_active))

    matrix_frames: list[list[np.ndarray]] = []
    for e_ov in eye_states:
        row: list[np.ndarray] = []
        for m_ov in mouth_states:
            row.append(compose_lite_frame(base_bgra, e_ov, m_ov))
        matrix_frames.append(row)

    def _max_rgba_diff(a: np.ndarray, b: np.ndarray, region_mask: np.ndarray | None = None) -> float:
        if region_mask is not None:
            if not np.any(region_mask):
                return 0.0
            diff = np.abs(a[region_mask].astype(np.int16) - b[region_mask].astype(np.int16))
        else:
            diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        return float(diff.max()) / 255.0

    open_closed_diff = _max_rgba_diff(matrix_frames[0][0], base_bgra)
    max_outer_diff = 0.0
    max_row_diff = 0.0
    max_col_diff = 0.0
    outside_mouth = ~mouth_active
    outside_eye = ~eye_active

    for r in range(3):
        for c in range(3):
            cur = matrix_frames[r][c]
            max_outer_diff = max(max_outer_diff, _max_rgba_diff(cur, base_bgra, neither))
            max_row_diff = max(max_row_diff, _max_rgba_diff(cur, matrix_frames[r][0], outside_mouth))
            max_col_diff = max(max_col_diff, _max_rgba_diff(cur, matrix_frames[0][c], outside_eye))

    passed = (
        open_closed_diff == 0.0
        and max_outer_diff == 0.0
        and max_row_diff == 0.0
        and max_col_diff == 0.0
        and overlap_pixels == 0
    )

    qa = {
        "openClosedVsOrigRgbaDiff": round(open_closed_diff, 8),
        "maxOuterRgbaDiff": round(max_outer_diff, 8),
        "maxRowOutsideMouthDiff": round(max_row_diff, 8),
        "maxColOutsideEyeDiff": round(max_col_diff, 8),
        "eyeMouthOverlapPixels": overlap_pixels,
        "passed": passed,
    }
    return qa, matrix_frames
