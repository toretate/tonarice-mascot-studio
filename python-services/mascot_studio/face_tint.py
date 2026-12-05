"""顔の肌色差を目と口から分離し、表情を切り替えても一定の赤面を保持する。"""

from __future__ import annotations

import cv2
import numpy as np


def _mouth_support(
    edited_lab: np.ndarray,
    base_lab: np.ndarray,
    skin: np.ndarray,
    start_y: int,
) -> np.ndarray | None:
    """顔の下部で暗い口の輪郭を探し、その内側と縁だけを含める。"""
    h, w = skin.shape
    lightness = edited_lab[:, :, 0]
    local_lightness = cv2.GaussianBlur(lightness, (0, 0), max(2.0, w * 0.027))
    candidate = skin & (lightness < base_lab[:, :, 0] - 26)
    candidate[:start_y] = False
    candidate[round(h * 0.92):] = False
    candidate[:, :round(w * 0.29)] = False
    candidate[:, round(w * 0.71):] = False
    contrast = local_lightness - lightness
    dark = candidate & (contrast > 14)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    if count <= 1:
        return None
    distance = np.abs(centers[1:, 0] - w / 2)
    score = stats[1:, cv2.CC_STAT_AREA] / (1 + distance / max(4.0, w * 0.08))
    winner = int(np.argmax(score)) + 1
    if stats[winner, cv2.CC_STAT_AREA] < max(6, round(w * h * 0.0004)):
        return None
    mask = np.zeros((h, w), np.uint8)
    # 口内が左右で明るさの異なる場合も、暗い口角から近接する弱い輪郭へ広げる。
    left, top, width, height = stats[winner, :4]
    pad_x, pad_y = max(3, round(w * 0.11)), max(2, round(h * 0.045))
    roi = np.s_[max(0, top - pad_y):top + height + pad_y, max(0, left - pad_x):left + width + pad_x]
    _, weak_labels = cv2.connectedComponents((candidate[roi] & (contrast[roi] > 7)).astype(np.uint8))
    leading = np.unique(weak_labels[labels[roi] == winner])
    connected = np.zeros_like(mask)
    connected[roi] = np.isin(weak_labels, leading[leading > 0])
    points = cv2.findNonZero(connected)
    cv2.fillConvexPoly(mask, cv2.convexHull(points), 1)
    radius = max(1, round(w * 0.012))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask, kernel).astype(bool)


def _interpolate_color(field: np.ndarray, observed: np.ndarray, sigma: float) -> np.ndarray:
    weight = cv2.GaussianBlur(observed.astype(np.float32), (0, 0), sigma)
    weighted = cv2.GaussianBlur(field * observed[:, :, None], (0, 0), sigma)
    return weighted / np.maximum(weight[:, :, None], 0.0001)


def _remove_eyelid_shadow(
    diff: np.ndarray,
    base_bgr: np.ndarray,
    base_lab: np.ndarray,
    raw_diff: np.ndarray,
    valid: np.ndarray,
    eye_band: np.ndarray,
    dark_features: np.ndarray,
    fade: np.ndarray,
) -> np.ndarray:
    # まぶたの影に近い色だけを明るくし、赤みと明るいハイライトを維持する。
    delta_lab = cv2.cvtColor(
        np.rint(np.clip(base_bgr + diff, 0, 255)).astype(np.uint8), cv2.COLOR_BGR2LAB
    ).astype(np.float32)
    redness = delta_lab[:, :, 1] - base_lab[:, :, 1]
    darkness = base_lab[:, :, 0] - delta_lab[:, :, 0]
    sigma = max(3.0, base_bgr.shape[1] * 0.06)
    safe_skin = valid & ~dark_features
    fill = _interpolate_color(raw_diff, safe_skin, sigma) * fade[:, :, None]
    fill_l = cv2.cvtColor(
        np.rint(np.clip(base_bgr + fill, 0, 255)).astype(np.uint8), cv2.COLOR_BGR2LAB
    )[:, :, 0].astype(np.float32)
    weight = eye_band * np.clip((7 - redness) / 6, 0, 1) * np.clip((darkness - 3) / 7, 0, 1)
    delta_lab[:, :, 0] += np.maximum(fill_l - delta_lab[:, :, 0], 0) * weight
    corrected = cv2.cvtColor(np.rint(delta_lab).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where((weight > 0.001)[:, :, None], corrected.astype(np.float32) - base_bgr, diff)


def separate_face_tint(
    edited: np.ndarray,
    noface: np.ndarray,
    face: dict[str, int],
    mouth_anchor: dict[str, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """赤面が十分に観測できる場合だけ、着色済みベース・RGBA レイヤー・口マスクを返す。"""
    x, y, w, h = (face[k] for k in ("x", "y", "width", "height"))
    if w < 32 or h < 32:
        return None
    roi = np.s_[y:y + h, x:x + w]
    ref = noface[roi]
    edit = edited[roi]
    base_bgr = ref[:, :, :3].astype(np.float32)
    raw_diff = edit[:, :, :3].astype(np.float32) - base_bgr
    base_lab = cv2.cvtColor(ref[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    edited_lab = cv2.cvtColor(edit[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    delta = edited_lab - base_lab
    yy, xx = np.ogrid[:h, :w]

    # 顔下部中央の肌を基準に髪・輪郭・透過部を除く。
    skin_sample = base_lab[round(h * 0.64):round(h * 0.79), round(w * 0.44):round(w * 0.56)]
    skin_color = np.median(skin_sample.reshape(-1, 3), axis=0)
    skin = (np.linalg.norm(base_lab - skin_color, axis=2) < 20) & (ref[:, :, 3] > 240) & (edit[:, :, 3] > 240)
    warm = delta[:, :, 1]
    visible_skin = skin & (yy > h * 0.39) & (edited_lab[:, :, 0] > 150)
    visible_skin &= (edited_lab[:, :, 1] >= 117) & (edited_lab[:, :, 2] >= 123)
    cheek_band = (yy > h * 0.52) & (yy < h * 0.83)
    red_skin = visible_skin & cheek_band & (warm >= 6) & (delta[:, :, 0] > -36)
    sides = ((xx > w * 0.13) & (xx < w * 0.44), (xx > w * 0.56) & (xx < w * 0.87))
    if any(np.count_nonzero(red_skin & side) < w * h * 0.008 for side in sides):
        return None

    mouth_start = round(h * 0.65)
    if mouth_anchor is not None:
        mouth_start = int(np.clip(mouth_anchor["y"] - y - h * 0.04, h * 0.60, h * 0.78))
    mouth = _mouth_support(edited_lab, base_lab, skin, mouth_start)
    if mouth is None:
        return None

    upper_face = (yy > h * 0.28) & (yy < h * 0.73)
    lightness = edited_lab[:, :, 0]
    eye_features = upper_face & (
        (lightness < 145)
        | (delta[:, :, 0] < -20 - 2.1 * np.maximum(warm, 0))
        | ((warm < -5) & (np.linalg.norm(delta, axis=2) > 12))
    )
    radius = max(2, round(w * 0.022))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    dark_features = cv2.dilate(eye_features.astype(np.uint8), kernel).astype(bool)
    observed = visible_skin & ~mouth & ~dark_features

    # 観測できた頬の色差はそのまま使い、目・口で隠れる部分だけを補間する。
    filled = _interpolate_color(raw_diff, observed, max(3.0, w * 0.045))
    direct = np.clip(cv2.distanceTransform(observed.astype(np.uint8), cv2.DIST_L2, 3) / 2, 0, 1)
    fade = np.clip(cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 3) / radius, 0, 1)
    fade *= np.clip((yy - h * 0.40) / (h * 0.085), 0, 1)
    diff = (raw_diff * direct[:, :, None] + filled * (1 - direct[:, :, None])) * fade[:, :, None]
    eye_band = np.clip(cv2.GaussianBlur(dark_features.astype(np.float32), (0, 0), radius) * 2, 0, 1) * fade
    diff = _remove_eyelid_shadow(diff, base_bgr, base_lab, raw_diff, observed, eye_band, dark_features, fade)

    # ベースへの合成色を再現できる最小のアルファで保存する。
    diff[np.max(np.abs(diff), axis=2) <= 1] = 0
    opacity = np.max(np.where(diff >= 0, diff / np.maximum(1, 255 - base_bgr), -diff / np.maximum(1, base_bgr)), axis=2)
    alpha = np.ceil(np.clip(opacity, 0, 1) * 255).astype(np.uint8)
    weight = alpha[:, :, None] / 255.0
    foreground = np.rint(np.clip(base_bgr + diff / np.maximum(weight, 1e-6), 0, 255)).astype(np.uint8)
    foreground[alpha == 0] = 0
    layer = np.dstack((foreground, alpha))
    tinted = noface.copy()
    tinted[y:y + h, x:x + w, :3] = np.rint(base_bgr * (1 - weight) + foreground * weight).astype(np.uint8)
    return tinted, layer, mouth
