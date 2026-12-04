"""非人間・CRTモニター型キャラクター用の頭部・胴体分離および発光LED表情抽出モジュール。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_rig import CANVAS_H, CANVAS_W, _alpha_over, _estimate_arm_bone_from_layer, _layer_bbox, _trim_bgra
from .image_io import load_validated_rgba, save_png_atomic


def has_humanoid_face_layers(full_layers: dict[str, np.ndarray]) -> bool:
    """全身 See-Through レイヤー群に人間キャラクター用の顔パーツが含まれるか判定する。"""
    for key in ("face", "eyewhite-r", "eyewhite-l", "mouth"):
        arr = full_layers.get(key)
        if arr is not None and arr.ndim == 3 and arr.shape[2] == 4 and np.any(arr[:, :, 3] > 20):
            return True
    return False


def split_monolithic_topwear_head_neck_torso(topwear_bgra: np.ndarray) -> dict[str, Any]:
    """頭・首・胴体が1枚に統合された topwear レイヤーを首くびれ境界で head / neck / torso へ分離する。"""
    h, w = topwear_bgra.shape[:2]
    alpha = topwear_bgra[:, :, 3] > 20
    ys = np.where(alpha)[0]
    if len(ys) == 0:
        empty = np.zeros((4, 4, 4), dtype=np.uint8)
        return {
            "neckSplitY": 640,
            "neckPivotX": w // 2,
            "head_raw": empty,
            "torso": empty,
            "neck": empty,
        }

    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(40, y_max - y_min + 1)
    band_y1 = y_min + int(round(span * 0.35))
    band_y2 = min(y_max - 10, y_min + int(round(span * 0.75)))

    # くびれ候補帯から水平幅最小の行を探す（頭部の幅に対して細くなっている首ライン）
    best_y = (band_y1 + band_y2) // 2
    best_width = w + 1
    best_nx1, best_nx2 = w // 2 - 60, w // 2 + 60
    for yy in range(band_y1, band_y2 + 1):
        xs_row = np.where(alpha[yy])[0]
        if len(xs_row) == 0:
            continue
        rw = int(xs_row.max() - xs_row.min() + 1)
        if rw < best_width:
            best_width = rw
            best_y = yy
            best_nx1 = int(xs_row.min())
            best_nx2 = int(xs_row.max())

    neck_split_y = int(best_y)
    neck_cx = (best_nx1 + best_nx2) // 2
    yy_grid = np.arange(h, dtype=np.float32)[:, None]

    # head_raw: neck_split_y + 2 付近で 4px ソフトフェザー
    head_w = 1.0 - np.clip((yy_grid - float(neck_split_y - 2)) / 4.0, 0.0, 1.0)
    head_raw = topwear_bgra.copy()
    head_raw[:, :, 3] = np.clip(head_raw[:, :, 3].astype(np.float32) * head_w, 0, 255).astype(np.uint8)
    head_raw[head_raw[:, :, 3] == 0] = 0

    # torso: neck_split_y - 8 から下を保持（頭部裏側へわずかに差し込む）
    torso_w = np.clip((yy_grid - float(neck_split_y - 8)) / 4.0, 0.0, 1.0)
    torso = topwear_bgra.copy()
    torso[:, :, 3] = np.clip(torso[:, :, 3].astype(np.float32) * torso_w, 0, 255).astype(np.uint8)
    torso[torso[:, :, 3] == 0] = 0

    # neck: 首くびれ中心の関節パッチ
    neck = topwear_bgra.copy()
    nw_half = max(48, best_width // 2 + 10)
    neck[:, : max(0, neck_cx - nw_half)] = 0
    neck[:, min(w, neck_cx + nw_half) :] = 0
    ny_top = max(0, neck_split_y - 16)
    ny_bot = min(h, neck_split_y + 20)
    neck[:ny_top, :] = 0
    neck[ny_bot:, :] = 0
    neck[neck[:, :, 3] == 0] = 0

    return {
        "neckSplitY": neck_split_y,
        "neckPivotX": int(neck_cx),
        "neckWidth": int(best_width),
        "head_raw": head_raw,
        "torso": torso,
        "neck": neck,
    }


def _fill_binary_holes(mask_u8: np.ndarray) -> np.ndarray:
    """2値マスク (0/255) 内部の閉じた穴を外周フラッドフィル反転で完全に埋める。"""
    h, w = mask_u8.shape[:2]
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask_u8
    flood = np.zeros((h + 4, w + 4), dtype=np.uint8)
    work = padded.copy()
    cv2.floodFill(work, flood, (0, 0), 128, 0, 0, 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY)
    filled = (flood[2:-2, 2:-2] == 0).astype(np.uint8) * 255
    return filled


def _detect_crt_screen_mask(head_raw_bgra: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """頭部内の暗いCRTガラス画面領域を特定し、発光表示穴を埋めた2値マスクと外接矩形を返す。"""
    h, w = head_raw_bgra.shape[:2]
    alpha = head_raw_bgra[:, :, 3] > 128
    hb = _layer_bbox(head_raw_bgra, thresh=20)
    if hb is None:
        return np.zeros((h, w), dtype=np.uint8), {"x": 360, "y": 400, "w": 300, "h": 200}

    hx, hy, hw, hh = hb["x"], hb["y"], hb["w"], hb["h"]
    hsv = cv2.cvtColor(head_raw_bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    dark = alpha & (hsv[:, :, 2] < 105)

    # 頭部の中心横帯（外縁黒輪郭や耳側面の黒部品と分ける）に絞って最大暗部連結成分を選ぶ
    cx1 = hx + int(round(hw * 0.14))
    cx2 = hx + int(round(hw * 0.86))
    cy1 = hy + int(round(hh * 0.25))
    cy2 = hy + int(round(hh * 0.94))
    roi_dark = np.zeros((h, w), dtype=np.uint8)
    roi_dark[cy1:cy2, cx1:cx2] = dark[cy1:cy2, cx1:cx2].astype(np.uint8) * 255

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats((roi_dark > 0).astype(np.uint8), connectivity=8)
    if num_l <= 1:
        # フォールバック矩形
        mask = np.zeros((h, w), dtype=np.uint8)
        fx1, fy1 = hx + int(round(hw * 0.22)), hy + int(round(hh * 0.40))
        fx2, fy2 = hx + int(round(hw * 0.78)), hy + int(round(hh * 0.86))
        mask[fy1:fy2, fx1:fx2] = 255
        return mask, {"x": fx1, "y": fy1, "w": fx2 - fx1, "h": fy2 - fy1}

    best_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    screen_raw = (labels == best_lbl).astype(np.uint8) * 255
    # 外接の細かな凹み・内部LEDホールを閉じて滑らかな画面マスクを作る
    closed = cv2.morphologyEx(screen_raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    filled = _fill_binary_holes(closed)
    ys, xs = np.where(filled > 0)
    sx, sy = int(xs.min()), int(ys.min())
    sw, sh = int(xs.max() - sx + 1), int(ys.max() - sy + 1)
    return filled, {"x": sx, "y": sy, "w": sw, "h": sh}


def _make_glass_clip_patch(
    head_noface_bgra: np.ndarray,
    ir_box: dict[str, int],
    *,
    pad_x: int = 12,
    pad_y: int = 8,
) -> tuple[np.ndarray, dict[str, int]]:
    """CRTのっぺらぼう画面から、視線追従・瞬きクリップ用の不可視ガラスパッチを切り出す。"""
    ch, cw = head_noface_bgra.shape[:2]
    x1 = max(0, ir_box["x"] - pad_x)
    y1 = max(0, ir_box["y"] - pad_y)
    x2 = min(cw, ir_box["x"] + ir_box["w"] + pad_x)
    y2 = min(ch, ir_box["y"] + ir_box["h"] + pad_y)
    pw = max(4, x2 - x1)
    ph = max(4, y2 - y1)

    patch = head_noface_bgra[y1:y2, x1:x2].copy()
    yy, xx = np.ogrid[:ph, :pw]
    cy, cx = (ph - 1) * 0.5, (pw - 1) * 0.5
    ry, rx = max(2.0, ph * 0.48), max(2.0, pw * 0.48)
    dist = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
    feather = np.clip((1.05 - dist) / 0.25, 0.0, 1.0).astype(np.float32)
    patch[:, :, 3] = np.clip(patch[:, :, 3].astype(np.float32) * feather, 0, 255).astype(np.uint8)
    patch[patch[:, :, 3] == 0] = 0
    return patch, {"x": int(x1), "y": int(y1), "w": int(pw), "h": int(ph)}


def _render_glowing_closed_eye_bar(
    ir_patch: np.ndarray,
    ir_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """元目LEDのシアン色に合わせて水平閉じ目バーLED (──) を生成する。"""
    alpha_mask = ir_patch[:, :, 3] > 140
    if np.any(alpha_mask):
        med_bgr = np.median(ir_patch[:, :, :3][alpha_mask], axis=0)
    else:
        med_bgr = np.array([248.0, 238.0, 110.0], dtype=np.float32)
    core_bgr = np.clip(med_bgr * 1.10, 0, 255).astype(np.uint8)

    bar_w = max(24, ir_box["w"] + 8)
    bar_h = max(20, int(round(ir_box["h"] * 0.42)))
    canvas = np.zeros((bar_h, bar_w, 4), dtype=np.uint8)

    cy = bar_h // 2
    x0, x1 = 4, bar_w - 5
    thickness = max(4, min(7, bar_h // 4))
    line_mask = np.zeros((bar_h, bar_w), dtype=np.uint8)
    cv2.line(line_mask, (x0, cy), (x1, cy), 255, thickness, cv2.LINE_AA)

    glow = cv2.GaussianBlur(line_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=2.4)
    core = line_mask.astype(np.float32) / 255.0
    alpha_f = np.clip(np.maximum(core, glow * 0.72), 0.0, 1.0)

    canvas[:, :, 0] = core_bgr[0]
    canvas[:, :, 1] = core_bgr[1]
    canvas[:, :, 2] = core_bgr[2]
    canvas[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    trimmed, local_box = _trim_bgra(canvas, pad=2)
    dst_x = ir_box["x"] + (ir_box["w"] - bar_w) // 2 + local_box["x"]
    dst_y = ir_box["y"] + int(round(ir_box["h"] * 0.54)) - bar_h // 2 + local_box["y"]
    return trimmed, {"x": int(dst_x), "y": int(dst_y), "w": int(local_box["w"]), "h": int(local_box["h"])}


def _extract_glowing_leds_against_noface(
    src_bgra: np.ndarray,
    head_noface_bgra: np.ndarray,
    screen_inner: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """CRT暗色背景との差分・彩度から発光LEDのみのBGRA層と2値成分マスクを抽出する。"""
    src_bgr = src_bgra[:, :, :3].astype(np.float32)
    nf_bgr = head_noface_bgra[:, :, :3].astype(np.float32)
    diff = np.linalg.norm(src_bgr - nf_bgr, axis=2)

    hsv = cv2.cvtColor(src_bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    # 画面内の暗い画素の中央値からの距離も併用し、生成画での微細な照明差に強くする
    dark_vals = src_bgr[screen_inner & (hsv[:, :, 2] < 95)]
    screen_dark_ref = np.median(dark_vals, axis=0) if len(dark_vals) > 20 else np.array([42.0, 34.0, 28.0], dtype=np.float32)
    diff_dark = np.linalg.norm(src_bgr - screen_dark_ref[None, None, :], axis=2)

    # 発光コア判定（連通成分分離用に十分明るいLED本体コアのみを拾い、グロー縁同士の連結を防ぐ）
    is_glow = screen_inner & (
        ((hsv[:, :, 2] > 168) & (diff_dark > 92.0))
        | ((hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 152) & (diff > 85.0))
    )
    bin_mask = is_glow.astype(np.uint8) * 255
    # 小さな反射ノイズ除去
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats((bin_mask > 0).astype(np.uint8), connectivity=8)
    clean_bin = np.zeros_like(bin_mask)
    for lbl in range(1, num_l):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= 16:
            clean_bin[labels == lbl] = 255

    # グロー縁を含めて滑らかなアルファを計算
    halo = cv2.dilate(clean_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    halo &= screen_inner
    score = np.maximum(diff, diff_dark * 0.90)
    alpha_f = np.zeros(src_bgr.shape[:2], dtype=np.float32)
    alpha_f[halo] = np.clip((score[halo] - 24.0) / 72.0, 0.0, 1.0)
    alpha_f[clean_bin > 0] = 1.0

    led_bgra = np.zeros((src_bgr.shape[0], src_bgr.shape[1], 4), dtype=np.uint8)
    led_bgra[:, :, :3] = src_bgra[:, :, :3]
    led_bgra[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    led_bgra[led_bgra[:, :, 3] == 0] = 0
    return led_bgra, clean_bin


def _classify_crt_face_components(
    led_bgra: np.ndarray,
    clean_bin: np.ndarray,
    screen_bbox: dict[str, int],
) -> dict[str, np.ndarray]:
    """CRT画面内の発光LED連結成分を 右目 / 左目 / 右眉 / 左眉 / 口 へ分類する。"""
    h, w = clean_bin.shape[:2]
    sx, sy, sw, sh = screen_bbox["x"], screen_bbox["y"], screen_bbox["w"], screen_bbox["h"]
    scx = sx + sw * 0.5

    num_l, labels, stats, centroids = cv2.connectedComponentsWithStats((clean_bin > 0).astype(np.uint8), connectivity=8)
    comps: list[dict[str, Any]] = []
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 18:
            continue
        bx, by, bw, bh = [int(stats[lbl, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        comps.append(
            {
                "lbl": lbl,
                "area": area,
                "box": (bx, by, bw, bh),
                "cx": cx,
                "cy": cy,
            }
        )

    mouth_mask = np.zeros((h, w), dtype=np.uint8)
    upper_r: list[dict[str, Any]] = []
    upper_l: list[dict[str, Any]] = []

    mouth_y_line = sy + sh * 0.56
    center_mouth_y = sy + sh * 0.48
    for c in comps:
        bx, by, bw, bh = c["box"]
        cx, cy = c["cx"], c["cy"]
        # 中央下部（または両目の間より下の小鼻・猫口帯）はすべて口系として統合
        is_mouth = (cy >= mouth_y_line) or (abs(cx - scx) < sw * 0.16 and cy >= center_mouth_y and bw < sw * 0.42)
        if is_mouth:
            mouth_mask[labels == c["lbl"]] = 255
        elif cx < scx:
            upper_r.append(c)
        else:
            upper_l.append(c)

    def _split_eye_and_brow(items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        eye_m = np.zeros((h, w), dtype=np.uint8)
        brow_m = np.zeros((h, w), dtype=np.uint8)
        if not items:
            return eye_m, brow_m
        # 最大面積成分を目本体とし、目中心より明確に上側に位置する成分を眉として分離する
        main = max(items, key=lambda it: it["area"])
        main_h = max(12.0, float(main["box"][3]))
        for it in items:
            if it is main:
                eye_m[labels == it["lbl"]] = 255
                continue
            if it["cy"] < main["cy"] - main_h * 0.28 and it["area"] < main["area"] * 0.92:
                brow_m[labels == it["lbl"]] = 255
            else:
                eye_m[labels == it["lbl"]] = 255
        return eye_m, brow_m

    eye_r_m, brow_r_m = _split_eye_and_brow(upper_r)
    eye_l_m, brow_l_m = _split_eye_and_brow(upper_l)

    # 2値マスク領域に対応するグロー領域を切り出すためボロノイ風に最近傍または膨張で割り当て
    def _extract_by_mask(seed_mask: np.ndarray) -> np.ndarray:
        if not np.any(seed_mask > 0):
            return np.zeros((h, w, 4), dtype=np.uint8)
        dil = cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        # 他カテゴリ種子に近いピクセルは除外して混入を防ぐ
        other = np.zeros((h, w), dtype=bool)
        for m_other in (eye_r_m, eye_l_m, brow_r_m, brow_l_m, mouth_mask):
            if m_other is not seed_mask:
                other |= m_other > 0
        other_dil = cv2.dilate(other.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        keep = dil & (~other_dil | (seed_mask > 0))
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[keep] = led_bgra[keep]
        return out

    return {
        "irides-r": _extract_by_mask(eye_r_m),
        "irides-l": _extract_by_mask(eye_l_m),
        "eyebrow-r": _extract_by_mask(brow_r_m),
        "eyebrow-l": _extract_by_mask(brow_l_m),
        "mouth": _extract_by_mask(mouth_mask),
    }


def extract_crt_screen_and_emissive_face(head_raw_bgra: np.ndarray) -> dict[str, Any]:
    """CRT頭部の暗色画面から のっぺらぼうベース (head_noface) と通常発光LED表情パーツ一式を抽出する。"""
    h, w = head_raw_bgra.shape[:2]
    screen_mask, screen_bbox = _detect_crt_screen_mask(head_raw_bgra)
    screen_inner = cv2.erode(screen_mask, np.ones((7, 7), np.uint8)) > 0

    hsv = cv2.cvtColor(head_raw_bgra[:, :, :3], cv2.COLOR_BGR2HSV)
    # 画面内の暗い色中央値を基準に発光LED領域を検出してテレメトリー補完する
    dark_px = head_raw_bgra[:, :, :3][screen_inner & (hsv[:, :, 2] < 95)]
    dark_med = np.median(dark_px, axis=0).astype(np.float32) if len(dark_px) > 20 else np.array([42.0, 34.0, 28.0], dtype=np.float32)
    diff_dark = np.linalg.norm(head_raw_bgra[:, :, :3].astype(np.float32) - dark_med[None, None, :], axis=2)

    emissive_seed = screen_inner & (
        ((hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 95))
        | ((hsv[:, :, 2] > 110) & (diff_dark > 50.0))
    )
    inpaint_mask = cv2.dilate(emissive_seed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    inpaint_mask[~screen_inner] = 0

    inpainted_bgr = cv2.inpaint(head_raw_bgra[:, :, :3], inpaint_mask, 11, cv2.INPAINT_TELEA)
    soft_bgr = cv2.GaussianBlur(inpainted_bgr, (0, 0), sigmaX=1.6)
    blend_w = cv2.GaussianBlur((inpaint_mask > 0).astype(np.float32), (0, 0), sigmaX=1.8)[:, :, None]
    clean_rgb = np.clip(
        inpainted_bgr.astype(np.float32) * (1.0 - blend_w * 0.45) + soft_bgr.astype(np.float32) * (blend_w * 0.45),
        0,
        255,
    ).astype(np.uint8)

    head_noface = head_raw_bgra.copy()
    head_noface[:, :, :3] = clean_rgb

    led_bgra, clean_bin = _extract_glowing_leds_against_noface(head_raw_bgra, head_noface, screen_inner)
    classified = _classify_crt_face_components(led_bgra, clean_bin, screen_bbox)

    ir_r_trim, ir_r_box = _trim_bgra(classified["irides-r"], pad=2)
    ir_l_trim, ir_l_box = _trim_bgra(classified["irides-l"], pad=2)
    ew_r_patch, ew_r_box = _make_glass_clip_patch(head_noface, ir_r_box)
    ew_l_patch, ew_l_box = _make_glass_clip_patch(head_noface, ir_l_box)
    mc_trim, mc_box = _trim_bgra(classified["mouth"], pad=2)
    ec_r_trim, ec_r_box = _render_glowing_closed_eye_bar(ir_r_trim, ir_r_box)
    ec_l_trim, ec_l_box = _render_glowing_closed_eye_bar(ir_l_trim, ir_l_box)

    empty = np.zeros((4, 4, 4), dtype=np.uint8)
    empty_box = {"x": 0, "y": 0, "w": 4, "h": 4}

    return {
        "screenMask": screen_mask,
        "screenBbox": screen_bbox,
        "head_noface": head_noface,
        "front_hair": np.zeros((h, w, 4), dtype=np.uint8),
        "nose": empty,
        "noseBox": empty_box,
        "mouth_closed": mc_trim,
        "mouthClosedBox": mc_box,
        "eyes_closed_r": ec_r_trim,
        "eyesClosedRBox": ec_r_box,
        "eyes_closed_l": ec_l_trim,
        "eyesClosedLBox": ec_l_box,
        "neutralParts": {
            "irides-r": (ir_r_trim, ir_r_box),
            "irides-l": (ir_l_trim, ir_l_box),
            "eyewhite-r": (ew_r_patch, ew_r_box),
            "eyewhite-l": (ew_l_patch, ew_l_box),
            "eyelash-r": (empty, empty_box),
            "eyelash-l": (empty, empty_box),
            "eyebrow-r": _trim_bgra(classified["eyebrow-r"], pad=2),
            "eyebrow-l": _trim_bgra(classified["eyebrow-l"], pad=2),
            "mouth_open": (mc_trim, mc_box),
        },
    }


def _align_raw_head_excluding_screen(
    raw_expr_bgr: np.ndarray,
    orig_head_ref_bgr: np.ndarray,
    head_mask_roi: np.ndarray,
    face_crop_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, float]]:
    """CRT画面を除外したベゼル・耳のみを使い、表情生成画像を 1024x1280 空間へ整列する。"""
    rh, rw = orig_head_ref_bgr.shape[:2]
    src_resized = cv2.resize(raw_expr_bgr, (rw, rh), interpolation=cv2.INTER_AREA if raw_expr_bgr.shape[0] > rh else cv2.INTER_CUBIC)
    raw_gray = cv2.cvtColor(src_resized, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(orig_head_ref_bgr, cv2.COLOR_BGR2GRAY)

    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    kp1, des1 = detector.detectAndCompute(raw_gray, None)
    kp2, des2 = detector.detectAndCompute(ref_gray, head_mask_roi)
    inlier_count = 0
    ecc_val = 0.0

    m_raw_to_ref = np.eye(2, 3, dtype=np.float64)
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type)
        knn = matcher.knnMatch(des1, des2, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.74 * p[1].distance]
        if len(good) >= 6:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            est, inl = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000)
            if est is not None:
                m_raw_to_ref = est
                inlier_count = int(inl.sum()) if inl is not None else 0

    init_ref = cv2.warpAffine(src_resized, m_raw_to_ref, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    try:
        warp_delta = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
        cc, inv_delta = cv2.findTransformECC(
            ref_gray.astype(np.float32) / 255.0,
            cv2.cvtColor(init_ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0,
            warp_delta,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=head_mask_roi,
            gaussFiltSize=5,
        )
        m_delta = cv2.invertAffineTransform(inv_delta.astype(np.float64))
        m_raw_to_ref = (np.vstack([m_delta, [0.0, 0.0, 1.0]]) @ np.vstack([m_raw_to_ref, [0.0, 0.0, 1.0]]))[:2, :]
        ecc_val = float(cc)
    except cv2.error:
        pass

    scale_to_crop = float(face_crop_box["width"]) / float(rw)
    t_roi_to_canvas = np.array(
        [
            [scale_to_crop, 0.0, float(face_crop_box["x"])],
            [0.0, scale_to_crop, float(face_crop_box["y"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    m_to_canvas = (t_roi_to_canvas @ np.vstack([m_raw_to_ref, [0.0, 0.0, 1.0]]))[:2, :]
    warped_canvas = cv2.warpAffine(
        src_resized,
        m_to_canvas,
        (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return warped_canvas, {"ecc": round(ecc_val, 4), "inliers": inlier_count}


def extract_crt_expression_parts(
    raw_expr_path: Path,
    orig_head_ref_bgr: np.ndarray,
    head_raw_bgra: np.ndarray,
    head_noface_bgra: np.ndarray,
    screen_mask: np.ndarray,
    screen_bbox: dict[str, int],
    face_crop_box: dict[str, int],
    fallback_eye_r_box: dict[str, int],
    fallback_eye_l_box: dict[str, int],
) -> tuple[dict[str, tuple[np.ndarray, dict[str, int]]], dict[str, Any], np.ndarray]:
    """生成されたCRT表情画像を整列し、発光LEDから目・眉・口パーツを抽出する。"""
    raw = cv2.imdecode(np.frombuffer(raw_expr_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"表情画像を読み込めません: {raw_expr_path}")
    if raw.ndim == 2:
        raw_bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        a = raw[:, :, 3:4].astype(np.float32) / 255.0
        raw_bgr = np.clip(raw[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
    else:
        raw_bgr = raw[:, :, :3]

    # SIFT/ECC用静止マスク（頭部の外周シルエット内側かつ CRT画面外）
    cx, cy, cw, ch = face_crop_box["x"], face_crop_box["y"], face_crop_box["width"], face_crop_box["height"]
    rh, rw = orig_head_ref_bgr.shape[:2]
    head_bezel = ((head_raw_bgra[:, :, 3] > 180) & (screen_mask == 0)).astype(np.uint8) * 255
    head_bezel = cv2.erode(head_bezel, np.ones((3, 3), np.uint8))
    crop_bezel = head_bezel[cy : cy + ch, cx : cx + cw]
    roi_mask = cv2.resize(crop_bezel, (rw, rh), interpolation=cv2.INTER_NEAREST)

    warped_bgr, align_meta = _align_raw_head_excluding_screen(raw_bgr, orig_head_ref_bgr, roi_mask, face_crop_box)
    warped_bgra = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    warped_bgra[:, :, :3] = warped_bgr
    warped_bgra[:, :, 3] = 255

    screen_inner = cv2.erode(screen_mask, np.ones((7, 7), np.uint8)) > 0
    led_bgra, clean_bin = _extract_glowing_leds_against_noface(warped_bgra, head_noface_bgra, screen_inner)
    classified = _classify_crt_face_components(led_bgra, clean_bin, screen_bbox)

    ir_r_trim, ir_r_box = _trim_bgra(classified["irides-r"], pad=2)
    ir_l_trim, ir_l_box = _trim_bgra(classified["irides-l"], pad=2)
    if ir_r_box["w"] <= 4:
        ir_r_box = dict(fallback_eye_r_box)
    if ir_l_box["w"] <= 4:
        ir_l_box = dict(fallback_eye_l_box)

    ew_r_patch, ew_r_box = _make_glass_clip_patch(head_noface_bgra, ir_r_box)
    ew_l_patch, ew_l_box = _make_glass_clip_patch(head_noface_bgra, ir_l_box)
    eb_r_trim, eb_r_box = _trim_bgra(classified["eyebrow-r"], pad=2)
    eb_l_trim, eb_l_box = _trim_bgra(classified["eyebrow-l"], pad=2)
    mo_trim, mo_box = _trim_bgra(classified["mouth"], pad=2)

    empty = np.zeros((4, 4, 4), dtype=np.uint8)
    empty_box = {"x": 0, "y": 0, "w": 4, "h": 4}

    parts = {
        "irides-r": (ir_r_trim, ir_r_box),
        "irides-l": (ir_l_trim, ir_l_box),
        "eyewhite-r": (ew_r_patch, ew_r_box),
        "eyewhite-l": (ew_l_patch, ew_l_box),
        "eyelash-r": (empty, empty_box),
        "eyelash-l": (empty, empty_box),
        "eyebrow-r": (eb_r_trim, eb_r_box),
        "eyebrow-l": (eb_l_trim, eb_l_box),
        "mouth_open": (mo_trim, mo_box),
    }
    return parts, align_meta, warped_bgr


def infer_nonhuman_rig_geometry(
    full_layers: dict[str, np.ndarray],
    split_info: dict[str, Any],
    crt_info: dict[str, Any],
) -> dict[str, Any]:
    """CRTロボットなど非人間キャラクター向けの関節ピボット・腕ボーン・顔矩形を推定する。"""
    sb = crt_info["screenBbox"]
    head_raw = split_info["head_raw"]
    hb = _layer_bbox(head_raw, thresh=20) or {"x": 295, "y": 186, "w": 456, "h": 502}
    torso_b = _layer_bbox(split_info["torso"], thresh=20) or {"x": 360, "y": 680, "w": 320, "h": 320}
    neck_split_y = int(split_info["neckSplitY"])
    neck_x = int(split_info["neckPivotX"])

    face_rect = {
        "x": int(sb["x"] + 28),
        "y": int(sb["y"] + 26),
        "width": int(max(80, sb["w"] - 56)),
        "height": int(max(60, sb["h"] - 42)),
    }
    fcx = sb["x"] + sb["w"] // 2
    fcy = hb["y"] + hb["h"] // 2

    side_c = max(320, int(round(max(hb["w"], hb["h"]) * 0.62)))
    half_c = side_c // 2
    face_card_crop = {
        "x1": max(0, min(CANVAS_W - side_c, fcx - half_c)),
        "y1": max(0, min(CANVAS_H - side_c, fcy - half_c)),
        "x2": max(side_c, min(CANVAS_W, fcx + half_c)),
        "y2": max(side_c, min(CANVAS_H, fcy + half_c)),
    }

    arm_r_layer = full_layers.get("handwear-r", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    arm_l_layer = full_layers.get("handwear-l", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    arm_r_bone = _estimate_arm_bone_from_layer(arm_r_layer, is_right_arm=True)
    arm_l_bone = _estimate_arm_bone_from_layer(arm_l_layer, is_right_arm=False)

    legwear_arr = full_layers.get("legwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    footwear_arr = full_layers.get("footwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    legs_mask = (legwear_arr[:, :, 3] > 20) | (footwear_arr[:, :, 3] > 20)
    ys_leg, xs_leg = np.where(legs_mask)
    if len(xs_leg) > 0:
        leg_top = int(ys_leg.min())
        col_sum = legs_mask[leg_top:, :].sum(axis=0)
        mid_leg = (int(xs_leg.min()) + int(xs_leg.max())) // 2
        band_start = max(1, mid_leg - 56)
        band_end = min(CANVAS_W - 1, mid_leg + 57)
        col_band = col_sum[band_start:band_end]
        min_cols = np.where(col_band == col_band.min())[0]
        leg_split_x = int(band_start + int(round(float(np.median(min_cols)))))
        r_xs = xs_leg[xs_leg < leg_split_x]
        l_xs = xs_leg[xs_leg >= leg_split_x]
        leg_r_px = int(round(float(np.median(r_xs)))) if len(r_xs) > 0 else leg_split_x - 75
        leg_l_px = int(round(float(np.median(l_xs)))) if len(l_xs) > 0 else leg_split_x + 75
        leg_py = leg_top + 22
    else:
        leg_split_x = neck_x
        leg_r_px, leg_l_px, leg_py = neck_x - 80, neck_x + 80, 950

    arm_r_sx, arm_r_sy = float(arm_r_bone["shoulder"]["x"]), float(arm_r_bone["shoulder"]["y"])
    arm_l_sx, arm_l_sy = float(arm_l_bone["shoulder"]["x"]), float(arm_l_bone["shoulder"]["y"])
    hip_x = torso_b["x"] + torso_b["w"] // 2
    hip_y = torso_b["y"] + int(round(torso_b["h"] * 0.72))

    pivots = {
        "hip": {"x": int(hip_x), "y": int(hip_y)},
        "neckPivot": {"x": int(neck_x), "y": int(neck_split_y)},
        "neck": {"x": int(neck_x), "y": int(neck_split_y + 4)},
        "backHair": {"x": int(fcx), "y": int(hb["y"] + 40)},
        "wingR": {"x": int(round(arm_r_sx - 4.0)), "y": int(round(arm_r_sy + 40.0))},
        "wingL": {"x": int(round(arm_l_sx + 4.0)), "y": int(round(arm_l_sy + 40.0))},
        "armR": {"x": int(round(arm_r_sx)), "y": int(round(arm_r_sy))},
        "armL": {"x": int(round(arm_l_sx)), "y": int(round(arm_l_sy))},
        "skirt": {"x": int(hip_x), "y": int(hip_y)},
        "legR": {"x": int(leg_r_px), "y": int(leg_py)},
        "legL": {"x": int(leg_l_px), "y": int(leg_py)},
    }
    mc_b = crt_info["mouthClosedBox"]
    return {
        "isNonhuman": True,
        "hasWings": False,
        "faceRect": face_rect,
        "neckPivot": {"x": int(neck_x), "y": int(neck_split_y)},
        "neckSplitY": int(neck_split_y),
        "mouthRoi": {
            "x1": max(0, mc_b["x"] - 10),
            "y1": max(0, mc_b["y"] - 10),
            "x2": min(CANVAS_W, mc_b["x"] + mc_b["w"] + 10),
            "y2": min(CANVAS_H, mc_b["y"] + mc_b["h"] + 10),
        },
        "faceCardCrop": face_card_crop,
        "legSplitX": int(leg_split_x),
        "topwearSplit": None,
        "pivots": pivots,
        "armBones": {"arm_r": arm_r_bone, "arm_l": arm_l_bone},
        "headNofaceProtectRect": [hb["x"], hb["y"], hb["x"] + hb["w"], neck_split_y + 4],
        "protectAboveFaceY": int(neck_split_y + 4),
    }


def save_crt_presets_bundle(
    demo_dir: Path,
    fullbody_seethrough_json: Path,
    expr_raw_paths: dict[str, Path],
    face_crop_box: dict[str, int],
    orig_head_ref_bgr: np.ndarray,
) -> Path:
    """全身 See-Through 結果＋生成済み5表情画像から CRT 発光パーツ一式と presets_index.json を構築する。"""
    from .comfyui_client import load_seethrough_layers_json
    from .layer_providers import _render_psd_layer_to_target

    pw, ph, layers = load_seethrough_layers_json(fullbody_seethrough_json)
    lmap: dict[str, np.ndarray] = {}
    for ly in layers:
        arr = _render_psd_layer_to_target(ly, pw, ph, CANVAS_W, CANVAS_H)
        arr[arr[:, :, 3] == 0] = 0
        lmap[ly.name] = arr

    split_info = split_monolithic_topwear_head_neck_torso(lmap["topwear"])
    crt_info = extract_crt_screen_and_emissive_face(split_info["head_raw"])
    geom = infer_nonhuman_rig_geometry(lmap, split_info, crt_info)

    presets_dir = demo_dir / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    head_nf_p = presets_dir / "head_noface.png"
    front_hair_p = presets_dir / "front_hair.png"
    nose_p = presets_dir / "nose.png"
    mc_p = presets_dir / "mouth_closed.png"
    ec_r_p = presets_dir / "eyes_closed_r.png"
    ec_l_p = presets_dir / "eyes_closed_l.png"

    save_png_atomic(head_nf_p, crt_info["head_noface"])
    save_png_atomic(front_hair_p, crt_info["front_hair"])
    save_png_atomic(nose_p, crt_info["nose"])
    save_png_atomic(mc_p, crt_info["mouth_closed"])
    save_png_atomic(ec_r_p, crt_info["eyes_closed_r"])
    save_png_atomic(ec_l_p, crt_info["eyes_closed_l"])

    presets_index: dict[str, Any] = {
        "mode": "crt_emissive",
        "isNonhuman": True,
        "geometry": geom,
        "commonFiles": {
            "head_noface": str(head_nf_p),
            "front_hair": str(front_hair_p),
            "nose": {"path": str(nose_p), "box": crt_info["noseBox"]},
            "mouth_closed": {"path": str(mc_p), "box": crt_info["mouthClosedBox"]},
            "eyes_closed_r": {"path": str(ec_r_p), "box": crt_info["eyesClosedRBox"]},
            "eyes_closed_l": {"path": str(ec_l_p), "box": crt_info["eyesClosedLBox"]},
        },
        "presets": {},
    }

    def _save_preset_entry(name: str, parts_dict: dict[str, tuple[np.ndarray, dict[str, int]]], align_meta: dict[str, Any]) -> None:
        out_p = presets_dir / name / "extracted"
        out_p.mkdir(parents=True, exist_ok=True)
        files_meta: dict[str, Any] = {}
        for k, (arr, bx) in parts_dict.items():
            fp = out_p / f"{k}.png"
            save_png_atomic(fp, arr)
            files_meta[k] = {"path": str(fp), "box": bx}
        presets_index["presets"][name] = {
            "mode": "crt_emissive",
            "alignMetrics": align_meta,
            "parts": files_meta,
        }

    # neutral: 画像生成があればそこから開口を取り、なければ原画抽出口を使用
    fb_er = crt_info["neutralParts"]["irides-r"][1]
    fb_el = crt_info["neutralParts"]["irides-l"][1]

    cards: list[np.ndarray] = []
    # 原画 noface カード
    fc = geom["faceCardCrop"]
    nf_crop = crt_info["head_noface"][fc["y1"] : fc["y2"], fc["x1"] : fc["x2"]]
    card_sz = 240
    nf_vis = cv2.resize(nf_crop, (card_sz, card_sz), interpolation=cv2.INTER_AREA)
    nf_a = nf_vis[:, :, 3:4].astype(np.float32) / 255.0
    chk = np.full((card_sz, card_sz, 3), 240, dtype=np.uint8)
    nf_card = np.clip(nf_vis[:, :, :3].astype(np.float32) * nf_a + chk.astype(np.float32) * (1.0 - nf_a), 0, 255).astype(np.uint8)
    cv2.putText(nf_card, "CRT NOFACE", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 30, 30), 2, cv2.LINE_AA)
    cards.append(nf_card)

    for ename in ("neutral", "happy", "angry", "troubled", "surprised"):
        raw_p = expr_raw_paths.get(ename)
        if raw_p is not None and raw_p.is_file():
            parts_d, align_m, _ = extract_crt_expression_parts(
                raw_p,
                orig_head_ref_bgr,
                split_info["head_raw"],
                crt_info["head_noface"],
                crt_info["screenMask"],
                crt_info["screenBbox"],
                face_crop_box,
                fb_er,
                fb_el,
            )
            # neutral は目の基準のみ原画と完全一致させ、口は開眼+開口生成物を使用
            if ename == "neutral":
                merged = dict(crt_info["neutralParts"])
                if parts_d["mouth_open"][1]["w"] > 4:
                    merged["mouth_open"] = parts_d["mouth_open"]
                parts_d = merged
        elif ename == "neutral":
            parts_d = crt_info["neutralParts"]
            align_m = {"ecc": 1.0, "inliers": 0}
        else:
            continue

        _save_preset_entry(ename, parts_d, align_m)

        # 再合成プレビューカード生成
        comp = crt_info["head_noface"].copy()
        for pk in ("irides-r", "irides-l", "eyebrow-r", "eyebrow-l", "mouth_open"):
            arr, bx = parts_d[pk]
            if bx["w"] > 4:
                empty_full = np.zeros_like(comp)
                h_p, w_p = arr.shape[:2]
                empty_full[bx["y"] : bx["y"] + h_p, bx["x"] : bx["x"] + w_p] = arr
                _alpha_over(comp, empty_full, 1.0)
        c_roi = cv2.resize(comp[fc["y1"] : fc["y2"], fc["x1"] : fc["x2"]], (card_sz, card_sz), interpolation=cv2.INTER_AREA)
        ca = c_roi[:, :, 3:4].astype(np.float32) / 255.0
        vis = np.clip(c_roi[:, :, :3].astype(np.float32) * ca + chk.astype(np.float32) * (1.0 - ca), 0, 255).astype(np.uint8)
        cv2.putText(vis, f"{ename.upper()} ecc={align_m.get('ecc', 0):.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 30, 30), 2, cv2.LINE_AA)
        cards.append(vis)

    out_idx = presets_dir / "presets_index.json"
    out_idx.write_text(json.dumps(presets_index, ensure_ascii=False, indent=4), encoding="utf-8")

    if cards:
        gap = np.full((card_sz, 8, 3), 255, dtype=np.uint8)
        row_items: list[np.ndarray] = []
        for idx, c in enumerate(cards):
            if idx > 0:
                row_items.append(gap)
            row_items.append(c)
        cv2.imwrite(str(demo_dir / "crt_presets_check.png"), np.hstack(row_items))
    return out_idx
