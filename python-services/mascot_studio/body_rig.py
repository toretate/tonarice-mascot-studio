"""全身 See-Through レイヤーからの体パーツ分離・関節ピボット・階層レンダリングモジュール。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .arm_mesh_rig import ARM_BONE_DEFS, render_bent_arm_to_canvas
from .comfyui_client import load_seethrough_layers_json
from .image_io import save_png_atomic
from .layer_providers import _render_psd_layer_to_target

CANVAS_W = 1024
CANVAS_H = 1280

# 各関節・部位のピボット座標（1024x1280 キャンバス座標系）
BODY_PIVOTS: dict[str, dict[str, int]] = {
    "hip": {"x": 524, "y": 565},
    "neckPivot": {"x": 523, "y": 364},
    "neck": {"x": 524, "y": 382},
    "backHair": {"x": 524, "y": 240},
    "wingR": {"x": 450, "y": 468},
    "wingL": {"x": 608, "y": 468},
    "armR": {"x": 454, "y": 412},
    "armL": {"x": 598, "y": 412},
    "skirt": {"x": 524, "y": 556},
    "legR": {"x": 468, "y": 675},
    "legL": {"x": 576, "y": 675},
}


def _trim_bgra(bgra: np.ndarray, pad: int = 2) -> tuple[np.ndarray, dict[str, int]]:
    """非透明画素の外接矩形へトリムし、(trimmed_bgra, box) を返す（alpha<=6 は完全透明・RGB=0）。"""
    work = bgra.copy()
    work[work[:, :, 3] <= 6] = 0
    h, w = work.shape[:2]
    ys, xs = np.where(work[:, :, 3] > 6)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((4, 4, 4), dtype=np.uint8), {"x": 0, "y": 0, "w": 4, "h": 4}
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    return work[y1:y2, x1:x2].copy(), {"x": x1, "y": y1, "w": int(x2 - x1), "h": int(y2 - y1)}


def _alpha_over(canvas: np.ndarray, src: np.ndarray, opacity: float = 1.0) -> None:
    """同サイズ BGRA canvas 上に src を Porter-Duff over でインプレース合成する。"""
    sa = (src[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    active = sa[:, :, 0] > 1e-4
    if not np.any(active):
        return
    sa_act = sa[active]
    da_act = canvas[:, :, 3:4].astype(np.float32)[active] / 255.0
    oa = sa_act + da_act * (1.0 - sa_act)
    safe = np.maximum(oa, 1e-6)
    orgb = (
        src[:, :, :3].astype(np.float32)[active] * sa_act
        + canvas[:, :, :3].astype(np.float32)[active] * da_act * (1.0 - sa_act)
    ) / safe
    c_rgb = canvas[:, :, :3].copy()
    c_a = canvas[:, :, 3].copy()
    c_rgb[active] = np.clip(orgb, 0, 255).astype(np.uint8)
    c_a[active] = np.clip(oa[:, 0] * 255.0, 0, 255).astype(np.uint8)
    canvas[:, :, :3] = c_rgb
    canvas[:, :, 3] = c_a


def _layer_bbox(bgra: np.ndarray, thresh: int = 20) -> dict[str, int] | None:
    """非透明画素の外接矩形 (x, y, w, h) を返す（空なら None）。"""
    ys, xs = np.where(bgra[:, :, 3] > thresh)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return {"x": x1, "y": y1, "w": x2 - x1 + 1, "h": y2 - y1 + 1}


def _estimate_arm_bone_from_layer(arm_bgra: np.ndarray, is_right_arm: bool) -> dict[str, Any]:
    """腕シルエットから shoulder / elbow / wrist と bendRadius を自動推定する。"""
    ha = arm_bgra[:, :, 3] > 20
    ys, xs_all = np.where(ha)
    if len(ys) == 0:
        return dict(ARM_BONE_DEFS["arm_r" if is_right_arm else "arm_l"])
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs_all.min()), int(xs_all.max())
    span_y = max(20, y1 - y0 + 1)
    span_x = max(20, x1 - x0 + 1)

    def _row_stats(frac: float) -> tuple[float, float, float, float]:
        ry = int(round(y0 + span_y * frac))
        for dy in (0, -2, 2, -4, 4, -8, 8):
            py = max(0, min(ha.shape[0] - 1, ry + dy))
            xs = np.where(ha[py])[0]
            if len(xs) > 0:
                return float(xs.min()), float(xs.max()), float(xs.mean()), float(py)
        return 512.0, 512.0, 512.0, float(ry)

    # 横に大きく曲がったポーズ腕（ロボットの前曲げ腕等）は距離＋屈曲点ベースで肩・肘・手首を推定
    if span_x >= span_y * 0.75:
        top_ys = y0 + max(8, int(round(span_y * 0.22)))
        top_mask = ha & (np.arange(ha.shape[0])[:, None] <= top_ys)
        ty, tx = np.where(top_mask)
        if len(tx) > 0:
            shoulder_x = (0.30 * float(tx.mean()) + 0.70 * float(tx.max())) if is_right_arm else (0.30 * float(tx.mean()) + 0.70 * float(tx.min()))
            s_y = float(np.median(ty))
        else:
            _, _, s_cx, s_y = _row_stats(0.10)
            shoulder_x = s_cx

        dists = np.hypot(xs_all.astype(np.float32) - shoulder_x, ys.astype(np.float32) - s_y)
        max_d = max(24.0, float(dists.max()))
        far_mask = dists >= max_d * 0.72
        w_cx = float(np.median(xs_all[far_mask])) if np.any(far_mask) else float(x0 if is_right_arm else x1)
        w_y = float(np.median(ys[far_mask])) if np.any(far_mask) else float(y0 + span_y * 0.50)

        bend_mask = (dists >= max_d * 0.38) & (dists <= max_d * 0.76) & (ys >= y0 + int(round(span_y * 0.45)))
        if not np.any(bend_mask):
            bend_mask = (dists >= max_d * 0.38) & (dists <= max_d * 0.76)
        e_cx = float(np.median(xs_all[bend_mask])) if np.any(bend_mask) else 0.5 * (shoulder_x + w_cx)
        e_y = float(np.median(ys[bend_mask])) if np.any(bend_mask) else float(y0 + span_y * 0.65)
        bend_radius = max(46.0, min(72.0, min(span_x, span_y) * 0.24))
        return {
            "shoulder": {"x": round(shoulder_x, 1), "y": round(s_y, 1)},
            "elbow": {"x": round(e_cx, 1), "y": round(e_y, 1)},
            "wrist": {"x": round(w_cx, 1), "y": round(w_y, 1)},
            "bendRadius": round(bend_radius, 1),
            "cols": 4,
            "rows": 18,
        }

    s_min, s_max, s_cx, s_y = _row_stats(0.08)
    e_min, e_max, e_cx, e_y = _row_stats(0.45)
    _, _, w_cx, w_y = _row_stats(0.80)

    # 肩ピボットは体中心側へ少し寄せて胴体接続部と揃える
    shoulder_x = (0.65 * s_cx + 0.35 * s_max) if is_right_arm else (0.65 * s_cx + 0.35 * s_min)
    elbow_w = max(20.0, e_max - e_min + 1.0)
    bend_radius = max(44.0, min(68.0, elbow_w * 0.72))
    return {
        "shoulder": {"x": round(shoulder_x, 1), "y": round(s_y, 1)},
        "elbow": {"x": round(e_cx, 1), "y": round(e_y, 1)},
        "wrist": {"x": round(w_cx, 1), "y": round(w_y, 1)},
        "bendRadius": round(bend_radius, 1),
        "cols": 4,
        "rows": 18,
    }


def infer_rig_geometry_from_seethrough(full_layers: dict[str, np.ndarray]) -> dict[str, Any]:
    """全身 See-Through レイヤー群から顔枠・首・羽根境界・脚分割・関節ピボット・腕ボーンを自動推定する。"""
    from .nonhuman_rig import (
        extract_crt_screen_and_emissive_face,
        has_humanoid_face_layers,
        infer_nonhuman_rig_geometry,
        split_monolithic_topwear_head_neck_torso,
    )

    if not has_humanoid_face_layers(full_layers) and "topwear" in full_layers:
        split_info = split_monolithic_topwear_head_neck_torso(full_layers["topwear"])
        crt_info = extract_crt_screen_and_emissive_face(split_info["head_raw"])
        return infer_nonhuman_rig_geometry(full_layers, split_info, crt_info)
    el_r = _layer_bbox(full_layers.get("eyelash-r", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    el_l = _layer_bbox(full_layers.get("eyelash-l", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    ew_r = _layer_bbox(full_layers.get("eyewhite-r", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    ew_l = _layer_bbox(full_layers.get("eyewhite-l", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    mouth_b = _layer_bbox(full_layers.get("mouth", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    eb_r = _layer_bbox(full_layers.get("eyebrow-r", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    eb_l = _layer_bbox(full_layers.get("eyebrow-l", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    face_b = _layer_bbox(full_layers.get("face", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    neck_b = _layer_bbox(full_layers.get("neck", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    bh_b = _layer_bbox(full_layers.get("back hair", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    skirt_b = _layer_bbox(full_layers.get("bottomwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))
    tw_b = _layer_bbox(full_layers.get("topwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)))

    eye_boxes = [b for b in (el_r, el_l, ew_r, ew_l) if b is not None]
    if eye_boxes and mouth_b is not None:
        fx1 = max(0, min(b["x"] for b in eye_boxes) - 12)
        fx2 = min(CANVAS_W, max(b["x"] + b["w"] for b in eye_boxes) + 12)
        fy1 = max(0, min(b["y"] for b in eye_boxes) - 2)
        fy2 = min(CANVAS_H, mouth_b["y"] + mouth_b["h"] + 24)
        face_rect = {"x": int(fx1), "y": int(fy1), "width": int(fx2 - fx1), "height": int(fy2 - fy1)}
    elif face_b is not None:
        face_rect = {
            "x": int(face_b["x"]),
            "y": int(face_b["y"] + face_b["h"] * 0.40),
            "width": int(face_b["w"]),
            "height": int(face_b["h"] * 0.56),
        }
    else:
        face_rect = {"x": 438, "y": 260, "width": 179, "height": 98}

    fcx = face_rect["x"] + face_rect["width"] // 2
    neck_x = (neck_b["x"] + neck_b["w"] // 2) if neck_b is not None else fcx
    if neck_b is not None:
        neck_split_y = max(face_rect["y"] + face_rect["height"] + 2, neck_b["y"] + int(round(neck_b["h"] * 0.58)))
        neck_y = neck_b["y"] + int(round(neck_b["h"] * 0.80))
    else:
        neck_split_y = face_rect["y"] + face_rect["height"] + 6
        neck_y = neck_split_y + 18

    if mouth_b is not None:
        mouth_roi = {
            "x1": max(0, mouth_b["x"] - 10),
            "y1": max(0, mouth_b["y"] - 8),
            "x2": min(CANVAS_W, mouth_b["x"] + mouth_b["w"] + 10),
            "y2": min(CANVAS_H, mouth_b["y"] + mouth_b["h"] + 12),
        }
    else:
        mouth_roi = {"x1": fcx - 24, "y1": face_rect["y"] + int(face_rect["height"] * 0.55), "x2": fcx + 24, "y2": neck_split_y - 4}

    face_card_cy = face_rect["y"] + face_rect["height"] // 2 - 4
    face_card_crop = {
        "x1": max(0, min(CANVAS_W - 300, fcx - 150)),
        "y1": max(0, min(CANVAS_H - 300, face_card_cy - 150)),
        "x2": max(300, min(CANVAS_W, fcx + 150)),
        "y2": max(300, min(CANVAS_H, face_card_cy + 150)),
    }

    # 両腕ボーン推定
    arm_r_layer = full_layers.get("handwear-r", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    arm_l_layer = full_layers.get("handwear-l", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    arm_r_bone = _estimate_arm_bone_from_layer(arm_r_layer, is_right_arm=True)
    arm_l_bone = _estimate_arm_bone_from_layer(arm_l_layer, is_right_arm=False)
    arm_bones = {"arm_r": arm_r_bone, "arm_l": arm_l_bone}

    # 脚隙間の最小アルファ列から分割 X と左右脚接地ピボットを推定
    legwear_arr = full_layers.get("legwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    footwear_arr = full_layers.get("footwear", np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8))
    legs_mask = (legwear_arr[:, :, 3] > 20) | (footwear_arr[:, :, 3] > 20)
    ys_leg, xs_leg = np.where(legs_mask)
    if len(xs_leg) > 0:
        leg_top = int(ys_leg.min())
        col_sum = legs_mask[leg_top:, :].sum(axis=0)
        mid_leg = (int(xs_leg.min()) + int(xs_leg.max())) // 2
        band_start = max(1, mid_leg - 36)
        band_end = min(CANVAS_W - 1, mid_leg + 37)
        leg_split_x = int(band_start + np.argmin(col_sum[band_start:band_end]))
        r_xs = xs_leg[xs_leg < leg_split_x]
        l_xs = xs_leg[xs_leg >= leg_split_x]
        leg_r_px = int(round(float(np.median(r_xs)))) if len(r_xs) > 0 else leg_split_x - 54
        leg_l_px = int(round(float(np.median(l_xs)))) if len(l_xs) > 0 else leg_split_x + 54
        leg_py = leg_top + 18
    else:
        leg_split_x = fcx
        leg_r_px, leg_l_px, leg_py = fcx - 56, fcx + 52, 675

    # 胴体・羽根境界の自動算出（腕肩位置とエプロン裾を考慮）
    arm_r_sx = float(arm_r_bone["shoulder"]["x"])
    arm_l_sx = float(arm_l_bone["shoulder"]["x"])
    arm_r_sy = float(arm_r_bone["shoulder"]["y"])
    arm_l_sy = float(arm_l_bone["shoulder"]["y"])
    arm_r_ey = float(arm_r_bone["elbow"]["y"])
    collar_y = min(arm_r_sy, arm_l_sy) + 14.0
    apron_y = float(skirt_b["y"]) if skirt_b is not None else (collar_y + 100.0)
    wing_bot_y = max(apron_y + 72.0, arm_r_ey + 95.0)
    apron_half_w = max(132.0, (arm_l_sx - arm_r_sx) * 0.94)
    body_cx = 0.5 * (arm_r_sx + arm_l_sx)

    topwear_split = {
        "collar_y": collar_y,
        "apron_y": apron_y,
        "wing_bot_y": wing_bot_y,
        "wr_top": arm_r_sx - 20.0,
        "wl_top": arm_l_sx + 20.0,
        "wr_mid": arm_r_sx - 4.0,
        "wl_mid": arm_l_sx + 4.0,
        "wr_apron": body_cx - apron_half_w,
        "wl_apron": body_cx + apron_half_w,
        "head_wing_left_x": max(0.0, arm_r_sx - 68.0),
        "head_wing_right_x": min(float(CANVAS_W), arm_l_sx + 68.0),
        "head_wing_y": float(face_rect["y"] - 15),
    }

    skirt_top_y = skirt_b["y"] if skirt_b is not None else 556
    hip_x = (skirt_b["x"] + skirt_b["w"] // 2) if skirt_b is not None else fcx
    hip_y = skirt_top_y + 12

    pivots: dict[str, dict[str, int]] = {
        "hip": {"x": int(hip_x), "y": int(hip_y)},
        "neckPivot": {"x": int(neck_x), "y": int(neck_split_y)},
        "neck": {"x": int(neck_x), "y": int(neck_y)},
        "backHair": {
            "x": int((bh_b["x"] + bh_b["w"] // 2) if bh_b is not None else fcx),
            "y": int((face_rect["y"] - 20)),
        },
        "wingR": {"x": int(round(arm_r_sx - 4.0)), "y": int(round(arm_r_sy + 54.0))},
        "wingL": {"x": int(round(arm_l_sx + 10.0)), "y": int(round(arm_l_sy + 54.0))},
        "armR": {"x": int(round(arm_r_sx)), "y": int(round(arm_r_sy))},
        "armL": {"x": int(round(arm_l_sx)), "y": int(round(arm_l_sy))},
        "skirt": {"x": int(hip_x), "y": int(skirt_top_y + 16)},
        "legR": {"x": int(leg_r_px), "y": int(leg_py)},
        "legL": {"x": int(leg_l_px), "y": int(leg_py)},
    }

    # 保護する眉上端（帽子やカチューシャなどの頭頂部飾りを back_hair 除去対象から外す）
    brow_ys = [b["y"] for b in (eb_r, eb_l) if b is not None]
    protect_above_y = max(0, (min(brow_ys) - 18) if brow_ys else (face_rect["y"] - 36))
    if face_b is not None:
        protect_rect = (
            max(0, face_b["x"] - 42),
            max(0, face_b["y"] - 10),
            min(CANVAS_W, face_b["x"] + face_b["w"] + 42),
            min(CANVAS_H, neck_split_y + 4),
        )
    else:
        protect_rect = (max(0, fcx - 120), max(0, face_rect["y"] - 95), min(CANVAS_W, fcx + 120), neck_split_y + 4)

    return {
        "faceRect": face_rect,
        "neckPivot": {"x": int(neck_x), "y": int(neck_split_y)},
        "neckSplitY": int(neck_split_y),
        "mouthRoi": mouth_roi,
        "faceCardCrop": face_card_crop,
        "legSplitX": int(leg_split_x),
        "topwearSplit": topwear_split,
        "pivots": pivots,
        "armBones": arm_bones,
        "headNofaceProtectRect": list(protect_rect),
        "protectAboveFaceY": int(protect_above_y),
        "topwearBottomY": int((tw_b["y"] + tw_b["h"]) if tw_b is not None else 565),
    }


def _split_topwear_and_wings(
    topwear_bgra: np.ndarray,
    split_cfg: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全身 topwear レイヤーから左右の羽根 (wing_r, wing_l) と胴体＋襟 (torso) を分離する。"""
    h, w = topwear_bgra.shape[:2]
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]

    if split_cfg is None:
        # 既定値 (outfit_base.png 互換)
        wing_y_blend = np.clip((ys - 428.0) / 16.0, 0.0, 1.0)
        wr_cut = 434.0 * (1.0 - wing_y_blend) + 458.0 * wing_y_blend
        wl_cut = 620.0 * (1.0 - wing_y_blend) + 598.0 * wing_y_blend

        wing_r_w = np.clip((wr_cut - xs) / 14.0, 0.0, 1.0)
        wing_r = topwear_bgra.copy()
        wing_r[:, :, 3] = np.clip(wing_r[:, :, 3].astype(np.float32) * wing_r_w, 0, 255).astype(np.uint8)
        wing_r[wing_r[:, :, 3] == 0] = 0

        wing_l_w = np.clip((xs - wl_cut) / 14.0, 0.0, 1.0)
        wing_l = topwear_bgra.copy()
        wing_l[:, :, 3] = np.clip(wing_l[:, :, 3].astype(np.float32) * wing_l_w, 0, 255).astype(np.uint8)
        wing_l[wing_l[:, :, 3] == 0] = 0

        lower_blend = np.clip((ys - 426.0) / 12.0, 0.0, 1.0)
        left_edge = 435.0 * (1.0 - lower_blend) + 452.0 * lower_blend
        right_edge = 619.0 * (1.0 - lower_blend) + 601.0 * lower_blend
        torso_left_w = np.clip((xs - (left_edge - 3.0)) / 4.0, 0.0, 1.0)
        torso_right_w = np.clip(((right_edge + 3.0) - xs) / 4.0, 0.0, 1.0)
        torso_w = torso_left_w * torso_right_w

        torso = topwear_bgra.copy()
        torso[:, :, 3] = np.clip(torso[:, :, 3].astype(np.float32) * torso_w, 0, 255).astype(np.uint8)
        torso[torso[:, :, 3] == 0] = 0
        return torso, wing_r, wing_l

    # 自動幾何設定: 襟・肩フリル帯は外寄りで切り、脇帯は内側寄り、腰より下のエプロン裾帯は中央幅を広げつつ外側の下羽根先端だけ分離する
    collar_y = float(split_cfg["collar_y"])
    apron_y = float(split_cfg.get("apron_y", collar_y + 100.0))
    wing_bot_y = float(split_cfg["wing_bot_y"])
    wing_y_blend = np.clip((ys - collar_y) / 16.0, 0.0, 1.0)
    apron_blend = np.clip((ys - apron_y) / 22.0, 0.0, 1.0)

    wr_apron = float(split_cfg.get("wr_apron", split_cfg["wr_mid"] - 56.0))
    wl_apron = float(split_cfg.get("wl_apron", split_cfg["wl_mid"] + 56.0))

    wr_cut_upper = float(split_cfg["wr_top"]) * (1.0 - wing_y_blend) + float(split_cfg["wr_mid"]) * wing_y_blend
    wl_cut_upper = float(split_cfg["wl_top"]) * (1.0 - wing_y_blend) + float(split_cfg["wl_mid"]) * wing_y_blend
    wr_cut = wr_cut_upper * (1.0 - apron_blend) + wr_apron * apron_blend
    wl_cut = wl_cut_upper * (1.0 - apron_blend) + wl_apron * apron_blend

    lower_gate = 1.0 - np.clip((ys - wing_bot_y) / 16.0, 0.0, 1.0)

    wing_r_w = np.clip((wr_cut - xs) / 14.0, 0.0, 1.0) * lower_gate
    wing_r = topwear_bgra.copy()
    wing_r[:, :, 3] = np.clip(wing_r[:, :, 3].astype(np.float32) * wing_r_w, 0, 255).astype(np.uint8)
    wing_r[wing_r[:, :, 3] == 0] = 0

    wing_l_w = np.clip((xs - wl_cut) / 14.0, 0.0, 1.0) * lower_gate
    wing_l = topwear_bgra.copy()
    wing_l[:, :, 3] = np.clip(wing_l[:, :, 3].astype(np.float32) * wing_l_w, 0, 255).astype(np.uint8)
    wing_l[wing_l[:, :, 3] == 0] = 0

    lower_blend = np.clip((ys - (collar_y - 2.0)) / 12.0, 0.0, 1.0)
    left_mid = (float(split_cfg["wr_top"]) + 1.0) * (1.0 - lower_blend) + (float(split_cfg["wr_mid"]) - 6.0) * lower_blend
    right_mid = (float(split_cfg["wl_top"]) - 1.0) * (1.0 - lower_blend) + (float(split_cfg["wl_mid"]) + 6.0) * lower_blend
    left_edge = left_mid * (1.0 - apron_blend) + wr_apron * apron_blend
    right_edge = right_mid * (1.0 - apron_blend) + wl_apron * apron_blend
    torso_left_w = np.clip((xs - (left_edge - 3.0)) / 4.0, 0.0, 1.0)
    torso_right_w = np.clip(((right_edge + 3.0) - xs) / 4.0, 0.0, 1.0)
    torso_w = torso_left_w * torso_right_w

    torso = topwear_bgra.copy()
    torso[:, :, 3] = np.clip(torso[:, :, 3].astype(np.float32) * torso_w, 0, 255).astype(np.uint8)
    torso[torso[:, :, 3] == 0] = 0
    return _keep_largest_component(torso), wing_r, wing_l


def _keep_largest_component(bgra: np.ndarray) -> np.ndarray:
    """最大連結成分（脚＋靴本体）のみを残し、分割境界の孤立ゴミピクセルを除去する。"""
    fg_bin = (bgra[:, :, 3] > 24).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_labels <= 1:
        return bgra
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_lbl = int(np.argmax(areas)) + 1
    keep_mask = cv2.dilate((labels == best_lbl).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)) > 0
    out = bgra.copy()
    out[~keep_mask] = 0
    out[out[:, :, 3] == 0] = 0
    return out


def _split_legs_and_shoes(
    legwear_bgra: np.ndarray,
    footwear_bgra: np.ndarray,
    split_x: int = 522,
) -> tuple[np.ndarray, np.ndarray]:
    """legwear と footwear を合成し、split_x の隙間中央で左右脚 (leg_r, leg_l) へ分離する。"""
    combined = legwear_bgra.copy()
    _alpha_over(combined, footwear_bgra, opacity=1.0)
    combined[combined[:, :, 3] == 0] = 0

    leg_r = combined.copy()
    leg_r[:, split_x:] = 0
    leg_l = combined.copy()
    leg_l[:, :split_x] = 0
    return _keep_largest_component(leg_r), _keep_largest_component(leg_l)


def strip_back_hair_from_head_noface(
    head_noface: np.ndarray,
    fullbody_layers: dict[str, np.ndarray],
    *,
    protect_rect: tuple[int, int, int, int] = (405, 165, 645, 368),
    protect_above_y: int | None = None,
) -> np.ndarray:
    """高精細 head_noface から純粋な後ろ髪領域だけを抜き、独立した back_hair レイヤーへ委譲する。"""
    h, w = head_noface.shape[:2]
    bh_alpha = fullbody_layers["back hair"][:, :, 3].astype(np.float32) / 255.0

    # 顔・前髪・帽子・両耳（＋葉飾り周辺）・首は絶対に削らない保護マスクを作る
    protect = np.zeros((h, w), dtype=np.uint8)
    for k in ("face", "front hair", "headwear", "ears-r", "ears-l", "neck"):
        if k in fullbody_layers:
            protect = np.maximum(protect, (fullbody_layers[k][:, :, 3] > 24).astype(np.uint8) * 255)
    # 顔中央〜葉飾り・頬周辺をさらに安全膨張（葉飾りが back hair と近いため少し余白を持たせる）
    rx1, ry1, rx2, ry2 = protect_rect
    cv2.rectangle(protect, (rx1, ry1), (rx2, ry2), 255, -1)
    # headwear が無い衣装（カチューシャ等）では顔上端より上の頭頂飾りを head_noface 側へ保護する
    if protect_above_y is not None and protect_above_y > 0:
        protect[:protect_above_y, :] = 255
    protect_dil = cv2.dilate(protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    protect_soft = cv2.GaussianBlur(protect_dil.astype(np.float32) / 255.0, (0, 0), sigmaX=3.2)

    # back hair が濃く存在し、かつ保護対象外の場所のみ head_noface から除去
    bh_dil = cv2.dilate((bh_alpha > 0.25).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
    remove_w = np.clip(bh_dil * (1.0 - protect_soft), 0.0, 1.0)

    out = head_noface.copy()
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * (1.0 - remove_w), 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out


def build_body_rig_assets(
    head_noface: np.ndarray,
    out_dir: Path,
    *,
    fullbody_seethrough_json: Path,
    wave_align_path: Path | None = None,
    geometry: dict[str, Any] | None = None,
    auto_geometry: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]], np.ndarray]:
    """全身 See-Through レイヤー群から体パーツと調整済み head_noface を構築・保存する。"""
    from .nonhuman_rig import has_humanoid_face_layers, split_monolithic_topwear_head_neck_torso

    psd_w, psd_h, raw_layers = load_seethrough_layers_json(fullbody_seethrough_json)
    full_layers: dict[str, np.ndarray] = {}
    for ly in raw_layers:
        rendered = _render_psd_layer_to_target(ly, psd_w, psd_h, CANVAS_W, CANVAS_H)
        rendered[rendered[:, :, 3] == 0] = 0
        full_layers[ly.name] = rendered

    empty_layer = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    is_humanoid = has_humanoid_face_layers(full_layers)
    geom = geometry or (infer_rig_geometry_from_seethrough(full_layers) if auto_geometry else None)

    topwear_arr = full_layers.get("topwear", empty_layer)
    legwear_arr = full_layers.get("legwear", empty_layer)
    footwear_arr = full_layers.get("footwear", empty_layer)
    back_hair_arr = full_layers.get("back hair", empty_layer)
    bottomwear_arr = full_layers.get("bottomwear", empty_layer)
    neck_arr = full_layers.get("neck", empty_layer)

    if not is_humanoid:
        split_info = split_monolithic_topwear_head_neck_torso(topwear_arr)
        torso = split_info["torso"]
        neck_arr = split_info["neck"] if np.any(split_info["neck"][:, :, 3] > 20) else neck_arr
        wing_r = empty_layer
        wing_l = empty_layer
        leg_split_x = int(geom["legSplitX"]) if geom is not None else 522
        leg_r, leg_l = _split_legs_and_shoes(legwear_arr, footwear_arr, split_x=leg_split_x)
    elif geom is not None:
        if geom.get("hasWings", True) and geom.get("topwearSplit") is not None:
            torso, wing_r, wing_l = _split_topwear_and_wings(topwear_arr, split_cfg=geom["topwearSplit"])
        else:
            torso, wing_r, wing_l = topwear_arr.copy(), empty_layer, empty_layer
        leg_r, leg_l = _split_legs_and_shoes(legwear_arr, footwear_arr, split_x=int(geom["legSplitX"]))
    else:
        torso, wing_r, wing_l = _split_topwear_and_wings(topwear_arr)
        leg_r, leg_l = _split_legs_and_shoes(legwear_arr, footwear_arr)

    raw_parts = {
        "wing_r": wing_r,
        "wing_l": wing_l,
        "back_hair": back_hair_arr,
        "leg_r": leg_r,
        "leg_l": leg_l,
        "arm_r": full_layers.get("handwear-r", empty_layer),
        "arm_l": full_layers.get("handwear-l", empty_layer),
        "bottomwear": bottomwear_arr,
        "torso": torso,
        "neck": neck_arr,
    }

    body_parts_dir = out_dir / "body_parts"
    body_parts_dir.mkdir(parents=True, exist_ok=True)
    part_imgs: dict[str, np.ndarray] = {}
    part_boxes: dict[str, dict[str, int]] = {}
    for k, arr in raw_parts.items():
        trimmed, box = _trim_bgra(arr, pad=2)
        part_imgs[k] = trimmed
        part_boxes[k] = box
        save_png_atomic(body_parts_dir / f"{k}.png", trimmed)

    # 方式 B 用の差し替え腕 (arm_r_wave.png) が抽出済みならリグへ取り込む
    wave_arm_path = body_parts_dir / "arm_r_wave.png"
    resolved_wave_align = wave_align_path or (out_dir.parent / "presets" / "wave_arm" / "align.json")
    if wave_arm_path.is_file() and resolved_wave_align.is_file():
        wave_arr = cv2.imdecode(np.frombuffer(wave_arm_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        wave_meta = json.loads(resolved_wave_align.read_text(encoding="utf-8"))
        if wave_arr is not None and wave_arr.ndim == 3 and wave_arr.shape[2] == 4 and "box" in wave_meta:
            part_imgs["arm_r_wave"] = wave_arr
            part_boxes["arm_r_wave"] = {
                "x": int(wave_meta["box"]["x"]),
                "y": int(wave_meta["box"]["y"]),
                "w": int(wave_meta["box"]["w"]),
                "h": int(wave_meta["box"]["h"]),
            }

    if not is_humanoid or "back hair" not in full_layers or not np.any(back_hair_arr[:, :, 3] > 24):
        cleaned_head = head_noface.copy()
    elif geom is not None:
        rx1, ry1, rx2, ry2 = [int(v) for v in geom["headNofaceProtectRect"]]
        cleaned_head = strip_back_hair_from_head_noface(
            head_noface,
            full_layers,
            protect_rect=(rx1, ry1, rx2, ry2),
            protect_above_y=int(geom["protectAboveFaceY"]),
        )
    else:
        cleaned_head = strip_back_hair_from_head_noface(head_noface, full_layers)
    return part_imgs, part_boxes, cleaned_head


def _mat_translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_rotate_about(px: float, py: float, deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c = math.cos(rad)
    s = math.sin(rad)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return _mat_translate(px, py) @ r @ _mat_translate(-px, -py)


def _mat_scale_y_about(px: float, py: float, scale_y: float) -> np.ndarray:
    s = np.array([[1.0, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return _mat_translate(px, py) @ s @ _mat_translate(-px, -py)


def _warp_part_to_canvas(
    canvas: np.ndarray,
    part_bgra: np.ndarray,
    part_box: dict[str, int],
    mat_3x3: np.ndarray,
    *,
    exploded_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    """ローカル矩形 (part_box) を持つ BGRA パーツを 3x3 同次変換行列でキャンバスへワープ合成する。"""
    ch, cw = canvas.shape[:2]
    ex, ey = exploded_offset
    m_final = _mat_translate(ex, ey) @ mat_3x3 @ _mat_translate(float(part_box["x"]), float(part_box["y"]))
    warped = cv2.warpAffine(
        part_bgra,
        m_final[:2, :],
        (cw, ch),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    _alpha_over(canvas, warped, opacity=1.0)


def composite_fullbody_frame(
    body_parts: dict[str, np.ndarray],
    body_boxes: dict[str, dict[str, int]],
    head_canvas: np.ndarray,
    params: dict[str, Any],
    *,
    pivots: dict[str, dict[str, int]] | None = None,
    arm_bones: dict[str, dict[str, Any]] | None = None,
) -> np.ndarray:
    """親子階層と Z 順に従って全身パーツ＋頭キャンバスを 1024x1280 へ合成する。"""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    piv = pivots or BODY_PIVOTS
    bones = arm_bones or ARM_BONE_DEFS
    exploded = bool(params.get("exploded", False))

    def _exp(dx: float, dy: float) -> tuple[float, float]:
        return (dx, dy) if exploded else (0.0, 0.0)

    body_offset_y = float(params.get("bodyOffsetY", 0.0))
    body_tilt = float(params.get("bodyTiltDeg", 0.0))
    breath_scale = float(params.get("breathScale", 0.0))
    wing_flap = float(params.get("wingFlapDeg", 0.0))
    arm_r_deg = float(params.get("armRDeg", 0.0))
    arm_l_deg = float(params.get("armLDeg", 0.0))
    arm_r_elbow = float(params.get("armRElbowDeg", 0.0))
    arm_l_elbow = float(params.get("armLElbowDeg", 0.0))
    arm_mode = str(params.get("armMode", "method_a"))
    arm_r_wave_deg = params.get("armRWaveDeg")
    skirt_deg = float(params.get("skirtSwayDeg", 0.0))
    hair_sway = float(params.get("hairSwayDeg", 0.0))
    leg_r_deg = float(params.get("legRDeg", 0.0))
    leg_l_deg = float(params.get("legLDeg", 0.0))
    head_tilt = float(params.get("headTiltDeg", 0.0))

    vis_wings = bool(params.get("showWings", True))
    vis_hair = bool(params.get("showBackHair", True))
    vis_legs = bool(params.get("showLegs", True))
    vis_arms = bool(params.get("showArms", True))
    vis_skirt = bool(params.get("showSkirt", True))
    vis_torso = bool(params.get("showTorso", True))
    vis_neck = bool(params.get("showNeck", True))
    vis_head = bool(params.get("showHead", True))

    # 腰グループの親変換（呼吸スケール + 上下動 + 上半身傾き）
    hx, hy = float(piv["hip"]["x"]), float(piv["hip"]["y"])
    m_hip = (
        _mat_translate(0.0, body_offset_y)
        @ _mat_rotate_about(hx, hy, body_tilt)
        @ _mat_scale_y_about(hx, hy, 1.0 + breath_scale)
    )
    nx, ny = float(piv["neckPivot"]["x"]), float(piv["neckPivot"]["y"])
    m_head = m_hip @ _mat_rotate_about(nx, ny, head_tilt)

    # Z=5: 左右羽根（腰追従）
    if vis_wings:
        wr_mat = m_hip @ _mat_rotate_about(float(piv["wingR"]["x"]), float(piv["wingR"]["y"]), -wing_flap)
        wl_mat = m_hip @ _mat_rotate_about(float(piv["wingL"]["x"]), float(piv["wingL"]["y"]), wing_flap)
        _warp_part_to_canvas(canvas, body_parts["wing_r"], body_boxes["wing_r"], wr_mat, exploded_offset=_exp(-45.0, -15.0))
        _warp_part_to_canvas(canvas, body_parts["wing_l"], body_boxes["wing_l"], wl_mat, exploded_offset=_exp(45.0, -15.0))

    # Z=8: 後ろ髪（位置・傾きは頭に追従させつつ、描画順は胴体・襟より奥）
    if vis_hair:
        bh_mat = m_head @ _mat_rotate_about(float(piv["backHair"]["x"]), float(piv["backHair"]["y"]), hair_sway)
        _warp_part_to_canvas(canvas, body_parts["back_hair"], body_boxes["back_hair"], bh_mat, exploded_offset=_exp(0.0, -28.0))

    # Z=10: 左右脚（ルート基準・接地ピボット固定回転）
    if vis_legs:
        lr_mat = _mat_rotate_about(float(piv["legR"]["x"]), float(piv["legR"]["y"]), leg_r_deg)
        ll_mat = _mat_rotate_about(float(piv["legL"]["x"]), float(piv["legL"]["y"]), leg_l_deg)
        _warp_part_to_canvas(canvas, body_parts["leg_r"], body_boxes["leg_r"], lr_mat, exploded_offset=_exp(-20.0, 32.0))
        _warp_part_to_canvas(canvas, body_parts["leg_l"], body_boxes["leg_l"], ll_mat, exploded_offset=_exp(20.0, 32.0))

    # Z=14: 左右腕（方式A: 2ボーン肘曲げ / 方式B: 差し替えパー右腕）
    if vis_arms:
        if arm_mode == "method_b" and "arm_r_wave" in body_parts:
            if arm_r_wave_deg is None:
                wave_deg = max(-16.0, min(16.0, arm_r_deg * 0.22))
            else:
                wave_deg = float(arm_r_wave_deg)
            ar_mat = m_hip @ _mat_rotate_about(float(piv["armR"]["x"]), float(piv["armR"]["y"]), wave_deg)
            _warp_part_to_canvas(canvas, body_parts["arm_r_wave"], body_boxes["arm_r_wave"], ar_mat, exploded_offset=_exp(-36.0, 0.0))
        else:
            render_bent_arm_to_canvas(
                canvas,
                body_parts["arm_r"],
                body_boxes["arm_r"],
                bones["arm_r"],
                m_hip,
                arm_r_deg,
                arm_r_elbow,
                exploded_offset=_exp(-36.0, 0.0),
            )
        render_bent_arm_to_canvas(
            canvas,
            body_parts["arm_l"],
            body_boxes["arm_l"],
            bones["arm_l"],
            m_hip,
            arm_l_deg,
            arm_l_elbow,
            exploded_offset=_exp(36.0, 0.0),
        )

    # Z=16: スカート（腰グループ追従＋ウエストピボット揺れ）
    if vis_skirt:
        sk_mat = m_hip @ _mat_rotate_about(float(piv["skirt"]["x"]), float(piv["skirt"]["y"]), skirt_deg)
        _warp_part_to_canvas(canvas, body_parts["bottomwear"], body_boxes["bottomwear"], sk_mat, exploded_offset=_exp(0.0, 14.0))

    # Z=18: 胴体（上着＋襟）
    if vis_torso:
        _warp_part_to_canvas(canvas, body_parts["torso"], body_boxes["torso"], m_hip, exploded_offset=_exp(0.0, 0.0))

    # Z=19: 首
    if vis_neck:
        _warp_part_to_canvas(canvas, body_parts["neck"], body_boxes["neck"], m_hip, exploded_offset=_exp(0.0, -14.0))

    # Z=20..50: 頭（のっぺらぼう顔＋表情＋前髪）
    if vis_head:
        _warp_part_to_canvas(
            canvas,
            head_canvas,
            {"x": 0, "y": 0, "w": CANVAS_W, "h": CANVAS_H},
            m_head,
            exploded_offset=_exp(0.0, -34.0),
        )

    return canvas
