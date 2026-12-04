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


def _split_topwear_and_wings(topwear_bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """全身 topwear レイヤーから左右の羽根 (wing_r, wing_l) と胴体＋襟 (torso) を分離する。"""
    h, w = topwear_bgra.shape[:2]
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]

    # 襟帯 (y < 438) は襟外縁が羽根へ混入しないよう外側で切り、胴体側 (y >= 438) は内側へ差し込む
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

    # 胴体＋襟: 丸襟上部 (y < 428) は襟丸みを丸ごと残し、脇より下 (y >= 432) は羽根残りを完全に除く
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


def _split_legs_and_shoes(legwear_bgra: np.ndarray, footwear_bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """legwear と footwear を合成し、x=522 の隙間中央で左右脚 (leg_r, leg_l) へ分離する。"""
    combined = legwear_bgra.copy()
    _alpha_over(combined, footwear_bgra, opacity=1.0)
    combined[combined[:, :, 3] == 0] = 0

    split_x = 522
    leg_r = combined.copy()
    leg_r[:, split_x:] = 0
    leg_l = combined.copy()
    leg_l[:, :split_x] = 0
    return _keep_largest_component(leg_r), _keep_largest_component(leg_l)


def strip_back_hair_from_head_noface(
    head_noface: np.ndarray,
    fullbody_layers: dict[str, np.ndarray],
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
    cv2.rectangle(protect, (405, 165), (645, 368), 255, -1)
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
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]], np.ndarray]:
    """全身 See-Through 23 レイヤーから体パーツ 10 種と調整済み head_noface を構築・保存する。"""
    psd_w, psd_h, raw_layers = load_seethrough_layers_json(fullbody_seethrough_json)
    full_layers: dict[str, np.ndarray] = {}
    for ly in raw_layers:
        rendered = _render_psd_layer_to_target(ly, psd_w, psd_h, CANVAS_W, CANVAS_H)
        rendered[rendered[:, :, 3] == 0] = 0
        full_layers[ly.name] = rendered

    torso, wing_r, wing_l = _split_topwear_and_wings(full_layers["topwear"])
    leg_r, leg_l = _split_legs_and_shoes(full_layers["legwear"], full_layers["footwear"])

    raw_parts = {
        "wing_r": wing_r,
        "wing_l": wing_l,
        "back_hair": full_layers["back hair"],
        "leg_r": leg_r,
        "leg_l": leg_l,
        "arm_r": full_layers["handwear-r"],
        "arm_l": full_layers["handwear-l"],
        "bottomwear": full_layers["bottomwear"],
        "torso": torso,
        "neck": full_layers["neck"],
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
) -> np.ndarray:
    """親子階層と Z 順に従って全身パーツ＋頭キャンバスを 1024x1280 へ合成する。"""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    piv = BODY_PIVOTS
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
                ARM_BONE_DEFS["arm_r"],
                m_hip,
                arm_r_deg,
                arm_r_elbow,
                exploded_offset=_exp(-36.0, 0.0),
            )
        render_bent_arm_to_canvas(
            canvas,
            body_parts["arm_l"],
            body_boxes["arm_l"],
            ARM_BONE_DEFS["arm_l"],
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
