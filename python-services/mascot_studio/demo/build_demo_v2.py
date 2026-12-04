"""Stage 3: 3コマ画像＋表情プリセット毎「開眼＋開口」画像→SeeThrough 統合デモ v2。"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..arm_mesh_rig import ARM_BONE_DEFS
from ..body_rig import BODY_PIVOTS, build_body_rig_assets, composite_fullbody_frame, infer_rig_geometry_from_seethrough
from ..comfyui_client import load_seethrough_layers_json
from ..image_io import load_validated_rgba, save_png_atomic
from ..layer_providers import _inpaint_under_front_hair, _render_psd_layer_to_target, alpha_composite_bgra
from ..step1_normalize import _normalize_crop_and_canvas

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
_PLANS_DIR = Path(__file__).resolve().parents[4]
DEFAULT_ORIG_IMAGE = _WORKTREE_ROOT / "tests" / "assets" / "outfit_base.png"
DEFAULT_DEMO_DIR = _PLANS_DIR / "mascot_editor_next_gen" / "triptych_demo"
DEFAULT_FULLBODY_SEETHROUGH_JSON = (
    _PLANS_DIR
    / "mascot_editor_next_gen"
    / "seethrough_outfit_base"
    / "mascot_studio_seethrough_20261204_032732_a44b566f_layers.json"
)

PRESET_NAMES = ("neutral", "happy", "angry", "troubled", "surprised")
PRESET_PART_KEYS = (
    "eyewhite-r",
    "eyewhite-l",
    "irides-r",
    "irides-l",
    "eyelash-r",
    "eyelash-l",
    "eyebrow-r",
    "eyebrow-l",
    "mouth_open",
)

FACE_RECT = {"x": 438, "y": 260, "width": 179, "height": 98}
NECK_PIVOT = {"x": 523, "y": 364}
NECK_SPLIT_Y = 364


def _trim_layer(bgra: np.ndarray, pad: int = 2) -> tuple[np.ndarray, dict[str, int]]:
    """非透明画素の外接矩形へトリムし、(trimmed_bgra, box) を返す（alpha==0 は RGB=0）。"""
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


def _to_data_uri(bgra: np.ndarray) -> str:
    """BGRA ndarray を PNG Base64 Data URI へ変換する。"""
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("PNG エンコードに失敗しました。")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _paste_bgra(canvas: np.ndarray, patch: np.ndarray, x: float, y: float, opacity: float = 1.0) -> None:
    """BGRA パッチを canvas へアルファ合成する（alpha==0 はスキップ）。"""
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    ix = int(round(x))
    iy = int(round(y))
    x1, y1 = max(0, ix), max(0, iy)
    x2, y2 = min(cw, ix + pw), min(ch, iy + ph)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - ix, y1 - iy
    src = patch[sy1 : sy1 + (y2 - y1), sx1 : sx1 + (x2 - x1)]
    sa = (src[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    active = sa[:, :, 0] > 1e-4
    if not np.any(active):
        return
    dst = canvas[y1:y2, x1:x2]
    sa_act = sa[active]
    da_act = dst[:, :, 3:4].astype(np.float32)[active] / 255.0
    oa = sa_act + da_act * (1.0 - sa_act)
    safe = np.maximum(oa, 1e-6)
    orgb = (
        src[:, :, :3].astype(np.float32)[active] * sa_act
        + dst[:, :, :3].astype(np.float32)[active] * da_act * (1.0 - sa_act)
    ) / safe
    d_rgb = dst[:, :, :3].copy()
    d_a = dst[:, :, 3].copy()
    d_rgb[active] = np.clip(orgb, 0, 255).astype(np.uint8)
    d_a[active] = np.clip(oa[:, 0] * 255.0, 0, 255).astype(np.uint8)
    dst[:, :, :3] = d_rgb
    dst[:, :, 3] = d_a


def _extract_closed_mouth_line(
    src_norm: np.ndarray,
    mouth_roi: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """原画 1024x1280 の閉口領域から肌背景を除いた閉口線のみを透過抽出する。"""
    if mouth_roi is not None:
        x1, y1, x2, y2 = int(mouth_roi["x1"]), int(mouth_roi["y1"]), int(mouth_roi["x2"]), int(mouth_roi["y2"])
    else:
        x1, y1, x2, y2 = 502, 314, 550, 342
    roi = src_norm[y1:y2, x1:x2]
    lab = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    border_pixels = np.vstack([lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]])
    skin_lab = np.median(border_pixels, axis=0).astype(np.float32)
    dist = np.linalg.norm(lab - skin_lab[None, None, :], axis=2)
    alpha = np.clip((dist - 10.0) / 14.0, 0.0, 1.0)
    out = np.zeros_like(roi)
    out[:, :, :3] = roi[:, :, :3]
    out[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    trimmed, local_box = _trim_layer(out, pad=2)
    return trimmed, {"x": x1 + local_box["x"], "y": y1 + local_box["y"], "w": local_box["w"], "h": local_box["h"]}


def _warp_seethrough_layers(
    entry: dict[str, Any],
    m_orig_to_norm: np.ndarray,
    nw: int,
    nh: int,
) -> dict[str, np.ndarray]:
    """単一プリセットの See-Through レイヤー JSON を正規化キャンバス 1024x1280 へワープする。"""
    st_json_path = Path(entry["rawDir"]) / entry["layersJson"]
    st_w, st_h, raw_layers = load_seethrough_layers_json(st_json_path)
    panel_w = int(entry["panelSize"]["width"])
    s_st_to_panel = float(panel_w) / float(max(1, st_w))
    m_st_to_panel = np.array(
        [[s_st_to_panel, 0.0, 0.0], [0.0, s_st_to_panel, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    m_p2o_3x3 = np.vstack([np.array(entry["transformPanelToOrig"], dtype=np.float64), [0.0, 0.0, 1.0]])
    m_st_to_norm = (m_orig_to_norm @ m_p2o_3x3 @ m_st_to_panel)[:2, :]

    st_norm_layers: dict[str, np.ndarray] = {}
    for ly in raw_layers:
        canvas_st = ly.to_canvas_bgra(st_w, st_h)
        warped = cv2.warpAffine(
            canvas_st,
            m_st_to_norm,
            (nw, nh),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        warped[warped[:, :, 3] == 0] = 0
        st_norm_layers[ly.name] = warped
    return st_norm_layers


def _prepare_mouth_open(mouth_layer: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """See-Through 抽出の開口レイヤーの外縁肌ハローをわずかに抑えてトリムする。"""
    mouth_open_full = mouth_layer.copy()
    m_alpha = mouth_open_full[:, :, 3]
    eroded_m = cv2.erode((m_alpha > 128).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    soft_m = cv2.GaussianBlur(eroded_m.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    mouth_open_full[:, :, 3] = np.clip(np.minimum(m_alpha.astype(np.float32), soft_m * 255.0), 0, 255).astype(np.uint8)
    mouth_open_full[mouth_open_full[:, :, 3] == 0] = 0
    return _trim_layer(mouth_open_full, pad=2)


def build_v2_assets(
    demo_dir: Path,
    orig_image: Path,
    fullbody_seethrough_json: Path,
    *,
    auto_geometry: bool = False,
    skip_lite: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """原画固定ベース＋全 5 表情プリセット See-Through パーツセットを構築・保存する。"""
    lite_manifest_path = demo_dir / "lite_manifest.json"
    seethrough_summary_path = demo_dir / "seethrough_face_summary.json"
    seethrough_raw_dir = demo_dir / "seethrough_face_raw"
    presets_index_path = demo_dir / "presets" / "presets_index.json"
    lite_dir = demo_dir / "lite_parts"
    has_lite = (not skip_lite) and (lite_dir / "eyes_closed.png").is_file() and lite_manifest_path.is_file()

    loaded_orig = load_validated_rgba(orig_image)
    src_norm, norm_meta = _normalize_crop_and_canvas(
        loaded_orig.bgra,
        {"x": 0, "y": 0, "width": loaded_orig.width, "height": loaded_orig.height},
    )
    nh, nw = src_norm.shape[:2]

    geom: dict[str, Any] | None = None
    if auto_geometry:
        psd_w, psd_h, full_raw = load_seethrough_layers_json(fullbody_seethrough_json)
        full_layers_map: dict[str, np.ndarray] = {}
        for ly in full_raw:
            rendered = _render_psd_layer_to_target(ly, psd_w, psd_h, nw, nh)
            rendered[rendered[:, :, 3] == 0] = 0
            full_layers_map[ly.name] = rendered
        geom = infer_rig_geometry_from_seethrough(full_layers_map)

    # presets_index.json があれば全 5 表情を読み込み、なければ neutral のみ構成
    if presets_index_path.is_file():
        presets_index = json.loads(presets_index_path.read_text(encoding="utf-8"))
    else:
        lite_meta = json.loads(lite_manifest_path.read_text(encoding="utf-8"))
        st_summary = json.loads(seethrough_summary_path.read_text(encoding="utf-8"))
        presets_index = {
            "neutral": {
                "transformPanelToOrig": lite_meta["transformsPanelToOrig"]["right"],
                "alignMetrics": lite_meta["alignMetrics"]["right"],
                "panelSize": lite_meta["triptychPanelSize"],
                "rawDir": str(seethrough_raw_dir),
                "layersJson": st_summary["layersJson"],
            }
        }

    is_crt_mode = presets_index.get("mode") == "crt_emissive"
    if is_crt_mode and isinstance(presets_index.get("geometry"), dict):
        geom = presets_index["geometry"]

    face_rect = geom["faceRect"] if geom is not None else FACE_RECT
    neck_pivot = geom["neckPivot"] if geom is not None else NECK_PIVOT
    neck_split_y = int(geom["neckSplitY"]) if geom is not None else NECK_SPLIT_Y
    pivots = geom["pivots"] if geom is not None else BODY_PIVOTS
    arm_bones = geom["armBones"] if geom is not None else ARM_BONE_DEFS
    mouth_roi = geom["mouthRoi"] if geom is not None else None
    face_card_crop = geom["faceCardCrop"] if geom is not None else {"x1": 372, "y1": 155, "x2": 672, "y2": 455}

    norm_scale = float(norm_meta["scale"])
    m_orig_to_norm = np.array(
        [[norm_scale, 0.0, float(norm_meta["padX"])], [0.0, norm_scale, float(norm_meta["padY"])], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    if is_crt_mode:
        cf = presets_index["commonFiles"]
        head_noface = load_validated_rgba(Path(cf["head_noface"])).bgra
        front_hair = load_validated_rgba(Path(cf["front_hair"])).bgra
        nose_trim = load_validated_rgba(Path(cf["nose"]["path"])).bgra
        nose_box = cf["nose"]["box"]
        mouth_closed_trim = load_validated_rgba(Path(cf["mouth_closed"]["path"])).bgra
        mouth_closed_box = cf["mouth_closed"]["box"]
        ec_r_trim = load_validated_rgba(Path(cf["eyes_closed_r"]["path"])).bgra
        ec_r_box = cf["eyes_closed_r"]["box"]
        ec_l_trim = load_validated_rgba(Path(cf["eyes_closed_l"]["path"])).bgra
        ec_l_box = cf["eyes_closed_l"]["box"]
        body_bgra = np.zeros_like(src_norm)
        split_row = max(0, min(nh, neck_split_y - 6))
        body_bgra[split_row:, :] = src_norm[split_row:, :]
        neutral_layers = {}
    else:
        neutral_layers = _warp_seethrough_layers(presets_index["neutral"], m_orig_to_norm, nw, nh)

        # 1. 共通固定ベース: neutral See-Through の face を Lab 肌色補正＋前髪影補完
        st_face = neutral_layers["face"].copy()
        front_hair_raw = neutral_layers["front hair"]
        front_hair_alpha = front_hair_raw[:, :, 3].astype(np.float32) / 255.0

        fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
        src_lab = cv2.cvtColor(src_norm[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        st_lab = cv2.cvtColor(st_face[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
        skin_sample = np.zeros((nh, nw), dtype=bool)
        skin_sample[fy : min(nh, neck_split_y), fx : fx + fw] = True
        skin_sample &= (src_norm[:, :, 3] > 200) & (st_face[:, :, 3] > 200) & (front_hair_alpha < 0.08)
        skin_sample &= (src_lab[:, :, 0] > 210.0) & (st_lab[:, :, 0] > 195.0)
        if np.any(skin_sample):
            lab_shift = np.median(src_lab[skin_sample] - st_lab[skin_sample], axis=0).astype(np.float32)
            shifted_lab = np.clip(st_lab + lab_shift[None, None, :], 0, 255).astype(np.uint8)
            st_face[:, :, :3] = cv2.cvtColor(shifted_lab, cv2.COLOR_LAB2BGR)

        gate = np.zeros((nh, nw), dtype=np.float32)
        gx1, gx2 = max(0, fx + 10), min(nw, fx + fw - 10)
        gy1, gy2 = max(0, fy - int(round(fh * 0.34))), min(nh, neck_split_y, fy + fh - 6)
        gate[fy:gy2, gx1:gx2] = 1.0
        if gy1 < fy:
            gate[gy1:fy, gx1:gx2] = np.clip(front_hair_alpha[gy1:fy, gx1:gx2] * 1.45, 0.0, 1.0)
        gate = cv2.GaussianBlur(gate, (0, 0), sigmaX=5.0)

        st_alpha = (st_face[:, :, 3].astype(np.float32) / 255.0) * gate
        blend = st_alpha[:, :, None]
        full_noface = src_norm.copy()
        full_noface[:, :, :3] = np.clip(
            src_norm[:, :, :3].astype(np.float32) * (1.0 - blend) + st_face[:, :, :3].astype(np.float32) * blend,
            0,
            255,
        ).astype(np.uint8)
        full_noface[:, :, 3] = np.maximum(
            src_norm[:, :, 3],
            np.clip(st_face[:, :, 3].astype(np.float32) * gate, 0, 255).astype(np.uint8),
        )
        full_noface = _inpaint_under_front_hair(full_noface, front_hair_alpha, face_rect, neck_split_y)

        # 頭部と体部（背中の羽根上端は 100% body に残し、首かしげで動かないようにする）
        yy_grid, xx_grid = np.ogrid[:nh, :nw]
        if geom is not None and geom.get("topwearSplit") is not None:
            ts = geom["topwearSplit"]
            hw_lx, hw_rx, hw_y = float(ts["head_wing_left_x"]), float(ts["head_wing_right_x"]), float(ts["head_wing_y"])
            wing_zone = ((yy_grid >= hw_y) & ((xx_grid < hw_lx - 35.0) | (xx_grid > hw_rx + 35.0))) | (
                (yy_grid >= hw_y + 45.0) & ((xx_grid < hw_lx + 15.0) | (xx_grid > hw_rx - 15.0))
            )
        else:
            wing_zone = ((yy_grid >= 245) & ((xx_grid < 350) | (xx_grid > 700))) | (
                (yy_grid >= 295) & ((xx_grid < 402) | (xx_grid > 648))
            )
        head_keep = (yy_grid < neck_split_y + 8) & (~wing_zone)

        head_noface = np.zeros_like(full_noface)
        head_noface[head_keep] = full_noface[head_keep]
        body_bgra = np.zeros_like(src_norm)
        body_keep = (yy_grid >= neck_split_y - 4) | wing_zone
        body_bgra[body_keep] = src_norm[body_keep]

        # 前髪: 眉・まつ毛周辺以外は原画 RGB を 70% 引き戻し
        feat_union = np.zeros((nh, nw), dtype=np.uint8)
        for pk in ("eyebrow-l", "eyebrow-r", "eyelash-l", "eyelash-r"):
            if pk in neutral_layers:
                feat_union = np.maximum(feat_union, neutral_layers[pk][:, :, 3])
        feat_soft = cv2.GaussianBlur(
            cv2.dilate((feat_union > 20).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)).astype(np.float32) / 255.0,
            (0, 0),
            sigmaX=1.6,
        )
        orig_match = np.clip((src_norm[:, :, 3].astype(np.float32) / 255.0) * (1.0 - feat_soft), 0.0, 1.0)[:, :, None]
        front_hair = front_hair_raw.copy()
        front_hair[:, :, :3] = np.clip(
            front_hair_raw[:, :, :3].astype(np.float32) * (1.0 - orig_match * 0.70)
            + src_norm[:, :, :3].astype(np.float32) * (orig_match * 0.70),
            0,
            255,
        ).astype(np.uint8)

        nose_trim, nose_box = _trim_layer(neutral_layers["nose"], pad=2)
        mouth_closed_trim, mouth_closed_box = _extract_closed_mouth_line(src_norm, mouth_roi=mouth_roi)

        split_x = int(neck_pivot["x"])
        if (lite_dir / "eyes_closed.png").is_file():
            lite_eyes_closed_1536 = load_validated_rgba(lite_dir / "eyes_closed.png").bgra
            lite_eyes_closed_1024 = cv2.resize(lite_eyes_closed_1536, (nw, nh), interpolation=cv2.INTER_AREA)
            ec_r_full = lite_eyes_closed_1024.copy()
            ec_r_full[:, split_x:] = 0
            ec_l_full = lite_eyes_closed_1024.copy()
            ec_l_full[:, :split_x] = 0
            ec_r_trim, ec_r_box = _trim_layer(ec_r_full, pad=1)
            ec_l_trim, ec_l_box = _trim_layer(ec_l_full, pad=1)
        elif (demo_dir / "presets" / "eyes_closed_r.png").is_file() and (demo_dir / "presets" / "eyes_closed_l.png").is_file():
            ec_r_trim, ec_r_box = _trim_layer(load_validated_rgba(demo_dir / "presets" / "eyes_closed_r.png").bgra, pad=1)
            ec_l_trim, ec_l_box = _trim_layer(load_validated_rgba(demo_dir / "presets" / "eyes_closed_l.png").bgra, pad=1)
        else:
            ec_r_trim, ec_r_box = _trim_layer(neutral_layers["eyelash-r"], pad=1)
            ec_l_trim, ec_l_box = _trim_layer(neutral_layers["eyelash-l"], pad=1)

    lite_assets: dict[str, np.ndarray] = {}
    lite_boxes: dict[str, dict[str, int]] = {}
    if has_lite:
        for lkey in ("eyes_half", "eyes_closed", "mouth_small", "mouth_wide"):
            orig_l = load_validated_rgba(lite_dir / f"{lkey}.png").bgra
            norm_l = cv2.resize(orig_l, (nw, nh), interpolation=cv2.INTER_AREA)
            norm_l[norm_l[:, :, 3] == 0] = 0
            tr, bx = _trim_layer(norm_l, pad=2)
            lite_assets[f"lite_{lkey}"] = tr
            lite_boxes[f"lite_{lkey}"] = bx

    common_assets: dict[str, np.ndarray] = {
        "src_norm": src_norm,
        "body": body_bgra,
        "head_noface": head_noface,
        "front_hair": front_hair,
        "nose": nose_trim,
        "mouth_closed": mouth_closed_trim,
        "eyes_closed_r": ec_r_trim,
        "eyes_closed_l": ec_l_trim,
        **lite_assets,
    }
    common_boxes: dict[str, dict[str, int]] = {
        "nose": nose_box,
        "mouth_closed": mouth_closed_box,
        "eyes_closed_r": ec_r_box,
        "eyes_closed_l": ec_l_box,
        **lite_boxes,
    }

    # 全身 See-Through から体パーツを分離し、head_noface から純後ろ髪を除外して二重表示を防ぐ
    v2_dir = demo_dir / "v2_assets"
    v2_dir.mkdir(parents=True, exist_ok=True)
    body_parts, body_boxes, cleaned_head = build_body_rig_assets(
        head_noface,
        v2_dir,
        fullbody_seethrough_json=fullbody_seethrough_json,
        geometry=geom,
    )
    common_assets["head_noface"] = cleaned_head

    # 2. 表情プリセット毎の 9 パーツ構築
    preset_assets: dict[str, dict[str, np.ndarray]] = {}
    preset_boxes: dict[str, dict[str, dict[str, int]]] = {}
    preset_align_metrics: dict[str, Any] = {}

    for k, arr in common_assets.items():
        save_png_atomic(v2_dir / f"{k}.png", arr)

    presets_source = presets_index["presets"] if is_crt_mode else presets_index
    available_presets = [p for p in PRESET_NAMES if p in presets_source]
    for pname in available_presets:
        p_imgs: dict[str, np.ndarray] = {}
        p_bxs: dict[str, dict[str, int]] = {}
        p_dir = v2_dir / "presets" / pname
        p_dir.mkdir(parents=True, exist_ok=True)

        if is_crt_mode:
            entry_p = presets_source[pname]
            for pkey in PRESET_PART_KEYS:
                part_meta = entry_p["parts"][pkey]
                tr = load_validated_rgba(Path(part_meta["path"])).bgra
                bx = part_meta["box"]
                p_imgs[pkey] = tr
                p_bxs[pkey] = bx
                save_png_atomic(p_dir / f"{pkey}.png", tr)
            preset_align_metrics[pname] = entry_p.get("alignMetrics", {})
        else:
            layers_map = neutral_layers if pname == "neutral" else _warp_seethrough_layers(presets_source[pname], m_orig_to_norm, nw, nh)
            for pkey in PRESET_PART_KEYS:
                if pkey == "mouth_open":
                    raw_arr = layers_map.get("mouth")
                    if raw_arr is not None and np.any(raw_arr[:, :, 3] > 20):
                        tr, bx = _prepare_mouth_open(raw_arr)
                    else:
                        tr = preset_assets["neutral"]["mouth_open"]
                        bx = preset_boxes["neutral"]["mouth_open"]
                else:
                    raw_arr = layers_map.get(pkey)
                    if raw_arr is not None and np.any(raw_arr[:, :, 3] > 20):
                        tr, bx = _trim_layer(raw_arr, pad=2)
                    else:
                        tr = preset_assets["neutral"][pkey]
                        bx = preset_boxes["neutral"][pkey]
                p_imgs[pkey] = tr
                p_bxs[pkey] = bx
                save_png_atomic(p_dir / f"{pkey}.png", tr)
            preset_align_metrics[pname] = presets_source[pname].get("alignMetrics", {})

        preset_assets[pname] = p_imgs
        preset_boxes[pname] = p_bxs

    assets_bundle: dict[str, Any] = {
        "common": common_assets,
        "presets": preset_assets,
        "bodyParts": body_parts,
    }
    manifest: dict[str, Any] = {
        "canvas": {"width": nw, "height": nh},
        "hasLite": has_lite,
        "isNonhuman": bool(presets_index.get("isNonhuman") or (geom and geom.get("isNonhuman"))),
        "faceRect": face_rect,
        "faceCardCrop": face_card_crop,
        "neckPivot": neck_pivot,
        "neckSplitY": neck_split_y,
        "pivots": pivots,
        "armBones": arm_bones,
        "hasWaveArm": ("arm_r_wave" in body_parts),
        "availablePresets": available_presets,
        "presetAlignMetrics": preset_align_metrics,
        "commonParts": common_boxes,
        "presetParts": preset_boxes,
        "bodyParts": body_boxes,
    }
    (demo_dir / "v2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=4), encoding="utf-8")
    return assets_bundle, manifest


def _draw_morphed_eye_v2(
    head_canvas: np.ndarray,
    common_assets: dict[str, np.ndarray],
    common_boxes: dict[str, dict[str, int]],
    p_assets: dict[str, np.ndarray],
    p_boxes: dict[str, dict[str, int]],
    side: str,
    *,
    eye_open: float,
    eye_smile: float,
    gaze_x: float,
    gaze_y: float,
) -> None:
    """表情別の白目＋視線虹彩＋まつ毛を使い、自然閉じ目時は中コマ本物閉じ目へクロスフェードする。"""
    ew_key, ir_key, el_key, ec_key = f"eyewhite-{side}", f"irides-{side}", f"eyelash-{side}", f"eyes_closed_{side}"
    ew_box, ir_box, el_box, ec_box = p_boxes[ew_key], p_boxes[ir_key], p_boxes[el_key], common_boxes[ec_key]
    eyewhite, irides, eyelash, eye_closed_img = p_assets[ew_key], p_assets[ir_key], p_assets[el_key], common_assets[ec_key]

    op = float(np.clip(eye_open, 0.0, 1.0))
    sm = float(np.clip(eye_smile, 0.0, 1.0))
    has_lash = el_box["w"] > 6 and el_box["h"] > 6
    close_y = ew_box["y"] + ew_box["h"] * 0.72
    nat_closed_mix = float(np.clip((0.28 - op) / 0.20, 0.0, 1.0)) * ((1.0 - sm) if has_lash else 1.0)

    if op > 0.03:
        new_h = max(1, int(round(ew_box["h"] * op)))
        ew_scaled = cv2.resize(eyewhite, (ew_box["w"], new_h), interpolation=cv2.INTER_CUBIC)
        ew_top = int(round(close_y - ew_box["h"] * 0.72 * op))

        eye_mask_full = np.zeros(head_canvas.shape[:2], dtype=np.float32)
        ch, cw = head_canvas.shape[:2]
        ex1, ey1 = max(0, ew_box["x"]), max(0, ew_top)
        ex2, ey2 = min(cw, ew_box["x"] + ew_box["w"]), min(ch, ew_top + new_h)
        if ex2 > ex1 and ey2 > ey1:
            sx1, sy1 = ex1 - ew_box["x"], ey1 - ew_top
            eye_mask_full[ey1:ey2, ex1:ex2] = (
                ew_scaled[sy1 : sy1 + (ey2 - ey1), sx1 : sx1 + (ex2 - ex1), 3].astype(np.float32) / 255.0
            )
        _paste_bgra(head_canvas, ew_scaled, ew_box["x"], ew_top, opacity=1.0 - nat_closed_mix * 0.9)

        ir_canvas = np.zeros_like(head_canvas)
        _paste_bgra(ir_canvas, irides, ir_box["x"] + gaze_x * 4.5, ir_box["y"] + gaze_y * 3.2, opacity=1.0)
        dilated_mask = cv2.dilate((eye_mask_full > 0.08).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        soft_mask = np.maximum(eye_mask_full, cv2.GaussianBlur(dilated_mask.astype(np.float32) / 255.0, (0, 0), 0.7) * 0.85)
        ir_canvas[:, :, 3] = np.clip(ir_canvas[:, :, 3].astype(np.float32) * soft_mask * (1.0 - nat_closed_mix), 0, 255).astype(np.uint8)
        _paste_bgra(head_canvas, ir_canvas, 0, 0, opacity=1.0)

    lash_op = (1.0 - nat_closed_mix) if has_lash else 0.0
    if lash_op > 0.02:
        lw, lh = el_box["w"], el_box["h"]
        slices = max(14, lw // 2)
        thickness_ratio = 0.56 + 0.44 * op
        new_lh = max(3, int(round(lh * thickness_ratio)))
        lash_resized = cv2.resize(eyelash, (lw, new_lh), interpolation=cv2.INTER_CUBIC)
        base_top = el_box["y"]
        closed_top = close_y - new_lh * 0.52
        for i in range(slices):
            sx0 = int(round(i * lw / slices))
            sx1 = int(round((i + 1) * lw / slices))
            if sx1 <= sx0:
                continue
            u = (sx0 + sx1) / (2.0 * lw)
            arch = math.sin(u * math.pi)
            target_y = closed_top + (1.0 - arch) * 2.5 - sm * (1.0 - op) * arch * 5.0
            cur_y = base_top * op + target_y * (1.0 - op)
            _paste_bgra(head_canvas, lash_resized[:, sx0:sx1], el_box["x"] + sx0, cur_y, opacity=lash_op)

    if nat_closed_mix > 0.01:
        _paste_bgra(head_canvas, eye_closed_img, ec_box["x"], ec_box["y"], opacity=nat_closed_mix)


def _draw_morphed_mouth_v2(
    head_canvas: np.ndarray,
    common_assets: dict[str, np.ndarray],
    common_boxes: dict[str, dict[str, int]],
    p_assets: dict[str, np.ndarray],
    p_boxes: dict[str, dict[str, int]],
    *,
    expression: str,
    mouth_open: float,
    mouth_width: float,
    mouth_smile: float,
) -> None:
    """表情プリセット固有の See-Through 本物開口 PNG (mouth_open) を連続メッシュ変形で描画する。"""
    op = float(np.clip(mouth_open, 0.0, 1.0))
    mw_scale = float(np.clip(mouth_width, 0.5, 1.4))
    sm = float(np.clip(mouth_smile, -1.0, 1.0))

    mc, mc_box = common_assets["mouth_closed"], common_boxes["mouth_closed"]
    mo, mo_box = p_assets["mouth_open"], p_boxes["mouth_open"]

    if op < 0.07:
        cx = mc_box["x"] + mc_box["w"] * 0.5
        cy = mc_box["y"] + mc_box["h"] * 0.5
        nw = max(4, int(round(mc_box["w"] * mw_scale)))
        nh = max(3, int(round(mc_box["h"] * (1.0 + 0.14 * abs(sm)))))
        scaled = cv2.resize(mc, (nw, nh), interpolation=cv2.INTER_CUBIC)
        _paste_bgra(head_canvas, scaled, cx - nw * 0.5, cy - nh * 0.5, opacity=1.0)
        return

    cx = mo_box["x"] + mo_box["w"] * 0.5
    top_y = mo_box["y"] + 1.0 - max(0.0, sm) * 1.2
    scale_x = mw_scale
    # neutral は小開口素材のため最大 1.32x まで伸長可。他プリセットは既に大〜中開口のため 0.90〜1.00 で等倍付近にする
    scale_y = (0.26 + 1.06 * op) if expression == "neutral" else (0.38 + 0.68 * op)
    nw = max(6, int(round(mo_box["w"] * scale_x)))
    nh = max(4, int(round(mo_box["h"] * scale_y)))
    scaled_mo = cv2.resize(mo, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if abs(sm) > 0.10:
        pad_y = 6
        out_h = nh + pad_y * 2
        u = ((np.arange(nw, dtype=np.float32) + 0.5) / float(nw)) * 2.0 - 1.0
        dy_col = -sm * 1.6 * (u**2)
        map_x = np.broadcast_to(np.arange(nw, dtype=np.float32)[None, :], (out_h, nw)).copy()
        map_y = np.arange(out_h, dtype=np.float32)[:, None] - float(pad_y) - dy_col[None, :]
        curved = cv2.remap(
            scaled_mo,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        _paste_bgra(head_canvas, curved, cx - nw * 0.5, top_y - pad_y, opacity=1.0)
    else:
        _paste_bgra(head_canvas, scaled_mo, cx - nw * 0.5, top_y, opacity=1.0)


def _draw_rotated_part(canvas: np.ndarray, patch: np.ndarray, x: float, y: float, angle_deg: float, opacity: float = 1.0) -> None:
    if abs(angle_deg) < 0.05:
        _paste_bgra(canvas, patch, x, y, opacity=opacity)
        return
    ph, pw = patch.shape[:2]
    pad = max(ph, pw)
    canvas_p = np.zeros((ph + pad * 2, pw + pad * 2, 4), dtype=np.uint8)
    canvas_p[pad : pad + ph, pad : pad + pw] = patch
    mat = cv2.getRotationMatrix2D((pad + pw * 0.5, pad + ph * 0.5), angle_deg, 1.0)
    rot = cv2.warpAffine(canvas_p, mat, (canvas_p.shape[1], canvas_p.shape[0]), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))
    _paste_bgra(canvas, rot, x - pad, y - pad, opacity=opacity)


def render_v2_frame(assets: dict[str, Any], manifest: dict[str, Any], params: dict[str, Any]) -> np.ndarray:
    """Rich モード v2（表情別 SeeThrough パーツ切替）または Lite モードで 1024x1280 フレームを合成する。"""
    common_assets = assets["common"]
    common_boxes = manifest["commonParts"]
    mode = str(params.get("mode", "rich"))

    if mode == "lite":
        frame = common_assets["src_norm"].copy()
        eye_state = str(params.get("liteEye", "open"))
        mouth_state = str(params.get("liteMouth", "closed"))
        if eye_state == "half":
            bx = common_boxes["lite_eyes_half"]
            _paste_bgra(frame, common_assets["lite_eyes_half"], bx["x"], bx["y"], 1.0)
        elif eye_state == "closed":
            bx = common_boxes["lite_eyes_closed"]
            _paste_bgra(frame, common_assets["lite_eyes_closed"], bx["x"], bx["y"], 1.0)
        if mouth_state == "small":
            bx = common_boxes["lite_mouth_small"]
            _paste_bgra(frame, common_assets["lite_mouth_small"], bx["x"], bx["y"], 1.0)
        elif mouth_state == "wide":
            bx = common_boxes["lite_mouth_wide"]
            _paste_bgra(frame, common_assets["lite_mouth_wide"], bx["x"], bx["y"], 1.0)
        return frame

    expr = str(params.get("expression", "neutral"))
    if expr not in assets["presets"]:
        expr = "neutral"
    p_assets = assets["presets"][expr]
    p_boxes = manifest["presetParts"][expr]

    use_body_rig = bool(params.get("useBodyRig", True))
    body = common_assets["body"]
    h, w = body.shape[:2]
    head = common_assets["head_noface"].copy()

    if params.get("nofaceOnly"):
        head_only = alpha_composite_bgra(head, common_assets["front_hair"])
        if use_body_rig:
            return composite_fullbody_frame(
                assets["bodyParts"],
                manifest["bodyParts"],
                head_only,
                params,
                pivots=manifest.get("pivots"),
                arm_bones=manifest.get("armBones"),
            )
        return alpha_composite_bgra(body, head_only)

    eye_l = float(params.get("eyeOpenL", 1.0))
    eye_r = float(params.get("eyeOpenR", 1.0))
    eye_smile = float(params.get("eyeSmile", 0.0))
    gx = float(params.get("gazeX", 0.0))
    gy = float(params.get("gazeY", 0.0))

    _draw_morphed_eye_v2(head, common_assets, common_boxes, p_assets, p_boxes, "r", eye_open=eye_r, eye_smile=eye_smile, gaze_x=gx, gaze_y=gy)
    _draw_morphed_eye_v2(head, common_assets, common_boxes, p_assets, p_boxes, "l", eye_open=eye_l, eye_smile=eye_smile, gaze_x=gx, gaze_y=gy)

    _paste_bgra(head, common_assets["nose"], common_boxes["nose"]["x"], common_boxes["nose"]["y"], opacity=1.0)
    _draw_morphed_mouth_v2(
        head,
        common_assets,
        common_boxes,
        p_assets,
        p_boxes,
        expression=expr,
        mouth_open=float(params.get("mouthOpen", 0.0)),
        mouth_width=float(params.get("mouthWidth", 1.0)),
        mouth_smile=float(params.get("mouthSmile", 0.0)),
    )

    brow_y = float(params.get("eyebrowY", 0.0))
    brow_ang = float(params.get("eyebrowAngle", 0.0))
    brow_mode = str(params.get("eyebrowMode", "sandwich_translucent"))
    brow_op = float(params.get("eyebrowOpacity", 0.78))

    if brow_mode == "behind_front_hair":
        _draw_rotated_part(head, p_assets["eyebrow-r"], p_boxes["eyebrow-r"]["x"], p_boxes["eyebrow-r"]["y"] + brow_y, brow_ang, 1.0)
        _draw_rotated_part(head, p_assets["eyebrow-l"], p_boxes["eyebrow-l"]["x"], p_boxes["eyebrow-l"]["y"] + brow_y, -brow_ang, 1.0)
        head = alpha_composite_bgra(head, common_assets["front_hair"])
    else:
        head = alpha_composite_bgra(head, common_assets["front_hair"])
        _draw_rotated_part(head, p_assets["eyebrow-r"], p_boxes["eyebrow-r"]["x"], p_boxes["eyebrow-r"]["y"] + brow_y, brow_ang, brow_op)
        _draw_rotated_part(head, p_assets["eyebrow-l"], p_boxes["eyebrow-l"]["x"], p_boxes["eyebrow-l"]["y"] + brow_y, -brow_ang, brow_op)

    if use_body_rig:
        return composite_fullbody_frame(
            assets["bodyParts"],
            manifest["bodyParts"],
            head,
            params,
            pivots=manifest.get("pivots"),
            arm_bones=manifest.get("armBones"),
        )

    tilt = float(params.get("headTiltDeg", 0.0))
    if abs(tilt) >= 0.05:
        px, py = manifest["neckPivot"]["x"], manifest["neckPivot"]["y"]
        mat = cv2.getRotationMatrix2D((px, py), -tilt, 1.0)
        head = cv2.warpAffine(head, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0, 0))

    return alpha_composite_bgra(body, head)


def _crop_card(
    frame_bgra: np.ndarray,
    label: str,
    size: int = 210,
    crop_box: dict[str, int] | None = None,
) -> np.ndarray:
    bx = crop_box or {"x1": 372, "y1": 155, "x2": 672, "y2": 455}
    roi = frame_bgra[int(bx["y1"]) : int(bx["y2"]), int(bx["x1"]) : int(bx["x2"])]
    resized = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    yy = np.arange(size, dtype=np.int32)[:, None] // 14
    xx = np.arange(size, dtype=np.int32)[None, :] // 14
    bg = np.empty((size, size, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (249, 244, 245)
    bg[~even] = (238, 232, 236)
    alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
    comp = (resized[:, :, :3].astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    cv2.rectangle(comp, (0, size - 24), (size, size), (48, 32, 29), -1)
    cv2.putText(comp, label, (8, size - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
    return comp


def build_v2_contact_sheet_and_webp(demo_dir: Path, assets: dict[str, Any], manifest: dict[str, Any]) -> None:
    rows_spec = [
        [
            ("NEUTRAL: OPEN+TALK", {"expression": "neutral", "mouthOpen": 0.72}),
            ("NEUTRAL: BLINK 0.45", {"expression": "neutral", "eyeOpenL": 0.45, "eyeOpenR": 0.45, "mouthOpen": 0.0}),
            ("NEUTRAL: CLOSED", {"expression": "neutral", "eyeOpenL": 0.0, "eyeOpenR": 0.0, "mouthOpen": 0.0}),
            ("NEUTRAL: VOWEL I", {"expression": "neutral", "mouthOpen": 0.36, "mouthWidth": 1.28, "mouthSmile": 0.7}),
            ("NEUTRAL: VOWEL U", {"expression": "neutral", "mouthOpen": 0.46, "mouthWidth": 0.56, "mouthSmile": 0.0}),
        ],
        [
            ("HAPPY: PRESET OPEN", {"expression": "happy", "mouthOpen": 0.88}),
            ("HAPPY: BLINK 0.45", {"expression": "happy", "eyeOpenL": 0.45, "eyeOpenR": 0.45, "mouthOpen": 0.72}),
            ("HAPPY: SMILE CLOSED", {"expression": "happy", "eyeOpenL": 0.0, "eyeOpenR": 0.0, "eyeSmile": 1.0, "mouthOpen": 0.85}),
            ("HAPPY: VOWEL I", {"expression": "happy", "mouthOpen": 0.50, "mouthWidth": 1.22, "mouthSmile": 0.3}),
            ("HAPPY: WINK+GAZE R", {"expression": "happy", "eyeOpenL": 0.0, "eyeOpenR": 1.0, "gazeX": 1.0, "mouthOpen": 0.80, "headTiltDeg": -4.5}),
        ],
        [
            ("ANGRY: PRESET OPEN", {"expression": "angry", "mouthOpen": 0.86}),
            ("ANGRY: BLINK 0.45", {"expression": "angry", "eyeOpenL": 0.45, "eyeOpenR": 0.45, "mouthOpen": 0.78}),
            ("ANGRY: GAZE L", {"expression": "angry", "gazeX": -0.9, "mouthOpen": 0.86}),
            ("ANGRY: SMALL MOUTH", {"expression": "angry", "mouthOpen": 0.36, "mouthWidth": 0.90}),
            ("ANGRY: Z35 + TILT", {"expression": "angry", "eyebrowMode": "behind_front_hair", "mouthOpen": 0.86, "headTiltDeg": -4.0}),
        ],
        [
            ("TROUBLED: PRESET OPEN", {"expression": "troubled", "mouthOpen": 0.84}),
            ("TROUBLED: BLINK 0.45", {"expression": "troubled", "eyeOpenL": 0.45, "eyeOpenR": 0.45, "mouthOpen": 0.72}),
            ("TROUBLED: GAZE R", {"expression": "troubled", "gazeX": 0.9, "gazeY": 0.4, "mouthOpen": 0.82}),
            ("TROUBLED: CLOSED MOUTH", {"expression": "troubled", "mouthOpen": 0.0}),
            ("TROUBLED: TILT", {"expression": "troubled", "mouthOpen": 0.80, "headTiltDeg": 5.5}),
        ],
        [
            ("SURPRISED: PRESET", {"expression": "surprised", "mouthOpen": 0.88}),
            ("SURPRISED: BLINK 0.45", {"expression": "surprised", "eyeOpenL": 0.45, "eyeOpenR": 0.45, "mouthOpen": 0.82}),
            ("SURPRISED: GAZE UP", {"expression": "surprised", "gazeY": -0.9, "mouthOpen": 0.90}),
            ("RICH NO-FACE BASE", {"nofaceOnly": True}),
            (
                ("LITE: HALF+WIDE", {"mode": "lite", "liteEye": "half", "liteMouth": "wide"})
                if manifest.get("hasLite", True)
                else ("NEUTRAL: WINK R", {"expression": "neutral", "eyeOpenL": 0.0, "eyeOpenR": 1.0, "mouthOpen": 0.45})
            ),
        ],
    ]

    card_size = 210
    face_crop_box = manifest.get("faceCardCrop")
    gap_x = np.full((card_size, 8, 3), (255, 255, 255), dtype=np.uint8)
    row_imgs: list[np.ndarray] = []
    for row in rows_spec:
        cards: list[np.ndarray] = []
        for idx, (lbl, spec) in enumerate(row):
            frame = render_v2_frame(assets, manifest, spec)
            if idx > 0:
                cards.append(gap_x)
            cards.append(_crop_card(frame, lbl, card_size, crop_box=face_crop_box))
        row_imgs.append(np.hstack(cards))

    hgap = np.full((10, row_imgs[0].shape[1], 3), (255, 255, 255), dtype=np.uint8)
    header = np.full((54, row_imgs[0].shape[1], 3), (255, 255, 255), dtype=np.uint8)
    cv2.putText(header, "DEMO V2: 5-PRESET EXPRESSION GENERATION -> SEETHROUGH RIG + ANIMATION", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (48, 32, 29), 2, cv2.LINE_AA)
    cv2.putText(header, "Neutral / Happy / Angry / Troubled / Surprised real SeeThrough parts + Shared Pixel-locked Base", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (110, 85, 80), 1, cv2.LINE_AA)
    sheet_parts = [header]
    for r_idx, r_img in enumerate(row_imgs):
        if r_idx > 0:
            sheet_parts.append(hgap)
        sheet_parts.append(r_img)
    sheet = np.vstack(sheet_parts)
    save_png_atomic(demo_dir / "morph_v2_contact_sheet.png", sheet)

    # 5 表情巡回アニメーション WebP（60 フレーム・各表情でおしゃべり＋瞬き＋視線＋首かしげ）
    pil_frames: list[Image.Image] = []
    total_frames = 60
    available = manifest["availablePresets"]
    for idx in range(total_frames):
        t = idx / total_frames
        seg = min(len(available) - 1, int(t * len(available)))
        local_t = (t * len(available)) - seg
        expr = available[seg]

        blink_val = 1.0
        dist = abs(local_t - 0.52)
        if dist < 0.16:
            blink_val = max(0.0, (dist / 0.16 - 0.22) / 0.78)
        mouth_val = max(0.0, 0.56 + 0.36 * math.sin(local_t * math.pi * 4.0)) if 0.08 < local_t < 0.92 else 0.0
        w_val = 0.88 + 0.16 * math.cos(local_t * math.pi * 2.0)
        tilt = (5.0 if expr == "troubled" else -3.5 if expr == "angry" else 3.0) * math.sin(t * math.pi * 2.0)
        gaze_x = 0.7 * math.sin(t * math.pi * 4.0)

        frame = render_v2_frame(
            assets,
            manifest,
            {
                "mode": "rich",
                "expression": expr,
                "eyeOpenL": blink_val,
                "eyeOpenR": blink_val,
                "eyeSmile": 0.0,
                "gazeX": gaze_x,
                "mouthOpen": mouth_val,
                "mouthWidth": w_val,
                "mouthSmile": 0.0,
                "eyebrowY": 0.0,
                "headTiltDeg": tilt,
                "eyebrowMode": "sandwich_translucent",
                "eyebrowOpacity": 0.78,
            },
        )
        card = _crop_card(frame, f"PRESET: {expr.upper()} ({idx + 1}/{total_frames})", 340, crop_box=face_crop_box)
        pil_frames.append(Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGR2RGB)))

    pil_frames[0].save(
        demo_dir / "morph_v2_preview.webp",
        save_all=True,
        append_images=pil_frames[1:],
        duration=85,
        loop=0,
        lossless=False,
        quality=92,
    )


def _crop_fullbody_card(frame_bgra: np.ndarray, label: str, width: int = 290, height: int = 362) -> np.ndarray:
    """全身 1024x1280 フレームを市松模様背景＋ラベル帯付きカードへ描画する。"""
    resized = cv2.resize(frame_bgra, (width, height), interpolation=cv2.INTER_AREA)
    yy = np.arange(height, dtype=np.int32)[:, None] // 14
    xx = np.arange(width, dtype=np.int32)[None, :] // 14
    bg = np.empty((height, width, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (249, 244, 245)
    bg[~even] = (238, 232, 236)
    alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
    comp = (resized[:, :, :3].astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    cv2.rectangle(comp, (0, height - 26), (width, height), (48, 32, 29), -1)
    font_scale = 0.37 if len(label) >= 22 else 0.42
    cv2.putText(comp, label, (8, height - 8), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return comp


def build_fullbody_contact_sheet_and_webp(demo_dir: Path, assets: dict[str, Any], manifest: dict[str, Any]) -> None:
    """全身多関節リグ（方式A 2ボーン肘曲げ＆方式B 差し替え腕比較）8 パネルとループ WebP を出力する。"""
    cards_spec = [
        ("IDLE (BASE)", {"expression": "neutral", "mouthOpen": 0.0}),
        (
            "WAVE: METHOD A (2-BONE)",
            {
                "expression": "happy",
                "mouthOpen": 0.85,
                "armMode": "method_a",
                "armRDeg": 42.0,
                "armRElbowDeg": 86.0,
                "armLDeg": -6.0,
                "armLElbowDeg": 16.0,
                "wingFlapDeg": 12.0,
                "headTiltDeg": -5.0,
                "bodyTiltDeg": 2.0,
                "hairSwayDeg": -3.0,
                "skirtSwayDeg": 2.5,
            },
        ),
        (
            "WAVE: METHOD B (SWAP PALM)",
            {
                "expression": "happy",
                "mouthOpen": 0.85,
                "armMode": "method_b",
                "armRWaveDeg": -6.0,
                "armLDeg": -6.0,
                "armLElbowDeg": 16.0,
                "wingFlapDeg": 12.0,
                "headTiltDeg": -5.0,
                "bodyTiltDeg": 2.0,
                "hairSwayDeg": -3.0,
                "skirtSwayDeg": 2.5,
            },
        ),
        (
            "JOY (ELBOW BEND)",
            {
                "expression": "happy",
                "mouthOpen": 0.90,
                "bodyOffsetY": -18.0,
                "breathScale": 0.012,
                "armRDeg": 36.0,
                "armRElbowDeg": 60.0,
                "armLDeg": -36.0,
                "armLElbowDeg": -60.0,
                "wingFlapDeg": 18.0,
                "skirtSwayDeg": 5.0,
                "legRDeg": 5.0,
                "legLDeg": -5.0,
            },
        ),
        (
            "ANGRY (ELBOWS OUT)",
            {
                "expression": "angry",
                "mouthOpen": 0.86,
                "bodyTiltDeg": -2.5,
                "headTiltDeg": -4.0,
                "armRDeg": 22.0,
                "armRElbowDeg": -46.0,
                "armLDeg": -22.0,
                "armLElbowDeg": 46.0,
                "wingFlapDeg": -10.0,
                "skirtSwayDeg": -2.0,
            },
        ),
        (
            "TROUBLED (DROOP)",
            {
                "expression": "troubled",
                "mouthOpen": 0.82,
                "bodyOffsetY": 6.0,
                "bodyTiltDeg": 3.5,
                "headTiltDeg": 6.5,
                "armRDeg": -4.0,
                "armRElbowDeg": -20.0,
                "armLDeg": 4.0,
                "armLElbowDeg": 20.0,
                "wingFlapDeg": -6.0,
                "hairSwayDeg": 4.5,
            },
        ),
        (
            "SURPRISED (ELBOWS UP)",
            {
                "expression": "surprised",
                "mouthOpen": 0.90,
                "bodyOffsetY": -14.0,
                "armRDeg": 28.0,
                "armRElbowDeg": 66.0,
                "armLDeg": -28.0,
                "armLElbowDeg": -66.0,
                "wingFlapDeg": 16.0,
                "legRDeg": 4.0,
                "legLDeg": -4.0,
            },
        ),
        ("EXPLODED PARTS VIEW", {"expression": "neutral", "mouthOpen": 0.45, "exploded": True}),
    ]

    cw, ch = 290, 362
    gap_x = np.full((ch, 8, 3), (255, 255, 255), dtype=np.uint8)
    rendered_cards: list[np.ndarray] = []
    for lbl, spec in cards_spec:
        frame = render_v2_frame(assets, manifest, spec)
        rendered_cards.append(_crop_fullbody_card(frame, lbl, cw, ch))

    row1 = np.hstack([rendered_cards[0], gap_x, rendered_cards[1], gap_x, rendered_cards[2], gap_x, rendered_cards[3]])
    row2 = np.hstack([rendered_cards[4], gap_x, rendered_cards[5], gap_x, rendered_cards[6], gap_x, rendered_cards[7]])
    hgap = np.full((10, row1.shape[1], 3), (255, 255, 255), dtype=np.uint8)
    header = np.full((54, row1.shape[1], 3), (255, 255, 255), dtype=np.uint8)
    cv2.putText(header, "FULL-BODY RIG: METHOD A (2-BONE ELBOW MESH) VS METHOD B (GENERATED WAVE ARM)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (48, 32, 29), 2, cv2.LINE_AA)
    cv2.putText(header, "2-Bone Shoulder+Elbow Skinning across all actions + Open-Palm Replacement Wave Arm Comparison", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 85, 80), 1, cv2.LINE_AA)
    save_png_atomic(demo_dir / "fullbody_rig_contact_sheet.png", np.vstack([header, row1, hgap, row2]))

    # 全身アニメーション WebP（6 アクション巡回: Method A と Method B の比較入り）
    pil_frames: list[Image.Image] = []
    total_frames = 72
    actions = ("idle", "wave_a", "wave_b", "angry_act", "sad_act", "shock_act")
    expr_for = {
        "idle": "neutral",
        "wave_a": "happy",
        "wave_b": "happy",
        "angry_act": "angry",
        "sad_act": "troubled",
        "shock_act": "surprised",
    }
    for idx in range(total_frames):
        t = idx / total_frames
        seg = min(len(actions) - 1, int(t * len(actions)))
        lt = (t * len(actions)) - seg
        act = actions[seg]
        expr = expr_for[act]

        blink_val = 1.0
        dist = abs(lt - 0.5)
        if dist < 0.16:
            blink_val = max(0.0, (dist / 0.16 - 0.22) / 0.78)
        mouth_val = max(0.0, 0.56 + 0.36 * math.sin(lt * math.pi * 4.0)) if 0.08 < lt < 0.92 else 0.0
        breath = 0.010 * math.sin(t * math.pi * 6.0)
        wing_flap = (14.0 if act in ("wave_a", "wave_b", "shock_act") else 7.0) * math.sin(lt * math.pi * 4.0)
        arm_mode = "method_a"
        arm_r, arm_l, arm_r_el, arm_l_el, arm_r_wave = 0.0, 0.0, 0.0, 0.0, 0.0
        body_y, body_tilt, head_tilt, skirt, hair, leg_r, leg_l = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        if act == "wave_a":
            arm_r = 40.0 + 6.0 * math.sin(lt * math.pi * 4.0)
            arm_r_el = 80.0 + 18.0 * math.sin(lt * math.pi * 4.0)
            arm_l = -6.0
            arm_l_el = 16.0
            body_y = -6.0 * abs(math.sin(lt * math.pi * 2.0))
            head_tilt = -5.0 * math.sin(lt * math.pi * 2.0)
            skirt = 3.0 * math.sin(lt * math.pi * 4.0)
        elif act == "wave_b":
            arm_mode = "method_b"
            arm_r_wave = 11.0 * math.sin(lt * math.pi * 4.0)
            arm_l = -6.0
            arm_l_el = 16.0
            body_y = -6.0 * abs(math.sin(lt * math.pi * 2.0))
            head_tilt = -5.0 * math.sin(lt * math.pi * 2.0)
            skirt = 3.0 * math.sin(lt * math.pi * 4.0)
        elif act == "angry_act":
            arm_r = 22.0 + 3.0 * math.sin(lt * math.pi * 6.0)
            arm_r_el = -46.0 - 4.0 * math.sin(lt * math.pi * 6.0)
            arm_l = -22.0 - 3.0 * math.sin(lt * math.pi * 6.0)
            arm_l_el = 46.0 + 4.0 * math.sin(lt * math.pi * 6.0)
            body_tilt = -2.5
            head_tilt = -3.5
            wing_flap = -8.0 + 3.0 * math.sin(lt * math.pi * 6.0)
        elif act == "sad_act":
            body_y = 5.0
            body_tilt = 3.0
            head_tilt = 6.0
            arm_r = -4.0
            arm_r_el = -20.0
            arm_l = 4.0
            arm_l_el = 20.0
            hair = 4.0 * math.sin(lt * math.pi * 2.0)
        elif act == "shock_act":
            hop = abs(math.sin(lt * math.pi * 2.0))
            body_y = -15.0 * hop
            arm_r = 28.0 * hop
            arm_r_el = 66.0 * hop
            arm_l = -28.0 * hop
            arm_l_el = -66.0 * hop
            leg_r = 4.0 * hop
            leg_l = -4.0 * hop

        frame = render_v2_frame(
            assets,
            manifest,
            {
                "mode": "rich",
                "expression": expr,
                "eyeOpenL": blink_val,
                "eyeOpenR": blink_val,
                "mouthOpen": mouth_val,
                "bodyOffsetY": body_y,
                "breathScale": breath,
                "bodyTiltDeg": body_tilt,
                "headTiltDeg": head_tilt,
                "armMode": arm_mode,
                "armRDeg": arm_r,
                "armLDeg": arm_l,
                "armRElbowDeg": arm_r_el,
                "armLElbowDeg": arm_l_el,
                "armRWaveDeg": arm_r_wave,
                "wingFlapDeg": wing_flap,
                "skirtSwayDeg": skirt,
                "hairSwayDeg": hair,
                "legRDeg": leg_r,
                "legLDeg": leg_l,
            },
        )
        card = _crop_fullbody_card(frame, f"ACTION: {act.upper()} ({idx + 1}/{total_frames})", 304, 380)
        pil_frames.append(Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGR2RGB)))

    pil_frames[0].save(
        demo_dir / "fullbody_rig_preview.webp",
        save_all=True,
        append_images=pil_frames[1:],
        duration=85,
        loop=0,
        lossless=False,
        quality=92,
    )


def build_demo_v2_html(demo_dir: Path, assets: dict[str, Any], manifest: dict[str, Any]) -> None:
    """全 5 表情＋全身 10 パーツ多関節アニメ＆Lite 比較付き HTML を生成する。"""
    embedded: dict[str, str] = {k: _to_data_uri(arr) for k, arr in assets["common"].items()}
    for pname, pmap in assets["presets"].items():
        for pkey, arr in pmap.items():
            embedded[f"preset:{pname}:{pkey}"] = _to_data_uri(arr)
    for bkey, arr in assets["bodyParts"].items():
        embedded[f"body:{bkey}"] = _to_data_uri(arr)

    payload = json.dumps({"manifest": manifest, "images": embedded}, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>tonarice — 表情別「開眼＋開口」→ See-Through アニメ統合デモ v2</title>
<style>
  :root {{
    --bg: #f6f2f5;
    --panel: #ffffff;
    --ink: #30201d;
    --muted: #76615d;
    --accent: #e45d8b;
    --accent-soft: #fdecf2;
    --border: #e5dce0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif;
    background: var(--bg);
    color: var(--ink);
    display: flex;
    min-height: 100vh;
  }}
  .stage-wrap {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 20px;
    gap: 10px;
  }}
  .stage-header {{ text-align: center; }}
  .stage-header h1 {{ margin: 0 0 4px; font-size: 18px; }}
  .stage-header p {{ margin: 0; font-size: 12px; color: var(--muted); }}
  canvas#stage {{
    background-image:
      linear-gradient(45deg, #eee8ed 25%, transparent 25%),
      linear-gradient(-45deg, #eee8ed 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #eee8ed 75%),
      linear-gradient(-45deg, transparent 75%, #eee8ed 75%);
    background-size: 24px 24px;
    background-position: 0 0, 0 12px, 12px -12px, -12px 0;
    background-color: #faf7f9;
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 10px 28px rgba(48, 32, 29, 0.08);
    max-width: 100%;
    height: auto;
    cursor: crosshair;
  }}
  .btn-grid.scales {{ grid-template-columns: repeat(4, 1fr); }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }}
  .active-rig-badge {{
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid #f4c2d3;
    padding: 5px 12px;
    border-radius: 999px;
  }}
  .size-badge {{
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    background: #fff;
    border: 1px solid var(--border);
    padding: 5px 12px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }}
  .controls {{
    width: 410px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 16px;
    overflow-y: auto;
    max-height: 100vh;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .mode-tabs {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    background: #f3edf0;
    padding: 4px;
    border-radius: 10px;
  }}
  .mode-tabs button {{
    border: none;
    background: transparent;
    padding: 8px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    color: var(--muted);
  }}
  .mode-tabs button.active {{
    background: #fff;
    color: var(--accent);
    box-shadow: 0 2px 6px rgba(0,0,0,0.08);
  }}
  .section {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px;
  }}
  .section h2 {{
    margin: 0 0 8px;
    font-size: 13px;
    display: flex;
    justify-content: space-between;
  }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  .btn-grid.vowels {{ grid-template-columns: repeat(6, 1fr); }}
  button.ctrl {{
    border: 1px solid var(--border);
    background: #fff;
    color: var(--ink);
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  button.ctrl:hover {{ border-color: var(--accent); background: var(--accent-soft); }}
  button.ctrl.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .toggle-row {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; }}
  .toggle-row label {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }}
  .slider-row {{
    display: grid;
    grid-template-columns: 106px 1fr 44px;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 6px;
  }}
  .slider-row:last-child {{ margin-bottom: 0; }}
  .slider-row input[type=range] {{ width: 100%; accent-color: var(--accent); }}
  .slider-val {{ text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .hint {{ font-size: 11px; color: var(--muted); margin: 4px 0 0; line-height: 1.45; }}
</style>
</head>
<body>
<div class="stage-wrap">
  <div class="stage-header">
    <h1>表情プリセット別「開眼＋開口」→ See-Through 統合デモ v2</h1>
    <p>各表情専用に生成・SeeThrough分解した目・眉・口パーツを共通原画ベース上へ切替合成</p>
  </div>
  <canvas id="stage" width="640" height="720"></canvas>
  <div class="badge-row">
    <div id="rigBadge" class="active-rig-badge">全身リグ + SeeThrough (neutral)</div>
    <div id="sizeBadge" class="size-badge">表示: 100% (全身中央) | 全身 576×720 px | 顔幅 101 px</div>
  </div>
</div>

<div class="controls">
  <div class="mode-tabs">
    <button id="tabRich" class="active" onclick="setRenderMode('rich')">Rich v2 (全身リグ＋表情)</button>
    <button id="tabLite" onclick="setRenderMode('lite')">Lite (原画＋局所4枚差分)</button>
  </div>

  <div id="litePanel" class="section" style="display:none;">
    <h2>Lite トラック切替（マスク外差分 0.000）</h2>
    <div style="margin-bottom:8px;">
      <div style="font-size:12px;font-weight:600;margin-bottom:4px;">目トラック (160ms 瞬き)</div>
      <div class="btn-grid">
        <button class="ctrl active" id="leOpen" onclick="setLite('eye','open')">開眼(原画)</button>
        <button class="ctrl" id="leHalf" onclick="setLite('eye','half')">半目</button>
        <button class="ctrl" id="leClosed" onclick="setLite('eye','closed')">閉じ目</button>
      </div>
    </div>
    <div>
      <div style="font-size:12px;font-weight:600;margin-bottom:4px;">口トラック</div>
      <div class="btn-grid">
        <button class="ctrl active" id="lmClosed" onclick="setLite('mouth','closed')">閉口(原画)</button>
        <button class="ctrl" id="lmSmall" onclick="setLite('mouth','small')">小開</button>
        <button class="ctrl" id="lmWide" onclick="setLite('mouth','wide')">大開</button>
      </div>
    </div>
  </div>

  <div id="richPresets" class="section">
    <h2>表情プリセット（専用 See-Through リグ切替）</h2>
    <div class="btn-grid">
      <button class="ctrl active" id="p_neutral" onclick="applyPreset('neutral')">通常</button>
      <button class="ctrl" id="p_happy" onclick="applyPreset('happy')">笑顔(開眼)</button>
      <button class="ctrl" id="p_angry" onclick="applyPreset('angry')">怒り</button>
      <button class="ctrl" id="p_troubled" onclick="applyPreset('troubled')">困り</button>
      <button class="ctrl" id="p_surprised" onclick="applyPreset('surprised')">驚き</button>
      <button class="ctrl" id="p_happy_closed" onclick="applyPreset('happy_closed')">笑顔閉じ</button>
      <button class="ctrl" id="p_wink" onclick="applyPreset('wink')">自然ウィンク</button>
      <button class="ctrl" id="p_noface" onclick="applyPreset('noface')" style="grid-column:span 2;">のっぺらぼう確認</button>
    </div>
  </div>

  <div class="section">
    <h2>母音テスト（選択中表情の開口パーツ変形）</h2>
    <div class="btn-grid vowels">
      <button class="ctrl" onclick="setVowel('closed')">閉</button>
      <button class="ctrl" onclick="setVowel('a')">あ</button>
      <button class="ctrl" onclick="setVowel('i')">い</button>
      <button class="ctrl" onclick="setVowel('u')">う</button>
      <button class="ctrl" onclick="setVowel('e')">え</button>
      <button class="ctrl" onclick="setVowel('o')">お</button>
    </div>
  </div>

  <div id="richActions" class="section">
    <h2>全身アクションプリセット（体＋表情連動）</h2>
    <div id="actionBtnGrid" class="btn-grid">
      <button class="ctrl active" id="a_idle" onclick="applyBodyAction('idle')">待機(呼吸)</button>
      <button class="ctrl" id="a_wave" onclick="applyBodyAction('wave')">手を振る</button>
      <button class="ctrl" id="a_joy" onclick="applyBodyAction('joy')">喜び</button>
      <button class="ctrl" id="a_angry_act" onclick="applyBodyAction('angry_act')">おこ</button>
      <button class="ctrl" id="a_sad_act" onclick="applyBodyAction('sad_act')">しょんぼり</button>
      <button class="ctrl" id="a_shock_act" onclick="applyBodyAction('shock_act')">びっくり</button>
      <button class="ctrl" id="a_manual" onclick="applyBodyAction('manual')" style="grid-column:span 3;">手動スライダー固定</button>
    </div>
    <div style="margin-top:8px;padding-top:8px;border-top:1px dashed var(--border);">
      <div style="font-size:12px;font-weight:700;margin-bottom:5px;">腕アニメーション方式（比較切替）</div>
      <div class="btn-grid" style="grid-template-columns:1fr 1fr;">
        <button class="ctrl active" id="armModeA" onclick="setArmMode('method_a')">方式A: 2ボーン肘曲げ (既定)</button>
        <button class="ctrl" id="armModeB" onclick="setArmMode('method_b')">方式B: 差し替え腕 (パー)</button>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>表示サイズ・拡大率（チャット縮小〜顔アップ）</h2>
    <div class="btn-grid scales" style="margin-bottom:8px;">
      <button class="ctrl" id="z_face" onclick="setViewPreset('face', 250, true)">顔アップ(250%)</button>
      <button class="ctrl active" id="z_body" onclick="setViewPreset('body', 100, false)">全身(100%)</button>
      <button class="ctrl" id="z_chat" onclick="setViewPreset('chat', 55, false)">チャット中(55%)</button>
      <button class="ctrl" id="z_mini" onclick="setViewPreset('mini', 35, false)">チャット小(35%)</button>
    </div>
    <div class="slider-row"><span>拡大率 (%)</span><input id="sViewScale" type="range" min="20" max="300" step="5" value="100"><span class="slider-val" id="vViewScale">100%</span></div>
    <div class="slider-row"><span>縦位置調整</span><input id="sViewOffsetY" type="range" min="-300" max="300" step="5" value="0"><span class="slider-val" id="vViewOffsetY">0px</span></div>
    <div class="toggle-row" style="margin-top:6px;">
      <label><input type="checkbox" id="focusFace" autocomplete="off"> 顔中心フォーカス（OFFで全身中央）</label>
    </div>
  </div>

  <div id="richBodyControls" class="section">
    <h2>体パーツ関節＆分解確認</h2>
    <div class="slider-row"><span>体上下 (px)</span><input id="sBodyY" type="range" min="-30" max="20" step="1" value="0"><span class="slider-val" id="vBodyY">0</span></div>
    <div class="slider-row"><span>上半身傾き(°)</span><input id="sBodyTilt" type="range" min="-15" max="15" step="0.5" value="0"><span class="slider-val" id="vBodyTilt">0.0</span></div>
    <div class="slider-row"><span>右腕回転 (°)</span><input id="sArmR" type="range" min="-40" max="90" step="1" value="0"><span class="slider-val" id="vArmR">0</span></div>
    <div class="slider-row"><span>右肘曲げ (°)</span><input id="sArmRElbow" type="range" min="-60" max="115" step="1" value="0"><span class="slider-val" id="vArmRElbow">0</span></div>
    <div class="slider-row"><span>左腕回転 (°)</span><input id="sArmL" type="range" min="-90" max="40" step="1" value="0"><span class="slider-val" id="vArmL">0</span></div>
    <div class="slider-row"><span>左肘曲げ (°)</span><input id="sArmLElbow" type="range" min="-115" max="60" step="1" value="0"><span class="slider-val" id="vArmLElbow">0</span></div>
    <div class="slider-row"><span>羽ばたき (°)</span><input id="sWingFlap" type="range" min="-25" max="25" step="1" value="0"><span class="slider-val" id="vWingFlap">0</span></div>
    <div class="slider-row"><span>スカート揺れ</span><input id="sSkirt" type="range" min="-15" max="15" step="0.5" value="0"><span class="slider-val" id="vSkirt">0.0</span></div>
    <div class="slider-row"><span>後ろ髪揺れ</span><input id="sHairSway" type="range" min="-15" max="15" step="0.5" value="0"><span class="slider-val" id="vHairSway">0.0</span></div>
    <div class="slider-row"><span>右脚回転 (°)</span><input id="sLegR" type="range" min="-20" max="20" step="0.5" value="0"><span class="slider-val" id="vLegR">0.0</span></div>
    <div class="slider-row"><span>左脚回転 (°)</span><input id="sLegL" type="range" min="-20" max="20" step="0.5" value="0"><span class="slider-val" id="vLegL">0.0</span></div>
    <div class="toggle-row" style="margin-top:8px;">
      <label><input type="checkbox" id="chkExploded" autocomplete="off"> パーツ分解ビュー(爆発図)</label>
      <label><input type="checkbox" id="visWings" autocomplete="off" checked> 羽根</label>
      <label><input type="checkbox" id="visBackHair" autocomplete="off" checked> 後ろ髪</label>
      <label><input type="checkbox" id="visLegs" autocomplete="off" checked> 両脚</label>
      <label><input type="checkbox" id="visArms" autocomplete="off" checked> 両腕</label>
      <label><input type="checkbox" id="visSkirt" autocomplete="off" checked> スカート</label>
      <label><input type="checkbox" id="visTorso" autocomplete="off" checked> 胴体</label>
      <label><input type="checkbox" id="visNeck" autocomplete="off" checked> 首</label>
      <label><input type="checkbox" id="visHead" autocomplete="off" checked> 頭・表情</label>
    </div>
  </div>

  <div class="section">
    <h2>自動アニメーション</h2>
    <div class="toggle-row">
      <label><input type="checkbox" id="autoCycle" autocomplete="off"> 全表情自動巡回</label>
      <label><input type="checkbox" id="autoBlink" autocomplete="off" checked> 自動瞬き</label>
      <label><input type="checkbox" id="autoTalk" autocomplete="off" checked> おしゃべり口パク</label>
      <label><input type="checkbox" id="mouseGaze" autocomplete="off" checked> マウス視線追従</label>
      <label><input type="checkbox" id="idleSway" autocomplete="off" checked> 首ゆれ呼吸</label>
    </div>
  </div>

  <div id="richSliders" class="section">
    <h2>微調整パラメータ</h2>
    <div class="slider-row"><span>左目開閉</span><input id="sEyeL" type="range" min="0" max="1" step="0.01" value="1"><span class="slider-val" id="vEyeL">1.00</span></div>
    <div class="slider-row"><span>右目開閉</span><input id="sEyeR" type="range" min="0" max="1" step="0.01" value="1"><span class="slider-val" id="vEyeR">1.00</span></div>
    <div class="slider-row"><span>笑顔アーチ閉じ</span><input id="sEyeSmile" type="range" min="0" max="1" step="0.01" value="0"><span class="slider-val" id="vEyeSmile">0.00</span></div>
    <div class="slider-row"><span>口の開き</span><input id="sMouthOpen" type="range" min="0" max="1" step="0.01" value="0"><span class="slider-val" id="vMouthOpen">0.00</span></div>
    <div class="slider-row"><span>口の幅</span><input id="sMouthWidth" type="range" min="0.5" max="1.35" step="0.01" value="1"><span class="slider-val" id="vMouthWidth">1.00</span></div>
    <div class="slider-row"><span>口角微調整</span><input id="sMouthSmile" type="range" min="-1" max="1" step="0.02" value="0"><span class="slider-val" id="vMouthSmile">0.00</span></div>
    <div class="slider-row"><span>眉 上下</span><input id="sBrowY" type="range" min="-10" max="10" step="0.5" value="0"><span class="slider-val" id="vBrowY">0.0</span></div>
    <div class="slider-row"><span>眉 角度</span><input id="sBrowAng" type="range" min="-20" max="20" step="0.5" value="0"><span class="slider-val" id="vBrowAng">0.0</span></div>
    <div class="slider-row"><span>透け眉 濃さ</span><input id="sBrowOp" type="range" min="0.2" max="1" step="0.02" value="0.78"><span class="slider-val" id="vBrowOp">0.78</span></div>
    <div class="slider-row"><span>首かしげ (°)</span><input id="sTilt" type="range" min="-12" max="12" step="0.5" value="0"><span class="slider-val" id="vTilt">0.0</span></div>
  </div>

  <div id="richBrows" class="section">
    <h2>眉毛レイヤー配置（前髪サンドイッチ）</h2>
    <div class="toggle-row" style="flex-direction:column;gap:5px;">
      <label><input type="radio" name="browMode" value="sandwich_translucent" checked> 透け眉オーバーレイ (z=50 / 前髪の上)</label>
      <label><input type="radio" name="browMode" value="behind_front_hair"> 前髪裏 (z=35 / 前髪の奥)</label>
    </div>
  </div>
</div>

<script>
const RIG_DATA = {payload};
const M = RIG_DATA.manifest;
const IMGS = {{}};
const totalImgCount = Object.keys(RIG_DATA.images).length;
let readyCount = 0;
let renderMode = "rich";
let currentExpression = "neutral";
let currentAction = "idle";
let armMode = "method_a";
let actionStartTs = performance.now();
let viewScalePct = 100;
let viewOffsetY = 0;
const liteState = {{ eye: "open", mouth: "closed" }};
const ARM_MESH_CACHE = {{}};

function setViewPreset(btnKey, pct, faceFocus) {{
  viewScalePct = pct;
  viewOffsetY = 0;
  document.getElementById("sViewScale").value = String(pct);
  document.getElementById("vViewScale").textContent = `${{pct}}%`;
  document.getElementById("sViewOffsetY").value = "0";
  document.getElementById("vViewOffsetY").textContent = "0px";
  document.getElementById("focusFace").checked = faceFocus;
  ["face", "body", "chat", "mini"].forEach((k) => {{
    const el = document.getElementById("z_" + k);
    if (el) el.classList.toggle("active", k === btnKey);
  }});
}}

document.getElementById("sViewScale").addEventListener("input", (ev) => {{
  viewScalePct = parseFloat(ev.target.value);
  document.getElementById("vViewScale").textContent = `${{viewScalePct}}%`;
  ["face", "body", "chat", "mini"].forEach((k) => {{
    const el = document.getElementById("z_" + k);
    if (el) el.classList.remove("active");
  }});
}});
document.getElementById("sViewOffsetY").addEventListener("input", (ev) => {{
  viewOffsetY = parseFloat(ev.target.value);
  document.getElementById("vViewOffsetY").textContent = `${{viewOffsetY}}px`;
}});

const state = {{
  eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0,
  mouthOpen: 0, mouthWidth: 1, mouthSmile: 0,
  eyebrowY: 0, eyebrowAngle: 0, eyebrowOpacity: 0.78,
  headTiltDeg: 0, gazeX: 0, gazeY: 0, nofaceOnly: false,
  bodyOffsetY: 0, bodyTiltDeg: 0, armRDeg: 0, armRElbowDeg: 0, armLDeg: 0, armLElbowDeg: 0,
  wingFlapDeg: 0, skirtSwayDeg: 0, hairSwayDeg: 0, legRDeg: 0, legLDeg: 0,
}};

const stage = document.getElementById("stage");
const ctx = stage.getContext("2d");
const headBuf = document.createElement("canvas");
headBuf.width = M.canvas.width;
headBuf.height = M.canvas.height;
const hctx = headBuf.getContext("2d");

const eyeClipCanvas = document.createElement("canvas");
eyeClipCanvas.width = 240;
eyeClipCanvas.height = 240;
const ectx = eyeClipCanvas.getContext("2d");

const target = {{ ...state }};
const mousePos = {{ gx: 0, gy: 0 }};

// ブラウザのリロード時フォーム状態復元でチェックボックス位置ズレが起きないよう初期状態へリセットする
document.querySelectorAll("input").forEach((el) => {{
  el.setAttribute("autocomplete", "off");
  if (el.type === "checkbox" || el.type === "radio") el.checked = el.defaultChecked;
  else el.value = el.defaultValue;
}});

function pImg(expr, key) {{
  return IMGS[`preset:${{expr}}:${{key}}`] || IMGS[`preset:neutral:${{key}}`];
}}
function pBox(expr, key) {{
  const map = M.presetParts[expr] || M.presetParts.neutral;
  return map[key] || M.presetParts.neutral[key];
}}

function updateRigBadge() {{
  if (renderMode === "lite") {{
    document.getElementById("rigBadge").textContent = "使用パーツ: Lite (原画＋局所4枚差分)";
    return;
  }}
  if (target.nofaceOnly) {{
    document.getElementById("rigBadge").textContent = "のっぺらぼうベース (head_noface + front_hair)";
    return;
  }}
  const modeLabel = armMode === "method_b" ? "方式B: 差し替えパー" : "方式A: 2ボーン肘";
  document.getElementById("rigBadge").textContent = `全身リグ + SeeThrough (${{currentExpression}} / ${{currentAction}} / ${{modeLabel}})`;
}}

function setArmMode(m) {{
  const hasWave = Boolean(M.hasWaveArm && IMGS["body:arm_r_wave"]);
  armMode = (m === "method_b" && hasWave) ? "method_b" : "method_a";
  document.getElementById("armModeA").classList.toggle("active", armMode === "method_a");
  document.getElementById("armModeB").classList.toggle("active", armMode === "method_b");
  if (armMode === "method_b" && currentAction !== "wave" && currentAction !== "manual") {{
    applyBodyAction("wave");
  }} else {{
    updateRigBadge();
  }}
}}

function setRenderMode(m) {{
  renderMode = m;
  document.getElementById("tabRich").classList.toggle("active", m === "rich");
  document.getElementById("tabLite").classList.toggle("active", m === "lite");
  document.getElementById("litePanel").style.display = m === "lite" ? "block" : "none";
  document.getElementById("richActions").style.display = m === "rich" ? "block" : "none";
  document.getElementById("richPresets").style.display = m === "rich" ? "block" : "none";
  document.getElementById("richBodyControls").style.display = m === "rich" ? "block" : "none";
  document.getElementById("richSliders").style.display = m === "rich" ? "block" : "none";
  document.getElementById("richBrows").style.display = m === "rich" ? "block" : "none";
  updateRigBadge();
}}

function setLite(track, val) {{
  liteState[track] = val;
  if (track === "eye") {{
    document.getElementById("leOpen").classList.toggle("active", val === "open");
    document.getElementById("leHalf").classList.toggle("active", val === "half");
    document.getElementById("leClosed").classList.toggle("active", val === "closed");
  }} else {{
    document.getElementById("lmClosed").classList.toggle("active", val === "closed");
    document.getElementById("lmSmall").classList.toggle("active", val === "small");
    document.getElementById("lmWide").classList.toggle("active", val === "wide");
  }}
}}

const sliderMap = [
  ["sEyeL", "vEyeL", "eyeOpenL", 2],
  ["sEyeR", "vEyeR", "eyeOpenR", 2],
  ["sEyeSmile", "vEyeSmile", "eyeSmile", 2],
  ["sMouthOpen", "vMouthOpen", "mouthOpen", 2],
  ["sMouthWidth", "vMouthWidth", "mouthWidth", 2],
  ["sMouthSmile", "vMouthSmile", "mouthSmile", 2],
  ["sBrowY", "vBrowY", "eyebrowY", 1],
  ["sBrowAng", "vBrowAng", "eyebrowAngle", 1],
  ["sBrowOp", "vBrowOp", "eyebrowOpacity", 2],
  ["sTilt", "vTilt", "headTiltDeg", 1],
  ["sBodyY", "vBodyY", "bodyOffsetY", 0],
  ["sBodyTilt", "vBodyTilt", "bodyTiltDeg", 1],
  ["sArmR", "vArmR", "armRDeg", 0],
  ["sArmRElbow", "vArmRElbow", "armRElbowDeg", 0],
  ["sArmL", "vArmL", "armLDeg", 0],
  ["sArmLElbow", "vArmLElbow", "armLElbowDeg", 0],
  ["sWingFlap", "vWingFlap", "wingFlapDeg", 0],
  ["sSkirt", "vSkirt", "skirtSwayDeg", 1],
  ["sHairSway", "vHairSway", "hairSwayDeg", 1],
  ["sLegR", "vLegR", "legRDeg", 1],
  ["sLegL", "vLegL", "legLDeg", 1],
];

const bodySliderKeys = new Set(["bodyOffsetY", "bodyTiltDeg", "armRDeg", "armRElbowDeg", "armLDeg", "armLElbowDeg", "wingFlapDeg", "skirtSwayDeg", "hairSwayDeg", "legRDeg", "legLDeg"]);
for (const [sid, vid, key, dec] of sliderMap) {{
  const el = document.getElementById(sid);
  el.addEventListener("input", () => {{
    target[key] = parseFloat(el.value);
    state[key] = target[key];
    target.nofaceOnly = false;
    if (bodySliderKeys.has(key)) {{
      currentAction = "manual";
      markActionButton("a_manual");
    }}
    document.getElementById(vid).textContent = target[key].toFixed(dec);
  }});
}}

function syncSliders() {{
  for (const [sid, vid, key, dec] of sliderMap) {{
    document.getElementById(sid).value = target[key];
    document.getElementById(vid).textContent = Number(target[key]).toFixed(dec);
  }}
}}

function markPresetButton(btnId) {{
  document.querySelectorAll("#richPresets button.ctrl").forEach((b) => b.classList.remove("active"));
  const el = document.getElementById(btnId);
  if (el) el.classList.add("active");
}}

function markActionButton(btnId) {{
  document.querySelectorAll("#actionBtnGrid button.ctrl").forEach((b) => b.classList.remove("active"));
  const el = document.getElementById(btnId);
  if (el) el.classList.add("active");
}}

function applyBodyAction(act) {{
  currentAction = act;
  actionStartTs = performance.now();
  markActionButton("a_" + act);
  target.nofaceOnly = false;
  if (act === "idle") applyPreset("neutral");
  else if (act === "wave") applyPreset("happy");
  else if (act === "joy") applyPreset("happy");
  else if (act === "angry_act") applyPreset("angry");
  else if (act === "sad_act") applyPreset("troubled");
  else if (act === "shock_act") applyPreset("surprised");
  updateRigBadge();
}}

function switchExpression(expr) {{
  currentExpression = M.presetParts[expr] ? expr : "neutral";
  updateRigBadge();
}}

function applyPreset(name) {{
  target.nofaceOnly = false;
  document.getElementById("autoCycle").checked = false;
  markPresetButton("p_" + name);
  if (name === "neutral") {{
    switchExpression("neutral");
    Object.assign(target, {{ eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0, mouthWidth: 1, mouthSmile: 0, eyebrowY: 0, eyebrowAngle: 0, headTiltDeg: 0 }});
  }} else if (name === "happy") {{
    switchExpression("happy");
    Object.assign(target, {{ eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0.88, mouthWidth: 1.0, mouthSmile: 0, eyebrowY: 0, eyebrowAngle: 0, headTiltDeg: 2.5 }});
  }} else if (name === "angry") {{
    switchExpression("angry");
    Object.assign(target, {{ eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0.86, mouthWidth: 1.0, mouthSmile: 0, eyebrowY: 0, eyebrowAngle: 0, headTiltDeg: -3.0 }});
  }} else if (name === "troubled") {{
    switchExpression("troubled");
    Object.assign(target, {{ eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0.84, mouthWidth: 1.0, mouthSmile: 0, eyebrowY: 0, eyebrowAngle: 0, headTiltDeg: 5.0 }});
  }} else if (name === "surprised") {{
    switchExpression("surprised");
    Object.assign(target, {{ eyeOpenL: 1, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0.88, mouthWidth: 1.0, mouthSmile: 0, eyebrowY: 0, eyebrowAngle: 0, headTiltDeg: -1.5 }});
  }} else if (name === "happy_closed") {{
    switchExpression("happy");
    Object.assign(target, {{ eyeOpenL: 0, eyeOpenR: 0, eyeSmile: 1, mouthOpen: 0.86, mouthWidth: 1.0, mouthSmile: 0.2, eyebrowY: -2, eyebrowAngle: 0, headTiltDeg: 3.5 }});
  }} else if (name === "wink") {{
    switchExpression("happy");
    Object.assign(target, {{ eyeOpenL: 0, eyeOpenR: 1, eyeSmile: 0, mouthOpen: 0.80, mouthWidth: 1.0, mouthSmile: 0.1, eyebrowY: -1, eyebrowAngle: 0, headTiltDeg: -4.5 }});
  }} else if (name === "noface") {{
    target.nofaceOnly = true;
    document.getElementById("rigBadge").textContent = "のっぺらぼうベース (head_noface + front_hair)";
  }}
  syncSliders();
}}

function setVowel(v) {{
  target.nofaceOnly = false;
  if (v === "closed") {{ Object.assign(target, {{ mouthOpen: 0, mouthWidth: 1, mouthSmile: 0 }}); setLite("mouth", "closed"); }}
  if (v === "a") {{ Object.assign(target, {{ mouthOpen: 0.90, mouthWidth: 1.02, mouthSmile: 0 }}); setLite("mouth", "wide"); }}
  if (v === "i") {{ Object.assign(target, {{ mouthOpen: 0.42, mouthWidth: 1.24, mouthSmile: 0.35 }}); setLite("mouth", "small"); }}
  if (v === "u") {{ Object.assign(target, {{ mouthOpen: 0.48, mouthWidth: 0.62, mouthSmile: 0 }}); setLite("mouth", "small"); }}
  if (v === "e") {{ Object.assign(target, {{ mouthOpen: 0.68, mouthWidth: 1.12, mouthSmile: 0.15 }}); setLite("mouth", "wide"); }}
  if (v === "o") {{ Object.assign(target, {{ mouthOpen: 0.86, mouthWidth: 0.72, mouthSmile: 0 }}); setLite("mouth", "wide"); }}
  syncSliders();
}}

stage.addEventListener("mousemove", (ev) => {{
  const r = stage.getBoundingClientRect();
  mousePos.gx = Math.max(-1, Math.min(1, ((ev.clientX - r.left) / r.width - 0.5) * 2.2));
  mousePos.gy = Math.max(-1, Math.min(1, ((ev.clientY - r.top) / r.height - 0.42) * 2.2));
}});
stage.addEventListener("mouseleave", () => {{ mousePos.gx = 0; mousePos.gy = 0; }});

function drawMorphedEyeV2(targetCtx, expr, side, eyeOpen, eyeSmile, gazeX, gazeY) {{
  const ewKey = "eyewhite-" + side, irKey = "irides-" + side, elKey = "eyelash-" + side, ecKey = "eyes_closed_" + side;
  const ewBox = pBox(expr, ewKey), irBox = pBox(expr, irKey), elBox = pBox(expr, elKey), ecBox = M.commonParts[ecKey];
  const ewImg = pImg(expr, ewKey), irImg = pImg(expr, irKey), elImg = pImg(expr, elKey);

  const op = Math.max(0, Math.min(1, eyeOpen));
  const sm = Math.max(0, Math.min(1, eyeSmile));
  const hasLash = elBox.w > 6 && elBox.h > 6;
  const closeY = ewBox.y + ewBox.h * 0.72;
  const natClosedMix = Math.max(0, Math.min(1, (0.28 - op) / 0.20)) * (hasLash ? (1 - sm) : 1);

  if (op > 0.03) {{
    const newH = Math.max(1, ewBox.h * op);
    const ewTop = closeY - ewBox.h * 0.72 * op;
    const ox = ewBox.x - 16;
    const oy = Math.min(ewTop, irBox.y) - 16;
    ectx.clearRect(0, 0, eyeClipCanvas.width, eyeClipCanvas.height);
    ectx.globalCompositeOperation = "source-over";
    ectx.drawImage(ewImg, ewBox.x - ox, ewTop - oy, ewBox.w, newH);
    ectx.globalCompositeOperation = "source-atop";
    ectx.drawImage(irImg, irBox.x - ox + gazeX * 4.5, irBox.y - oy + gazeY * 3.2, irBox.w, irBox.h);
    ectx.globalCompositeOperation = "source-over";
    targetCtx.save();
    targetCtx.globalAlpha = 1 - natClosedMix * 0.9;
    targetCtx.drawImage(eyeClipCanvas, ox, oy);
    targetCtx.restore();
  }}

  const lashOp = hasLash ? (1 - natClosedMix) : 0;
  if (lashOp > 0.02) {{
    const slices = 16;
    const newLh = Math.max(3, elBox.h * (0.56 + 0.44 * op));
    const closedTop = closeY - newLh * 0.52;
    targetCtx.save();
    targetCtx.globalAlpha = lashOp;
    for (let i = 0; i < slices; i++) {{
      const sx0 = (i * elBox.w) / slices;
      const sx1 = ((i + 1) * elBox.w) / slices;
      const u = (i + 0.5) / slices;
      const arch = Math.sin(u * Math.PI);
      const targetY = closedTop + (1 - arch) * 2.5 - sm * (1 - op) * arch * 5.0;
      const curY = elBox.y * op + targetY * (1 - op);
      const sw = (sx1 - sx0) * (elImg.naturalWidth / elBox.w);
      const sx = sx0 * (elImg.naturalWidth / elBox.w);
      targetCtx.drawImage(elImg, sx, 0, Math.max(0.5, sw), elImg.naturalHeight, elBox.x + sx0, curY, Math.max(1, sx1 - sx0 + 0.6), newLh);
    }}
    targetCtx.restore();
  }}

  if (natClosedMix > 0.01) {{
    targetCtx.save();
    targetCtx.globalAlpha = natClosedMix;
    targetCtx.drawImage(IMGS[ecKey], ecBox.x, ecBox.y, ecBox.w, ecBox.h);
    targetCtx.restore();
  }}
}}

function drawMorphedMouthV2(targetCtx, expr, mouthOpen, mouthWidth, mouthSmile) {{
  const op = Math.max(0, Math.min(1, mouthOpen));
  const mwScale = Math.max(0.5, Math.min(1.4, mouthWidth));
  const sm = Math.max(-1, Math.min(1, mouthSmile));

  if (op < 0.07) {{
    const mb = M.commonParts.mouth_closed;
    const nw = mb.w * mwScale;
    const nh = mb.h * (1 + 0.14 * Math.abs(sm));
    targetCtx.drawImage(IMGS.mouth_closed, mb.x + mb.w * 0.5 - nw * 0.5, mb.y + mb.h * 0.5 - nh * 0.5, nw, nh);
    return;
  }}

  const mo = pBox(expr, "mouth_open");
  const img = pImg(expr, "mouth_open");
  const cx = mo.x + mo.w * 0.5;
  const topY = mo.y + 1 - Math.max(0, sm) * 1.2;
  const nw = mo.w * mwScale;
  const scaleY = expr === "neutral" ? (0.26 + 1.06 * op) : (0.38 + 0.68 * op);
  const nh = mo.h * scaleY;

  if (Math.abs(sm) > 0.10) {{
    const slices = 12;
    for (let i = 0; i < slices; i++) {{
      const sx0 = (i * nw) / slices;
      const sx1 = ((i + 1) * nw) / slices;
      const u = ((sx0 + sx1) / (2 * nw)) * 2 - 1;
      const dy = -sm * 1.6 * u * u;
      targetCtx.drawImage(
        img,
        (i * img.naturalWidth) / slices, 0, img.naturalWidth / slices, img.naturalHeight,
        cx - nw * 0.5 + sx0, topY + dy, Math.max(0.8, sx1 - sx0 + 0.4), nh
      );
    }}
  }} else {{
    targetCtx.drawImage(img, cx - nw * 0.5, topY, nw, nh);
  }}
}}

function drawRotatedPart(targetCtx, img, box, dy, deg, alpha) {{
  targetCtx.save();
  targetCtx.globalAlpha = alpha;
  targetCtx.translate(box.x + box.w * 0.5, box.y + box.h * 0.5 + dy);
  targetCtx.rotate((deg * Math.PI) / 180);
  targetCtx.drawImage(img, -box.w * 0.5, -box.h * 0.5, box.w, box.h);
  targetCtx.restore();
}}

let lastTs = performance.now();
let nextBlinkAt = performance.now() + 2200;
let blinkStart = -1;
const cycleStart = performance.now();

function tick(now) {{
  const dt = Math.min(0.05, (now - lastTs) / 1000);
  lastTs = now;
  const k = 1 - Math.exp(-16 * dt);

  if (document.getElementById("autoCycle").checked && renderMode === "rich" && M.availablePresets.length > 0) {{
    const idx = Math.floor(((now - cycleStart) / 2200) % M.availablePresets.length);
    const expr = M.availablePresets[idx];
    if (expr !== currentExpression) {{
      switchExpression(expr);
      markPresetButton("p_" + expr);
      target.headTiltDeg = expr === "troubled" ? 5.0 : (expr === "angry" ? -3.0 : (expr === "happy" ? 2.5 : 0));
    }}
  }}

  for (const key of ["eyeOpenL", "eyeOpenR", "eyeSmile", "mouthOpen", "mouthWidth", "mouthSmile", "eyebrowY", "eyebrowAngle", "eyebrowOpacity", "headTiltDeg", "bodyOffsetY", "bodyTiltDeg", "armRDeg", "armRElbowDeg", "armLDeg", "armLElbowDeg", "wingFlapDeg", "skirtSwayDeg", "hairSwayDeg", "legRDeg", "legLDeg"]) {{
    state[key] += (target[key] - state[key]) * k;
  }}

  let drawEyeL = state.eyeOpenL, drawEyeR = state.eyeOpenR;
  let liteEyeDraw = liteState.eye;
  if (document.getElementById("autoBlink").checked && !target.nofaceOnly) {{
    if (blinkStart < 0 && now >= nextBlinkAt) blinkStart = now;
    if (blinkStart >= 0) {{
      const elapsed = now - blinkStart;
      if (elapsed >= 170) {{
        blinkStart = -1;
        nextBlinkAt = now + 2200 + Math.random() * 2200;
      }} else {{
        const p = elapsed / 170;
        const b = Math.abs(p * 2 - 1);
        drawEyeL = Math.min(drawEyeL, b);
        drawEyeR = Math.min(drawEyeR, b);
        if (elapsed >= 40 && elapsed < 100) liteEyeDraw = "closed";
        else liteEyeDraw = "half";
      }}
    }}
  }}

  let drawMouthOpen = state.mouthOpen, drawMouthW = state.mouthWidth;
  let liteMouthDraw = liteState.mouth;
  if (document.getElementById("autoTalk").checked && !target.nofaceOnly) {{
    const tSec = now / 1000;
    drawMouthOpen = Math.max(0.04, 0.56 + 0.34 * Math.sin(tSec * 12.5) * Math.sin(tSec * 3.7));
    drawMouthW = 0.82 + 0.24 * Math.cos(tSec * 8.2);
    liteMouthDraw = drawMouthOpen > 0.62 ? "wide" : (drawMouthOpen > 0.16 ? "small" : "closed");
  }}

  const idleSwayOn = document.getElementById("idleSway").checked;
  const actSec = (now - actionStartTs) / 1000;
  let actBodyY = state.bodyOffsetY;
  let actBreath = 0;
  let actBodyTilt = state.bodyTiltDeg;
  let actHeadTilt = state.headTiltDeg;
  let actArmR = state.armRDeg;
  let actArmRElbow = state.armRElbowDeg;
  let actArmL = state.armLDeg;
  let actArmLElbow = state.armLElbowDeg;
  let actArmRWave = Math.max(-16, Math.min(16, state.armRDeg * 0.22));
  let actWing = state.wingFlapDeg;
  let actSkirt = state.skirtSwayDeg;
  let actHair = state.hairSwayDeg;
  let actLegR = state.legRDeg;
  let actLegL = state.legLDeg;

  if (renderMode === "rich" && currentAction !== "manual") {{
    if (idleSwayOn) {{
      actBreath = 0.008 * Math.sin(now / 700);
      actBodyY += -2.5 * Math.sin(now / 700);
      actWing += 6.0 * Math.sin(now / 420);
      actSkirt += 1.6 * Math.sin(now / 850);
      actHair += 2.2 * Math.sin(now / 850 - 0.6);
      actHeadTilt += 1.5 * Math.sin(now / 1400);
      actArmR += 2.0 * Math.sin(now / 700);
      actArmL -= 2.0 * Math.sin(now / 700);
    }}
    if (currentAction === "wave") {{
      if (armMode === "method_b") {{
        actArmRWave = 11.0 * Math.sin(actSec * 7.5);
      }} else {{
        actArmR += 40 + 6 * Math.sin(actSec * 7.5);
        actArmRElbow += 80 + 18 * Math.sin(actSec * 7.5);
      }}
      actArmL += -6;
      actArmLElbow += 16;
      actHeadTilt += -4.5 + 3.0 * Math.sin(actSec * 3.7);
      actBodyTilt += 2.0;
      actWing += 10 * Math.sin(actSec * 7.5);
      actSkirt += 2.5 * Math.sin(actSec * 7.5);
    }} else if (currentAction === "joy") {{
      const hop = Math.abs(Math.sin(actSec * 5.2));
      actBodyY += -20 * hop;
      actArmR += 24 + 22 * hop;
      actArmRElbow += 42 + 24 * hop;
      actArmL += -24 - 22 * hop;
      actArmLElbow += -42 - 24 * hop;
      actWing += 18 * Math.sin(actSec * 10.4);
      actSkirt += 5.5 * Math.sin(actSec * 5.2);
      actLegR += 5 * hop;
      actLegL += -5 * hop;
    }} else if (currentAction === "angry_act") {{
      actArmR += 22 + 3 * Math.sin(actSec * 18);
      actArmRElbow += -46 - 4 * Math.sin(actSec * 18);
      actArmL += -22 - 3 * Math.sin(actSec * 18);
      actArmLElbow += 46 + 4 * Math.sin(actSec * 18);
      actBodyTilt += -2.5;
      actHeadTilt += -3.5;
      actWing += -10 + 3 * Math.sin(actSec * 18);
    }} else if (currentAction === "sad_act") {{
      actBodyY += 5;
      actBodyTilt += 3.0;
      actHeadTilt += 4.5;
      actArmR += -4;
      actArmRElbow += -20;
      actArmL += 4;
      actArmLElbow += 20;
      actWing += -7;
      actHair += 3.5;
    }} else if (currentAction === "shock_act") {{
      const jump = Math.exp(-((actSec % 2.2) * 3.0)) * Math.sin((actSec % 2.2) * 14);
      const lift = Math.max(0, Math.sin(actSec * 4.0));
      actBodyY += -16 * lift - 6 * jump;
      actArmR += 28 * lift;
      actArmRElbow += 66 * lift;
      actArmL += -28 * lift;
      actArmLElbow += -66 * lift;
      actWing += 16 * lift;
      actLegR += 4 * lift;
      actLegL += -4 * lift;
    }}
  }}

  if (document.getElementById("mouseGaze").checked) {{
    state.gazeX += (mousePos.gx - state.gazeX) * k;
    state.gazeY += (mousePos.gy - state.gazeY) * k;
  }} else {{
    state.gazeX = 0; state.gazeY = 0;
  }}

  if (readyCount === totalImgCount) {{
    ctx.clearRect(0, 0, stage.width, stage.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    const baseFitScale = Math.min(stage.width / M.canvas.width, stage.height / M.canvas.height);
    const s = baseFitScale * (viewScalePct / 100.0);
    const focusOnFace = document.getElementById("focusFace").checked;
    const ax = focusOnFace ? (M.faceRect.x + M.faceRect.width * 0.5) : (M.canvas.width * 0.5);
    const ay = focusOnFace ? (M.faceRect.y + M.faceRect.height * 0.42) : (M.canvas.height * 0.5);
    const stageTargetY = focusOnFace ? (stage.height * 0.46) : (stage.height * 0.5);

    const fullW = Math.round(M.canvas.width * s);
    const fullH = Math.round(M.canvas.height * s);
    const faceW = Math.round(M.faceRect.width * s);
    document.getElementById("sizeBadge").textContent = `表示: ${{viewScalePct}}% (${{focusOnFace ? "顔中心" : "全身中央"}}) | 全身 ${{fullW}}×${{fullH}} px | 顔幅 ${{faceW}} px`;

    ctx.save();
    ctx.translate(stage.width * 0.5, stageTargetY + viewOffsetY);
    ctx.scale(s, s);
    ctx.translate(-ax, -ay);

    if (renderMode === "lite") {{
      ctx.drawImage(IMGS.src_norm, 0, 0);
      if (liteEyeDraw === "half") {{
        const b = M.commonParts.lite_eyes_half;
        ctx.drawImage(IMGS.lite_eyes_half, b.x, b.y, b.w, b.h);
      }} else if (liteEyeDraw === "closed") {{
        const b = M.commonParts.lite_eyes_closed;
        ctx.drawImage(IMGS.lite_eyes_closed, b.x, b.y, b.w, b.h);
      }}
      if (liteMouthDraw === "small") {{
        const b = M.commonParts.lite_mouth_small;
        ctx.drawImage(IMGS.lite_mouth_small, b.x, b.y, b.w, b.h);
      }} else if (liteMouthDraw === "wide") {{
        const b = M.commonParts.lite_mouth_wide;
        ctx.drawImage(IMGS.lite_mouth_wide, b.x, b.y, b.w, b.h);
      }}
    }} else {{
      const expr = currentExpression;
      hctx.clearRect(0, 0, headBuf.width, headBuf.height);
      hctx.drawImage(IMGS.head_noface, 0, 0);
      if (!target.nofaceOnly) {{
        drawMorphedEyeV2(hctx, expr, "r", drawEyeR, state.eyeSmile, state.gazeX, state.gazeY);
        drawMorphedEyeV2(hctx, expr, "l", drawEyeL, state.eyeSmile, state.gazeX, state.gazeY);
        const nb = M.commonParts.nose;
        hctx.drawImage(IMGS.nose, nb.x, nb.y, nb.w, nb.h);
        drawMorphedMouthV2(hctx, expr, drawMouthOpen, drawMouthW, state.mouthSmile);
      }}
      const browMode = document.querySelector("input[name='browMode']:checked").value;
      if (!target.nofaceOnly && browMode === "behind_front_hair") {{
        drawRotatedPart(hctx, pImg(expr, "eyebrow-r"), pBox(expr, "eyebrow-r"), state.eyebrowY, -state.eyebrowAngle, 1.0);
        drawRotatedPart(hctx, pImg(expr, "eyebrow-l"), pBox(expr, "eyebrow-l"), state.eyebrowY, state.eyebrowAngle, 1.0);
      }}
      hctx.drawImage(IMGS.front_hair, 0, 0);
      if (!target.nofaceOnly && browMode !== "behind_front_hair") {{
        drawRotatedPart(hctx, pImg(expr, "eyebrow-r"), pBox(expr, "eyebrow-r"), state.eyebrowY, -state.eyebrowAngle, state.eyebrowOpacity);
        drawRotatedPart(hctx, pImg(expr, "eyebrow-l"), pBox(expr, "eyebrow-l"), state.eyebrowY, state.eyebrowAngle, state.eyebrowOpacity);
      }}

      const exploded = document.getElementById("chkExploded").checked;
      const piv = M.pivots;
      function drawBodyPart(bKey, pivot, deg, edx, edy) {{
        const img = IMGS["body:" + bKey];
        const bx = M.bodyParts[bKey];
        ctx.save();
        if (exploded) ctx.translate(edx, edy);
        ctx.translate(pivot.x, pivot.y);
        ctx.rotate((deg * Math.PI) / 180);
        ctx.translate(-pivot.x, -pivot.y);
        ctx.drawImage(img, bx.x, bx.y, bx.w, bx.h);
        ctx.restore();
      }}

      function getArmMeshGrid(bKey) {{
        if (ARM_MESH_CACHE[bKey]) return ARM_MESH_CACHE[bKey];
        const bx = M.bodyParts[bKey];
        const bone = M.armBones && M.armBones[bKey];
        if (!bx || !bone) return null;
        const sx = bone.shoulder.x, sy = bone.shoulder.y;
        const ex = bone.elbow.x, ey = bone.elbow.y;
        const wx = bone.wrist.x, wy = bone.wrist.y;
        const len = Math.max(1e-6, Math.hypot(wx - sx, wy - sy));
        const ax = (wx - sx) / len, ay = (wy - sy) / len;
        const nx = -ay, ny = ax;
        const corners = [
          [bx.x, bx.y],
          [bx.x + bx.w, bx.y],
          [bx.x, bx.y + bx.h],
          [bx.x + bx.w, bx.y + bx.h],
        ];
        const sVals = corners.map(([cx, cy]) => (cx - sx) * ax + (cy - sy) * ay);
        const nVals = corners.map(([cx, cy]) => (cx - sx) * nx + (cy - sy) * ny);
        const sMin = Math.min(...sVals) - 4, sMax = Math.max(...sVals) + 4;
        const nMin = Math.min(...nVals) - 4, nMax = Math.max(...nVals) + 4;
        const sElbow = (ex - sx) * ax + (ey - sy) * ay;
        const denom = Math.max(1e-3, 2 * bone.bendRadius);
        const cols = bone.cols, rows = bone.rows;
        const verts = [];
        for (let r = 0; r <= rows; r++) {{
          const sPos = sMin + (sMax - sMin) * (r / rows);
          const t = Math.max(0, Math.min(1, (sPos - (sElbow - bone.bendRadius)) / denom));
          const w = t * t * (3 - 2 * t);
          for (let c = 0; c <= cols; c++) {{
            const nPos = nMin + (nMax - nMin) * (c / cols);
            const rx = sx + sPos * ax + nPos * nx;
            const ry = sy + sPos * ay + nPos * ny;
            verts.push({{ rx, ry, u: rx - bx.x, v: ry - bx.y, w }});
          }}
        }}
        const grid = {{ cols, rows, sx, sy, ex, ey, bx, verts }};
        ARM_MESH_CACHE[bKey] = grid;
        return grid;
      }}

      function rot2D(px, py, cx, cy, deg) {{
        if (Math.abs(deg) < 1e-6) return [px, py];
        const rad = (deg * Math.PI) / 180;
        const ca = Math.cos(rad), sa = Math.sin(rad);
        const dx = px - cx, dy = py - cy;
        return [cx + dx * ca - dy * sa, cy + dx * sa + dy * ca];
      }}

      function drawTexturedTri(img, su, sv, uv0, uv1, uv2, d0, d1, d2) {{
        const u0 = uv0[0] * su, v0 = uv0[1] * sv;
        const u1 = uv1[0] * su, v1 = uv1[1] * sv;
        const u2 = uv2[0] * su, v2 = uv2[1] * sv;
        const denom = u0 * (v1 - v2) + u1 * (v2 - v0) + u2 * (v0 - v1);
        if (Math.abs(denom) < 1e-3) return;

        const cx = (d0[0] + d1[0] + d2[0]) / 3;
        const cy = (d0[1] + d1[1] + d2[1]) / 3;
        const exp = (pt) => {{
          const dx = pt[0] - cx, dy = pt[1] - cy;
          const dist = Math.hypot(dx, dy);
          if (dist < 1e-4) return pt;
          const sc = 0.55 / dist;
          return [pt[0] + dx * sc, pt[1] + dy * sc];
        }};
        const p0 = exp(d0), p1 = exp(d1), p2 = exp(d2);

        const a = (d0[0] * (v1 - v2) + d1[0] * (v2 - v0) + d2[0] * (v0 - v1)) / denom;
        const b = (d0[1] * (v1 - v2) + d1[1] * (v2 - v0) + d2[1] * (v0 - v1)) / denom;
        const c = (u0 * (d1[0] - d2[0]) + u1 * (d2[0] - d0[0]) + u2 * (d0[0] - d1[0])) / denom;
        const d = (u0 * (d1[1] - d2[1]) + u1 * (d2[1] - d0[1]) + u2 * (d0[1] - d1[1])) / denom;
        const e = (d0[0] * (u1 * v2 - u2 * v1) + d1[0] * (u2 * v0 - u0 * v2) + d2[0] * (u0 * v1 - u1 * v0)) / denom;
        const f = (d0[1] * (u1 * v2 - u2 * v1) + d1[1] * (u2 * v0 - u0 * v2) + d2[1] * (u0 * v1 - u1 * v0)) / denom;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.closePath();
        ctx.clip();
        ctx.transform(a, b, c, d, e, f);
        ctx.drawImage(img, 0, 0);
        ctx.restore();
      }}

      function drawBentArmMesh(bKey, pivotFallback, shoulderDeg, elbowDeg, edx, edy) {{
        const grid = getArmMeshGrid(bKey);
        if (!grid || Math.abs(elbowDeg) < 0.05) {{
          drawBodyPart(bKey, pivotFallback, shoulderDeg, edx, edy);
          return;
        }}
        const img = IMGS["body:" + bKey];
        const su = img.naturalWidth / grid.bx.w;
        const sv = img.naturalHeight / grid.bx.h;
        const ox = exploded ? edx : 0;
        const oy = exploded ? edy : 0;
        const dst = grid.verts.map((v) => {{
          let [px, py] = rot2D(v.rx, v.ry, grid.ex, grid.ey, v.w * elbowDeg);
          [px, py] = rot2D(px, py, grid.sx, grid.sy, shoulderDeg);
          return [px + ox, py + oy];
        }});
        const stride = grid.cols + 1;
        for (let r = 0; r < grid.rows; r++) {{
          for (let c = 0; c < grid.cols; c++) {{
            const i00 = r * stride + c;
            const i10 = i00 + 1;
            const i01 = (r + 1) * stride + c;
            const i11 = i01 + 1;
            const u00 = [grid.verts[i00].u, grid.verts[i00].v];
            const u10 = [grid.verts[i10].u, grid.verts[i10].v];
            const u01 = [grid.verts[i01].u, grid.verts[i01].v];
            const u11 = [grid.verts[i11].u, grid.verts[i11].v];
            drawTexturedTri(img, su, sv, u00, u10, u11, dst[i00], dst[i10], dst[i11]);
            drawTexturedTri(img, su, sv, u00, u11, u01, dst[i00], dst[i11], dst[i01]);
          }}
        }}
      }}

      const visWings = document.getElementById("visWings").checked;
      const visBackHair = document.getElementById("visBackHair").checked;
      const visLegs = document.getElementById("visLegs").checked;
      const visArms = document.getElementById("visArms").checked;
      const visSkirt = document.getElementById("visSkirt").checked;
      const visTorso = document.getElementById("visTorso").checked;
      const visNeck = document.getElementById("visNeck").checked;
      const visHead = document.getElementById("visHead").checked;

      // Z=10: 両脚（ルート基準・接地ピボット固定）
      if (visLegs) {{
        drawBodyPart("leg_r", piv.legR, actLegR, -20, 32);
        drawBodyPart("leg_l", piv.legL, actLegL, 20, 32);
      }}

      // 腰グループ（上下＋呼吸スケール＋上半身傾き）
      ctx.save();
      ctx.translate(0, actBodyY);
      ctx.translate(piv.hip.x, piv.hip.y);
      ctx.rotate((actBodyTilt * Math.PI) / 180);
      ctx.scale(1, 1 + actBreath);
      ctx.translate(-piv.hip.x, -piv.hip.y);

      if (visWings) {{
        drawBodyPart("wing_r", piv.wingR, -actWing, -45, -15);
        drawBodyPart("wing_l", piv.wingL, actWing, 45, -15);
      }}

      // Z=8: 後ろ髪（首ピボット追従だが胴体より奥）
      if (visBackHair) {{
        ctx.save();
        ctx.translate(piv.neckPivot.x, piv.neckPivot.y);
        ctx.rotate((actHeadTilt * Math.PI) / 180);
        ctx.translate(-piv.neckPivot.x, -piv.neckPivot.y);
        drawBodyPart("back_hair", piv.backHair, actHair, 0, -28);
        ctx.restore();
      }}

      if (visArms) {{
        if (armMode === "method_b" && IMGS["body:arm_r_wave"] && M.bodyParts.arm_r_wave) {{
          drawBodyPart("arm_r_wave", piv.armR, actArmRWave, -36, 0);
        }} else {{
          drawBentArmMesh("arm_r", piv.armR, actArmR, actArmRElbow, -36, 0);
        }}
        drawBentArmMesh("arm_l", piv.armL, actArmL, actArmLElbow, 36, 0);
      }}
      if (visSkirt) {{
        drawBodyPart("bottomwear", piv.skirt, actSkirt, 0, 14);
      }}
      if (visTorso) {{
        drawBodyPart("torso", piv.hip, 0, 0, 0);
      }}
      if (visNeck) {{
        drawBodyPart("neck", piv.neck, 0, 0, -14);
      }}
      if (visHead) {{
        ctx.save();
        if (exploded) ctx.translate(0, -34);
        ctx.translate(piv.neckPivot.x, piv.neckPivot.y);
        ctx.rotate((actHeadTilt * Math.PI) / 180);
        ctx.drawImage(headBuf, -piv.neckPivot.x, -piv.neckPivot.y);
        ctx.restore();
      }}
      ctx.restore();
    }}
    ctx.restore();
  }}
  requestAnimationFrame(tick);
}}

for (const [k, src] of Object.entries(RIG_DATA.images)) {{
  const im = new Image();
  im.onload = () => {{ readyCount++; }};
  im.src = src;
  IMGS[k] = im;
}}
if (!M.hasLite) {{
  const tabLite = document.getElementById("tabLite");
  if (tabLite) tabLite.style.display = "none";
  const tabsWrap = document.querySelector(".mode-tabs");
  if (tabsWrap) tabsWrap.style.gridTemplateColumns = "1fr";
}}
updateRigBadge();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    (demo_dir / "demo_v2.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="5表情＋全身リグ統合デモ v2 ビルダー")
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR, help="デモ作業ディレクトリパス")
    parser.add_argument("--orig-image", type=Path, default=DEFAULT_ORIG_IMAGE, help="原画 PNG パス")
    parser.add_argument(
        "--fullbody-seethrough-json",
        type=Path,
        default=DEFAULT_FULLBODY_SEETHROUGH_JSON,
        help="全身 See-Through layers.json パス",
    )
    parser.add_argument("--auto-geometry", action="store_true", help="全身 See-Through レイヤーから顔枠・ピボット・ボーンを自動推定する")
    parser.add_argument("--skip-lite", action="store_true", help="Lite モード用 4 枚差分をスキップして Rich v2 のみビルドする")
    args = parser.parse_args()

    assets, manifest = build_v2_assets(
        args.demo_dir,
        args.orig_image,
        args.fullbody_seethrough_json,
        auto_geometry=bool(args.auto_geometry),
        skip_lite=bool(args.skip_lite),
    )
    build_v2_contact_sheet_and_webp(args.demo_dir, assets, manifest)
    build_fullbody_contact_sheet_and_webp(args.demo_dir, assets, manifest)
    build_demo_v2_html(args.demo_dir, assets, manifest)
    print("Built 5-preset + Full-Body Rig Demo v2 successfully in:", args.demo_dir, "presets:", manifest["availablePresets"])


if __name__ == "__main__":
    main()
