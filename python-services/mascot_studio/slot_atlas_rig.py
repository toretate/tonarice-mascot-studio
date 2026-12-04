"""Spine 互換スロットアタッチメント式リグ（元ポーズ維持＋感情パッチ＋随時アクション差し替え）モジュール。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_rig import CANVAS_H, CANVAS_W, _alpha_over, _trim_bgra, composite_fullbody_frame
from .image_io import load_validated_rgba, save_png_atomic

# リッチ v2 プリセット名 → Spine 互換感情スロット名マッピング
EMOTION_PRESET_MAP: tuple[tuple[str, str], ...] = (
    ("neutral", "normal"),
    ("happy", "joy"),
    ("angry", "anger"),
    ("troubled", "sad"),
    ("surprised", "surprised"),
)


def _paste_roi_bgra(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """canvas 上の (x, y) 位置へ BGRA パッチを alpha_over で合成する。"""
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(cw, int(x) + pw), min(ch, int(y) + ph)
    if x2 <= x1 or y2 <= y1:
        return
    sx1, sy1 = x1 - int(x), y1 - int(y)
    sub_src = patch[sy1 : sy1 + (y2 - y1), sx1 : sx1 + (x2 - x1)]
    sub_dst = canvas[y1:y2, x1:x2]
    _alpha_over(sub_dst, sub_src, opacity=1.0)


def _try_shelf_pack(
    items: list[tuple[str, np.ndarray]],
    atlas_w: int,
    atlas_h: int,
    pad: int,
) -> dict[str, dict[str, int]] | None:
    """シェルフ（行単位）パッキングで全リージョンが (atlas_w, atlas_h) 内に収まるか試算する。"""
    cur_x = pad
    cur_y = pad
    shelf_h = 0
    placements: dict[str, dict[str, int]] = {}

    for name, arr in items:
        ih, iw = arr.shape[:2]
        if iw + pad * 2 > atlas_w or ih + pad * 2 > atlas_h:
            return None
        if cur_x + iw + pad > atlas_w:
            cur_y += shelf_h + pad
            cur_x = pad
            shelf_h = 0
        if cur_y + ih + pad > atlas_h:
            return None
        placements[name] = {"x": int(cur_x), "y": int(cur_y), "w": int(iw), "h": int(ih)}
        cur_x += iw + pad
        shelf_h = max(shelf_h, ih)
    return placements


def pack_regions_to_atlas(
    regions: dict[str, np.ndarray],
    pad: int = 2,
    max_size: int = 2048,
) -> tuple[np.ndarray, dict[str, dict[str, int]]]:
    """複数 BGRA パッチを 2 の累乗サイズの RGBA8888 テクスチャ 1 枚へ重複なくパッキングする。"""
    if not regions:
        empty = np.zeros((64, 64, 4), dtype=np.uint8)
        return empty, {}

    sorted_items = sorted(
        regions.items(),
        key=lambda kv: (-int(kv[1].shape[0]), -int(kv[1].shape[1]), kv[0]),
    )

    candidates = [
        (512, 512),
        (1024, 512),
        (1024, 1024),
        (2048, 1024),
        (2048, 2048),
    ]
    if max_size > 2048:
        candidates.extend([(4096, 2048), (4096, 4096)])
    candidates = [(w, h) for (w, h) in candidates if w <= max_size and h <= max_size]
    if not candidates:
        candidates = [(max_size, max_size)]

    chosen_size: tuple[int, int] | None = None
    placements: dict[str, dict[str, int]] | None = None
    for cw, ch in candidates:
        res = _try_shelf_pack(sorted_items, cw, ch, pad)
        if res is not None:
            chosen_size = (cw, ch)
            placements = res
            break

    if chosen_size is None or placements is None:
        raise ValueError(
            f"全リージョン ({len(regions)}件) が最大サイズ {max_size}x{max_size} のアトラスに収まりませんでした。"
        )

    aw, ah = chosen_size
    atlas = np.zeros((ah, aw, 4), dtype=np.uint8)
    for name, arr in sorted_items:
        p = placements[name]
        atlas[p["y"] : p["y"] + p["h"], p["x"] : p["x"] + p["w"]] = arr
    return atlas, placements


def format_spine_atlas(
    image_filename: str,
    atlas_w: int,
    atlas_h: int,
    placements: dict[str, dict[str, int]],
) -> str:
    """LibGDX / Spine 互換の `.atlas` テキストを生成する。"""
    lines = [
        image_filename,
        f"size: {atlas_w},{atlas_h}",
        "format: RGBA8888",
        "filter: Linear,Linear",
        "repeat: none",
    ]
    for name in sorted(placements.keys()):
        p = placements[name]
        pw, ph = int(p["w"]), int(p["h"])
        orig_w = int(p.get("origW", pw))
        orig_h = int(p.get("origH", ph))
        off_x = int(p.get("offsetX", 0))
        off_y = int(p.get("offsetY", 0))
        lines.extend(
            [
                name,
                "  rotate: false",
                f"  xy: {int(p['x'])}, {int(p['y'])}",
                f"  size: {pw}, {ph}",
                f"  orig: {orig_w}, {orig_h}",
                f"  offset: {off_x}, {off_y}",
                "  index: -1",
            ]
        )
    return "\n".join(lines) + "\n"


def synthesize_mouth_open2(
    mouth_open_bgra: np.ndarray,
    mouth_open_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """大開口パーツ (`mouthOpen`) から自然な中開口 (`mouthOpen2`) パッチを生成する。"""
    oh, ow = mouth_open_bgra.shape[:2]
    nw = max(4, int(round(ow * 0.92)))
    nh = max(4, int(round(oh * 0.62)))
    interp = cv2.INTER_AREA if nh < oh else cv2.INTER_CUBIC
    resized = cv2.resize(mouth_open_bgra, (nw, nh), interpolation=interp)

    cx = int(mouth_open_box["x"]) + ow // 2
    # 上唇側寄り（やや上中心）に配置して自然な半開口に見せる
    ny = int(mouth_open_box["y"]) + int(round((oh - nh) * 0.25))
    nx = cx - nw // 2

    trimmed, local_box = _trim_bgra(resized, pad=1)
    return trimmed, {
        "x": int(nx + local_box["x"]),
        "y": int(ny + local_box["y"]),
        "w": int(local_box["w"]),
        "h": int(local_box["h"]),
    }


def synthesize_mouth_close(
    mouth_open_bgra: np.ndarray,
    mouth_open_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """感情別の大開口 (`mouthOpen`) から、その感情の雰囲気を保った専用閉口 (`mouthClose`) を生成する。"""
    oh, ow = mouth_open_bgra.shape[:2]
    nw = max(6, int(round(ow * 0.76)))
    nh = max(6, int(round(oh * 0.36)))
    interp = cv2.INTER_AREA if nh < oh else cv2.INTER_CUBIC
    resized = cv2.resize(mouth_open_bgra, (nw, nh), interpolation=interp)

    # 上端・中軸付近の引き締まった口ラインに見せる
    cx = int(mouth_open_box["x"]) + ow // 2
    ny = int(mouth_open_box["y"]) + int(round((oh - nh) * 0.34))
    nx = cx - nw // 2

    trimmed, local_box = _trim_bgra(resized, pad=1)
    return trimmed, {
        "x": int(nx + local_box["x"]),
        "y": int(ny + local_box["y"]),
        "w": int(local_box["w"]),
        "h": int(local_box["h"]),
    }


def compose_emotion_eye_patch(
    parts_list: list[tuple[np.ndarray, dict[str, int]]],
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> tuple[np.ndarray, dict[str, int]]:
    """左右目・眉など複数の局所パーツを Spine 型 1 枚パッチ (`eyeOpen` / `eyeClose`) へ統合する。"""
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    for arr, box in parts_list:
        if arr is None or arr.ndim != 3 or arr.shape[2] != 4:
            continue
        if int(box.get("w", 0)) <= 4 and int(box.get("h", 0)) <= 4 and not np.any(arr[:, :, 3] > 20):
            continue
        _paste_roi_bgra(canvas, arr, int(box["x"]), int(box["y"]))
    return _trim_bgra(canvas, pad=2)


def _remove_white_background_action(bgr: np.ndarray) -> np.ndarray:
    """全身アクション画像から外周フラッドフィルで白背景・足元薄影を除去し、白いハイライト内側を保護する。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 明度が高く低彩度な画素を外周のみから通過可能にし、黒輪郭でしっかり止める
    walkable = ((gray >= 165) & (hsv[:, :, 1] <= 28)).astype(np.uint8) * 255
    flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = walkable.copy()
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2), (w - 1, h // 2)]
    for sx, sy in seeds:
        if work[sy, sx] > 0 and flood[sy + 1, sx + 1] == 0:
            cv2.floodFill(work, flood, (sx, sy), 128, 0, 0, flags)

    # 脚間下部などの明らかに下辺付近の閉じられた空白ポケットのみ補助チェック
    bg_mask = flood[1:-1, 1:-1] > 0
    fg_bin = (~bg_mask).astype(np.uint8) * 255
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats((fg_bin > 0).astype(np.uint8), connectivity=8)
    if num_l > 1:
        best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        fg_bin = (labels == best).astype(np.uint8) * 255

    # 脚間ポケットの透過化（前景内側の下部 45% に閉じられた中〜大サイズの背景色ポケット）
    closed_white = ((fg_bin > 0) & (gray >= 232) & (hsv[:, :, 1] <= 18)).astype(np.uint8)
    nw_l, w_lbl, w_st, w_cen = cv2.connectedComponentsWithStats(closed_white, connectivity=8)
    ys_fg = np.where(fg_bin > 0)[0]
    if len(ys_fg) > 0:
        fg_y0, fg_y1 = int(ys_fg.min()), int(ys_fg.max())
        fg_h = fg_y1 - fg_y0 + 1
        for i in range(1, nw_l):
            area = int(w_st[i, cv2.CC_STAT_AREA])
            cy = float(w_cen[i][1])
            bh = int(w_st[i, cv2.CC_STAT_HEIGHT])
            # 下半分の縦長大きな隙間（股〜脚間）や脇ポケット候補を除去
            if area >= 600 and cy >= fg_y0 + fg_h * 0.55 and bh >= 50:
                fg_bin[w_lbl == i] = 0

    fg_erode = cv2.erode(fg_bin, np.ones((2, 2), np.uint8))
    soft_a = cv2.GaussianBlur(fg_erode.astype(np.float32) / 255.0, (0, 0), sigmaX=0.65)
    alpha_u8 = np.where(fg_bin == 0, 0, np.clip(soft_a * 255.0, 0, 255).astype(np.uint8))
    fg_core = cv2.erode(fg_bin, np.ones((5, 5), np.uint8)) > 0
    alpha_u8[fg_core] = 255

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = bgr
    rgba[:, :, 3] = alpha_u8
    rgba[rgba[:, :, 3] == 0] = 0
    return rgba


def _rgba_to_white_bgr(bgra: np.ndarray) -> np.ndarray:
    """BGRA を純白 #FFFFFF 背景 BGR へ変換する。"""
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    return np.clip(fg * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)


def align_and_build_action_base(
    raw_action_path: Path,
    orig_rgba_1024: np.ndarray,
    head_noface_1024: np.ndarray,
    *,
    face_region_mask: np.ndarray | None = None,
    neck_split_y: int = 688,
) -> tuple[np.ndarray, dict[str, Any]]:
    """随時生成されたアクション全身画像を頭部基準で整列し、顔領域を元 noface ベースでロックする。"""
    raw = cv2.imdecode(np.frombuffer(raw_action_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"アクション画像を読み込めません: {raw_action_path}")
    if raw.ndim == 2:
        raw_bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        raw_bgr = _rgba_to_white_bgr(raw)
    else:
        raw_bgr = raw[:, :, :3].copy()

    # 白背景で生成されたアクション画像を透過抜きし、外縁白ハローのないクリーンBGRAを得る
    raw_bgra = _remove_white_background_action(raw_bgr)

    # 基準参照と同じキャンバス解像度へリサイズしてSIFT初期合わせ→ECC精密合わせ
    ch, cw = orig_rgba_1024.shape[:2]
    ref_white = _rgba_to_white_bgr(orig_rgba_1024)
    ref_gray = cv2.cvtColor(ref_white, cv2.COLOR_BGR2GRAY)

    # 頭部ベゼル静止領域のみから特徴点を抽出（両腕の広がりや脚幅の違いを完全に除外）
    mask_static = np.zeros((ch, cw), dtype=np.uint8)
    head_alpha = (head_noface_1024[:, :, 3] > 180).astype(np.uint8) * 255
    mask_static[: min(ch, neck_split_y), :] = head_alpha[: min(ch, neck_split_y), :]
    # 顔画面内側（目口変化領域）がある場合は静止マスクから外す
    if face_region_mask is not None:
        mask_static[face_region_mask > 0] = 0

    # raw 画像の上半部 45% 帯（頭部中心）を基準に概算スケール・位置合わせしてSIFTを安定化
    ys_r, xs_r = np.where(raw_bgra[:, :, 3] > 20)
    ys_o, xs_o = np.where(orig_rgba_1024[:, :, 3] > 20)
    if len(ys_r) > 0 and len(ys_o) > 0:
        ry0, ry1 = int(ys_r.min()), int(ys_r.max())
        oy0, oy1 = int(ys_o.min()), int(ys_o.max())
        rh = float(ry1 - ry0 + 1)
        oh = float(oy1 - oy0 + 1)
        s0 = oh / max(1.0, rh)
        head_cut_r = ry0 + max(16, int(round(rh * 0.45)))
        head_cut_o = oy0 + max(16, int(round(oh * 0.45)))
        hr_xs = xs_r[ys_r <= head_cut_r]
        ho_xs = xs_o[ys_o <= head_cut_o]
        cx_r = float(np.median(hr_xs)) if len(hr_xs) > 0 else 0.5 * (xs_r.min() + xs_r.max())
        cx_o = float(np.median(ho_xs)) if len(ho_xs) > 0 else 0.5 * (xs_o.min() + xs_o.max())
        cy_r = float(ry0) + rh * 0.25
        cy_o = float(oy0) + oh * 0.25
        m_pre = np.array([[s0, 0.0, cx_o - s0 * cx_r], [0.0, s0, cy_o - s0 * cy_r]], dtype=np.float64)
    else:
        m_pre = np.eye(2, 3, dtype=np.float64)

    pre_bgr = cv2.warpAffine(raw_bgr, m_pre, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    pre_gray = cv2.cvtColor(pre_bgr, cv2.COLOR_BGR2GRAY)

    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    kp1, des1 = detector.detectAndCompute(pre_gray, None)
    kp2, des2 = detector.detectAndCompute(ref_gray, mask_static)

    m_pre_to_ref = np.eye(2, 3, dtype=np.float64)
    inlier_count = 0
    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type)
        knn = matcher.knnMatch(des1, des2, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.74 * p[1].distance]
        if len(good) >= 8:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            est, inl = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.5, maxIters=5000)
            if est is not None:
                m_pre_to_ref = est
                inlier_count = int(inl.sum()) if inl is not None else 0

    init_bgr = cv2.warpAffine(pre_bgr, m_pre_to_ref, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    ecc_val = 0.0
    try:
        warp_delta = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
        cc, inv_delta = cv2.findTransformECC(
            ref_gray.astype(np.float32) / 255.0,
            cv2.cvtColor(init_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0,
            warp_delta,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=mask_static,
            gaussFiltSize=5,
        )
        m_delta = cv2.invertAffineTransform(inv_delta.astype(np.float64))
        m_pre_to_ref = (np.vstack([m_delta, [0.0, 0.0, 1.0]]) @ np.vstack([m_pre_to_ref, [0.0, 0.0, 1.0]]))[:2, :]
        ecc_val = float(cc)
    except cv2.error:
        pass

    m_total = (np.vstack([m_pre_to_ref, [0.0, 0.0, 1.0]]) @ np.vstack([m_pre, [0.0, 0.0, 1.0]]))[:2, :]
    warped_bgra = cv2.warpAffine(
        raw_bgra,
        m_total,
        (cw, ch),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    warped_bgra[warped_bgra[:, :, 3] <= 8] = 0

    # 顔領域（head_noface）で元ののっぺらぼう表情画面を画素ロック置換（全表情パッチの 1px 互換性を保証）
    out_bgra = warped_bgra.copy()
    if face_region_mask is not None:
        lock_w = cv2.GaussianBlur((face_region_mask > 0).astype(np.float32), (0, 0), sigmaX=2.2)[:, :, None]
        nf_rgb = head_noface_1024[:, :, :3].astype(np.float32)
        nf_a = head_noface_1024[:, :, 3].astype(np.float32)
        out_bgra[:, :, :3] = np.clip(out_bgra[:, :, :3].astype(np.float32) * (1.0 - lock_w) + nf_rgb * lock_w, 0, 255).astype(np.uint8)
        out_bgra[:, :, 3] = np.clip(out_bgra[:, :, 3].astype(np.float32) * (1.0 - lock_w[:, :, 0]) + nf_a * lock_w[:, :, 0], 0, 255).astype(np.uint8)
    else:
        # 顔領域マスク未指定時は頭部上半分を差し替え
        head_band = np.zeros((ch, cw), dtype=np.float32)
        head_band[: max(0, neck_split_y - 4), :] = (head_noface_1024[: max(0, neck_split_y - 4), :, 3] > 200).astype(np.float32)
        lock_w = cv2.GaussianBlur(head_band, (0, 0), sigmaX=2.0)[:, :, None]
        out_bgra[:, :, :3] = np.clip(
            out_bgra[:, :, :3].astype(np.float32) * (1.0 - lock_w) + head_noface_1024[:, :, :3].astype(np.float32) * lock_w,
            0,
            255,
        ).astype(np.uint8)

    metrics = {
        "ecc": round(ecc_val, 4),
        "inliers": inlier_count,
        "transformRawToCanvas": m_total.tolist(),
    }
    return out_bgra, metrics


def _blit_atlas_region(frame: np.ndarray, atlas_bgra: np.ndarray, reg_meta: dict[str, Any]) -> None:
    """アトラス領域を切り出し、canvasPos サイズへリサイズしてフレームへ合成する。"""
    ab, cb = reg_meta["atlas"], reg_meta["canvasPos"]
    patch = atlas_bgra[ab["y"] : ab["y"] + ab["h"], ab["x"] : ab["x"] + ab["w"]]
    tw, th = int(cb["w"]), int(cb["h"])
    if patch.shape[1] != tw or patch.shape[0] != th:
        interp = cv2.INTER_CUBIC if tw > patch.shape[1] or th > patch.shape[0] else cv2.INTER_AREA
        patch = cv2.resize(patch, (max(1, tw), max(1, th)), interpolation=interp)
    _paste_roi_bgra(frame, patch, int(cb["x"]), int(cb["y"]))


def render_slot_rig_frame(
    atlas_bgra: np.ndarray,
    rig_manifest: dict[str, Any],
    *,
    action: str = "idle",
    emotion: str = "normal",
    eye_state: str = "open",
    mouth_state: str = "close",
    mouth_emotion: str | None = None,
) -> np.ndarray:
    """1 枚のパック済みアトラス PNG と slot_rig.json 情報から全身フレームを合成する。"""
    cw = int(rig_manifest["canvas"]["width"])
    ch = int(rig_manifest["canvas"]["height"])
    frame = np.zeros((ch, cw, 4), dtype=np.uint8)

    regions = rig_manifest["regions"]
    actions = rig_manifest["actions"]
    act_entry = actions.get(action) or actions["idle"]
    base_key = act_entry["baseRegion"]
    if base_key in regions:
        _blit_atlas_region(frame, atlas_bgra, regions[base_key])

    if emotion == "noface":
        return frame

    emotions = rig_manifest["emotions"]
    emo_entry = emotions.get(emotion) or emotions.get("normal")
    if emo_entry:
        eye_key = emo_entry.get(f"eye_{eye_state}") or emo_entry.get("eye_open")
        if eye_key and eye_key in regions:
            _blit_atlas_region(frame, atlas_bgra, regions[eye_key])

        mouth_emo_key = mouth_emotion if mouth_emotion and mouth_emotion != "auto" else None
        mouth_entry = (emotions.get(mouth_emo_key) if mouth_emo_key else None) or emo_entry
        mouth_key = mouth_entry.get(f"mouth_{mouth_state}") or mouth_entry.get("mouth_close")
        if mouth_key and mouth_key in regions:
            _blit_atlas_region(frame, atlas_bgra, regions[mouth_key])

    return frame


def _compose_idle_noface_base(v2_dir: Path, v2_manifest: dict[str, Any]) -> np.ndarray:
    """既存の v2_assets から体＋のっぺらぼう頭を 1 枚に統合した元ポーズベース (1024x1280) を構築する。"""
    cw = int(v2_manifest["canvas"]["width"])
    ch = int(v2_manifest["canvas"]["height"])
    head_nf = load_validated_rgba(v2_dir / "head_noface.png").bgra
    front_hair = load_validated_rgba(v2_dir / "front_hair.png").bgra
    if head_nf.shape[:2] != (ch, cw):
        canvas_head = np.zeros((ch, cw, 4), dtype=np.uint8)
        _paste_roi_bgra(canvas_head, head_nf, 0, 0)
        head_nf = canvas_head
    if front_hair.shape[:2] == (ch, cw) and np.any(front_hair[:, :, 3] > 20):
        _alpha_over(head_nf, front_hair, 1.0)

    body_parts_dir = v2_dir / "body_parts"
    body_imgs: dict[str, np.ndarray] = {}
    for k in v2_manifest["bodyParts"].keys():
        if k == "arm_r_wave":
            continue
        p = body_parts_dir / f"{k}.png"
        if p.is_file():
            body_imgs[k] = load_validated_rgba(p).bgra

    base_full = composite_fullbody_frame(
        body_imgs,
        v2_manifest["bodyParts"],
        head_nf,
        {"nofaceOnly": True},
        pivots=v2_manifest.get("pivots"),
        arm_bones=v2_manifest.get("armBones"),
    )
    return base_full


def _detect_head_face_lock_mask(head_noface_1024: np.ndarray, v2_manifest: dict[str, Any]) -> np.ndarray:
    """顔パーツ（目＋口）全範囲を包含する顔ロックマスクを作成する。"""
    ch, cw = head_noface_1024.shape[:2]
    mask = np.zeros((ch, cw), dtype=np.uint8)
    fr = v2_manifest.get("faceRect")
    if isinstance(fr, dict):
        x1 = max(0, int(fr["x"]) - 18)
        y1 = max(0, int(fr["y"]) - 22)
        x2 = min(cw, int(fr["x"]) + int(fr["width"]) + 18)
        y2 = min(ch, int(fr["y"]) + int(fr["height"]) + 16)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    # プリセットの全部位ボックスも必ず含める
    for pmap in v2_manifest.get("presetParts", {}).values():
        for pkey in ("irides-r", "irides-l", "eyewhite-r", "eyewhite-l", "eyebrow-r", "eyebrow-l", "mouth_open"):
            bx = pmap.get(pkey)
            if isinstance(bx, dict) and int(bx.get("w", 0)) > 4:
                px1 = max(0, int(bx["x"]) - 6)
                py1 = max(0, int(bx["y"]) - 6)
                px2 = min(cw, int(bx["x"]) + int(bx["w"]) + 6)
                py2 = min(ch, int(bx["y"]) + int(bx["h"]) + 6)
                cv2.rectangle(mask, (px1, py1), (px2, py2), 255, -1)
    return mask


def build_slot_rig_from_demo(
    source_demo_dir: Path,
    out_dir: Path,
    *,
    action_raw_paths: dict[str, Path] | None = None,
    orig_image_path: Path | None = None,
    atlas_scale: float | None = None,
    auto_fit: bool = True,
) -> dict[str, Any]:
    """既存の v2_assets / v2_manifest と随時アクション生成画像から Spine 互換アトラスリグを構築・保存する。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_dir = source_demo_dir / "v2_assets"
    v2_manifest = json.loads((source_demo_dir / "v2_manifest.json").read_text(encoding="utf-8"))
    cw = int(v2_manifest["canvas"]["width"])
    ch = int(v2_manifest["canvas"]["height"])

    head_nf = load_validated_rgba(v2_dir / "head_noface.png").bgra
    idle_base_1024 = _compose_idle_noface_base(v2_dir, v2_manifest)
    if orig_image_path is not None and orig_image_path.is_file():
        orig_rgba = load_validated_rgba(orig_image_path).bgra
        if orig_rgba.shape[:2] != (ch, cw):
            orig_rgba = cv2.resize(orig_rgba, (cw, ch), interpolation=cv2.INTER_AREA)
    else:
        orig_rgba = load_validated_rgba(v2_dir / "src_norm.png").bgra

    face_lock_mask = _detect_head_face_lock_mask(head_nf, v2_manifest)
    neck_split_y = int(v2_manifest.get("neckSplitY", 688))

    # 全リージョンを収集: name -> (patch_bgra_fullres, canvas_box)
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    idle_trim, idle_box = _trim_bgra(idle_base_1024, pad=2)
    raw_regions["base"] = (idle_trim, idle_box)

    actions_meta: dict[str, Any] = {
        "idle": {
            "label": "待機 (元ポーズ)",
            "baseRegion": "base",
            "mouthSet": "auto",
            "alignMetrics": {"ecc": 1.0, "inliers": 0},
        },
    }

    action_labels = {"wave": "手を振る", "cheer": "喜びバンザイ"}
    default_action_mouth = {"wave": "joy", "cheer": "joy"}
    for act_id, raw_p in (action_raw_paths or {}).items():
        if not raw_p.is_file():
            continue
        aligned_1024, act_metrics = align_and_build_action_base(
            raw_p,
            orig_rgba,
            head_nf,
            face_region_mask=face_lock_mask,
            neck_split_y=neck_split_y,
        )
        act_trim, act_box = _trim_bgra(aligned_1024, pad=2)
        reg_name = f"actions/{act_id}/base"
        raw_regions[reg_name] = (act_trim, act_box)
        actions_meta[act_id] = {
            "label": action_labels.get(act_id, act_id),
            "baseRegion": reg_name,
            "mouthSet": default_action_mouth.get(act_id, "auto"),
            "alignMetrics": act_metrics,
        }

    # 共通の閉口・閉じ目パーツ
    cb = v2_manifest["commonParts"]
    mc_arr = load_validated_rgba(v2_dir / "mouth_closed.png").bgra
    mc_box = cb["mouth_closed"]
    ec_r_arr = load_validated_rgba(v2_dir / "eyes_closed_r.png").bgra
    ec_r_box = cb["eyes_closed_r"]
    ec_l_arr = load_validated_rgba(v2_dir / "eyes_closed_l.png").bgra
    ec_l_box = cb["eyes_closed_l"]
    eye_close_arr, eye_close_box = compose_emotion_eye_patch([(ec_r_arr, ec_r_box), (ec_l_arr, ec_l_box)], cw, ch)
    raw_regions["common/eyeClose"] = (eye_close_arr, eye_close_box)
    raw_regions["common/mouthClose"] = (mc_arr, mc_box)

    # 感情別パッチ構築
    emotions_meta: dict[str, Any] = {}
    available_presets = set(v2_manifest.get("availablePresets", []))
    emotion_labels = {"normal": "通常", "joy": "喜び", "anger": "怒り", "sad": "悲しみ", "surprised": "驚き"}
    for preset_name, emo_name in EMOTION_PRESET_MAP:
        if preset_name not in available_presets:
            continue
        p_dir = v2_dir / "presets" / preset_name
        p_boxes = v2_manifest["presetParts"][preset_name]
        eye_inputs: list[tuple[np.ndarray, dict[str, int]]] = []
        for pk in ("irides-r", "irides-l", "eyelash-r", "eyelash-l", "eyebrow-r", "eyebrow-l"):
            pp = p_dir / f"{pk}.png"
            if pp.is_file():
                eye_inputs.append((load_validated_rgba(pp).bgra, p_boxes[pk]))
        eye_open_arr, eye_open_box = compose_emotion_eye_patch(eye_inputs, cw, ch)

        mo_arr = load_validated_rgba(p_dir / "mouth_open.png").bgra
        mo_box = p_boxes["mouth_open"]
        mo2_arr, mo2_box = synthesize_mouth_open2(mo_arr, mo_box)

        r_eye_open = f"{emo_name}/eyeOpen"
        r_mouth_open = f"{emo_name}/mouthOpen"
        r_mouth_open2 = f"{emo_name}/mouthOpen2"
        raw_regions[r_eye_open] = (eye_open_arr, eye_open_box)
        raw_regions[r_mouth_open] = (mo_arr, mo_box)
        raw_regions[r_mouth_open2] = (mo2_arr, mo2_box)

        # normal / joy は原画の笑顔閉口 (:3) を共有し、anger / sad / surprised は専用閉口を生成して混入を防ぐ
        if emo_name in ("normal", "joy"):
            mouth_close_key = "common/mouthClose"
        else:
            mc_emo_arr, mc_emo_box = synthesize_mouth_close(mo_arr, mo_box)
            mouth_close_key = f"{emo_name}/mouthClose"
            raw_regions[mouth_close_key] = (mc_emo_arr, mc_emo_box)

        emotions_meta[emo_name] = {
            "label": emotion_labels.get(emo_name, emo_name),
            "sourcePreset": preset_name,
            "eye_open": r_eye_open,
            "eye_close": "common/eyeClose",
            "mouth_close": mouth_close_key,
            "mouth_open2": r_mouth_open2,
            "mouth_open": r_mouth_open,
        }

    # アトラスサイズ制限 (2048x2048) へ自動解像度フィットまたは指定倍率でパッキング
    if atlas_scale is not None:
        scales_to_try = [float(atlas_scale)]
    elif auto_fit:
        scales_to_try = [1.0, 0.94, 0.90, 0.85, 0.80, 0.72, 0.64]
    else:
        scales_to_try = [1.0]

    atlas_bgra = None
    atlas_placements = None
    chosen_scale = scales_to_try[-1]
    last_err: Exception | None = None
    for sc in scales_to_try:
        packed_inputs: dict[str, np.ndarray] = {}
        for rname, (arr, _cbox) in raw_regions.items():
            if abs(sc - 1.0) > 1e-4:
                nh_r = max(4, int(round(arr.shape[0] * sc)))
                nw_r = max(4, int(round(arr.shape[1] * sc)))
                packed_inputs[rname] = cv2.resize(arr, (nw_r, nh_r), interpolation=cv2.INTER_AREA)
            else:
                packed_inputs[rname] = arr
        try:
            atlas_bgra, atlas_placements = pack_regions_to_atlas(packed_inputs, pad=2, max_size=2048)
            chosen_scale = float(sc)
            break
        except ValueError as exc:
            last_err = exc

    if atlas_bgra is None or atlas_placements is None:
        raise ValueError(str(last_err or "アトラスパッキングに失敗しました。"))
    atlas_scale = chosen_scale
    ah, aw = atlas_bgra.shape[:2]

    atlas_img_path = out_dir / "character_atlas.png"
    save_png_atomic(atlas_img_path, atlas_bgra)

    spine_txt = format_spine_atlas("character_atlas.png", aw, ah, atlas_placements)
    atlas_txt_path = out_dir / "character.atlas"
    atlas_txt_path.write_text(spine_txt, encoding="utf-8")

    # 接地アンカー・呼吸ピボット
    pivots = v2_manifest.get("pivots", {})
    leg_y = max(int(idle_box["y"] + idle_box["h"]), int(pivots.get("legR", {}).get("y", ch - 60)))
    ground_x = int(idle_box["x"] + idle_box["w"] // 2)

    regions_meta: dict[str, Any] = {}
    for rname, (_arr, cbox) in raw_regions.items():
        ap = atlas_placements[rname]
        regions_meta[rname] = {
            "atlas": {"x": ap["x"], "y": ap["y"], "w": ap["w"], "h": ap["h"]},
            "canvasPos": cbox,
        }

    rig_manifest: dict[str, Any] = {
        "schemaVersion": 1,
        "format": "spine_slot_attachment_prototype",
        "atlasImage": "character_atlas.png",
        "atlasFile": "character.atlas",
        "atlasSize": {"width": aw, "height": ah},
        "atlasScale": float(atlas_scale),
        "canvas": {"width": cw, "height": ch},
        "faceRect": v2_manifest.get("faceRect"),
        "faceCardCrop": v2_manifest.get("faceCardCrop"),
        "groundAnchor": {"x": ground_x, "y": leg_y},
        "neckPivot": v2_manifest.get("neckPivot"),
        "lipSyncDefault": {"includeClose": False, "frames": ["open2", "open"]},
        "emotions": emotions_meta,
        "actions": actions_meta,
        "regions": regions_meta,
    }
    (out_dir / "slot_rig.json").write_text(json.dumps(rig_manifest, ensure_ascii=False, indent=4), encoding="utf-8")
    return rig_manifest
