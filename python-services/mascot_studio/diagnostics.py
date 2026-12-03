"""AI 検品用の座標グリッド・3 面比較診断 PNG レンダラー。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .image_io import save_png_atomic


def make_checkerboard_bgr(width: int, height: int, tile: int = 24) -> np.ndarray:
    """透過確認用の薄紫市松模様背景（BGR）を生成する。"""
    yy = np.arange(height, dtype=np.int32)[:, None] // tile
    xx = np.arange(width, dtype=np.int32)[None, :] // tile
    even = ((yy + xx) % 2) == 0
    bg = np.empty((height, width, 3), dtype=np.uint8)
    # BGR: #f4f2f9 -> (249, 242, 244), #e9e6f0 -> (240, 230, 233)
    bg[even] = (249, 242, 244)
    bg[~even] = (240, 230, 233)
    return bg


def composite_on_checkerboard(bgra: np.ndarray, tile: int = 24) -> np.ndarray:
    """BGRA 画像を市松模様背景の上に合成して BGR 画像を返す。"""
    h, w = bgra.shape[:2]
    bg = make_checkerboard_bgr(w, h, tile=tile).astype(np.float32)
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    return (fg * alpha + bg * (1.0 - alpha)).clip(0, 255).astype(np.uint8)


def draw_coordinate_grid(
    bgr: np.ndarray,
    step: int = 100,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """100px 単位の座標グリッド線と目盛りラベルを画像へ描画する。"""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    grid_color = (205, 195, 220)
    label_color = (90, 75, 130)

    logical_w = max(1, int(round(w / scale_x)))
    logical_h = max(1, int(round(h / scale_y)))

    for lx in range(0, logical_w + 1, step):
        px = int(round(lx * scale_x))
        if 0 <= px < w:
            cv2.line(canvas, (px, 0), (px, h - 1), grid_color, 1)
            if lx > 0:
                cv2.putText(
                    canvas,
                    str(lx),
                    (min(px + 3, w - 34), 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    label_color,
                    1,
                    cv2.LINE_AA,
                )

    for ly in range(0, logical_h + 1, step):
        py = int(round(ly * scale_y))
        if 0 <= py < h:
            cv2.line(canvas, (0, py), (w - 1, py), grid_color, 1)
            if ly > 0:
                cv2.putText(
                    canvas,
                    str(ly),
                    (4, max(12, py - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    label_color,
                    1,
                    cv2.LINE_AA,
                )
    return canvas


def _draw_dashed_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    dash: int = 8,
) -> None:
    """矩形の 4 辺を破線で描画する。"""
    for sx, sy, ex, ey in [
        (x1, y1, x2, y1),
        (x2, y1, x2, y2),
        (x2, y2, x1, y2),
        (x1, y2, x1, y1),
    ]:
        dist = int(round(np.hypot(ex - sx, ey - sy)))
        if dist <= 0:
            continue
        steps = max(1, dist // (dash * 2))
        for i in range(steps + 1):
            t0 = (i * dash * 2) / dist
            t1 = min(1.0, (i * dash * 2 + dash) / dist)
            if t0 >= 1.0:
                break
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1 = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def _draw_header_banner(width: int, title: str, subtitle: str) -> np.ndarray:
    """診断画像上部のサマリヘッダバナーを生成する。"""
    banner = np.full((54, width, 3), (255, 255, 255), dtype=np.uint8)
    cv2.line(banner, (0, 53), (width - 1, 53), (223, 223, 235), 1)
    cv2.putText(banner, title, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (48, 32, 29), 2, cv2.LINE_AA)
    cv2.putText(banner, subtitle, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (111, 88, 82), 1, cv2.LINE_AA)
    return banner


def render_crop_grid(
    orig_bgra: np.ndarray,
    crop_rect: dict[str, int],
    norm_bgra: np.ndarray,
    output_path: Path,
) -> None:
    """Step 1 診断 PNG: 原画（グリッド＋切り抜き枠）と正規化結果の 2 面比較を保存する。"""
    target_h = 640
    oh, ow = orig_bgra.shape[:2]
    o_scale = target_h / max(1, oh)
    o_disp_w = max(160, int(round(ow * o_scale)))
    orig_resized = cv2.resize(orig_bgra, (o_disp_w, target_h), interpolation=cv2.INTER_AREA)
    orig_panel = draw_coordinate_grid(
        composite_on_checkerboard(orig_resized, tile=16),
        step=100,
        scale_x=o_scale,
        scale_y=o_scale,
    )

    cx = int(round(crop_rect["x"] * o_scale))
    cy = int(round(crop_rect["y"] * o_scale))
    cw = max(2, int(round(crop_rect["width"] * o_scale)))
    ch = max(2, int(round(crop_rect["height"] * o_scale)))
    # 切り抜き範囲外を薄く暗転する
    mask_overlay = orig_panel.copy()
    cv2.rectangle(mask_overlay, (0, 0), (o_disp_w, target_h), (45, 23, 29), -1)
    cv2.rectangle(mask_overlay, (cx, cy), (cx + cw, cy + ch), (0, 0, 0), -1)
    outside = np.ones((target_h, o_disp_w), dtype=bool)
    outside[max(0, cy) : min(target_h, cy + ch), max(0, cx) : min(o_disp_w, cx + cw)] = False
    orig_panel[outside] = (
        orig_panel[outside].astype(np.float32) * 0.58 + np.array([45, 23, 29], dtype=np.float32) * 0.42
    ).astype(np.uint8)
    cv2.rectangle(orig_panel, (cx, cy), (min(o_disp_w - 1, cx + cw), min(target_h - 1, cy + ch)), (239, 105, 148), 2)

    nh, nw = norm_bgra.shape[:2]
    n_scale = target_h / max(1, nh)
    n_disp_w = max(160, int(round(nw * n_scale)))
    norm_resized = cv2.resize(norm_bgra, (n_disp_w, target_h), interpolation=cv2.INTER_AREA)
    norm_panel = draw_coordinate_grid(
        composite_on_checkerboard(norm_resized, tile=16),
        step=100,
        scale_x=n_scale,
        scale_y=n_scale,
    )

    gap = np.full((target_h, 20, 3), (250, 245, 245), dtype=np.uint8)
    body = np.hstack([orig_panel, gap, norm_panel])
    banner = _draw_header_banner(
        body.shape[1],
        "STEP 1 DIAGNOSTIC: ORIGINAL CROP -> NORMALIZED (1024x1280)",
        f"Orig={ow}x{oh} | Crop=(x:{crop_rect['x']}, y:{crop_rect['y']}, w:{crop_rect['width']}, h:{crop_rect['height']})",
    )
    combined = np.vstack([banner, body])
    save_png_atomic(output_path, combined)


def render_structure_grid(
    norm_bgra: np.ndarray,
    structure: dict[str, Any],
    output_path: Path,
) -> None:
    """Step 2 診断 PNG: 座標グリッド＋顔枠＋首ピボット＋漫符アンカーのオーバーレイ画像を保存する。"""
    panel = draw_coordinate_grid(composite_on_checkerboard(norm_bgra, tile=24), step=100)
    h, w = panel.shape[:2]

    face = structure["faceRect"]
    fx, fy, fw, fh = int(face["x"]), int(face["y"]), int(face["width"]), int(face["height"])
    _draw_dashed_rect(panel, fx, fy, fx + fw, fy + fh, (246, 130, 59), thickness=3, dash=10)
    for hx, hy in [(fx, fy), (fx + fw, fy), (fx, fy + fh), (fx + fw, fy + fh)]:
        cv2.rectangle(panel, (hx - 5, hy - 5), (hx + 5, hy + 5), (255, 255, 255), -1)
        cv2.rectangle(panel, (hx - 5, hy - 5), (hx + 5, hy + 5), (246, 130, 59), 2)
    cv2.putText(
        panel,
        f"FACE ({fx},{fy},{fw}x{fh})",
        (max(8, fx), max(22, fy - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 90, 20),
        2,
        cv2.LINE_AA,
    )

    pivot = structure["neckPivot"]
    px, py = int(pivot["x"]), int(pivot["y"])
    split_y = int(structure.get("neckSplitY", py))
    cv2.line(panel, (max(0, px - 180), split_y), (min(w - 1, px + 180), split_y), (74, 163, 22), 2, cv2.LINE_AA)
    cv2.circle(panel, (px, py), 11, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(panel, (px, py), 11, (74, 163, 22), 3, cv2.LINE_AA)
    cv2.circle(panel, (px, py), 4, (74, 163, 22), -1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"NECK_PIVOT ({px},{py}) splitY={split_y}",
        (min(w - 310, px + 16), max(24, py + 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (30, 128, 21),
        2,
        cv2.LINE_AA,
    )

    anchors = structure.get("effectAnchors", {})
    for key, label in [("top", "TOP"), ("rightTemple", "R_TEMPLE"), ("leftTemple", "L_TEMPLE")]:
        pt = anchors.get(key)
        if not pt:
            continue
        ax, ay = int(pt["x"]), int(pt["y"])
        cv2.circle(panel, (ax, ay), 8, (199, 132, 2), -1, cv2.LINE_AA)
        cv2.circle(panel, (ax, ay), 8, (255, 255, 255), 2, cv2.LINE_AA)
        text_x = ax - 115 if key == "leftTemple" else ax + 12
        cv2.putText(
            panel,
            f"{label}({ax},{ay})",
            (max(6, min(w - 150, text_x)), max(20, ay + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (161, 105, 3),
            2,
            cv2.LINE_AA,
        )

    src_mode = structure.get("detectionSource", "manual")
    split_mode = structure.get("headSplitMode", "simple_split")
    banner = _draw_header_banner(
        w,
        "STEP 2 DIAGNOSTIC: FACE REGION / NECK PIVOT / EFFECT ANCHORS",
        f"Source={src_mode} | SplitMode={split_mode} | Grid=100px",
    )
    save_png_atomic(output_path, np.vstack([banner, panel]))


def render_noface_diff(
    src_bgra: np.ndarray,
    noface_bgra: np.ndarray,
    face_rect: dict[str, int],
    edge_score: float,
    outer_diff: float,
    output_path: Path,
) -> None:
    """Step 3 診断 PNG: 顔周辺の Before | After(+Grid) | 差分ヒートマップ 3 面比較を保存する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])
    pad_x = max(40, int(round(fw * 0.35)))
    pad_y = max(40, int(round(fh * 0.35)))
    x1 = max(0, fx - pad_x)
    y1 = max(0, fy - pad_y)
    x2 = min(w, fx + fw + pad_x)
    y2 = min(h, fy + fh + pad_y)

    roi_src = src_bgra[y1:y2, x1:x2]
    roi_out = noface_bgra[y1:y2, x1:x2]

    panel_size = 420
    rw = max(1, x2 - x1)
    rh = max(1, y2 - y1)
    scale = min(panel_size / rw, panel_size / rh)
    dw = max(120, int(round(rw * scale)))
    dh = max(120, int(round(rh * scale)))

    src_vis = composite_on_checkerboard(cv2.resize(roi_src, (dw, dh), interpolation=cv2.INTER_AREA), tile=14)
    out_vis = composite_on_checkerboard(cv2.resize(roi_out, (dw, dh), interpolation=cv2.INTER_AREA), tile=14)
    out_vis = draw_coordinate_grid(out_vis, step=50, scale_x=scale, scale_y=scale)

    # 絶対差分（BGR + Alpha 最大値）を強調ヒートマップ化
    abs_diff = np.abs(roi_src.astype(np.int16) - roi_out.astype(np.int16)).max(axis=2).astype(np.uint8)
    amplified = np.clip(abs_diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(cv2.resize(amplified, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLORMAP_JET)

    # 顔枠を各パネル上へ描画
    lfx = int(round((fx - x1) * scale))
    lfy = int(round((fy - y1) * scale))
    lfw = int(round(fw * scale))
    lfh = int(round(fh * scale))
    for p, title in [(src_vis, "BEFORE"), (out_vis, "AFTER (+50px local grid)"), (heat, "ABS DIFF HEATMAP")]:
        _draw_dashed_rect(p, lfx, lfy, lfx + lfw, lfy + lfh, (246, 130, 59), thickness=1, dash=6)
        cv2.putText(p, title, (8, dh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(p, title, (8, dh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (48, 32, 29), 1, cv2.LINE_AA)

    gap = np.full((dh, 12, 3), (250, 245, 245), dtype=np.uint8)
    body = np.hstack([src_vis, gap, out_vis, gap, heat])
    banner = _draw_header_banner(
        body.shape[1],
        "STEP 3 DIAGNOSTIC: NOFACE BEFORE / AFTER / DIFF",
        f"CropOrigin=({x1},{y1}) | EdgeResidual={edge_score:.4f} | OuterDiffRGBA={outer_diff:.6f}",
    )
    save_png_atomic(output_path, np.vstack([banner, body]))


def _blend_bgra_layer(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """診断画像用のストレートアルファ BGRA 合成ヘルパー。"""
    da = dst[:, :, 3:4].astype(np.float32) / 255.0
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
    drgb = dst[:, :, :3].astype(np.float32)
    srgb = src[:, :, :3].astype(np.float32)
    oa = sa + da * (1.0 - sa)
    safe = np.maximum(oa, 1e-6)
    orgb = (srgb * sa + drgb * da * (1.0 - sa)) / safe
    out = np.empty_like(dst)
    out[:, :, :3] = np.clip(orgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(oa[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    return out


def render_layer_sandwich_preview(
    src_bgra: np.ndarray,
    head_noface_bgra: np.ndarray,
    front_hair_bgra: np.ndarray,
    face_rect: dict[str, int],
    eyebrow_mode: str,
    eyebrow_opacity: float,
    scores: dict[str, float],
    output_path: Path,
) -> None:
    """Step 3 最小2層分離診断 PNG: Before / HeadNoface / FrontHair / Sandwich Test の 4 面比較を保存する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])
    pad_x = max(44, int(round(fw * 0.42)))
    pad_top = max(56, int(round(fh * 0.58)))
    pad_bottom = max(36, int(round(fh * 0.30)))
    x1 = max(0, fx - pad_x)
    y1 = max(0, fy - pad_top)
    x2 = min(w, fx + fw + pad_x)
    y2 = min(h, fy + fh + pad_bottom)

    roi_src = src_bgra[y1:y2, x1:x2]
    roi_head = head_noface_bgra[y1:y2, x1:x2]
    roi_hair = front_hair_bgra[y1:y2, x1:x2]

    # テスト用の仮パーツ（目 z=30 と眉 z=35/50）をローカル座標で描き、サンドイッチ合成を可視化
    rh, rw = roi_src.shape[:2]
    lfx, lfy = fx - x1, fy - y1
    test_eyes = np.zeros((rh, rw, 4), dtype=np.uint8)
    eye_y = int(round(lfy + fh * 0.46))
    eye_rx = max(6, int(round(fw * 0.085)))
    eye_ry = max(8, int(round(fh * 0.11)))
    for ex in (int(round(lfx + fw * 0.28)), int(round(lfx + fw * 0.72))):
        cv2.ellipse(test_eyes, (ex, eye_y), (eye_rx, eye_ry), 0, 0, 360, (70, 95, 220, 235), -1, cv2.LINE_AA)
        cv2.circle(test_eyes, (ex - 2, eye_y - 3), max(2, eye_rx // 3), (255, 255, 255, 255), -1, cv2.LINE_AA)

    test_brows = np.zeros((rh, rw, 4), dtype=np.uint8)
    brow_y = int(round(lfy + fh * 0.24))
    brow_alpha = int(round(np.clip(eyebrow_opacity, 0.0, 1.0) * 255))
    brow_thick = max(2, int(round(fh * 0.032)))
    cv2.ellipse(
        test_brows,
        (int(round(lfx + fw * 0.28)), brow_y),
        (max(8, int(round(fw * 0.12))), max(3, int(round(fh * 0.045)))),
        -8,
        195,
        345,
        (45, 50, 95, brow_alpha),
        brow_thick,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        test_brows,
        (int(round(lfx + fw * 0.72)), brow_y),
        (max(8, int(round(fw * 0.12))), max(3, int(round(fh * 0.045)))),
        8,
        195,
        345,
        (45, 50, 95, brow_alpha),
        brow_thick,
        cv2.LINE_AA,
    )

    sandwich = _blend_bgra_layer(roi_head, test_eyes)
    if eyebrow_mode == "behind_front_hair":
        sandwich = _blend_bgra_layer(sandwich, test_brows)
        sandwich = _blend_bgra_layer(sandwich, roi_hair)
    else:
        sandwich = _blend_bgra_layer(sandwich, roi_hair)
        sandwich = _blend_bgra_layer(sandwich, test_brows)

    panel_size = 340
    scale = min(panel_size / max(1, rw), panel_size / max(1, rh))
    dw = max(120, int(round(rw * scale)))
    dh = max(120, int(round(rh * scale)))

    panels_spec = [
        (roi_src, "BEFORE (ORIGINAL)"),
        (roi_head, "HEAD_NOFACE (z=20)"),
        (roi_hair, "FRONT_HAIR (z=40)"),
        (sandwich, "SANDWICH TEST"),
    ]
    vis_panels: list[np.ndarray] = []
    dfx = int(round(lfx * scale))
    dfy = int(round(lfy * scale))
    dfw = int(round(fw * scale))
    dfh = int(round(fh * scale))

    for arr, label in panels_spec:
        resized = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_AREA)
        vis = composite_on_checkerboard(resized, tile=14)
        _draw_dashed_rect(vis, dfx, dfy, dfx + dfw, dfy + dfh, (246, 130, 59), thickness=1, dash=6)
        cv2.putText(vis, label, (8, dh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (8, dh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (48, 32, 29), 1, cv2.LINE_AA)
        vis_panels.append(vis)

    gap = np.full((dh, 10, 3), (250, 245, 245), dtype=np.uint8)
    body = np.hstack([vis_panels[0], gap, vis_panels[1], gap, vis_panels[2], gap, vis_panels[3]])
    cov = float(scores.get("frontHairCoverage", 0.0))
    outer_diff = float(scores.get("outerDiffRgba", 0.0))
    banner = _draw_header_banner(
        body.shape[1],
        "STEP 3 DIAGNOSTIC: FRONT-HAIR SANDWICH LAYER SEPARATION",
        f"EyebrowMode={eyebrow_mode} (opacity={eyebrow_opacity:.2f}) | FrontHairCoverage={cov:.4f} | OuterDiffRGBA={outer_diff:.6f}",
    )
    save_png_atomic(output_path, np.vstack([banner, body]))


def _render_face_card(
    frame_bgra: np.ndarray,
    face_rect: dict[str, int],
    label: str,
    size: int = 220,
) -> np.ndarray:
    """face_rect を中心に顔アップを切り出し、市松模様背景とラベル帯を付けた BGR カードを返す。"""
    h, w = frame_bgra.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))

    cx = fx + fw * 0.5
    cy = fy + fh * 0.42
    span = max(fw, fh) * 1.65
    half = span * 0.5
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    roi = frame_bgra[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame_bgra

    resized = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    comp = composite_on_checkerboard(resized, tile=14)
    cv2.rectangle(comp, (0, size - 24), (size, size), (48, 32, 29), -1)
    cv2.putText(comp, label, (8, size - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    return comp


def render_lite_3x3_sheet(
    matrix_frames: list[list[np.ndarray]],
    face_rect: dict[str, int],
    qa: dict[str, Any],
    output_path: Path,
) -> None:
    """Lite モード検品用 3x3 コンタクトシート（目 3 状態 × 口 3 状態 + 4 指標バナー）を保存する。"""
    eye_labels = ("OPEN", "HALF", "CLOSED")
    mouth_labels = ("CLOSED", "SMALL", "WIDE")
    card_size = 220
    gap_x = np.full((card_size, 8, 3), (250, 245, 245), dtype=np.uint8)

    rows_vis: list[np.ndarray] = []
    for r, e_lbl in enumerate(eye_labels):
        row_cards: list[np.ndarray] = []
        for c, m_lbl in enumerate(mouth_labels):
            if c > 0:
                row_cards.append(gap_x)
            row_cards.append(_render_face_card(matrix_frames[r][c], face_rect, f"E:{e_lbl} / M:{m_lbl}", card_size))
        rows_vis.append(np.hstack(row_cards))

    hgap = np.full((8, rows_vis[0].shape[1], 3), (250, 245, 245), dtype=np.uint8)
    grid = np.vstack([rows_vis[0], hgap, rows_vis[1], hgap, rows_vis[2]])

    status_tag = "PASS" if qa.get("passed") else "FAIL"
    sub = (
        f"[{status_tag}] OpenClosed={float(qa.get('openClosedVsOrigRgbaDiff', 0.0)):.4f} | "
        f"Outer={float(qa.get('maxOuterRgbaDiff', 0.0)):.4f} | "
        f"Row={float(qa.get('maxRowOutsideMouthDiff', 0.0)):.4f} | "
        f"Col={float(qa.get('maxColOutsideEyeDiff', 0.0)):.4f} | "
        f"Overlap={int(qa.get('eyeMouthOverlapPixels', 0))}"
    )
    banner = _draw_header_banner(
        grid.shape[1],
        "STEP 4 LITE DIAGNOSTIC: 3x3 INDEPENDENT EYE & MOUTH MATRIX",
        sub,
    )
    save_png_atomic(output_path, np.vstack([banner, grid]))


def render_lite_timeline_strip(
    base_bgra: np.ndarray,
    lite_result: Any,
    face_rect: dict[str, int],
    keyframes: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """工程 4（発話中の瞬き重畳＋閉眼中音声停止検証）キーフレーム比較シートを保存する。"""
    from .lite_diff import compose_lite_frame

    if not keyframes:
        return

    card_size = 200
    cols = 4
    gap_x = np.full((card_size, 8, 3), (250, 245, 245), dtype=np.uint8)
    cards: list[np.ndarray] = []

    for kf in keyframes:
        e_state = str(kf.get("eye", "open"))
        m_state = str(kf.get("mouth", "closed"))
        e_ov = lite_result.eyes_half_bgra if e_state == "half" else (lite_result.eyes_closed_bgra if e_state == "closed" else None)
        m_ov = lite_result.mouth_small_bgra if m_state == "small" else (lite_result.mouth_wide_bgra if m_state == "wide" else None)
        frame = compose_lite_frame(base_bgra, e_ov, m_ov)
        label = f"t={int(kf['timeMs'])}ms E:{e_state} M:{m_state}"
        cards.append(_render_face_card(frame, face_rect, label, card_size))

    row_imgs: list[np.ndarray] = []
    blank_card = np.full((card_size, card_size, 3), (250, 245, 245), dtype=np.uint8)
    for start in range(0, len(cards), cols):
        chunk = cards[start : start + cols]
        while len(chunk) < cols:
            chunk.append(blank_card)
        row_parts: list[np.ndarray] = []
        for idx, card in enumerate(chunk):
            if idx > 0:
                row_parts.append(gap_x)
            row_parts.append(card)
        row_imgs.append(np.hstack(row_parts))

    hgap = np.full((8, row_imgs[0].shape[1], 3), (250, 245, 245), dtype=np.uint8)
    body_parts: list[np.ndarray] = []
    for r_idx, r_img in enumerate(row_imgs):
        if r_idx > 0:
            body_parts.append(hgap)
        body_parts.append(r_img)
    body = np.vstack(body_parts)
    banner = _draw_header_banner(
        body.shape[1],
        "STEP 4 LITE TIMELINE STRIP: BLINK + LIPSYNC + STOP DURING BLINK",
        "Independent 2-track verification keyframes (Section 8 Step 4)",
    )
    save_png_atomic(output_path, np.vstack([banner, body]))
