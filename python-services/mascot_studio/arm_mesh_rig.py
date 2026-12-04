"""2ボーン（肩＋肘）腕メッシュスキニングモジュール（方式 A 用）。"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# 各腕パーツのボーン定義（1024x1280 キャンバス座標系）
ARM_BONE_DEFS: dict[str, dict[str, Any]] = {
    "arm_r": {
        "shoulder": {"x": 454.0, "y": 412.0},
        "elbow": {"x": 406.0, "y": 530.0},
        "wrist": {"x": 342.0, "y": 634.0},
        "bendRadius": 58.0,
        "cols": 4,
        "rows": 18,
    },
    "arm_l": {
        "shoulder": {"x": 598.0, "y": 412.0},
        "elbow": {"x": 644.0, "y": 534.0},
        "wrist": {"x": 704.0, "y": 646.0},
        "bendRadius": 58.0,
        "cols": 4,
        "rows": 18,
    },
}


def _smoothstep01(t: float) -> float:
    """0..1 の範囲で滑らかな S 字補間値を返す。"""
    clamped = max(0.0, min(1.0, float(t)))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _rotate_point_2d(px: float, py: float, cx: float, cy: float, deg: float) -> tuple[float, float]:
    """点 (px, py) を中心 (cx, cy) まわりに deg 度回転する。"""
    if abs(deg) < 1e-6:
        return px, py
    rad = math.radians(deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    dx = px - cx
    dy = py - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def build_arm_mesh_grid(part_box: dict[str, int], bone_def: dict[str, Any]) -> dict[str, Any]:
    """パーツ矩形とボーン定義から腕軸整列 (s, n) メッシュ格子と肘ウェイトを構築する。"""
    sx = float(bone_def["shoulder"]["x"])
    sy = float(bone_def["shoulder"]["y"])
    ex = float(bone_def["elbow"]["x"])
    ey = float(bone_def["elbow"]["y"])
    wx = float(bone_def["wrist"]["x"])
    wy = float(bone_def["wrist"]["y"])
    bend_radius = float(bone_def["bendRadius"])
    cols = int(bone_def["cols"])
    rows = int(bone_def["rows"])

    vx = wx - sx
    vy = wy - sy
    length = max(1e-6, math.hypot(vx, vy))
    ax = vx / length
    ay = vy / length
    nx = -ay
    ny = ax

    # パーツバウンディングボックス 4 隅を (shoulder, A, N) 空間へ射影
    bx = float(part_box["x"])
    by = float(part_box["y"])
    bw = float(part_box["w"])
    bh = float(part_box["h"])
    corners = [
        (bx, by),
        (bx + bw, by),
        (bx, by + bh),
        (bx + bw, by + bh),
    ]
    s_vals = [(cx - sx) * ax + (cy - sy) * ay for cx, cy in corners]
    n_vals = [(cx - sx) * nx + (cy - sy) * ny for cx, cy in corners]

    s_min = min(s_vals) - 4.0
    s_max = max(s_vals) + 4.0
    n_min = min(n_vals) - 4.0
    n_max = max(n_vals) + 4.0

    s_elbow = (ex - sx) * ax + (ey - sy) * ay
    denom = max(1e-3, 2.0 * bend_radius)

    vertices: list[dict[str, float]] = []
    for r in range(rows + 1):
        s_pos = s_min + (s_max - s_min) * (r / float(rows))
        w_elbow = _smoothstep01((s_pos - (s_elbow - bend_radius)) / denom)
        for c in range(cols + 1):
            n_pos = n_min + (n_max - n_min) * (c / float(cols))
            rx = sx + s_pos * ax + n_pos * nx
            ry = sy + s_pos * ay + n_pos * ny
            vertices.append(
                {
                    "rx": rx,
                    "ry": ry,
                    "u": rx - bx,
                    "v": ry - by,
                    "w": w_elbow,
                }
            )

    return {
        "cols": cols,
        "rows": rows,
        "shoulder": (sx, sy),
        "elbow": (ex, ey),
        "vertices": vertices,
    }


def _apply_parent_transform(px: float, py: float, parent_mat_3x3: np.ndarray, ex_off: float, ey_off: float) -> tuple[float, float]:
    """3x3 同次親行列と分解ビュー用オフセットを適用してキャンバス座標を返す。"""
    tx = float(parent_mat_3x3[0, 0] * px + parent_mat_3x3[0, 1] * py + parent_mat_3x3[0, 2]) + ex_off
    ty = float(parent_mat_3x3[1, 0] * px + parent_mat_3x3[1, 1] * py + parent_mat_3x3[1, 2]) + ey_off
    return tx, ty


def _alpha_over_bgra(canvas: np.ndarray, src: np.ndarray) -> None:
    """同サイズ BGRA canvas 上に src を Porter-Duff over でインプレース合成する。"""
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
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


def _draw_mesh_triangle(
    arm_canvas: np.ndarray,
    row_buf: np.ndarray,
    part_bgra: np.ndarray,
    uv_pts: np.ndarray,
    dst_pts: np.ndarray,
    row_idx: int,
) -> None:
    """単一メッシュ三角形を重心 0.7px 膨張クリップ付きでワープし arm_canvas へ合成する。"""
    ch, cw = arm_canvas.shape[:2]

    # 重心から 0.7px 外側へ膨張したクリップ用頂点
    centroid = dst_pts.mean(axis=0)
    expanded_pts = np.empty_like(dst_pts)
    for i in range(3):
        dx = float(dst_pts[i, 0] - centroid[0])
        dy = float(dst_pts[i, 1] - centroid[1])
        dist = math.hypot(dx, dy)
        if dist > 1e-5:
            scale = 0.7 / dist
            expanded_pts[i, 0] = dst_pts[i, 0] + dx * scale
            expanded_pts[i, 1] = dst_pts[i, 1] + dy * scale
        else:
            expanded_pts[i] = dst_pts[i]

    x1 = max(0, int(math.floor(float(expanded_pts[:, 0].min()))) - 1)
    y1 = max(0, int(math.floor(float(expanded_pts[:, 1].min()))) - 1)
    x2 = min(cw, int(math.ceil(float(expanded_pts[:, 0].max()))) + 2)
    y2 = min(ch, int(math.ceil(float(expanded_pts[:, 1].max()))) + 2)
    rw = x2 - x1
    rh = y2 - y1
    if rw <= 0 or rh <= 0:
        return

    # アフィン変換行列は膨張前の正確な UV -> (Dst - ROI左上) 対応から算出
    dst_roi = dst_pts - np.array([[float(x1), float(y1)]], dtype=np.float32)
    area_uv = (uv_pts[1, 0] - uv_pts[0, 0]) * (uv_pts[2, 1] - uv_pts[0, 1]) - (uv_pts[2, 0] - uv_pts[0, 0]) * (uv_pts[1, 1] - uv_pts[0, 1])
    area_dst = (dst_roi[1, 0] - dst_roi[0, 0]) * (dst_roi[2, 1] - dst_roi[0, 1]) - (dst_roi[2, 0] - dst_roi[0, 0]) * (dst_roi[1, 1] - dst_roi[0, 1])
    if abs(area_uv) < 1e-3 or abs(area_dst) < 1e-3:
        return

    affine = cv2.getAffineTransform(uv_pts.astype(np.float32), dst_roi.astype(np.float32))
    warped = cv2.warpAffine(
        part_bgra,
        affine,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    exp_roi = np.round(expanded_pts - np.array([[float(x1), float(y1)]], dtype=np.float32)).astype(np.int32)
    clip_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(clip_mask, exp_roi, 255, lineType=cv2.LINE_8)

    in_tri = (clip_mask > 0) & (warped[:, :, 3] > 0)
    if not np.any(in_tri):
        return

    dst_region = arm_canvas[y1:y2, x1:x2]
    row_region = row_buf[y1:y2, x1:x2]

    # 同一または隣接行の膨張境界: 高いアルファ側を直接採用し二重ハロを防止
    same_or_adj = in_tri & ((row_region < 0) | ((row_idx - row_region) <= 1))
    higher_alpha = same_or_adj & (warped[:, :, 3] > dst_region[:, :, 3])
    if np.any(higher_alpha):
        dst_region[higher_alpha] = warped[higher_alpha]
        row_region[higher_alpha] = np.maximum(row_region[higher_alpha], row_idx)

    # 前腕が上腕へ折り返して重なる場合 (row 差 >= 2): Porter-Duff over で自然に重ねる
    fold_over = in_tri & (row_region >= 0) & ((row_idx - row_region) >= 2)
    if np.any(fold_over):
        sa = warped[:, :, 3:4].astype(np.float32)[fold_over] / 255.0
        da = dst_region[:, :, 3:4].astype(np.float32)[fold_over] / 255.0
        oa = sa + da * (1.0 - sa)
        safe = np.maximum(oa, 1e-6)
        orgb = (
            warped[:, :, :3].astype(np.float32)[fold_over] * sa
            + dst_region[:, :, :3].astype(np.float32)[fold_over] * da * (1.0 - sa)
        ) / safe
        d_rgb = dst_region[:, :, :3].copy()
        d_a = dst_region[:, :, 3].copy()
        d_rgb[fold_over] = np.clip(orgb, 0, 255).astype(np.uint8)
        d_a[fold_over] = np.clip(oa[:, 0] * 255.0, 0, 255).astype(np.uint8)
        dst_region[:, :, :3] = d_rgb
        dst_region[:, :, 3] = d_a
        row_region[fold_over] = row_idx


def render_bent_arm_to_canvas(
    canvas: np.ndarray,
    part_bgra: np.ndarray,
    part_box: dict[str, int],
    bone_def: dict[str, Any],
    parent_mat_3x3: np.ndarray,
    shoulder_deg: float,
    elbow_deg: float,
    *,
    exploded_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    """2ボーン（肩＋肘）角度補間スキニングで腕パーツをキャンバスへ合成する。"""
    ch, cw = canvas.shape[:2]
    ex_off, ey_off = exploded_offset

    # 肘曲げがほぼ 0 なら高速アフィンへフォールバック
    if abs(elbow_deg) < 0.05:
        sx = float(bone_def["shoulder"]["x"])
        sy = float(bone_def["shoulder"]["y"])
        rad = math.radians(shoulder_deg)
        c = math.cos(rad)
        s = math.sin(rad)
        m_rot = np.array(
            [
                [c, -s, sx - c * sx + s * sy],
                [s, c, sy - s * sx - c * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        m_box = np.array(
            [
                [1.0, 0.0, float(part_box["x"])],
                [0.0, 1.0, float(part_box["y"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        m_exp = np.array([[1.0, 0.0, ex_off], [0.0, 1.0, ey_off], [0.0, 0.0, 1.0]], dtype=np.float64)
        m_final = (m_exp @ parent_mat_3x3 @ m_rot @ m_box)[:2, :]
        warped = cv2.warpAffine(
            part_bgra,
            m_final,
            (cw, ch),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        _alpha_over_bgra(canvas, warped)
        return

    grid = build_arm_mesh_grid(part_box, bone_def)
    cols = grid["cols"]
    rows = grid["rows"]
    sx, sy = grid["shoulder"]
    ex, ey = grid["elbow"]
    verts = grid["vertices"]

    dst_coords: list[tuple[float, float]] = []
    uv_coords: list[tuple[float, float]] = []
    for v in verts:
        # まず肘ピボットまわりにウェイト付き回転、その後肩まわりに剛体回転
        px, py = _rotate_point_2d(v["rx"], v["ry"], ex, ey, v["w"] * elbow_deg)
        px, py = _rotate_point_2d(px, py, sx, sy, shoulder_deg)
        dx, dy = _apply_parent_transform(px, py, parent_mat_3x3, ex_off, ey_off)
        dst_coords.append((dx, dy))
        uv_coords.append((v["u"], v["v"]))

    arm_canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    row_buf = np.full((ch, cw), -99, dtype=np.int32)
    stride = cols + 1

    # 肩側から手先側へ向けてペインターズ順で三角形を描画
    for r in range(rows):
        for c in range(cols):
            i00 = r * stride + c
            i10 = i00 + 1
            i01 = (r + 1) * stride + c
            i11 = i01 + 1

            tri1_uv = np.array([uv_coords[i00], uv_coords[i10], uv_coords[i11]], dtype=np.float32)
            tri1_dst = np.array([dst_coords[i00], dst_coords[i10], dst_coords[i11]], dtype=np.float32)
            _draw_mesh_triangle(arm_canvas, row_buf, part_bgra, tri1_uv, tri1_dst, r)

            tri2_uv = np.array([uv_coords[i00], uv_coords[i11], uv_coords[i01]], dtype=np.float32)
            tri2_dst = np.array([dst_coords[i00], dst_coords[i11], dst_coords[i01]], dtype=np.float32)
            _draw_mesh_triangle(arm_canvas, row_buf, part_bgra, tri2_uv, tri2_dst, r)

    _alpha_over_bgra(canvas, arm_canvas)
