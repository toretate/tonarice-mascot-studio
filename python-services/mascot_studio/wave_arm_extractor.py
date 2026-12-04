"""方式 B 用「パーで手を振る右腕」参照生成・位置合わせ・背景抜き抽出モジュール（See-Through 不使用）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .image_io import load_validated_rgba, save_png_atomic

CANVAS_W = 1024
CANVAS_H = 1280
# 参照切り出し領域 (768x768): 腕を大きく上げても枠内に収まるよう左側・上側にゆとりを取る
UPPER_REF_ROI = {"x": 120, "y": 40, "w": 768, "h": 768}


def _compute_upper_ref_rect(manifest: dict[str, Any], head_noface: np.ndarray) -> dict[str, int]:
    """キャラクターの頭部・胴体・両腕サイズに応じた上半身参照矩形を算出する。"""
    if not manifest.get("isNonhuman"):
        return dict(UPPER_REF_ROI)

    boxes = []
    ys, xs = np.where(head_noface[:, :, 3] > 20)
    if len(xs) > 0:
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    bp = manifest.get("bodyParts", {})
    for k in ("torso", "arm_r", "arm_l", "neck"):
        b = bp.get(k)
        if b and int(b.get("w", 0)) > 6:
            boxes.append((int(b["x"]), int(b["y"]), int(b["x"]) + int(b["w"]), int(b["y"]) + int(b["h"])))
    if not boxes:
        return {"x": 40, "y": 140, "w": 920, "h": 920}

    x1 = min(b[0] for b in boxes) - 110
    y1 = min(b[1] for b in boxes) - 36
    x2 = max(b[2] for b in boxes) + 64
    y2 = max(b[3] for b in boxes) + 32
    side = max(768, x2 - x1, y2 - y1)
    side = min(side, CANVAS_W)
    cx = (x1 + x2) // 2 - 20
    rx = max(0, min(CANVAS_W - side, cx - side // 2))
    ry = max(0, min(CANVAS_H - side, y1))
    return {"x": int(rx), "y": int(ry), "w": int(side), "h": int(side)}


def _demo_paths(demo_dir: Path) -> dict[str, Path]:
    """作業ディレクトリ配下の参照・出力ファイルパス群を返す。"""
    v2_assets = demo_dir / "v2_assets"
    body_parts = v2_assets / "body_parts"
    presets = demo_dir / "presets"
    wave_arm = presets / "wave_arm"
    return {
        "v2_assets": v2_assets,
        "body_parts": body_parts,
        "presets": presets,
        "wave_arm": wave_arm,
        "manifest": demo_dir / "v2_manifest.json",
        "upper_ref": presets / "orig_upper_no_wing_ref.png",
        "wave_part": body_parts / "arm_r_wave.png",
        "align_json": wave_arm / "align.json",
    }


def _paste_bgra(canvas: np.ndarray, patch: np.ndarray, x: float, y: float, opacity: float = 1.0) -> None:
    """BGRA パッチを canvas へ Porter-Duff over で合成する。"""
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


def _rgba_to_white_bgr(bgra: np.ndarray) -> np.ndarray:
    """透過 BGRA を純白 #FFFFFF 背景 BGR へ合成する。"""
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    white = np.full_like(fg, 255.0)
    return np.clip(fg * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)


def _trim_bgra(bgra: np.ndarray, pad: int = 2) -> tuple[np.ndarray, dict[str, int]]:
    """非透明画素の外接矩形へトリムし、(trimmed_bgra, box) を返す。"""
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


def _compose_upper_layers_without_wings(demo_dir: Path, include_arm_r: bool = True) -> np.ndarray:
    """v2_assets と v2_manifest から左右羽根を除いた上半身含む全身キャンバス (1024x1280) を合成する。"""
    paths = _demo_paths(demo_dir)
    v2_dir = paths["v2_assets"]
    body_dir = paths["body_parts"]
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)

    body_boxes = manifest["bodyParts"]
    # Z順に従って羽根を除いて合成（下位層から順に重ねる）
    order = ["back_hair", "leg_r", "leg_l"]
    if include_arm_r:
        order.append("arm_r")
    order.extend(["arm_l", "bottomwear", "torso", "neck"])
    for key in order:
        if key not in body_boxes:
            continue
        bx = body_boxes[key]
        part = load_validated_rgba(body_dir / f"{key}.png").bgra
        _paste_bgra(canvas, part, bx["x"], bx["y"], opacity=1.0)

    # 頭部（のっぺらぼう＋通常表情＋前髪）
    head = load_validated_rgba(v2_dir / "head_noface.png").bgra
    if include_arm_r:
        # 参照用には原画通りの自然な顔・前髪を重ねる
        p_dir = v2_dir / "presets" / "neutral"
        p_boxes = manifest["presetParts"]["neutral"]
        c_boxes = manifest["commonParts"]

        for side in ("r", "l"):
            ew_b = p_boxes[f"eyewhite-{side}"]
            ir_b = p_boxes[f"irides-{side}"]
            el_b = p_boxes[f"eyelash-{side}"]
            ew = load_validated_rgba(p_dir / f"eyewhite-{side}.png").bgra
            ir = load_validated_rgba(p_dir / f"irides-{side}.png").bgra
            el = load_validated_rgba(p_dir / f"eyelash-{side}.png").bgra

            _paste_bgra(head, ew, ew_b["x"], ew_b["y"], 1.0)
            ew_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
            ew_mask[ew_b["y"] : ew_b["y"] + ew_b["h"], ew_b["x"] : ew_b["x"] + ew_b["w"]] = ew[:, :, 3].astype(np.float32) / 255.0
            ew_mask = cv2.GaussianBlur(
                cv2.dilate((ew_mask > 0.08).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0,
                (0, 0),
                0.7,
            )
            ir_full = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
            _paste_bgra(ir_full, ir, ir_b["x"], ir_b["y"], 1.0)
            ir_full[:, :, 3] = np.clip(ir_full[:, :, 3].astype(np.float32) * ew_mask, 0, 255).astype(np.uint8)
            _paste_bgra(head, ir_full, 0, 0, 1.0)
            _paste_bgra(head, el, el_b["x"], el_b["y"], 1.0)

        nb = c_boxes["nose"]
        _paste_bgra(head, load_validated_rgba(v2_dir / "nose.png").bgra, nb["x"], nb["y"], 1.0)
        mb = c_boxes["mouth_closed"]
        _paste_bgra(head, load_validated_rgba(v2_dir / "mouth_closed.png").bgra, mb["x"], mb["y"], 1.0)

        front_hair = load_validated_rgba(v2_dir / "front_hair.png").bgra
        _paste_bgra(head, front_hair, 0, 0, 1.0)
        for side in ("r", "l"):
            eb = p_boxes[f"eyebrow-{side}"]
            _paste_bgra(head, load_validated_rgba(p_dir / f"eyebrow-{side}.png").bgra, eb["x"], eb["y"], 0.78)
    else:
        # 静的パーツシルエット用：前髪も必ず含める
        front_hair = load_validated_rgba(v2_dir / "front_hair.png").bgra
        _paste_bgra(head, front_hair, 0, 0, 1.0)

    _paste_bgra(canvas, head, 0, 0, 1.0)
    return canvas


def build_upper_ref_without_wings(demo_dir: Path) -> Path:
    """羽根なし上半身参照画像 (#FFFFFF 背景) を生成して保存する。"""
    paths = _demo_paths(demo_dir)
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    head_nf = load_validated_rgba(paths["v2_assets"] / "head_noface.png").bgra
    ref_roi = _compute_upper_ref_rect(manifest, head_nf)
    full_bgra = _compose_upper_layers_without_wings(demo_dir, include_arm_r=True)
    white_bgr = _rgba_to_white_bgr(full_bgra)
    rx, ry, rw, rh = ref_roi["x"], ref_roi["y"], ref_roi["w"], ref_roi["h"]
    crop = white_bgr[ry : ry + rh, rx : rx + rw].copy()
    paths["presets"].mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise RuntimeError("参照画像の PNG エンコードに失敗しました。")
    paths["upper_ref"].write_bytes(buf.tobytes())
    return paths["upper_ref"]


def _load_image_white_bg(path: Path) -> np.ndarray:
    """JPEG/PNG 画像を白背景 BGR へ正規化して読み込む。"""
    raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"生成画像を読み込めませんでした: {path}")
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        return _rgba_to_white_bgr(raw)
    return raw[:, :, :3].copy()


def _align_raw_to_canvas(
    raw_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    static_mask_canvas: np.ndarray,
    ref_roi: dict[str, int] | None = None,
    arm_sx: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """生成画像 raw_bgr を 1024x1280 キャンバス座標系へ SIFT + ECC で高精度整列する。"""
    raw_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)

    # 左腕側（生成で新規ポーズになっている側）を特徴点検出から除外し、胴体・顔・右腕に絞って安定化
    roi = ref_roi or UPPER_REF_ROI
    rx, ry, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
    ref_sift_mask = np.zeros((rh, rw), dtype=np.uint8)
    # 右腕（画面左）以外の静止側に特徴点を絞る
    if arm_sx is not None:
        cut_x_in_ref = max(0, min(rw - 40, arm_sx - 8 - rx))
    else:
        cut_x_in_ref = max(0, int(round(rw * 0.42)))
    ref_sift_mask[:, cut_x_in_ref:] = 255

    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    kp1, des1 = detector.detectAndCompute(raw_gray, None)
    kp2, des2 = detector.detectAndCompute(ref_gray, ref_sift_mask)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        raise RuntimeError("位置合わせ用の特徴点が不足しています。")

    norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
    if len(good) < 12:
        singles = [pair[0] for pair in knn if len(pair) >= 1]
        good = sorted(singles, key=lambda x: x.distance)[:60]

    pts_raw = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_ref = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    m_raw_to_ref, inliers = cv2.estimateAffinePartial2D(
        pts_raw,
        pts_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.5,
        maxIters=5000,
    )
    if m_raw_to_ref is None:
        raise RuntimeError("RANSAC アフィン推定に失敗しました。")

    # ECC 精密位置合わせ：静止パーツ（顔・頭・胴体・キャラ左腕、キャンバス x >= 455）で追い込む
    m_r2r_3x3 = np.vstack([m_raw_to_ref, [0.0, 0.0, 1.0]])
    init_ref = cv2.warpAffine(
        raw_bgr,
        m_raw_to_ref,
        (rw, rh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    ref_gray_f = ref_gray.astype(np.float32) / 255.0
    init_gray_f = cv2.cvtColor(init_ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # 静的パーツ ROI マスク（静止部位のエッジ・内部に限定）
    static_sub = (static_mask_canvas[ry : ry + rh, rx : rx + rw] > 32).astype(np.uint8) * 255
    static_sub = cv2.dilate(static_sub, np.ones((7, 7), np.uint8))
    static_sub[:, :cut_x_in_ref] = 0

    warp_delta = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 160, 1e-6)
    try:
        cc, refined_inv = cv2.findTransformECC(
            ref_gray_f,
            init_gray_f,
            warp_delta,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=static_sub,
            gaussFiltSize=5,
        )
        m_delta = cv2.invertAffineTransform(refined_inv.astype(np.float64))
        m_delta_3x3 = np.vstack([m_delta, [0.0, 0.0, 1.0]])
        m_raw_to_ref_refined = (m_delta_3x3 @ m_r2r_3x3)[:2, :]
    except cv2.error:
        cc = 0.0
        m_raw_to_ref_refined = m_raw_to_ref

    t_ref_to_canvas = np.array([[1.0, 0.0, float(rx)], [0.0, 1.0, float(ry)], [0.0, 0.0, 1.0]], dtype=np.float64)
    m_raw_to_canvas = (t_ref_to_canvas @ np.vstack([m_raw_to_ref_refined, [0.0, 0.0, 1.0]]))[:2, :]
    return m_raw_to_canvas, {"ecc": float(cc), "inliers": int(inliers.sum()) if inliers is not None else 0}


def _remove_white_background(bgr: np.ndarray) -> np.ndarray:
    """外周フラッドフィル＋境界ソフト化で白背景を除去した BGRA を返す。"""
    h, w = bgr.shape[:2]
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = bgr.copy()
    diff = (16, 16, 16)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    seeds = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2)]
    for sx, sy in seeds:
        if work[sy, sx, 0] > 235 and work[sy, sx, 1] > 235 and work[sy, sx, 2] > 235:
            cv2.floodFill(work, mask, (sx, sy), (0, 0, 0), diff, diff, flags)

    # 外周からのフラッドフィル領域のみを白背景として扱う（袖口カフスやロボット装甲の白いハイライト抜けを防ぐ）
    bg_mask = mask[1:-1, 1:-1] > 0

    fg_u8 = (~bg_mask).astype(np.uint8) * 255
    # 1px 侵食して外縁アンチエイリアスの白ハローを抑える
    fg_eroded = cv2.erode(fg_u8, np.ones((2, 2), np.uint8))
    soft_a = cv2.GaussianBlur(fg_eroded.astype(np.float32) / 255.0, (0, 0), sigmaX=0.75)

    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[:, :, :3] = bgr
    bgra[:, :, 3] = np.clip(soft_a * 255.0, 0, 255).astype(np.uint8)
    bgra[bgra[:, :, 3] == 0] = 0
    return bgra


def _checkerboard(w: int, h: int, cell: int = 16) -> np.ndarray:
    """確認用市松模様 BGR 背景を生成する。"""
    yy = np.arange(h, dtype=np.int32)[:, None] // cell
    xx = np.arange(w, dtype=np.int32)[None, :] // cell
    bg = np.empty((h, w, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (246, 242, 245)
    bg[~even] = (224, 218, 224)
    return bg


def extract_wave_arm(demo_dir: Path, raw_image_path: Path | None = None) -> dict[str, Any]:
    """生成済みポーズ画像を整列・透過抜き・胴体除外して arm_r_wave.png を抽出保存する。"""
    paths = _demo_paths(demo_dir)
    v2_dir = paths["v2_assets"]
    body_dir = paths["body_parts"]
    wave_dir = paths["wave_arm"]
    wave_dir.mkdir(parents=True, exist_ok=True)
    if not paths["upper_ref"].is_file():
        build_upper_ref_without_wings(demo_dir)
    ref_bgr = _load_image_white_bg(paths["upper_ref"])

    src_raw_path = raw_image_path or (wave_dir / "generated_raw.png")
    raw_bgr = _load_image_white_bg(src_raw_path)

    # 静的パーツキャンバス（arm_r と羽根を除くすべて）を合成し、マスクとして使う
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    head_nf = load_validated_rgba(v2_dir / "head_noface.png").bgra
    ref_roi = _compute_upper_ref_rect(manifest, head_nf)
    piv_arm_r = manifest.get("pivots", {}).get("armR", {"x": 454, "y": 412})
    arm_sx = int(round(piv_arm_r["x"]))
    arm_sy = int(round(piv_arm_r["y"]))

    static_canvas = _compose_upper_layers_without_wings(demo_dir, include_arm_r=False)
    static_alpha = static_canvas[:, :, 3]

    m_raw_to_canvas, align_metrics = _align_raw_to_canvas(raw_bgr, ref_bgr, static_alpha, ref_roi=ref_roi, arm_sx=arm_sx)

    warped_bgr = cv2.warpAffine(
        raw_bgr,
        m_raw_to_canvas,
        (CANVAS_W, CANVAS_H),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    warped_bgra = _remove_white_background(warped_bgr)

    # 静的パーツ除外マスクを構築（肩ピボット＋元 arm_r の肩付け根範囲だけ保護して torso 裏へ綺麗に差し込む）
    dil_k = 3 if manifest.get("isNonhuman") else 7
    static_dil = cv2.dilate((static_alpha > 20).astype(np.uint8) * 255, np.ones((dil_k, dil_k), np.uint8))
    arm_r_orig_box = manifest["bodyParts"]["arm_r"]
    arm_r_orig = load_validated_rgba(body_dir / "arm_r.png").bgra
    arm_r_orig_full = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    arm_r_orig_full[
        arm_r_orig_box["y"] : arm_r_orig_box["y"] + arm_r_orig_box["h"],
        arm_r_orig_box["x"] : arm_r_orig_box["x"] + arm_r_orig_box["w"],
    ] = arm_r_orig[:, :, 3]
    # 元 arm_r の肩周辺のみをわずかに膨張して保護し、襟の白・胴体脇のはみ出しを防ぐ
    shoulder_seed = (arm_r_orig_full > 20).astype(np.uint8) * 255
    shoulder_seed[min(CANVAS_H, arm_sy + (24 if manifest.get("isNonhuman") else 38)) :, :] = 0
    protect_shoulder = cv2.dilate(shoulder_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    protect_shoulder[:, min(CANVAS_W, arm_sx + 2) :] = 0
    protect_shoulder[: max(0, arm_sy - 14), :] = 0

    remove_mask = static_dil.copy()
    remove_mask[protect_shoulder > 0] = 0
    # 人間衣装では肩付け根に混入しやすい白い丸襟・肩フリル画素を除去する（ロボット装甲の銀ハイライトは残す）
    if not manifest.get("isNonhuman"):
        warped_hsv = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2HSV)
        collar_cream = (
            (warped_hsv[:, :, 2] > 185)
            & (warped_hsv[:, :, 1] < 75)
            & (np.arange(CANVAS_W)[None, :] >= max(0, arm_sx - 24))
            & (np.arange(CANVAS_H)[:, None] <= min(CANVAS_H, arm_sy + 68))
        )
        remove_mask[collar_cream] = 255
    remove_mask[:, min(CANVAS_W, arm_sx + 4) :] = 255
    remove_mask[: max(40, min(120, ref_roi["y"])), :] = 255
    remove_mask[min(CANVAS_H, arm_r_orig_box["y"] + arm_r_orig_box["h"] + 30) :, :] = 255

    remove_soft = cv2.GaussianBlur(remove_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=1.2)
    arm_only = warped_bgra.copy()
    arm_only[:, :, 3] = np.clip(arm_only[:, :, 3].astype(np.float32) * (1.0 - remove_soft), 0, 255).astype(np.uint8)

    # 最大連結成分（肩接続領域と繋がっている主体）のみ残してゴミを除去
    fg_bin = (arm_only[:, :, 3] > 28).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    best_label = 0
    best_score = -1
    ox1, ox2 = max(0, arm_sx - 44), min(CANVAS_W, arm_sx + 18)
    oy1, oy2 = max(0, arm_sy - 22), min(CANVAS_H, arm_sy + 53)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 300:
            continue
        overlap = int(np.sum(labels[oy1:oy2, ox1:ox2] == lbl))
        score = overlap * 100 + area
        if score > best_score:
            best_score = score
            best_label = lbl
    if best_label > 0:
        keep_mask = cv2.dilate((labels == best_label).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0
        arm_only[~keep_mask] = 0
    arm_only[arm_only[:, :, 3] <= 6] = 0

    trimmed, arm_box = _trim_bgra(arm_only, pad=2)
    body_dir.mkdir(parents=True, exist_ok=True)
    save_png_atomic(paths["wave_part"], trimmed)

    # デバッグ画像作成: 左=抽出単体（肩赤点）, 右=胴体＋羽根＋頭との合成確認
    bx_al = manifest["bodyParts"]["arm_l"]
    if manifest.get("isNonhuman"):
        roi_x1, roi_y1 = ref_roi["x"], ref_roi["y"]
        roi_x2, roi_y2 = ref_roi["x"] + ref_roi["w"], ref_roi["y"] + ref_roi["h"]
    else:
        roi_x1, roi_y1, roi_x2, roi_y2 = 120, 140, 760, 780
    dw, dh = 420, 420
    panel_solo_bgra = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    _paste_bgra(panel_solo_bgra, trimmed, arm_box["x"], arm_box["y"], 1.0)
    solo_crop = cv2.resize(panel_solo_bgra[roi_y1:roi_y2, roi_x1:roi_x2], (dw, dh), interpolation=cv2.INTER_AREA)
    solo_bg = _checkerboard(dw, dh)
    sa = solo_crop[:, :, 3:4].astype(np.float32) / 255.0
    solo_vis = np.clip(solo_crop[:, :, :3].astype(np.float32) * sa + solo_bg.astype(np.float32) * (1.0 - sa), 0, 255).astype(np.uint8)
    px_mark = int(round((arm_sx - roi_x1) * dw / (roi_x2 - roi_x1)))
    py_mark = int(round((arm_sy - roi_y1) * dh / (roi_y2 - roi_y1)))
    cv2.circle(solo_vis, (px_mark, py_mark), 6, (0, 0, 255), -1)
    cv2.putText(solo_vis, "EXTRACTED arm_r_wave (red=shoulder)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (48, 32, 29), 1, cv2.LINE_AA)

    comp_full = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    for k in ("wing_r", "wing_l", "back_hair", "leg_r", "leg_l"):
        bx = manifest["bodyParts"][k]
        _paste_bgra(comp_full, load_validated_rgba(body_dir / f"{k}.png").bgra, bx["x"], bx["y"], 1.0)
    _paste_bgra(comp_full, trimmed, arm_box["x"], arm_box["y"], 1.0)
    _paste_bgra(comp_full, load_validated_rgba(body_dir / "arm_l.png").bgra, bx_al["x"], bx_al["y"], 1.0)
    for k in ("bottomwear", "torso", "neck"):
        bx = manifest["bodyParts"][k]
        _paste_bgra(comp_full, load_validated_rgba(body_dir / f"{k}.png").bgra, bx["x"], bx["y"], 1.0)
    p_dir = v2_dir / "presets" / "happy"
    p_boxes = manifest["presetParts"]["happy"]
    head_h = load_validated_rgba(v2_dir / "head_noface.png").bgra
    for side in ("r", "l"):
        _paste_bgra(head_h, load_validated_rgba(p_dir / f"eyewhite-{side}.png").bgra, p_boxes[f"eyewhite-{side}"]["x"], p_boxes[f"eyewhite-{side}"]["y"], 1.0)
        _paste_bgra(head_h, load_validated_rgba(p_dir / f"irides-{side}.png").bgra, p_boxes[f"irides-{side}"]["x"], p_boxes[f"irides-{side}"]["y"], 1.0)
        _paste_bgra(head_h, load_validated_rgba(p_dir / f"eyelash-{side}.png").bgra, p_boxes[f"eyelash-{side}"]["x"], p_boxes[f"eyelash-{side}"]["y"], 1.0)
    _paste_bgra(head_h, load_validated_rgba(v2_dir / "nose.png").bgra, manifest["commonParts"]["nose"]["x"], manifest["commonParts"]["nose"]["y"], 1.0)
    _paste_bgra(head_h, load_validated_rgba(p_dir / "mouth_open.png").bgra, p_boxes["mouth_open"]["x"], p_boxes["mouth_open"]["y"], 1.0)
    _paste_bgra(head_h, load_validated_rgba(v2_dir / "front_hair.png").bgra, 0, 0, 1.0)
    for side in ("r", "l"):
        _paste_bgra(head_h, load_validated_rgba(p_dir / f"eyebrow-{side}.png").bgra, p_boxes[f"eyebrow-{side}"]["x"], p_boxes[f"eyebrow-{side}"]["y"], 0.78)
    _paste_bgra(comp_full, head_h, 0, 0, 1.0)

    comp_crop = cv2.resize(comp_full[roi_y1:roi_y2, roi_x1:roi_x2], (dw, dh), interpolation=cv2.INTER_AREA)
    comp_bg = _checkerboard(dw, dh)
    ca = comp_crop[:, :, 3:4].astype(np.float32) / 255.0
    comp_vis = np.clip(comp_crop[:, :, :3].astype(np.float32) * ca + comp_bg.astype(np.float32) * (1.0 - ca), 0, 255).astype(np.uint8)
    cv2.putText(comp_vis, f"COMPOSITED Z=14 (ECC={align_metrics['ecc']:.3f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (48, 32, 29), 1, cv2.LINE_AA)

    debug_img = np.hstack([solo_vis, np.full((dh, 8, 3), 255, dtype=np.uint8), comp_vis])
    ok_dbg, buf_dbg = cv2.imencode(".png", debug_img)
    if ok_dbg:
        (wave_dir / "extract_debug.png").write_bytes(buf_dbg.tobytes())

    info = {
        "ecc": align_metrics["ecc"],
        "inliers": align_metrics["inliers"],
        "transformRawToCanvas": m_raw_to_canvas.tolist(),
        "box": arm_box,
    }
    paths["align_json"].write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="方式 B 差し替え右腕の参照作成・抽出")
    parser.add_argument("--demo-dir", type=Path, required=True, help="デモ作業ディレクトリパス")
    parser.add_argument("--make-ref", action="store_true", help="羽根なし上半身参照画像を作成する")
    parser.add_argument("--extract", action="store_true", help="生成画像から arm_r_wave.png を抽出する")
    parser.add_argument("--raw", type=str, default="", help="生成画像パス（省略時は presets/wave_arm/generated_raw.png）")
    args = parser.parse_args()

    if args.make_ref:
        ref = build_upper_ref_without_wings(args.demo_dir)
        print("Created upper reference:", ref)
    if args.extract:
        raw_p = Path(args.raw) if args.raw else None
        res = extract_wave_arm(args.demo_dir, raw_p)
        print("Extracted wave arm:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
