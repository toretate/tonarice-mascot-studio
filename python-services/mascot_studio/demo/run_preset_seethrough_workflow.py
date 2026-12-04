"""表情プリセット別「開眼＋開口」顔アップ画像の背景除去・原画整列・See-Through 順次実行ワークフロー。"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..comfyui_client import ComfyUiClient
from ..image_io import load_validated_rgba, save_png_atomic

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
_PLANS_DIR = Path(__file__).resolve().parents[4]
DEFAULT_ORIG_IMAGE = _WORKTREE_ROOT / "tests" / "assets" / "outfit_base.png"
DEFAULT_DEMO_DIR = _PLANS_DIR / "mascot_editor_next_gen" / "triptych_demo"
DEFAULT_COMFY_OUTPUT_DIR = Path(r"I:\SD\outputs\comfy")

PRESET_ORDER = ("happy", "angry", "troubled", "surprised")


def _rgba_to_white_bgr(bgra: np.ndarray) -> np.ndarray:
    """透過 BGRA を白背景 BGR へ変換する。"""
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    white = np.full_like(fg, 255.0)
    return np.clip(fg * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)


def _normalize_square_724(img_path: Path) -> np.ndarray:
    """生成画像を 724x724 の白背景中心 BGR へ正規化する（正方形でない場合も中央クロップ対応）。"""
    raw = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"生成画像を読み込めませんでした: {img_path}")
    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        bgr = _rgba_to_white_bgr(raw)
    else:
        bgr = raw[:, :, :3]

    h, w = bgr.shape[:2]
    if h != w:
        side = min(h, w)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        bgr = bgr[y0 : y0 + side, x0 : x0 + side]
    if bgr.shape[0] != 724 or bgr.shape[1] != 724:
        interp = cv2.INTER_AREA if bgr.shape[0] > 724 else cv2.INTER_CUBIC
        bgr = cv2.resize(bgr, (724, 724), interpolation=interp)
    return bgr


def _remove_background_floodfill(panel_bgr: np.ndarray) -> np.ndarray:
    """724x724 白背景画像を四隅フラッドフィルで綺麗に透過 PNG 化する。"""
    ph, pw = panel_bgr.shape[:2]
    mask = np.zeros((ph + 2, pw + 2), dtype=np.uint8)
    work = panel_bgr.copy()
    diff = (14, 14, 14)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    for seed in [(0, 0), (pw - 1, 0), (0, ph - 1), (pw - 1, ph - 1)]:
        cv2.floodFill(work, mask, seed, (0, 0, 0), diff, diff, flags)

    bg_mask = mask[1:-1, 1:-1] > 0
    fg_alpha = (~bg_mask).astype(np.float32)
    fg_u8 = cv2.erode((fg_alpha > 0.5).astype(np.uint8) * 255, np.ones((2, 2), np.uint8))
    soft_a = cv2.GaussianBlur(fg_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.75)

    rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
    rgba[:, :, :3] = panel_bgr
    rgba[:, :, 3] = np.clip(soft_a * 255.0, 0, 255).astype(np.uint8)
    rgba[rgba[:, :, 3] == 0] = 0
    return rgba


def _make_static_expression_mask(
    orig_bgra: np.ndarray,
    crop_box: dict[str, Any] | None = None,
) -> np.ndarray:
    """表情差分で動く目・眉・口を除いた帽子・前髪・輪郭・首元の固定マスクを作る。"""
    h, w = orig_bgra.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if crop_box is None:
        mask[140:590, 560:1020] = 255
        mask[orig_bgra[:, :, 3] < 64] = 0
        # 眉・両目・口（表情ごとに形が大きく変わる可動領域）を除外
        cv2.rectangle(mask, (650, 340), (925, 474), 0, -1)
        cv2.rectangle(mask, (735, 464), (845, 536), 0, -1)
        return mask

    cx = int(crop_box["x"])
    cy = int(crop_box["y"])
    cw = int(crop_box["width"])
    ch = int(crop_box["height"])
    rx1 = max(0, cx + int(round(cw * 0.05)))
    ry1 = max(0, cy + int(round(ch * 0.04)))
    rx2 = min(w, cx + cw - int(round(cw * 0.05)))
    ry2 = min(h, cy + ch)
    mask[ry1:ry2, rx1:rx2] = 255
    mask[orig_bgra[:, :, 3] < 64] = 0

    fr = crop_box.get("faceRect")
    if isinstance(fr, dict):
        fx, fy, fw, fh = int(fr["x"]), int(fr["y"]), int(fr["width"]), int(fr["height"])
        # 眉・両目・口帯を余裕をもって保護除外
        ex1 = max(0, fx - 14)
        ex2 = min(w, fx + fw + 14)
        ey1 = max(0, fy - int(round(fh * 0.45)))
        ey2 = min(h, fy + fh + 6)
        cv2.rectangle(mask, (ex1, ey1), (ex2, ey2), 0, -1)
    return mask


def _align_preset_to_orig(
    orig_white_bgr: np.ndarray,
    panel_bgr: np.ndarray,
    static_mask_orig: np.ndarray,
    crop_box: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """SIFT(AKAZE) + 固定領域マスク ECC で 724x724 生成画像を原画座標へ整列する。"""
    oh, ow = orig_white_bgr.shape[:2]
    if crop_box is None:
        roi_x1, roi_y1, roi_x2, roi_y2 = 420, 40, 1140, 760
        ex1, ey1, ex2, ey2 = 540, 150, 1040, 600
    else:
        cx, cy = int(crop_box["x"]), int(crop_box["y"])
        cw, ch = int(crop_box["width"]), int(crop_box["height"])
        pad_x = max(60, int(round(cw * 0.25)))
        pad_y = max(40, int(round(ch * 0.20)))
        roi_x1, roi_y1 = max(0, cx - pad_x), max(0, cy - pad_y)
        roi_x2, roi_y2 = min(ow, cx + cw + pad_x), min(oh, cy + ch + pad_y)
        ex1, ey1 = max(0, cx - 24), max(0, cy - 20)
        ex2, ey2 = min(ow, cx + cw + 24), min(oh, cy + ch + 24)
    orig_roi_gray = cv2.cvtColor(orig_white_bgr[roi_y1:roi_y2, roi_x1:roi_x2], cv2.COLOR_BGR2GRAY)
    panel_gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)

    detector = cv2.SIFT_create() if hasattr(cv2, "SIFT_create") else cv2.AKAZE_create()
    kp1, des1 = detector.detectAndCompute(panel_gray, None)
    kp2, des2 = detector.detectAndCompute(orig_roi_gray, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        raise RuntimeError("表情プリセット位置合わせの特徴点が不足しています。")

    norm_type = cv2.NORM_L2 if des1.dtype == np.float32 else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type)
    knn = matcher.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
    if len(good) < 8:
        singles = [pair[0] for pair in knn if len(pair) >= 1]
        good = sorted(singles, key=lambda x: x.distance)[:40]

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
    if m_p2o is None:
        raise RuntimeError("初期アフィン変換の推定に失敗しました。")

    sw, sh = ex2 - ex1, ey2 - ey1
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

    warp_delta = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    try:
        cc, refined_inv = cv2.findTransformECC(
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
    except cv2.error:
        cc = 0.0
        m_panel_to_orig = m_p2o

    return m_panel_to_orig, {"ecc": float(cc), "inliers": int(inliers.sum()) if inliers is not None else 0}


def _run_one_preset(
    demo_dir: Path,
    preset: str,
    orig_white: np.ndarray,
    static_mask: np.ndarray,
    client: ComfyUiClient,
    comfy_output_dir: Path,
    *,
    crop_box: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """単一プリセットの正規化・透過・整列・SeeThrough 実行と成果物退避を行う。"""
    p_dir = demo_dir / "presets" / preset
    raw_path = p_dir / "generated_raw.png"
    if not raw_path.is_file():
        raise FileNotFoundError(f"生成画像が見つかりません: {raw_path}")

    face_rgba_path = p_dir / "face_rgba.png"
    align_path = p_dir / "align.json"
    summary_path = p_dir / "seethrough_summary.json"
    st_raw_dir = p_dir / "seethrough_raw"

    panel_bgr = _normalize_square_724(raw_path)

    if force or not face_rgba_path.is_file():
        rgba = _remove_background_floodfill(panel_bgr)
        save_png_atomic(face_rgba_path, rgba)

    if force or not align_path.is_file():
        m_p2o, metrics = _align_preset_to_orig(orig_white, panel_bgr, static_mask, crop_box=crop_box)
        align_payload = {
            "preset": preset,
            "panelSize": {"width": 724, "height": 724},
            "transformPanelToOrig": m_p2o.tolist(),
            "alignMetrics": metrics,
        }
        align_path.write_text(json.dumps(align_payload, ensure_ascii=False, indent=4), encoding="utf-8")
    else:
        align_payload = json.loads(align_path.read_text(encoding="utf-8"))

    if not force and summary_path.is_file() and st_raw_dir.is_dir():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("layersJson") and (st_raw_dir / prev["layersJson"]).is_file():
            print(f"[{preset}] already completed, skipping SeeThrough.", flush=True)
            return {"align": align_payload, "seethrough": prev}

    print(f"[{preset}] starting SeeThrough workflow (ecc={align_payload['alignMetrics']['ecc']:.3f})...", flush=True)
    png_bytes = face_rgba_path.read_bytes()
    _, meta = client.run_seethrough_workflow(
        png_bytes,
        seed=42,
        timeout_sec=720.0,
        quant_mode="none",
        group_offload=True,
    )
    layers_json_name = str(meta.get("layersJson", "")).strip()
    cw, ch, layers = meta["seethroughLayers"]
    print(f"[{preset}] SeeThrough completed: {cw}x{ch}, layers={len(layers)}, json={layers_json_name}", flush=True)

    st_raw_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = layers_json_name.removesuffix("_layers.json")
    copied = 0
    if stem_prefix and comfy_output_dir.is_dir():
        for f in comfy_output_dir.glob(f"{stem_prefix}*"):
            if f.is_file():
                shutil.copy2(f, st_raw_dir / f.name)
                copied += 1

    summary = {
        "preset": preset,
        "layersJson": layers_json_name,
        "width": cw,
        "height": ch,
        "layerNames": [ly.name for ly in layers],
        "copiedFilesCount": copied,
        "rawDir": str(st_raw_dir),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=4), encoding="utf-8")
    return {"align": align_payload, "seethrough": summary}


def build_presets_index(demo_dir: Path) -> dict[str, Any]:
    """既存 neutral + 新規 4 プリセットのインデックス JSON (presets_index.json) を生成する。"""
    presets_dir = demo_dir / "presets"
    lite_meta = json.loads((demo_dir / "lite_manifest.json").read_text(encoding="utf-8"))
    neutral_st = json.loads((demo_dir / "seethrough_face_summary.json").read_text(encoding="utf-8"))

    index: dict[str, Any] = {
        "neutral": {
            "faceRgba": str(demo_dir / "right_panel_rgba.png"),
            "transformPanelToOrig": lite_meta["transformsPanelToOrig"]["right"],
            "alignMetrics": lite_meta["alignMetrics"]["right"],
            "panelSize": lite_meta["triptychPanelSize"],
            "rawDir": str(demo_dir / "seethrough_face_raw"),
            "layersJson": neutral_st["layersJson"],
        }
    }
    for preset in PRESET_ORDER:
        p_dir = presets_dir / preset
        align_path = p_dir / "align.json"
        st_path = p_dir / "seethrough_summary.json"
        if align_path.is_file() and st_path.is_file():
            al = json.loads(align_path.read_text(encoding="utf-8"))
            st = json.loads(st_path.read_text(encoding="utf-8"))
            index[preset] = {
                "faceRgba": str(p_dir / "face_rgba.png"),
                "transformPanelToOrig": al["transformPanelToOrig"],
                "alignMetrics": al["alignMetrics"],
                "panelSize": al["panelSize"],
                "rawDir": str(p_dir / "seethrough_raw"),
                "layersJson": st["layersJson"],
            }

    idx_path = presets_dir / "presets_index.json"
    idx_path.write_text(json.dumps(index, ensure_ascii=False, indent=4), encoding="utf-8")
    return index


def _run_neutral_if_needed(
    demo_dir: Path,
    client: ComfyUiClient,
    comfy_output_dir: Path,
    *,
    force: bool = False,
) -> None:
    """seethrough_face_summary.json が無い新規衣装向けに neutral 右パネルへ SeeThrough を実行する。"""
    st_summary_path = demo_dir / "seethrough_face_summary.json"
    st_raw_dir = demo_dir / "seethrough_face_raw"
    right_panel_path = demo_dir / "right_panel_rgba.png"
    if not right_panel_path.is_file():
        return
    if not force and st_summary_path.is_file() and st_raw_dir.is_dir():
        prev = json.loads(st_summary_path.read_text(encoding="utf-8"))
        if prev.get("layersJson") and (st_raw_dir / prev["layersJson"]).is_file():
            return

    print("[neutral] starting SeeThrough workflow...", flush=True)
    _, meta = client.run_seethrough_workflow(
        right_panel_path.read_bytes(),
        seed=42,
        timeout_sec=720.0,
        quant_mode="none",
        group_offload=True,
    )
    layers_json_name = str(meta.get("layersJson", "")).strip()
    cw, ch, layers = meta["seethroughLayers"]
    st_raw_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = layers_json_name.removesuffix("_layers.json")
    copied = 0
    if stem_prefix and comfy_output_dir.is_dir():
        for f in comfy_output_dir.glob(f"{stem_prefix}*"):
            if f.is_file():
                shutil.copy2(f, st_raw_dir / f.name)
                copied += 1
    summary = {
        "preset": "neutral",
        "layersJson": layers_json_name,
        "width": cw,
        "height": ch,
        "layerNames": [ly.name for ly in layers],
        "copiedFilesCount": copied,
        "rawDir": str(st_raw_dir),
    }
    st_summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=4), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="表情プリセット毎 See-Through ワークフロー実行")
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR, help="デモ作業ディレクトリパス")
    parser.add_argument("--orig-image", type=Path, default=DEFAULT_ORIG_IMAGE, help="原画 PNG パス")
    parser.add_argument("--comfy-output-dir", type=Path, default=DEFAULT_COMFY_OUTPUT_DIR, help="ComfyUI 出力フォルダ")
    parser.add_argument("--preset", choices=list(PRESET_ORDER), default=None, help="特定プリセットのみ実行")
    parser.add_argument("--force", action="store_true", help="完了済みでも再実行する")
    args = parser.parse_args()

    crop_box_path = args.demo_dir / "presets" / "face_crop_box.json"
    crop_box = json.loads(crop_box_path.read_text(encoding="utf-8")) if crop_box_path.is_file() else None

    loaded_orig = load_validated_rgba(args.orig_image)
    orig_white = _rgba_to_white_bgr(loaded_orig.bgra)
    static_mask = _make_static_expression_mask(loaded_orig.bgra, crop_box=crop_box)
    client = ComfyUiClient(timeout_sec=720.0)

    _run_neutral_if_needed(args.demo_dir, client, args.comfy_output_dir, force=bool(args.force))
    targets = [args.preset] if args.preset else list(PRESET_ORDER)
    for preset in targets:
        _run_one_preset(
            args.demo_dir,
            preset,
            orig_white,
            static_mask,
            client,
            args.comfy_output_dir,
            crop_box=crop_box,
            force=bool(args.force),
        )
        build_presets_index(args.demo_dir)

    print("Preset workflow completed:", list(build_presets_index(args.demo_dir).keys()), flush=True)


if __name__ == "__main__":
    main()
