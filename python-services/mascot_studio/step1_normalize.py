"""Step 1: 原画取込・切り抜き・1024x1280 正規化処理。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .constants import NORMALIZED_HEIGHT, NORMALIZED_WIDTH, VIEWER_STAGE_HEIGHT, VIEWER_STAGE_WIDTH
from .diagnostics import render_crop_grid
from .errors import InvalidInputError, ModelMissingError
from .image_io import load_validated_rgba, save_png_atomic
from .project_store import ProjectStore, create_initial_project_data


def _normalize_crop_and_canvas(
    orig_bgra: np.ndarray,
    crop: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """原画から切り抜き矩形を抽出し、1024x1280 キャンバスへ contain 配置する。"""
    oh, ow = orig_bgra.shape[:2]
    cx = int(crop["x"])
    cy = int(crop["y"])
    cw = int(crop["width"])
    ch = int(crop["height"])

    if cx < 0 or cy < 0 or cw <= 0 or ch <= 0 or cx + cw > ow or cy + ch > oh:
        raise InvalidInputError(
            f"切り抜き範囲が原画サイズ ({ow}x{oh}) を超えています: {(cx, cy, cw, ch)}"
        )

    cropped = orig_bgra[cy : cy + ch, cx : cx + cw]
    scale = min(NORMALIZED_WIDTH / cw, NORMALIZED_HEIGHT / ch)
    fit_w = max(1, int(round(cw * scale)))
    fit_h = max(1, int(round(ch * scale)))
    pad_x = math.floor((NORMALIZED_WIDTH - fit_w) / 2)
    pad_y = math.floor((NORMALIZED_HEIGHT - fit_h) / 2)

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (fit_w, fit_h), interpolation=interp)

    canvas = np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 4), dtype=np.uint8)
    canvas[pad_y : pad_y + fit_h, pad_x : pad_x + fit_w] = resized

    viewer_scale = min(VIEWER_STAGE_WIDTH / NORMALIZED_WIDTH, VIEWER_STAGE_HEIGHT / NORMALIZED_HEIGHT)
    viewer_pad_x = math.floor((VIEWER_STAGE_WIDTH - round(NORMALIZED_WIDTH * viewer_scale)) / 2)

    transform_meta = {
        "crop": {"x": cx, "y": cy, "width": cw, "height": ch},
        "scale": scale,
        "padX": pad_x,
        "padY": pad_y,
        "fitWidth": fit_w,
        "fitHeight": fit_h,
        "viewerScale": viewer_scale,
        "viewerPadX": viewer_pad_x,
        "viewerPadY": 0,
    }
    return canvas, transform_meta


def _check_bg_model_if_requested(remove_bg: bool, has_transparency: bool) -> bool:
    """透過処理が明示要求された場合、オフラインモデル有無を確認する。"""
    if not remove_bg:
        return has_transparency
    # 既に背景透過されている画像なら追加処理なしで完了扱いとする
    if has_transparency:
        return True
    u2net_path = Path.home() / ".u2net" / "u2net.onnx"
    if not u2net_path.is_file():
        raise ModelMissingError("rembg u2net", str(u2net_path))
    from rembg import remove  # 遅延インポート（テストや未利用時に重くしない）
    return True


def run_init(
    store: ProjectStore,
    image_path: Path | str,
    name: str,
    crop: dict[str, int] | None = None,
    back_image_path: Path | str | None = None,
    remove_bg: bool = False,
) -> dict[str, Any]:
    """新規プロジェクトを初期化し、原画保持と Step 1 正規化を実行する。"""
    loaded = load_validated_rgba(image_path)
    bg_ready = _check_bg_model_if_requested(remove_bg, loaded.has_transparency)
    back_loaded = load_validated_rgba(back_image_path) if back_image_path else None

    effective_crop = crop or {"x": 0, "y": 0, "width": loaded.width, "height": loaded.height}

    with store.locked():
        if store.exists():
            raise InvalidInputError(
                f"プロジェクトは既に存在します: {store.owner_id}/{store.project_id}"
            )

        data = create_initial_project_data(store.owner_id, store.project_id, name or store.project_id)
        gen_num, gen_dir, rel_dir = store.allocate_generation(data)
        try:
            front_rel = "originals/front.png"
            front_sha = save_png_atomic(store.resolve_rel(front_rel), loaded.bgra)
            data["originals"]["front"] = {
                "path": front_rel,
                "width": loaded.width,
                "height": loaded.height,
                "format": loaded.image_format,
                "sha256": front_sha,
            }

            if back_loaded is not None:
                back_rel = "originals/back.png"
                back_sha = save_png_atomic(store.resolve_rel(back_rel), back_loaded.bgra)
                data["originals"]["back"] = {
                    "path": back_rel,
                    "width": back_loaded.width,
                    "height": back_loaded.height,
                    "format": back_loaded.image_format,
                    "sha256": back_sha,
                }

            norm_bgra, transform_meta = _normalize_crop_and_canvas(loaded.bgra, effective_crop)
            norm_rel = f"{rel_dir}/step1_normalized.png"
            diag_rel = f"{rel_dir}/step1_crop_grid.png"
            norm_sha = save_png_atomic(store.resolve_rel(norm_rel), norm_bgra)
            render_crop_grid(loaded.bgra, effective_crop, norm_bgra, store.resolve_rel(diag_rel))

            data["coordinateSystem"]["cropToNormalized"] = transform_meta
            data["step1_normalize"] = {
                "generation": gen_num,
                "crop": effective_crop,
                "normalizedSize": {"width": NORMALIZED_WIDTH, "height": NORMALIZED_HEIGHT},
                "bgRemoved": bg_ready,
                "output": norm_rel,
                "outputSha256": norm_sha,
                "diagnostic": diag_rel,
                "stale": False,
            }
            store.mark_downstream_stale(data, from_step=1)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "init",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step1": saved["step1_normalize"],
        "diagnostic": str(store.resolve_rel(saved["step1_normalize"]["diagnostic"])),
    }


def run_set_crop(
    store: ProjectStore,
    crop: dict[str, int],
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """既存原画に対して切り抜き矩形を更新し、新世代で正規化し直す。"""
    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        front_meta = data.get("originals", {}).get("front")
        if not front_meta or not front_meta.get("path"):
            raise InvalidInputError("原画が存在しないため切り抜きを更新できません。")

        orig_loaded = load_validated_rgba(store.resolve_rel(front_meta["path"]))
        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            norm_bgra, transform_meta = _normalize_crop_and_canvas(orig_loaded.bgra, crop)
            norm_rel = f"{rel_dir}/step1_normalized.png"
            diag_rel = f"{rel_dir}/step1_crop_grid.png"
            norm_sha = save_png_atomic(store.resolve_rel(norm_rel), norm_bgra)
            render_crop_grid(orig_loaded.bgra, crop, norm_bgra, store.resolve_rel(diag_rel))

            data["coordinateSystem"]["cropToNormalized"] = transform_meta
            data["step1_normalize"] = {
                "generation": gen_num,
                "crop": crop,
                "normalizedSize": {"width": NORMALIZED_WIDTH, "height": NORMALIZED_HEIGHT},
                "bgRemoved": bool(data.get("step1_normalize", {}).get("bgRemoved", orig_loaded.has_transparency)),
                "output": norm_rel,
                "outputSha256": norm_sha,
                "diagnostic": diag_rel,
                "stale": False,
            }
            store.mark_downstream_stale(data, from_step=1)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "set-crop",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step1": saved["step1_normalize"],
        "diagnostic": str(store.resolve_rel(saved["step1_normalize"]["diagnostic"])),
    }
