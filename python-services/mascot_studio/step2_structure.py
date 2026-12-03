"""Step 2: 顔領域・首ピボット・漫符アンカーの構造判定と手動数値更新。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .constants import DEFAULT_CLOUD_TIMEOUT_SEC
from .diagnostics import render_structure_grid
from .errors import InvalidInputError
from .http_client import JsonTransportFn as TransportFn
from .image_io import load_validated_rgba
from .project_store import ProjectStore
from .structure_providers import (
    StructureEstimator,
    create_structure_estimator,
    derive_default_structure,
)

_CASCADE_PATH = Path(__file__).resolve().parent.parent / "models" / "lbpcascade_animeface.xml"


def _detect_face_with_local_cascade(bgra: np.ndarray) -> dict[str, int] | None:
    """ローカル配置済みの lbpcascade_animeface.xml が存在する場合のみ顔検出を行う。"""
    if not _CASCADE_PATH.is_file():
        return None
    h, w = bgra.shape[:2]
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    cascade = cv2.CascadeClassifier(str(_CASCADE_PATH))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(max(48, w // 12), max(48, h // 12)),
    )
    if len(faces) == 0:
        return None
    # 上部かつ中心寄りの最大顔を優先採用する
    best = max(faces, key=lambda f: f[2] * f[3] - abs((f[0] + f[2] / 2) - w / 2) * 15)
    fx, fy, fw, fh = [int(v) for v in best]
    return {"x": fx, "y": fy, "width": fw, "height": fh}


def _estimate_face_from_silhouette(bgra: np.ndarray) -> dict[str, int]:
    """モデル未配置時でも外部通信なしで動作するアルファシルエット基準の初期推定。"""
    h, w = bgra.shape[:2]
    alpha = bgra[:, :, 3] > 16
    ys, xs = np.where(alpha)
    if len(xs) == 0:
        return {
            "x": w // 2 - 140,
            "y": int(h * 0.12),
            "width": 280,
            "height": 280,
        }

    top_y = int(ys.min())
    bot_y = int(ys.max())
    char_h = max(120, bot_y - top_y)
    # キャラクター上部（頭〜胸）付近の横幅から頭幅の目安を推定する
    head_band_y2 = min(h, top_y + max(60, int(char_h * 0.28)))
    band_ys, band_xs = np.where(alpha[top_y:head_band_y2, :])
    if len(band_xs) > 0:
        cx = int(round(float(band_xs.mean())))
        span_w = int(np.percentile(band_xs, 92) - np.percentile(band_xs, 8))
    else:
        cx = int(round(float(xs.mean())))
        span_w = max(160, int((xs.max() - xs.min()) * 0.45))

    fw = max(120, min(int(w * 0.65), int(round(span_w * 0.72))))
    fh = max(120, min(int(h * 0.45), int(round(fw * 1.05))))
    fx = max(0, min(w - fw, cx - fw // 2))
    fy = max(0, min(h - fh, top_y + max(12, int(round(char_h * 0.04)))))
    return {"x": fx, "y": fy, "width": fw, "height": fh}


def _derive_default_structure(
    face: dict[str, int],
    canvas_w: int,
    canvas_h: int,
    head_split_mode: str,
    detection_source: str,
) -> dict[str, Any]:
    """顔矩形から首ピボット・漫符アンカーの初期座標を導出する。"""
    fx, fy, fw, fh = face["x"], face["y"], face["width"], face["height"]
    cx = fx + fw // 2
    neck_y = min(canvas_h - 10, fy + fh + max(8, int(round(fh * 0.06))))

    return {
        "faceRect": face,
        "neckPivot": {"x": cx, "y": neck_y},
        "neckSplitY": neck_y,
        "headSplitMode": head_split_mode,
        "effectAnchors": {
            "top": {"x": cx, "y": max(16, fy - max(24, int(round(fh * 0.18))))},
            "rightTemple": {"x": min(canvas_w - 20, fx + fw + 24), "y": fy + max(16, int(round(fh * 0.22)))},
            "leftTemple": {"x": max(20, fx - 24), "y": fy + max(16, int(round(fh * 0.22)))},
        },
        "detectionSource": detection_source,
    }


def _validate_structure_bounds(structure: dict[str, Any], canvas_w: int, canvas_h: int) -> None:
    """構造座標が正規化キャンバス範囲内に収まっているか検証する。"""
    face = structure["faceRect"]
    fx, fy, fw, fh = face["x"], face["y"], face["width"], face["height"]
    if fw <= 16 or fh <= 16 or fx < 0 or fy < 0 or fx + fw > canvas_w or fy + fh > canvas_h:
        raise InvalidInputError(f"顔枠が正規化キャンバス範囲外です: {face}")
    split_mode = structure.get("headSplitMode")
    if split_mode not in ("none", "simple_split"):
        raise InvalidInputError(f"不正な headSplitMode です: {split_mode}")
    for key in ("neckPivot",):
        pt = structure[key]
        if not (0 <= pt["x"] < canvas_w and 0 <= pt["y"] < canvas_h):
            raise InvalidInputError(f"{key} がキャンバス範囲外です: {pt}")


def run_detect_structure(
    store: ProjectStore,
    require_model: bool = False,
    head_split_mode: str = "simple_split",
    expected_revision: int | None = None,
    provider: str = "local",
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
    coord_space: str = "auto",
    transport: TransportFn | None = None,
    estimator: StructureEstimator | None = None,
) -> dict[str, Any]:
    """StructureEstimator インタフェース経由で顔・首ピボット・漫符アンカーを推定し診断 PNG を出力する。"""
    if head_split_mode not in ("none", "simple_split"):
        raise InvalidInputError(f"不正な head_split_mode です: {head_split_mode}")

    active_estimator = estimator or create_structure_estimator(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        env_file=env_file,
        timeout_sec=timeout_sec,
        require_model=require_model,
        coord_space=coord_space,
        cascade_path=_CASCADE_PATH,
        transport=transport,
    )

    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        if not step1.get("output"):
            raise InvalidInputError("Step 1 が未実行のため構造判定を実行できません。")

        norm_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))
        structure = active_estimator.estimate(norm_loaded.bgra, head_split_mode=head_split_mode)
        structure.setdefault("provider", getattr(active_estimator, "provider_id", provider))
        _validate_structure_bounds(structure, norm_loaded.width, norm_loaded.height)

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            diag_rel = f"{rel_dir}/step2_structure_grid.png"
            render_structure_grid(norm_loaded.bgra, structure, store.resolve_rel(diag_rel))
            data["step2_structure"] = {
                "generation": gen_num,
                "dependsOn": {"step1": step1.get("generation")},
                **structure,
                "diagnostic": diag_rel,
                "stale": False,
            }
            store.mark_downstream_stale(data, from_step=2)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "detect-structure",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step2": saved["step2_structure"],
        "diagnostic": str(store.resolve_rel(saved["step2_structure"]["diagnostic"])),
    }


def run_set_structure(
    store: ProjectStore,
    face_rect: dict[str, int] | None = None,
    neck_pivot: dict[str, int] | None = None,
    neck_split_y: int | None = None,
    head_split_mode: str | None = None,
    effect_anchors: dict[str, dict[str, int]] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """顔枠・首ピボット・漫符アンカーを数値指定で更新し、診断 PNG を再出力する。"""
    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        if not step1.get("output"):
            raise InvalidInputError("Step 1 が未実行のため構造を更新できません。")
        norm_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))

        prev = data.get("step2_structure", {})
        base_face = face_rect or prev.get("faceRect")
        if not base_face:
            raise InvalidInputError("faceRect が未設定です。先に detect-structure または --face を指定してください。")

        mode = head_split_mode or prev.get("headSplitMode") or "simple_split"
        merged = _derive_default_structure(base_face, norm_loaded.width, norm_loaded.height, mode, "manual")
        if neck_pivot is not None:
            merged["neckPivot"] = neck_pivot
        elif prev.get("neckPivot") and face_rect is None:
            merged["neckPivot"] = prev["neckPivot"]

        if neck_split_y is not None:
            merged["neckSplitY"] = int(neck_split_y)
        elif prev.get("neckSplitY") is not None and face_rect is None:
            merged["neckSplitY"] = int(prev["neckSplitY"])
        else:
            merged["neckSplitY"] = int(merged["neckPivot"]["y"])

        if prev.get("effectAnchors") and face_rect is None:
            merged["effectAnchors"] = {**merged["effectAnchors"], **prev["effectAnchors"]}
        if effect_anchors:
            merged["effectAnchors"] = {**merged["effectAnchors"], **effect_anchors}

        _validate_structure_bounds(merged, norm_loaded.width, norm_loaded.height)

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            diag_rel = f"{rel_dir}/step2_structure_grid.png"
            render_structure_grid(norm_loaded.bgra, merged, store.resolve_rel(diag_rel))
            data["step2_structure"] = {
                "generation": gen_num,
                "dependsOn": {"step1": step1.get("generation")},
                **merged,
                "diagnostic": diag_rel,
                "stale": False,
            }
            store.mark_downstream_stale(data, from_step=2)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "set-structure",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step2": saved["step2_structure"],
        "diagnostic": str(store.resolve_rel(saved["step2_structure"]["diagnostic"])),
    }
