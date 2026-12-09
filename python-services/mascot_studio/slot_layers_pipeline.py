"""slot_rig 用の透過レイヤー分離とマニフェスト保存。"""

from __future__ import annotations

import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InvalidInputError
from .image_io import load_validated_rgba, save_png_atomic
from .layer_checkpoints import mark_published, read_record
from .layer_providers import create_front_hair_separator
from .noface_providers import generate_noface_local_array
from .slot_gemini_layers import separate_production_layers
from .slot_rig_editor import load_rig_manifest
from .slot_seethrough_checkpoint import checkpoint_seethrough

RESULT_PROVIDERS = frozenset({"gemini-nanobanana3", "comfyui-seethrough"})


def _bbox(image: np.ndarray) -> dict[str, int] | None:
    """アルファを持つ画素のキャンバス矩形を返す。"""
    ys, xs = np.where(image[:, :, 3] > 8)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}


def _fit_layer_to_canvas(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """出力の縦横比を保ち、元リグと同じ透明キャンバスへ中央配置する。"""
    if image.ndim != 3 or image.shape[2] != 4:
        raise InvalidInputError("プロバイダが返したレイヤー画像は BGRA 形式ではありません。")
    source_h, source_w = image.shape[:2]
    if source_w == width and source_h == height:
        return image
    scale = min(width / max(1, source_w), height / max(1, source_h))
    fitted_w = max(1, min(width, int(round(source_w * scale))))
    fitted_h = max(1, min(height, int(round(source_h * scale))))
    import cv2

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    fitted = cv2.resize(image, (fitted_w, fitted_h), interpolation=interpolation)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    left, top = (width - fitted_w) // 2, (height - fitted_h) // 2
    canvas[top : top + fitted_h, left : left + fitted_w] = fitted
    return canvas


def _initial_group(role: str, name: str) -> str:
    """レイヤー名・役割から標準グループ ID を決める。"""
    text = f"{role} {name}".lower().replace("-", "_")
    tokens = set(re.split(r"[\s_]+", text))
    # 耳のタグだけを照合し、topwear などの wear を耳と誤認しない。
    if tokens & {"ear", "ears", "earwear"} or any(
        word in text for word in ("hair", "head", "face_base", "face base", "髪", "頭", "顔ベース", "帽子", "耳")
    ):
        return "hair_head"
    if any(word in text for word in ("face", "eye", "iris", "irides", "mouth", "brow", "nose", "lip", "cheek", "facial", "顔", "目", "眉", "口", "鼻", "頬")):
        return "face_parts"
    if any(word in text for word in (
        "body", "neck", "outfit", "cloth", "torso", "topwear", "bottomwear", "handwear", "legwear",
        "footwear", "arm", "hand", "leg", "shoe", "体", "首", "衣装", "服", "腕", "手", "脚", "靴",
    )):
        return "body_outfit"
    return "other"


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """一時ファイル経由で UTF-8 JSON を置き換える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\r\n") as fp:
            json.dump(data, fp, ensure_ascii=False, indent=4)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def separate_slot_layers(
    rig_dir: Path,
    *,
    base_image_path: Path,
    provider: str = "local",
    model: str | None = None,
    base_url: str | None = None,
    seed: int | None = None,
    seethrough_quant: str = "none",
    seethrough_offload: bool = True,
    timeout_sec: float | None = None,
    env_file: str | Path | None = None,
    retry_layer_phase: str | None = None,
) -> dict[str, Any]:
    """立ち絵を分離し、slot_rig/layers に透過 PNG と一覧を保存する。"""
    rig = load_rig_manifest(rig_dir)
    canvas = rig.get("canvas") if isinstance(rig.get("canvas"), dict) else {}
    width, height = int(canvas.get("width", 0)), int(canvas.get("height", 0))
    if width < 1 or height < 1:
        raise InvalidInputError("slot_rig.json のキャンバス寸法が不正です。")
    face = rig.get("faceRect")
    if not isinstance(face, dict):
        raise InvalidInputError("先に Step 1 で顔範囲を設定してください。")
    face_rect = {
        "x": int(face.get("x", 0)), "y": int(face.get("y", 0)),
        "width": int(face.get("width", face.get("w", 0))),
        "height": int(face.get("height", face.get("h", 0))),
    }
    if face_rect["width"] <= 0 or face_rect["height"] <= 0:
        raise InvalidInputError("slot_rig.json の顔範囲が不正です。")

    source = load_validated_rgba(base_image_path).bgra
    if source.shape[1] != width or source.shape[0] != height:
        raise InvalidInputError(f"立ち絵サイズがリグと一致しません（立ち絵 {source.shape[1]}x{source.shape[0]}、リグ {width}x{height}）。")
    neck_hint = rig.get("neckSplitY", rig.get("neckPivot", {}).get("y") if isinstance(rig.get("neckPivot"), dict) else None)
    neck_split_y = min(height, max(face_rect["y"] + face_rect["height"], int(neck_hint or height * 0.72)))
    print("[progress] レイヤー分離を開始しています…", file=sys.stderr, flush=True)
    quality = None
    if retry_layer_phase and provider != "gemini-nanobanana3":
        raise InvalidInputError("再実行する工程を指定できるのは Nano Banana 3 だけです。")
    if provider == "gemini-nanobanana3":
        resolved_model, ordered, coverage, attempt_id = separate_production_layers(
            rig_dir, rig, source, face_rect, model=model, timeout_sec=timeout_sec, env_file=env_file, retry_phase=retry_layer_phase,
        )
        provider_id = provider
        quality = {"sourceSilhouetteCoverage": round(coverage, 4), "placement": "source_canvas", "face": "studio_slots", "attemptId": attempt_id}
    elif provider == "comfyui-seethrough":
        resolved_model, ordered, attempt_id = checkpoint_seethrough(
            rig_dir, source, face_rect, neck_split_y, create_separator=create_front_hair_separator,
            model=model, base_url=base_url, seed=seed,
            seethrough_quant=seethrough_quant, seethrough_offload=seethrough_offload,
            timeout_sec=timeout_sec, env_file=env_file,
        )
        provider_id = provider
        quality = {"attemptId": attempt_id}
    else:
        separator = create_front_hair_separator(
            provider=provider, model=model, base_url=base_url, seed=seed,
            seethrough_quant=seethrough_quant, seethrough_offload=seethrough_offload,
            timeout_sec=timeout_sec, env_file=env_file,
        )
        noface = generate_noface_local_array(source, face_rect)
        separated = separator.separate(source, noface, face_rect, neck_split_y)
        provider_id, resolved_model = separated.provider_id, separated.model
        ordered = list(separated.all_layers or [
            (0, "body", "body", separated.body_bgra),
            (1, "head_noface", "head_noface", separated.head_noface_bgra),
            (2, "front_hair", "front_hair", separated.front_hair_bgra),
        ])
    layers_dir = rig_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    manifest_layers = []
    # 更新前のマニフェストが参照する PNG を上書きせず、最後に参照を切り替える。
    generation_id = uuid.uuid4().hex
    pending_images = []
    used_ids: set[str] = set()
    groups = [
        {"id": "hair_head", "name": "髪・頭部", "visible": True, "opacity": 1.0, "collapsed": False},
        {"id": "face_parts", "name": "顔パーツ", "visible": True, "opacity": 1.0, "collapsed": False},
        {"id": "body_outfit", "name": "体・衣装", "visible": True, "opacity": 1.0, "collapsed": False},
        {"id": "other", "name": "その他", "visible": True, "opacity": 1.0, "collapsed": False},
    ]
    for index, (z_index, raw_name, role, raw_image) in enumerate(ordered):
        image = _fit_layer_to_canvas(raw_image, width, height)
        base_name = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(raw_name)).strip("_") or f"part_{index}"
        name = base_name
        suffix = 2
        while name in used_ids:
            name = f"{base_name}_{suffix}"
            suffix += 1
        used_ids.add(name)
        filename = f"{index:02d}_{name}_{generation_id}.png"
        pending_images.append((layers_dir / filename, image))
        box = _bbox(image)
        manifest_layers.append({
            "id": name, "index": index, "zIndex": int(z_index), "name": name, "role": str(role),
            "groupId": _initial_group(str(role), name),
            "path": f"slot_rig/layers/{filename}", "visible": True, "opacity": 1.0,
            "bbox": box,
        })

    payload = {
        "version": 1,
        "provider": provider_id,
        "model": resolved_model,
        "createdAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "canvas": {"width": width, "height": height},
        "groups": groups,
        "sourceImage": "slot_rig/orig_standing.png" if (rig_dir / "orig_standing.png").is_file() else f"slot_rig/{base_image_path.name}",
        "layers": manifest_layers,
    }
    if quality is not None:
        payload["quality"] = quality
    manifest_path = layers_dir / "layers_manifest.json"
    current = read_record(manifest_path)
    active_provider = current.get("provider")
    results_dir = rig_dir / "layer_results"
    candidate_written = False
    try:
        for path, image in pending_images:
            save_png_atomic(path, image)
        if active_provider in RESULT_PROVIDERS and active_provider != provider_id:
            _write_json_atomic(results_dir / f"{active_provider}.json", current)
        if provider_id in RESULT_PROVIDERS:
            _write_json_atomic(results_dir / f"{provider_id}.json", payload)
            candidate_written = True
        keep_active = provider_id in RESULT_PROVIDERS and active_provider in RESULT_PROVIDERS and active_provider != provider_id
        if not keep_active:
            _write_json_atomic(manifest_path, payload)
    except Exception:
        if not candidate_written:
            for path, _ in pending_images:
                path.unlink(missing_ok=True)
        raise
    if quality is not None:
        try:
            mark_published(rig_dir, quality["attemptId"])
        except OSError:
            print("[progress] 保存済みレイヤーを公開しましたが、履歴を更新できませんでした。", file=sys.stderr, flush=True)
    print("[progress] レイヤー分離が完了しました。", file=sys.stderr, flush=True)
    return {"success": True, "manifest": payload, "activeProvider": active_provider if keep_active else provider_id}
