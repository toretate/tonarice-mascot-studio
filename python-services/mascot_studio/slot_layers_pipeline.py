"""slot_rig 用の透過レイヤー分離とマニフェスト保存。"""

from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InvalidInputError
from .image_io import load_validated_rgba, save_png_atomic
from .layer_providers import create_front_hair_separator
from .noface_providers import generate_noface_local_array
from .slot_rig_editor import load_rig_manifest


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
    if any(word in text for word in ("hair", "head", "face_base", "face base", "髪", "頭", "顔ベース")):
        return "hair_head"
    if any(word in text for word in ("face", "eye", "mouth", "brow", "nose", "lip", "cheek", "facial", "顔", "目", "眉", "口", "鼻", "頬")):
        return "face_parts"
    if any(word in text for word in ("body", "outfit", "cloth", "torso", "arm", "leg", "体", "衣装", "服", "腕", "脚")):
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
    separator = create_front_hair_separator(
        provider=provider, model=model, base_url=base_url, seed=seed,
        seethrough_quant=seethrough_quant, seethrough_offload=seethrough_offload,
        timeout_sec=timeout_sec, env_file=env_file,
    )
    noface = generate_noface_local_array(source, face_rect)
    separated = separator.separate(source, noface, face_rect, neck_split_y)

    ordered: list[tuple[int, str, str, np.ndarray]] = list(separated.all_layers or [])
    if not ordered:
        ordered = [
            (0, "body", "body", separated.body_bgra),
            (1, "head_noface", "head_noface", separated.head_noface_bgra),
            (2, "front_hair", "front_hair", separated.front_hair_bgra),
        ]
    layers_dir = rig_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    manifest_layers = []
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
        filename = f"{index:02d}_{name}.png"
        save_png_atomic(layers_dir / filename, image)
        box = _bbox(image)
        manifest_layers.append({
            "id": name, "index": index, "zIndex": int(z_index), "name": name, "role": str(role),
            "groupId": _initial_group(str(role), name),
            "path": f"slot_rig/layers/{filename}", "visible": True, "opacity": 1.0,
            "bbox": box,
        })
        print(f"[progress] 保存中: {name}", file=sys.stderr, flush=True)

    payload = {
        "version": 1,
        "provider": separated.provider_id,
        "model": separated.model,
        "createdAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "canvas": {"width": width, "height": height},
        "groups": groups,
        "sourceImage": "slot_rig/orig_standing.png" if (rig_dir / "orig_standing.png").is_file() else f"slot_rig/{base_image_path.name}",
        "layers": manifest_layers,
    }
    _write_json_atomic(layers_dir / "layers_manifest.json", payload)
    print("[progress] レイヤー分離が完了しました。", file=sys.stderr, flush=True)
    return {"success": True, "manifest": payload}
