"""Nano Banana 3 の部位別出力をスロットリグの座標で検品する。"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .constants import DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC
from .errors import InvalidInputError, QaFailedError, StudioError
from .http_client import post_json_with_logging, resolve_api_key
from .layer_checkpoints import LayerAttempt, latest_attempt, open_checkpoints, read_images
from .layer_providers import _resolve_nanobanana3_model
from .slot_rig_editor import _load_raw_regions


@dataclass(frozen=True)
class Part:
    id: str
    description: str
    z: int
    role: str
    required: bool = True


PASSES = (
    (
        Part("accessories", "wings and other external accessories behind the torso", 0, "accessory", False),
        Part("back_hair", "hair behind the head and shoulders", 10, "back_hair", False),
        Part("lower_body_clothing", "lower garment only, including skirt or shorts; no legs or shoes", 50, "body_part", False),
        Part("face_base", "face, chin, ears and neck; remove eyes and mouth and preserve original head shape", 70, "face_base"),
        Part("front_hair", "all foreground hair and bangs covering the face", 90, "front_hair", False),
        Part("headwear", "hat and head decorations", 100, "headwear", False),
    ),
    (
        Part("left_arm", "sleeve or arm on the viewer's left without hand or jacket center", 62, "body_part"),
        Part("right_arm", "sleeve or arm on the viewer's right without hand or jacket center", 63, "body_part"),
        Part("left_hand", "hand on the viewer's left only", 60, "body_part"),
        Part("right_hand", "hand on the viewer's right only", 61, "body_part"),
    ),
    (
        Part("left_leg", "leg or stocking on the viewer's left with no shoe", 20, "body_part"),
        Part("right_leg", "leg or stocking on the viewer's right with no shoe", 21, "body_part"),
        Part("left_shoe", "shoe on the viewer's left only", 30, "body_part", False),
        Part("right_shoe", "shoe on the viewer's right only", 31, "body_part", False),
    ),
    (
        Part("torso_base", "inferred shoulders-to-hips base in a plain opaque undershirt; no limbs, head or accessories", 40, "body_part"),
        Part("torso_jacket", "visible original upper garment center, collar and trim with both sleeves removed", 72, "body_part"),
    ),
)
PARTS = {part.id: part for phase in PASSES for part in phase}
PHASE_NAMES = ("head_outfit", "arms", "legs", "torso")
LABEL = re.compile(r"LAYER_ID:\s*([a-z][a-z0-9_]*)", re.IGNORECASE)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _fail(part: str, reason: str) -> None:
    raise QaFailedError(f"レイヤーを保存できません（{part}: {reason}）。", {"layerId": part, "reason": reason})


def _decode_layer(encoded: str, part: str, size: tuple[int, int]) -> np.ndarray:
    try:
        raw = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if raw.startswith(PNG_SIGNATURE) else None
    except (TypeError, ValueError, cv2.error):
        image = None
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        _fail(part, "8bit 透過 PNG ではありません")
    width, height = size
    h, w = image.shape[:2]
    if abs((w / h) / (width / height) - 1) > 0.01:
        _fail(part, "出力と原画の縦横比が一致しません")
    if not np.any(image[:, :, 3] == 0):
        _fail(part, "完全透明な画素がありません")
    if (w, h) == size:
        return image
    # 全キャンバスを同じ倍率で換算し、部位ごとの移動やトリミングは行わない。
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def _pass_prompt(phase):
    items = "\n".join(
        f"- {part.id}: {part.description}" + ("" if part.required else " (omit if absent)")
        for part in phase
    )
    return (
        "Separate only the listed layers from this standing mascot. Return each as a full-canvas transparent "
        "RGBA PNG with the same original framing and exact relative coordinates. Keep pose, proportions and colors. "
        "Pixels outside each part must have zero alpha. No crop, zoom, remapping, background, labels inside the image, "
        "or contact sheets. Keep visible shapes and only restore covered seams. "
        "Immediately before each image put a separate text part containing only LAYER_ID: <id>.\n" + items
    )


def _candidate_images(candidate):
    images = []
    pending = None
    for block in candidate.get("content", {}).get("parts", []):
        if block.get("thought"):
            continue
        if isinstance(block.get("text"), str):
            match = LABEL.fullmatch(block["text"].strip())
            pending = match[1].lower() if match else None
        inline = block.get("inlineData") or block.get("inline_data")
        if isinstance(inline, dict):
            images.append((pending, inline.get("data") or ""))
            pending = None
    return images


def _request_pass(phase, source_b64, key, model, size, timeout, archive=None):
    width, height = size
    gcd = math.gcd(width, height)
    response = post_json_with_logging(
        provider="gemini", label="Nano Banana 3", model=model,
        url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        payload={
            "contents": [{"role": "user", "parts": [
                {"text": _pass_prompt(phase)},
                {"inline_data": {"mime_type": "image/png", "data": source_b64}},
            ]}],
            "generationConfig": {
                "responseModalities": ["IMAGE", "TEXT"],
                "imageConfig": {"aspectRatio": f"{width // gcd}:{height // gcd}"},
            },
        },
        api_key=key, timeout_sec=timeout,
    )
    candidates = response.get("candidates") or [{}]
    candidate = candidates[0]
    images = _candidate_images(candidate)
    if archive is not None:
        archive(images)
        archive([image for other in candidates[1:] for image in _candidate_images(other)], reusable=False)
    if candidate.get("finishReason", "STOP") != "STOP":
        _fail(phase[0].id, "モデルが応答を完了しませんでした")
    return _validate_pass_images(phase, images, size)


def _validate_pass_images(phase, images, size):
    expected = {part.id for part in phase}
    output = {}
    for label, encoded in images:
        if label not in expected or label in output:
            _fail(phase[0].id, "画像に有効で一意な LAYER_ID がありません")
        output[label] = _decode_layer(encoded, label, size)
    missing = [part.id for part in phase if part.required and part.id not in output]
    if missing:
        _fail(", ".join(missing), "必須レイヤーがありません")
    return output


def _studio_face(rig_dir: Path, rig: dict, size: tuple[int, int]):
    emotions = rig.get("emotions", {})
    normal = emotions.get("normal") or emotions.get("neutral") or {}
    regions = rig["regions"]
    keys = {"eyes": normal.get("eye_open"), "mouth": normal.get("mouth_close")}
    if any(key not in regions for key in keys.values()):
        raise InvalidInputError("先に通常表情の開眼と閉口をスロットリグに登録してください。")
    raw = _load_raw_regions(rig_dir, {**rig, "regions": {key: regions[key] for key in keys.values()}})
    width, height = size
    output = []
    for z, (part_id, key) in enumerate(keys.items(), start=80):
        if key not in raw:
            _fail(part_id, "Studio の顔スロットを読み込めません")
        image, rect = raw[key]
        x, y, w, h = (rect[k] for k in ("x", "y", "w", "h"))
        if x < 0 or y < 0 or x + w > width or y + h > height or not image[:, :, 3].any():
            _fail(part_id, "Studio の顔スロットがキャンバス外または空です")
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        layer[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        output.append((z, part_id, "facial_part", layer))
    return output


def _validate_positions(layers, source, face, *, require_coverage=True):
    silhouette = source[:, :, 3] >= 128
    if silhouette.all() or not silhouette.any():
        _fail("source", "立ち絵に透過した輪郭が必要です")
    outer = cv2.dilate(silhouette.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    covered = np.zeros_like(silhouette)
    center = face["x"] + face["width"] / 2
    for part_id, image in layers.items():
        mask = image[:, :, 3] >= 128
        total = np.count_nonzero(mask)
        if not total or np.count_nonzero(mask & outer) / total < 0.80:
            _fail(part_id, "空のレイヤー、または原画の輪郭との重なりが不足しています")
        if part_id.startswith(("left_", "right_")):
            x = float(np.nonzero(mask)[1].mean())
            if (x < center) != part_id.startswith("left_"):
                _fail(part_id, "原画上の左右が一致しません")
        if part_id == "face_base":
            rect = (slice(face["y"], face["y"] + face["height"]), slice(face["x"], face["x"] + face["width"]))
            if mask[rect].mean() < 0.45:
                _fail(part_id, "顔の土台がリグの顔範囲と重なりません")
        # 原画の透明な余白に発生したノイズだけを取り除く。
        image[~outer] = 0
        covered |= mask & outer
    coverage = np.count_nonzero(covered & silhouette) / np.count_nonzero(silhouette)
    if require_coverage and coverage < 0.85:
        _fail("composite", f"原画のシルエットの被覆率が不足しています（{coverage:.1%}）")
    return coverage


def _run_checkpointed_pass(session, name, phase, source, face, encoded, model, size, timeout, env_file, retry_phase):
    previous = latest_attempt(session, name)
    if name != retry_phase and previous and previous[1].get("status") == "passed":
        try:
            cached = _validate_pass_images(phase, read_images(*previous), size)
            _validate_positions(cached, source, face, require_coverage=False)
            return cached, True
        except (OSError, ValueError, StudioError):
            # 破損した保存データは今回の実行で取り直す。
            pass
    if retry_phase and name != retry_phase:
        _fail(name, "この工程は未完了です。未完了の工程を再実行してください")

    attempt = LayerAttempt(session, name)
    try:
        key = resolve_api_key(("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"), env_file=env_file, provider_label="Gemini")
        layers = _request_pass(phase, encoded, key, model, size, timeout, archive=attempt.store_images)
        _validate_positions(layers, source, face, require_coverage=False)
    except (StudioError, OSError) as exc:
        summary = str(exc) if isinstance(exc, QaFailedError) else "API 応答の取得または画像の保存に失敗しました。"
        attempt.finish("failed", summary)
        raise
    attempt.finish("passed")
    return layers, False


def separate_production_layers(rig_dir, rig, source, face, *, model=None, timeout_sec=None, env_file=None, retry_phase=None):
    """部位別生成と既存の顔を合成し、全体の検品を通ったレイヤーだけ返す。"""
    height, width = source.shape[:2]
    size = (width, height)
    if not np.any(source[:, :, 3] == 0) or not np.any(source[:, :, 3] >= 128):
        raise InvalidInputError("Nano Banana 3 には透過済みの立ち絵が必要です。")
    face_layers = _studio_face(rig_dir, rig, size)
    ok, png = cv2.imencode(".png", source)
    if not ok:
        raise InvalidInputError("元画像の PNG エンコードに失敗しました。")
    encoded = base64.b64encode(png).decode("ascii")
    model = _resolve_nanobanana3_model(model)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise InvalidInputError("Gemini のモデル ID が不正です。")
    fingerprint = hashlib.sha256(png.tobytes() + json.dumps(
        [model, face, list(PHASE_NAMES), [_pass_prompt(phase) for phase in PASSES]],
        sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    session, resumable = open_checkpoints(
        rig_dir, fingerprint, model, source_png=png.tobytes(), face=face, require_existing=retry_phase is not None,
    )
    if retry_phase is not None and (retry_phase not in PHASE_NAMES or not resumable):
        raise InvalidInputError("指定工程を再実行できる中断済みの分離がありません。")
    timeout = timeout_sec if timeout_sec is not None else DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC
    layers = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {
            pool.submit(_run_checkpointed_pass, session, name, phase, source, face, encoded, model, size, timeout, env_file, retry_phase): name
            for name, phase in zip(PHASE_NAMES, PASSES, strict=True)
        }
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                produced, reused = job.result()
            except (StudioError, OSError) as exc:
                errors[name] = exc
                continue
            layers.update(produced)
            status = "保存済み出力を再利用" if reused else "出力を保存"
            print(f"[progress] Nano Banana 3 {name}: {status}", file=sys.stderr, flush=True)
    if errors:
        first = next(errors[name] for name in PHASE_NAMES if name in errors)
        raise first
    try:
        coverage = _validate_positions(layers, source, face)
    except QaFailedError as exc:
        raise QaFailedError(f"{exc} 保存画像を確認し、やり直す工程を指定してください。", exc.details) from exc
    ordered = [(PARTS[id].z, id, PARTS[id].role, image) for id, image in layers.items()]
    return model, sorted(ordered + face_layers, key=lambda layer: layer[0]), coverage, session.name
