"""ブラウザ版 Mascot Studio Milestone 2: AI 自動生成パイプライン（ベース・感情5パーツ・アクション）。"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .action_background import load_toonout_remover
from .anime_face_landmarks import load_anime_face_detector
from .body_rig import CANVAS_H, CANVAS_W, _trim_bgra
from .comfyui_client import ComfyUiClient
from .constants import DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC, DEFAULT_GEMINI_IMAGE_MODEL
from .errors import CloudApiError, InvalidInputError
from .face_tint import separate_face_tint
from .http_client import JsonTransportFn, post_json_with_logging, resolve_api_key, sanitize_secret
from .image_io import load_validated_rgba, save_png_atomic
from .motion_video_provider import resolve_comfyui_base_url
from .noface_providers import (
    composite_pixel_locked_face,
    create_noface_generator,
    prepare_square_face_crop,
)
from .nonhuman_rig import (
    _classify_crt_face_components,
    _detect_crt_screen_mask,
    _extract_glowing_leds_against_noface,
    _render_glowing_closed_eye_bar,
    extract_crt_screen_and_emissive_face,
    split_monolithic_topwear_head_neck_torso,
)
from .slot_atlas_rig import (
    _rgba_to_white_bgr,
    align_and_build_action_base,
    compose_emotion_eye_patch,
    resolve_idle_ground_y,
    synthesize_mouth_close,
    synthesize_mouth_open2,
)
from .slot_ai_cache import (
    BASE_NOFACE,
    COMMON_EYE_CLOSE,
    cache_path,
    emotion_cache_id,
    list_cached_emotion_ids,
    load_raw_edit,
    save_raw_edit,
    source_digest,
)
from .slot_rig_editor import (
    _load_raw_regions,
    _parts_cache_path,
    estimate_humanoid_face_rect,
    init_empty_slot_rig,
    load_rig_manifest,
    repack_slot_rig,
    validate_slot_id,
)

EMOTION_PROMPTS: dict[str, tuple[str, str]] = {
    "neutral": ("通常", "relaxed open eyes, resting brows, and a naturally open mouth"),
    "amusement": ("面白がり", "crinkled eyes, playful raised brows, and an open laughing mouth"),
    "excitement": ("興奮", "wide sparkling eyes, high brows, and a broad open grin"),
    "love": ("愛情", "soft affectionate eyes, gently arched brows, and a warm open smile"),
    "admiration": ("賞賛", "attentive shining eyes, raised brows, and an appreciative open smile"),
    "approval": ("賛同", "steady friendly eyes, relaxed brows, and a confident open smile"),
    "gratitude": ("感謝", "warm slightly narrowed eyes, lifted inner brows, and a thankful open smile"),
    "optimism": ("楽観", "bright expectant eyes, lightly raised brows, and an upbeat open smile"),
    "pride": ("誇り", "confident half-lidded eyes, lifted brows, and a proud open smile"),
    "relief": ("安堵", "softened eyes, relaxed brows, and a gently open exhaling mouth"),
    "caring": ("気遣い", "gentle concerned eyes, soft raised inner brows, and a reassuring open mouth"),
    "desire": ("欲求", "intent gazing eyes, slightly lifted brows, and an eager open mouth"),
    "curiosity": ("好奇心", "alert searching eyes, one raised brow, and a slightly open questioning mouth"),
    "realization": ("気づき", "suddenly widened eyes, lifted brows, and a small rounded open mouth"),
    "surprise": ("驚き", "wide startled eyes, high arched brows, and a round open mouth"),
    "annoyance": ("苛立ち", "narrowed sideways eyes, one lowered brow, and a tight asymmetric open mouth"),
    "sadness": ("悲しみ", "downcast eyes, raised inner brows, and a small downturned open mouth"),
    "grief": ("深い悲しみ", "tearful squinting eyes, pinched raised inner brows, and a wide open sobbing mouth"),
    "disappointment": ("失望", "lowered eyes, sloping brows, and a softly open downturned mouth"),
    "disapproval": ("不賛成", "stern narrowed eyes, lowered brows, and a firm open frowning mouth"),
    "disgust": ("嫌悪", "squinting eyes, knitted brows, and a curled asymmetric open mouth"),
    "embarrassment": ("当惑", "averted eyes, uneven raised brows, flushed cheeks, and a small awkward open mouth"),
    "fear": ("恐れ", "wide tense eyes, raised knitted brows, and a stretched open mouth"),
    "nervousness": ("緊張", "darting eyes, tense uneven brows, and a hesitant open mouth"),
    "confusion": ("混乱", "unevenly widened eyes, one raised brow, and a crooked questioning open mouth"),
    "remorse": ("後悔", "lowered apologetic eyes, knitted inner brows, and a subdued open mouth"),
    "normal": ("通常", "natural neutral open eyes, relaxed brows, and an open expressive smiling mouth"),
    "joy": ("喜び", "happy sparkling curved eyes, lifted brows, and a wide cheerful open smiling mouth"),
    "anger": ("怒り", "sharp fierce narrowed eyes, furrowed brows, and shouting angry open mouth"),
    "sad": ("悲しみ", "worried drooping eyes, sad tilted brows, and hesitant slightly open mouth"),
    "surprised": ("驚き", "wide startled open eyes, raised eyebrows, and round surprised open O-shaped mouth"),
    "shy": ("照れ", "bashful upward-glancing eyes, raised inner brows, blushing cheeks, and small shy open mouth"),
    "sleepy": ("眠い", "sleepy half-closed eyes, relaxed brows, and a yawning open mouth"),
}

POSITIVE_COMMON_MOUTH_CLOSE_EMOTIONS = frozenset({
    "normal", "neutral", "joy", "amusement", "excitement", "love", "admiration",
    "approval", "gratitude", "optimism", "pride", "relief", "caring",
})

LOCAL_EMOTION_GROUPS = {
    **dict.fromkeys((
        "joy", "amusement", "excitement", "love", "admiration", "approval",
        "gratitude", "optimism", "pride", "relief", "caring",
    ), "positive"),
    **dict.fromkeys(("anger", "annoyance", "disapproval", "disgust"), "anger"),
    **dict.fromkeys(("sadness", "sad", "grief", "disappointment", "remorse"), "sadness"),
    **dict.fromkeys((
        "desire", "curiosity", "realization", "surprise", "surprised",
        "embarrassment", "fear", "nervousness", "confusion",
    ), "surprise"),
    **dict.fromkeys(("neutral", "normal", "shy", "sleepy"), "neutral"),
}


ACTION_PROMPTS: dict[str, tuple[str, str]] = {
    "wave": ("手を振る", "raise one hand beside the shoulder with an open palm in a friendly wave"),
    "welcome": ("出迎える", "open both hands gently to the sides, palms up in a welcoming gesture"),
    "listen": ("話を聞く", "rest one hand lightly near the chest, with the other arm relaxed at the side"),
    "acknowledge": ("了解する", "give a clear thumbs-up with one hand held at chest height"),
    "think": ("考える", "bring one hand just below the chin in a thinking pose, leaving the entire face unobstructed"),
    "wait": ("少し待ってもらう", "hold one open palm toward the viewer at chest level in a gentle please-wait gesture"),
    "explain": ("説明する", "hold one palm up in front of the torso as if explaining an idea, with the other arm relaxed"),
    "point": ("指差し", "extend one hand forward and gently point toward the viewer, with the hand fully in frame"),
    "thank": ("お礼を言う", "bring both palms together lightly at chest height in a gesture of thanks"),
    "apologize": ("謝る", "clasp both hands low in front with shoulders slightly drawn in, keeping the head angle fixed"),
    "encourage": ("応援する", "raise one small clenched fist beside the chest with the elbow bent in encouragement"),
    "cheer": ("喜びバンザイ", "raise both arms overhead in celebration with both hands fully visible"),
}


def _emit_progress(message: str) -> None:
    """サーバー側ジョブ監視向けに stderr へ進捗ログを出力する。"""
    print(f"[progress] {message}", file=sys.stderr, flush=True)


def _norm_face_rect(face_rect: dict[str, Any] | None, cw: int = CANVAS_W, ch: int = CANVAS_H) -> dict[str, int]:
    """faceRect を {x, y, width, height} 形式へ正規化する。"""
    if not isinstance(face_rect, dict):
        return {"x": cw // 3, "y": ch // 6, "width": cw // 3, "height": ch // 4}
    fx = max(0, int(face_rect.get("x", cw // 3)))
    fy = max(0, int(face_rect.get("y", ch // 6)))
    fw = max(24, min(cw - fx, int(face_rect.get("width", face_rect.get("w", cw // 3)))))
    fh = max(24, min(ch - fy, int(face_rect.get("height", face_rect.get("h", ch // 4)))))
    return {"x": fx, "y": fy, "width": fw, "height": fh}


def _restore_canvas_from_base_region(
    rig_dir: Path,
    manifest: dict[str, Any],
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
) -> np.ndarray:
    """orig_standing.png または base リージョンから 1024x1280 立ち絵キャンバスを復元する。"""
    orig_path = rig_dir / "orig_standing.png"
    cw = int(manifest.get("canvas", {}).get("width", CANVAS_W))
    ch = int(manifest.get("canvas", {}).get("height", CANVAS_H))
    if orig_path.is_file():
        arr = load_validated_rgba(orig_path).bgra
        if arr.shape[:2] == (ch, cw):
            return arr
        return cv2.resize(arr, (cw, ch), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    base_entry = raw_regions.get("base")
    if base_entry is not None:
        patch, box = base_entry
        x, y, w, h = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
        if patch.shape[1] != w or patch.shape[0] != h:
            patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
        x2 = min(cw, x + w)
        y2 = min(ch, y + h)
        if x2 > x and y2 > y:
            canvas[y:y2, x:x2] = patch[: y2 - y, : x2 - x]
    return canvas


def _load_or_build_base_noface(rig_dir: Path, orig_1024: np.ndarray, manifest: dict[str, Any]) -> np.ndarray:
    """base_noface.png が存在すれば読み込み、無ければ base リージョンまたはローカル補完で返す。"""
    nf_path = rig_dir / "base_noface.png"
    cw = int(manifest.get("canvas", {}).get("width", CANVAS_W))
    ch = int(manifest.get("canvas", {}).get("height", CANVAS_H))
    if nf_path.is_file():
        arr = load_validated_rgba(nf_path).bgra
        return arr if arr.shape[:2] == (ch, cw) else cv2.resize(arr, (cw, ch), interpolation=cv2.INTER_AREA)
    from .noface_providers import generate_noface_local_array

    frect = _norm_face_rect(manifest.get("faceRect"), cw, ch)
    return generate_noface_local_array(orig_1024, frect)


def _detect_crt_capability(orig_1024: np.ndarray) -> tuple[bool, dict[str, Any]]:
    """立ち絵が暗色 CRT モニター＋発光 LED 構造を持つ非人間キャラか判定する。"""
    alpha = orig_1024[:, :, 3] > 20
    ys = np.where(alpha)[0]
    if len(ys) == 0:
        return False, {}
    y_min, y_max = int(ys.min()), int(ys.max())
    span = max(1, y_max - y_min + 1)

    split = split_monolithic_topwear_head_neck_torso(orig_1024)
    head_raw = split["head_raw"]
    screen_mask, screen_bbox = _detect_crt_screen_mask(head_raw)
    area = int(np.sum(screen_mask > 0))
    if area < 3500:
        return False, {"split": split}

    # CRT モニター画面は全身の上半分（頭部位置）にあり、矩形に近い充実率を持つ必要がある
    cy_rel = (float(screen_bbox["y"]) + float(screen_bbox["h"]) / 2.0 - float(y_min)) / float(span)
    if cy_rel > 0.42:
        return False, {"split": split}

    bbox_area = max(1, int(screen_bbox["w"]) * int(screen_bbox["h"]))
    fill_ratio = float(area) / float(bbox_area)
    if fill_ratio < 0.55:
        return False, {"split": split}

    screen_inner = cv2.erode(screen_mask, np.ones((7, 7), np.uint8)) > 0
    inner_count = int(np.sum(screen_inner))
    if inner_count < 1800:
        return False, {"split": split}

    hsv = cv2.cvtColor(head_raw[:, :, :3], cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    dark_mask = screen_inner & (v_channel < 105)
    dark_count = int(np.sum(dark_mask))
    if dark_count < 600:
        return False, {"split": split}

    dark_ratio = float(dark_count) / float(inner_count)
    v_med = float(np.median(v_channel[screen_inner]))
    if dark_ratio < 0.45 or v_med > 95.0:
        return False, {"split": split}

    extracted = extract_crt_screen_and_emissive_face(head_raw)
    ir_r = extracted["neutralParts"]["irides-r"][0]
    mouth = extracted["neutralParts"]["mouth_open"][0]
    has_leds = int(np.sum(ir_r[:, :, 3] > 120)) >= 40 and int(np.sum(mouth[:, :, 3] > 120)) >= 30
    return has_leds, {"split": split, "extracted": extracted, "screenMask": screen_mask, "screenBbox": screen_bbox}


def _extract_humanoid_eye_patch_in_box(
    edited_1024: np.ndarray,
    noface_1024: np.ndarray,
    target_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """指定目領域の前後 ±6px 範囲で編集後画像と noface ベースの差分から目パッチを抽出する。"""
    ch, cw = edited_1024.shape[:2]
    x1 = max(0, int(target_box["x"]) - 6)
    y1 = max(0, int(target_box["y"]) - 6)
    x2 = min(cw, int(target_box["x"]) + int(target_box["w"]) + 6)
    y2 = min(ch, int(target_box["y"]) + int(target_box["h"]) + 6)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((4, 4, 4), dtype=np.uint8), {"x": 0, "y": 0, "w": 4, "h": 4}

    edit_roi = edited_1024[y1:y2, x1:x2]
    nf_roi = noface_1024[y1:y2, x1:x2]
    lab_e = cv2.cvtColor(edit_roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_n = cv2.cvtColor(nf_roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab_e - lab_n, axis=2)
    alpha_gate = (edit_roi[:, :, 3] > 24).astype(np.float32)
    alpha_u8 = np.clip(np.clip((diff - 12.0) / 24.0, 0.0, 1.0) * alpha_gate * 255.0, 0, 255).astype(np.uint8)

    patch_roi = edit_roi.copy()
    patch_roi[:, :, 3] = alpha_u8
    patch_roi[patch_roi[:, :, 3] <= 8] = 0
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    canvas[y1:y2, x1:x2] = patch_roi
    return _trim_bgra(canvas, pad=2)


def _replace_file_with_retry(src: Path, dst: Path) -> None:
    """Windows の一時ロックを考慮してファイルを原子的に置換する。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError:
            if attempt >= 7:
                raise
            time.sleep(0.04)


def _build_initial_manifest_in_memory(orig_1024: np.ndarray, *, name: str = "") -> dict[str, Any]:
    """ディスク書き込みなしで初期スロットリグ用マニフェスト構造を組み立てる。"""
    _, base_box = _trim_bgra(orig_1024, pad=2)
    resolved_face = estimate_humanoid_face_rect(orig_1024, base_box)
    return {
        "schemaVersion": 1,
        "format": "tonarice_slot_rig_v1",
        "name": name.strip() or "Mascot Slot Rig",
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "faceRect": resolved_face,
        "groundAnchor": {
            "x": int(base_box["x"] + base_box["w"] // 2),
            "y": int(base_box["y"] + base_box["h"]),
        },
        "neckPivot": {
            "x": int(resolved_face["x"] + resolved_face["width"] // 2),
            "y": int(resolved_face["y"] + resolved_face["height"]),
        },
        "lipSyncDefault": {"includeClose": False, "frames": ["open2", "open"]},
        "emotions": {
            "normal": {
                "label": "通常",
                "eye_open": None,
                "eye_close": None,
                "mouth_close": None,
                "mouth_open2": None,
                "mouth_open": None,
            }
        },
        "actions": {
            "idle": {
                "label": "待機 (元ポーズ)",
                "baseRegion": "base",
                "mouthSet": "auto",
                "motion": {"swayAmp": 0.65, "hopAmp": 0.0, "freq": 1.0, "breathAmp": 1.0},
                "alignMetrics": {"ecc": 1.0, "inliers": 0},
            }
        },
        "regions": {},
    }


def _promote_staged_rig(staging_dir: Path, rig_dir: Path, *, clean_stale_parts: bool) -> None:
    """ステージングディレクトリで完成したリグ一式を本番 rig_dir へ公開する（slot_rig.json は最後）。"""
    rig_dir.mkdir(parents=True, exist_ok=True)
    staged_parts_dir = staging_dir / "parts"
    target_parts_dir = rig_dir / "parts"
    if clean_stale_parts and target_parts_dir.exists():
        staged_names = {p.name for p in staged_parts_dir.glob("*.png")} if staged_parts_dir.is_dir() else set()
        for old_png in target_parts_dir.glob("*.png"):
            if old_png.name not in staged_names:
                old_png.unlink(missing_ok=True)

    for rel_name in ("orig_standing.png", "base_noface.png"):
        src_file = staging_dir / rel_name
        if src_file.is_file():
            _replace_file_with_retry(src_file, rig_dir / rel_name)

    if staged_parts_dir.is_dir():
        target_parts_dir.mkdir(parents=True, exist_ok=True)
        for part_file in staged_parts_dir.glob("*.png"):
            _replace_file_with_retry(part_file, target_parts_dir / part_file.name)

    for rel_name in ("character_sheet.png",):
        src_file = staging_dir / rel_name
        if src_file.is_file():
            _replace_file_with_retry(src_file, rig_dir / rel_name)

    staged_action_sheets = sorted(staging_dir.glob("actions_sheet_*.png"))
    staged_action_sheet_names = {p.name for p in staged_action_sheets}
    for sheet_file in staged_action_sheets:
        _replace_file_with_retry(sheet_file, rig_dir / sheet_file.name)
    for old_sheet in rig_dir.glob("actions_sheet_*.png"):
        if old_sheet.name not in staged_action_sheet_names:
            old_sheet.unlink(missing_ok=True)

    manifest_src = staging_dir / "slot_rig.json"
    if manifest_src.is_file():
        _replace_file_with_retry(manifest_src, rig_dir / "slot_rig.json")


def _fit_standing_to_canvas(base_image_path: Path) -> np.ndarray:
    """立ち絵 PNG を論理 1024x1280 キャンバスに正規化配置して返す。"""
    loaded = load_validated_rgba(base_image_path)
    trimmed_src, _ = _trim_bgra(loaded.bgra, pad=2)
    sh, sw = trimmed_src.shape[:2]
    scale = min((CANVAS_W - 64) / max(1, sw), (CANVAS_H - 48) / max(1, sh))
    nw = max(4, min(CANVAS_W, int(round(sw * scale))))
    nh = max(4, min(CANVAS_H, int(round(sh * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    fitted = cv2.resize(trimmed_src, (nw, nh), interpolation=interp)
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    dx = max(0, (CANVAS_W - nw) // 2)
    dy = max(0, CANVAS_H - 24 - nh)
    canvas[dy : dy + nh, dx : dx + nw] = fitted
    return canvas


def _resolve_gemini_key(env_file: str | Path | None) -> str:
    return resolve_api_key(
        ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
        env_file=env_file,
        required=True,
        provider_label="Gemini",
    )


def _call_gemini_image_edit(
    *,
    image_png_bytes: bytes,
    prompt_text: str,
    model: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
    api_key: str | None = None,
) -> bytes:
    """Gemini 画像編集 API を呼び出して編集後の画像バイト列 (PNG/JPEG) を返す。"""
    api_key = api_key or _resolve_gemini_key(env_file)
    resolved_model = model or DEFAULT_GEMINI_IMAGE_MODEL
    img_b64 = base64.b64encode(image_png_bytes).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{resolved_model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt_text},
                    {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                ],
            }
        ],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }
    data = post_json_with_logging(
        provider="gemini",
        label="Gemini",
        model=resolved_model,
        url=url,
        headers=headers,
        payload=payload,
        api_key=api_key,
        timeout_sec=DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
        transport=transport,
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise CloudApiError("gemini", f"Gemini 応答から画像データを取得できませんでした: {exc}") from exc
    raise CloudApiError("gemini", "Gemini 応答に画像データが含まれていませんでした。")


def _remove_isolated_mouth_components(mouth_alpha: np.ndarray, band_x1: int, band_x2: int) -> bool:
    """口の中央にある主成分と、そこから 10 px 以内の成分だけを残す。"""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mouth_alpha > 0.12).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return False

    band_width = band_x2 - band_x1
    center_x = (band_x1 + band_x2) / 2
    components = np.arange(1, count)
    central = components[np.abs(centroids[1:, 0] - center_x) <= 0.35 * band_width]
    candidates = central if len(central) else components
    primary = candidates[np.argmax(stats[candidates, cv2.CC_STAT_AREA])]

    x, y, w, h = stats[primary, :4]
    boxes = stats[:, :4]
    dx = np.maximum(0, np.maximum(x - (boxes[:, 0] + boxes[:, 2]), boxes[:, 0] - (x + w)))
    dy = np.maximum(0, np.maximum(y - (boxes[:, 1] + boxes[:, 3]), boxes[:, 1] - (y + h)))
    keep = np.hypot(dx, dy) <= 10
    keep[0] = False
    foreground = keep[labels]

    # 残した成分に接する半透明の縁も維持する。
    fringe = cv2.dilate(foreground.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    mouth_alpha[~(foreground | ((labels == 0) & fringe))] = 0.0
    return True


def _extract_humanoid_face_patches(
    edited_1024: np.ndarray,
    noface_1024: np.ndarray,
    face_rect: dict[str, int],
    anchor_eye_box: dict[str, int] | None = None,
    anchor_mouth_box: dict[str, int] | None = None,
    mouth_support: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int], np.ndarray, dict[str, int]]:
    """編集後立ち絵と noface ベースの顔枠内差分から目パッチと口パッチを精密に切り出す。"""
    ch, cw = edited_1024.shape[:2]
    fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]

    edit_roi = edited_1024[fy : fy + fh, fx : fx + fw]
    nf_roi = noface_1024[fy : fy + fh, fx : fx + fw]
    lab_e = cv2.cvtColor(edit_roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_n = cv2.cvtColor(nf_roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab_e - lab_n, axis=2)

    alpha_gate = (edit_roi[:, :, 3] > 24).astype(np.float32)
    mid_x = fw / 2.0
    eye_min_y, eye_max_y = 0, fh
    if anchor_mouth_box is not None:
        mouth_top = anchor_mouth_box["y"] - fy
        if 3 < mouth_top <= fh:
            eye_max_y = mouth_top - 3
    if anchor_eye_box is not None:
        eye_top = anchor_eye_box["y"] - fy
        if 0 <= eye_top < eye_max_y:
            upper_padding = max(18, int(anchor_eye_box["h"] * 0.45))
            eye_min_y = max(0, eye_top - upper_padding)
    left_eye = None
    right_eye = None

    for thr, use_open, min_area in ((38.0, True, 30), (26.0, True, 24), (18.0, False, 16)):
        bw = ((diff > thr) & (alpha_gate > 0)).astype(np.uint8)
        bw[:eye_min_y] = 0
        bw[eye_max_y:] = 0
        if use_open:
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        num, _labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
        left_cands: list[tuple[int, int, int, int, int, float, float]] = []
        right_cands: list[tuple[int, int, int, int, int, float, float]] = []
        for idx in range(1, num):
            x, y, w_i, h_i, area = (int(v) for v in stats[idx])
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            if area < min_area or cy < fh * 0.20 or cy > fh * 0.78:
                continue
            if cx < mid_x:
                left_cands.append((area, x, y, w_i, h_i, cx, cy))
            else:
                right_cands.append((area, x, y, w_i, h_i, cx, cy))
        if left_cands and right_cands:
            left_cands.sort(reverse=True)
            right_cands.sort(reverse=True)
            left_eye = left_cands[0]
            right_eye = right_cands[0]
            break

    eye_alpha = np.zeros((fh, fw), dtype=np.float32)
    mouth_alpha = np.zeros((fh, fw), dtype=np.float32)
    split_y = min(eye_max_y, max(8, min(fh - 8, int(round(fh * 0.62)))))

    if left_eye is not None and right_eye is not None:
        _, lx, ly, lw_i, lh_i, lcx, _lcy = left_eye
        _, rx, ry, rw_i, rh_i, rcx, _rcy = right_eye
        # 赤面を差し引いた画像では、目の端や上まつ毛まで探索を広げる。
        eye_padding = max(6, round(fw * 0.07)) if mouth_support is not None else 6
        eye_x1 = max(0, min(lx, rx) - eye_padding)
        eye_x2 = min(fw, max(lx + lw_i, rx + rw_i) + eye_padding)
        eye_y1 = max(eye_min_y, min(ly, ry) - eye_padding)
        eye_y2 = min(eye_max_y, max(ly + lh_i, ry + rh_i) + 5)

        eye_alpha[eye_y1:eye_y2, eye_x1:eye_x2] = (
            np.clip((diff[eye_y1:eye_y2, eye_x1:eye_x2] - 12.0) / 24.0, 0.0, 1.0)
            * alpha_gate[eye_y1:eye_y2, eye_x1:eye_x2]
        )

        eye_cx = (lcx + rcx) / 2.0
        eye_dist = max(24.0, rcx - lcx)
        mx1 = max(0, int(round(eye_cx - max(20.0, eye_dist * 0.38))))
        mx2 = min(fw, int(round(eye_cx + max(20.0, eye_dist * 0.38))))
        my1 = max(eye_y2, min(fh - 10, eye_y2 + 3))
        my2 = min(fh - 4, int(round(fh * 0.90)))
        if my2 > my1 and mx2 > mx1:
            m_sub = diff[my1:my2, mx1:mx2] * alpha_gate[my1:my2, mx1:mx2]
            m_ys, m_xs = np.where(m_sub > 28.0)
            if len(m_xs) < 6:
                m_ys, m_xs = np.where(m_sub > 16.0)
            if len(m_xs) >= 4:
                bx1 = max(mx1, mx1 + int(m_xs.min()) - 6)
                bx2 = min(mx2, mx1 + int(m_xs.max()) + 7)
                by1 = max(my1, my1 + int(m_ys.min()) - 5)
                by2 = min(my2, my1 + int(m_ys.max()) + 6)
                mouth_alpha[by1:by2, bx1:bx2] = (
                    np.clip((diff[by1:by2, bx1:bx2] - 10.0) / 24.0, 0.0, 1.0)
                    * alpha_gate[by1:by2, bx1:bx2]
                )
        split_y = min(eye_max_y, min(fh - 8, max(8, eye_y2 + 2)))
    else:
        ex1, ex2 = max(0, int(round(fw * 0.10))), min(fw, int(round(fw * 0.90)))
        ey1, ey2 = max(eye_min_y, int(round(fh * 0.18))), split_y
        eye_alpha[ey1:ey2, ex1:ex2] = (
            np.clip((diff[ey1:ey2, ex1:ex2] - 10.0) / 26.0, 0.0, 1.0) * alpha_gate[ey1:ey2, ex1:ex2]
        )
        mx1, mx2 = max(0, int(round(fw * 0.26))), min(fw, int(round(fw * 0.74)))
        my1, my2 = split_y, min(fh, int(round(fh * 0.90)))
        mouth_alpha[my1:my2, mx1:mx2] = (
            np.clip((diff[my1:my2, mx1:mx2] - 10.0) / 26.0, 0.0, 1.0) * alpha_gate[my1:my2, mx1:mx2]
        )

    if mouth_support is not None:
        mouth_alpha = np.clip((diff - 8.0) / 22.0, 0.0, 1.0) * alpha_gate * mouth_support
        mouth_found = bool(np.any(mouth_alpha > 0.12))
    else:
        mouth_found = _remove_isolated_mouth_components(mouth_alpha, mx1, mx2)

    eye_canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    mouth_canvas = np.zeros((ch, cw, 4), dtype=np.uint8)

    eye_roi = edit_roi.copy()
    eye_roi[:, :, 3] = np.clip(eye_alpha * 255.0, 0, 255).astype(np.uint8)
    eye_roi[eye_roi[:, :, 3] <= 8] = 0
    eye_canvas[fy : fy + fh, fx : fx + fw] = eye_roi

    mouth_roi = edit_roi.copy()
    mouth_roi[:, :, 3] = np.clip(mouth_alpha * 255.0, 0, 255).astype(np.uint8)
    mouth_roi[mouth_roi[:, :, 3] <= 8] = 0
    mouth_canvas[fy : fy + fh, fx : fx + fw] = mouth_roi

    # 差分が極端に少ない場合（同一表情等）のフォールバック
    if int(np.sum(eye_canvas[:, :, 3] > 16)) < 16:
        ey1, ey2 = fy + max(eye_min_y, int(round(fh * 0.18))), fy + split_y
        ex1, ex2 = fx + int(round(fw * 0.14)), fx + int(round(fw * 0.86))
        eye_canvas[ey1:ey2, ex1:ex2] = edited_1024[ey1:ey2, ex1:ex2]
    if mouth_support is None and not mouth_found and int(np.sum(mouth_canvas[:, :, 3] > 16)) < 16:
        my1, my2 = fy + split_y, fy + int(round(fh * 0.88))
        mx1, mx2 = fx + int(round(fw * 0.30)), fx + int(round(fw * 0.70))
        if anchor_mouth_box is not None:
            # 差分がないときの原画フォールバックも基準口の矩形内に収める。
            mx1 = max(fx, anchor_mouth_box["x"])
            mx2 = min(fx + fw, anchor_mouth_box["x"] + anchor_mouth_box["w"])
            my1 = max(fy + split_y, anchor_mouth_box["y"])
            my2 = min(fy + fh, anchor_mouth_box["y"] + anchor_mouth_box["h"])
        if mx2 > mx1 and my2 > my1:
            mouth_canvas[my1:my2, mx1:mx2] = edited_1024[my1:my2, mx1:mx2]

    eye_patch, eye_box = _trim_bgra(eye_canvas, pad=2)
    mouth_patch, mouth_box = _trim_bgra(mouth_canvas, pad=2)
    return eye_patch, eye_box, mouth_patch, mouth_box


def _synthesize_local_humanoid_close_eye(eye_open_arr: np.ndarray, eye_open_box: dict[str, int]) -> tuple[np.ndarray, dict[str, int]]:
    """人間キャラ用の簡易閉じ目パッチ（各目の実際の配置に合わせた上まぶた曲線）を生成する。"""
    ew = max(12, int(eye_open_arr.shape[1]))
    eh = max(12, int(eye_open_arr.shape[0]))
    patch = np.zeros((eh, ew, 4), dtype=np.uint8)

    mid = ew // 2
    eye_boxes: list[tuple[int, int, int, int]] = []
    for x_start, x_end in ((0, mid), (mid, ew)):
        sub_ys, sub_xs = np.where(eye_open_arr[:, x_start:x_end, 3] > 40)
        if len(sub_xs) >= 8:
            bx = x_start + int(sub_xs.min())
            by = int(sub_ys.min())
            bw_i = max(8, int(sub_xs.max() - sub_xs.min() + 1))
            bh_i = max(8, int(sub_ys.max() - sub_ys.min() + 1))
            eye_boxes.append((bx, by, bw_i, bh_i))

    if len(eye_boxes) < 2:
        default_w = max(10, int(round(ew * 0.28)))
        default_h = max(12, int(round(eh * 0.50)))
        default_y = max(0, int(round(eh * 0.25)))
        eye_boxes = [
            (max(0, int(round(ew * 0.14))), default_y, default_w, default_h),
            (max(0, ew - int(round(ew * 0.14)) - default_w), default_y, default_w, default_h),
        ]

    opaque = eye_open_arr[:, :, 3] > 80
    lash_bgr = (56, 40, 38)
    if np.any(opaque):
        rgb_vals = eye_open_arr[:, :, :3][opaque]
        luma = cv2.cvtColor(rgb_vals.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY).reshape(-1)
        dark_vals = rgb_vals[luma <= np.percentile(luma, 12)]
        if len(dark_vals) > 0:
            med = np.median(dark_vals, axis=0)
            lash_bgr = (int(med[0]), int(med[1]), int(med[2]))
    lash_bgra = (lash_bgr[0], lash_bgr[1], lash_bgr[2], 255)

    for ex, ey, ew_i, eh_i in eye_boxes:
        ax_cx = ex + ew_i // 2
        ax_cy = ey + int(round(eh_i * 0.56))
        ax_rx = max(6, int(round(ew_i * 0.44)))
        ax_ry = max(3, int(round(eh_i * 0.16)))
        thickness = max(3, min(5, int(round(eh_i * 0.11))))
        cv2.ellipse(patch, (ax_cx, ax_cy), (ax_rx, ax_ry), 0, 15, 165, lash_bgra, thickness, cv2.LINE_AA)

    trimmed, local_box = _trim_bgra(patch, pad=2)
    return trimmed, {
        "x": int(eye_open_box["x"] + local_box["x"]),
        "y": int(eye_open_box["y"] + local_box["y"]),
        "w": int(local_box["w"]),
        "h": int(local_box["h"]),
    }


def _synthesize_local_emotion_preview(
    orig_1024: np.ndarray,
    noface_1024: np.ndarray,
    face_rect: dict[str, int],
    emotion_id: str,
    is_crt: bool,
) -> np.ndarray:
    """オフライン (`local`) テスト用の感情差分画像を生成する。"""
    out = noface_1024.copy()
    fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
    eye_color = (248, 238, 110, 255) if is_crt else (64, 52, 92, 255)
    mouth_color = (248, 238, 110, 255) if is_crt else (70, 82, 215, 255)

    lx = fx + int(round(fw * 0.30))
    rx = fx + int(round(fw * 0.70))
    ey = fy + int(round(fh * 0.38))
    mx = fx + fw // 2
    my = fy + int(round(fh * 0.72))
    ew = max(8, fw // 10)
    eh = max(10, fh // 9)

    group = LOCAL_EMOTION_GROUPS.get(emotion_id, "neutral")
    if group == "positive":
        cv2.ellipse(out, (lx, ey), (ew, max(4, eh // 2)), 0, 180, 360, eye_color, 4, cv2.LINE_AA)
        cv2.ellipse(out, (rx, ey), (ew, max(4, eh // 2)), 0, 180, 360, eye_color, 4, cv2.LINE_AA)
        cv2.ellipse(out, (mx, my), (max(14, fw // 7), max(10, fh // 8)), 0, 0, 180, mouth_color, -1, cv2.LINE_AA)
    elif group == "anger":
        cv2.line(out, (lx - ew, ey - 8), (lx + ew, ey + 2), eye_color, 4, cv2.LINE_AA)
        cv2.line(out, (rx - ew, ey + 2), (rx + ew, ey - 8), eye_color, 4, cv2.LINE_AA)
        cv2.ellipse(out, (lx, ey + 4), (ew, eh), 0, 0, 360, eye_color, -1, cv2.LINE_AA)
        cv2.ellipse(out, (rx, ey + 4), (ew, eh), 0, 0, 360, eye_color, -1, cv2.LINE_AA)
        cv2.rectangle(out, (mx - max(12, fw // 8), my - 8), (mx + max(12, fw // 8), my + 12), mouth_color, -1)
    elif group == "sadness":
        cv2.line(out, (lx - ew, ey + 2), (lx + ew, ey - 8), eye_color, 3, cv2.LINE_AA)
        cv2.line(out, (rx - ew, ey - 8), (rx + ew, ey + 2), eye_color, 3, cv2.LINE_AA)
        cv2.ellipse(out, (lx, ey + 6), (ew, eh), 0, 0, 360, eye_color, -1, cv2.LINE_AA)
        cv2.ellipse(out, (rx, ey + 6), (ew, eh), 0, 0, 360, eye_color, -1, cv2.LINE_AA)
        cv2.ellipse(out, (mx, my + 6), (max(10, fw // 9), max(6, fh // 12)), 0, 180, 360, mouth_color, 4, cv2.LINE_AA)
    elif group == "surprise":
        cv2.circle(out, (lx, ey), max(10, ew + 2), eye_color, -1, cv2.LINE_AA)
        cv2.circle(out, (rx, ey), max(10, ew + 2), eye_color, -1, cv2.LINE_AA)
        cv2.circle(out, (mx, my), max(12, fh // 8), mouth_color, -1, cv2.LINE_AA)
    else:
        return orig_1024.copy()
    return out


def generate_slot_noface_base(
    rig_dir: Path,
    *,
    base_image_path: Path | None = None,
    style: str = "auto",
    provider: str = "local",
    model: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
) -> dict[str, Any]:
    """立ち絵からのっぺらぼうベースと初期通常スロット (`normal`/`common`) を生成しパーツシート化する。"""
    if style not in ("auto", "humanoid", "nonhuman_crt"):
        raise InvalidInputError(f"style が不正です: {style!r}")

    _emit_progress("元立ち絵と既存リグを読み込んでいます…")
    manifest_file = rig_dir / "slot_rig.json"
    prev_style: str | None = None
    need_clean_reset = False

    if not manifest_file.is_file():
        if base_image_path is None:
            raise InvalidInputError("slot_rig.json が未作成のため --base-image が必要です。")
        orig_1024 = _fit_standing_to_canvas(base_image_path)
        manifest = _build_initial_manifest_in_memory(orig_1024)
        raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
        need_clean_reset = True
    else:
        existing_manifest = load_rig_manifest(rig_dir)
        prev_style = existing_manifest.get("characterStyle") if isinstance(existing_manifest.get("characterStyle"), str) else None
        orig_file = rig_dir / "orig_standing.png"
        need_reinit = False
        if base_image_path is not None and base_image_path.is_file():
            if not orig_file.is_file():
                need_reinit = True
            else:
                existing_orig = load_validated_rgba(orig_file).bgra
                fitted_base = _fit_standing_to_canvas(base_image_path)
                if (
                    existing_orig.shape != fitted_base.shape
                    or float(np.mean(np.abs(existing_orig.astype(np.float32) - fitted_base.astype(np.float32)))) > 1.0
                ):
                    need_reinit = True
        if need_reinit and base_image_path is not None:
            orig_1024 = _fit_standing_to_canvas(base_image_path)
            manifest = _build_initial_manifest_in_memory(orig_1024, name=str(existing_manifest.get("name", "")))
            raw_regions = {}
            need_clean_reset = True
        else:
            manifest = existing_manifest
            raw_regions = _load_raw_regions(rig_dir, manifest)
            orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)

    _emit_progress("キャラクター構造を解析しています…")
    crt_detected, crt_info = _detect_crt_capability(orig_1024)
    resolved_style = ("nonhuman_crt" if crt_detected else "humanoid") if style == "auto" else style

    noface_result = None
    if resolved_style == "nonhuman_crt":
        _emit_progress("CRT 画面のっぺらぼうと発光 LED パーツを抽出しています…")
        extracted = crt_info.get("extracted") or extract_crt_screen_and_emissive_face(orig_1024)
        s_mask = extracted["screenMask"] > 0
        s_bbox = extracted["screenBbox"]
        noface_1024 = orig_1024.copy()
        head_nf = extracted["head_noface"]
        noface_1024[s_mask] = head_nf[s_mask]

        face_rect = {
            "x": int(s_bbox["x"]),
            "y": int(s_bbox["y"]),
            "width": int(s_bbox["w"]),
            "height": int(s_bbox["h"]),
        }
        parts = extracted["neutralParts"]
        eye_open_arr, eye_open_box = compose_emotion_eye_patch(
            [parts["irides-r"], parts["irides-l"], parts["eyebrow-r"], parts["eyebrow-l"]],
            CANVAS_W,
            CANVAS_H,
        )
        ec_r = (extracted["eyes_closed_r"], extracted["eyesClosedRBox"])
        ec_l = (extracted["eyes_closed_l"], extracted["eyesClosedLBox"])
        eye_close_arr, eye_close_box = compose_emotion_eye_patch([ec_r, ec_l], CANVAS_W, CANVAS_H)
        mc_arr, mc_box = extracted["mouth_closed"], extracted["mouthClosedBox"]
        mo_arr, mo_box = parts["mouth_open"]
        mo2_arr, mo2_box = synthesize_mouth_open2(mo_arr, mo_box)
        neck_y = int(crt_info["split"].get("neckSplitY", 688))
    else:
        _emit_progress(f"のっぺらぼうベースを生成しています ({provider})…")
        if resolved_style == "humanoid" and prev_style == "nonhuman_crt":
            # 過去に CRT 誤判定で胴体付近へ設定された faceRect を頭部推定値へ復元する
            _, base_box = _trim_bgra(orig_1024, pad=2)
            face_rect = estimate_humanoid_face_rect(orig_1024, base_box)
        else:
            face_rect = _norm_face_rect(manifest.get("faceRect"), CANVAS_W, CANVAS_H)
        gen = create_noface_generator(
            provider=provider,
            model=model,
            env_file=env_file,
            transport=transport,
        )
        noface_result = gen.generate(orig_1024, face_rect)
        noface_1024 = noface_result.full_noface_bgra
        eye_open_arr, eye_open_box, mo_arr, mo_box = _extract_humanoid_face_patches(
            orig_1024, noface_1024, face_rect
        )
        eye_close_arr, eye_close_box = _synthesize_local_humanoid_close_eye(eye_open_arr, eye_open_box)
        mc_arr, mc_box = mo_arr.copy(), dict(mo_box)
        mo2_arr, mo2_box = synthesize_mouth_open2(mo_arr, mo_box)
        neck_y = int(face_rect["y"] + face_rect["height"])

    _emit_progress("ベース画像とパーツシートを再パッキングしています…")
    base_patch, base_box = _trim_bgra(noface_1024, pad=2)

    updates = {
        "base": (base_patch, base_box),
        "common/eyeClose": (eye_close_arr, eye_close_box),
        "common/mouthClose": (mc_arr, mc_box),
        "normal/eyeOpen": (eye_open_arr, eye_open_box),
        "normal/mouthOpen2": (mo2_arr, mo2_box),
        "normal/mouthOpen": (mo_arr, mo_box),
    }
    for rname, (arr, box) in updates.items():
        raw_regions[rname] = (arr, box)

    manifest["characterStyle"] = resolved_style
    manifest["faceRect"] = face_rect
    manifest["neckSplitY"] = neck_y
    raw_regions.pop("normal/faceTint", None)
    manifest.setdefault("emotions", {})["normal"] = {
        "label": "通常",
        "eye_open": "normal/eyeOpen",
        "eye_close": "common/eyeClose",
        "mouth_close": "common/mouthClose",
        "mouth_open2": "normal/mouthOpen2",
        "mouth_open": "normal/mouthOpen",
    }

    rig_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".slot-rig-stage-", dir=rig_dir.parent))
    try:
        target_cache = cache_path(rig_dir)
        if noface_result is not None and noface_result.raw_image_bytes is not None:
            save_raw_edit(
                staging_dir,
                BASE_NOFACE,
                noface_result.raw_image_bytes,
                geom=noface_result.metadata["cropGeom"],
                face_rect=face_rect,
                model=sanitize_secret(noface_result.model or "", getattr(gen, "api_key", None)),
                source_sha=source_digest(orig_1024),
                base=True,
            )
        save_png_atomic(staging_dir / "orig_standing.png", orig_1024)
        save_png_atomic(staging_dir / "base_noface.png", noface_1024)
        for rname, (arr, _box) in raw_regions.items():
            save_png_atomic(_parts_cache_path(staging_dir, rname), arr)
        updated = repack_slot_rig(
            staging_dir,
            manifest,
            raw_regions,
            sequence_source_dir=None if need_clean_reset else rig_dir,
        )
        _promote_staged_rig(staging_dir, rig_dir, clean_stale_parts=need_clean_reset)
        if need_clean_reset and target_cache.is_dir():
            _replace_file_with_retry(target_cache, staging_dir / "old-ai-raw")
        staged_cache = cache_path(staging_dir)
        if staged_cache.is_dir():
            target_cache.mkdir(exist_ok=True)
            for cached_file in staged_cache.iterdir():
                _replace_file_with_retry(cached_file, cache_path(rig_dir, cached_file.name))
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    _emit_progress("のっぺらぼうベース生成が完了しました。")
    return {
        "success": True,
        "manifest": updated,
        "characterStyle": resolved_style,
        "updatedRegions": sorted(updates.keys()),
    }


def _extract_emotion_regions(
    edited_1024: np.ndarray,
    noface_1024: np.ndarray,
    face_rect: dict[str, int],
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
    clean_emo: str,
    is_crt: bool,
    *,
    split_tint: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, dict[str, int]]], str]:
    updates: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    if is_crt:
        s_mask = np.zeros(edited_1024.shape[:2], dtype=np.uint8)
        fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
        s_mask[fy : fy + fh, fx : fx + fw] = 255
        screen_inner = cv2.erode(s_mask, np.ones((5, 5), np.uint8)) > 0
        led_bgra, clean_bin = _extract_glowing_leds_against_noface(edited_1024, noface_1024, screen_inner)
        classified = _classify_crt_face_components(led_bgra, clean_bin, {"x": fx, "y": fy, "w": fw, "h": fh})
        eye_open_arr, eye_open_box = compose_emotion_eye_patch(
            [
                _trim_bgra(classified["irides-r"], pad=2),
                _trim_bgra(classified["irides-l"], pad=2),
                _trim_bgra(classified["eyebrow-r"], pad=2),
                _trim_bgra(classified["eyebrow-l"], pad=2),
            ],
            CANVAS_W,
            CANVAS_H,
        )
        mo_arr, mo_box = _trim_bgra(classified["mouth"], pad=2)
    else:
        # 読み込み済みリージョンの canvasPos は整数に正規化されている。
        eye_anchor = raw_regions.get("normal/eyeOpen") or raw_regions.get("neutral/eyeOpen")
        mouth_anchor = raw_regions.get("normal/mouthOpen") or raw_regions.get("neutral/mouthOpen")
        mouth_box = mouth_anchor[1] if mouth_anchor is not None else None
        mouth_support = None
        if split_tint:
            tint = separate_face_tint(edited_1024, noface_1024, face_rect, mouth_box)
            if tint is not None:
                noface_1024, overlay, mouth_support = tint
                patch, box = _trim_bgra(overlay, pad=2)
                box["x"] += face_rect["x"]
                box["y"] += face_rect["y"]
                updates[f"{clean_emo}/faceTint"] = (patch, box)
        eye_open_arr, eye_open_box, mo_arr, mo_box = _extract_humanoid_face_patches(
            edited_1024,
            noface_1024,
            face_rect,
            anchor_eye_box=eye_anchor[1] if eye_anchor is not None else None,
            anchor_mouth_box=mouth_box,
            mouth_support=mouth_support,
        )

    mo2_arr, mo2_box = synthesize_mouth_open2(mo_arr, mo_box)
    r_eye = f"{clean_emo}/eyeOpen"
    r_mo = f"{clean_emo}/mouthOpen"
    r_mo2 = f"{clean_emo}/mouthOpen2"

    updates.update({
        r_eye: (eye_open_arr, eye_open_box),
        r_mo: (mo_arr, mo_box),
        r_mo2: (mo2_arr, mo2_box),
    })

    has_common_mc = "common/mouthClose" in raw_regions
    if clean_emo in POSITIVE_COMMON_MOUTH_CLOSE_EMOTIONS and has_common_mc:
        mouth_close_key = "common/mouthClose"
    else:
        mc_arr, mc_box = synthesize_mouth_close(mo_arr, mo_box)
        mouth_close_key = f"{clean_emo}/mouthClose"
        updates[mouth_close_key] = (mc_arr, mc_box)

    return updates, mouth_close_key


def _register_extracted_emotion(
    manifest: dict[str, Any],
    emotion_id: str,
    label: str,
    mouth_close_key: str,
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
    updates: dict[str, tuple[np.ndarray, dict[str, int]]],
) -> None:
    tint_key = f"{emotion_id}/faceTint"
    emotion = {
        "label": label,
        "eye_open": f"{emotion_id}/eyeOpen",
        "eye_close": "common/eyeClose",
        "mouth_close": mouth_close_key,
        "mouth_open2": f"{emotion_id}/mouthOpen2",
        "mouth_open": f"{emotion_id}/mouthOpen",
    }
    if tint_key in updates:
        emotion["face_tint"] = tint_key
    else:
        raw_regions.pop(tint_key, None)
    manifest.setdefault("emotions", {})[emotion_id] = emotion


def _extract_cached_closed_eye(
    closed: np.ndarray,
    noface: np.ndarray,
    eye_open_box: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]] | None:
    patch, box = _extract_humanoid_eye_patch_in_box(closed, noface, eye_open_box)
    return (patch, box) if int(np.sum(patch[:, :, 3] > 16)) >= 16 else None


def generate_slot_emotion(
    rig_dir: Path,
    *,
    emotion_id: str,
    label: str = "",
    prompt: str = "",
    provider: str = "gemini",
    model: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
) -> dict[str, Any]:
    """指定感情の表情差分画像を生成し、5 パーツ抽出・口パク再合成してパーツシートを更新する。"""
    clean_emo = validate_slot_id(emotion_id, "emotionId")
    if provider not in ("gemini", "local"):
        raise InvalidInputError(f"未対応の表情生成プロバイダです: {provider}")

    _emit_progress(f"感情 '{clean_emo}' の準備をしています…")
    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)
    noface_1024 = _load_or_build_base_noface(rig_dir, orig_1024, manifest)
    face_rect = _norm_face_rect(manifest.get("faceRect"), orig_1024.shape[1], orig_1024.shape[0])
    is_crt = manifest.get("characterStyle") == "nonhuman_crt"

    default_label, default_desc = EMOTION_PROMPTS.get(clean_emo, (clean_emo, f"expressive {clean_emo} anime face"))
    resolved_label = (label or manifest.get("emotions", {}).get(clean_emo, {}).get("label") or default_label).strip()
    extra = f"\nAdditional style notes: {prompt.strip()}" if prompt.strip() else ""

    if provider == "gemini":
        clean_emo = emotion_cache_id(clean_emo)
        api_key = _resolve_gemini_key(env_file)
        if sanitize_secret(clean_emo, api_key) != clean_emo:
            raise InvalidInputError("感情 ID に認証情報は使えません。")
        resolved_model = model or DEFAULT_GEMINI_IMAGE_MODEL
        cached_model = sanitize_secret(resolved_model, api_key)
        resolved_label = sanitize_secret(resolved_label, api_key)
        source_sha = source_digest(orig_1024)
        _emit_progress(f"Gemini へ表情 '{clean_emo}' の画像生成をリクエストしています…")
        crop_png, geom = prepare_square_face_crop(orig_1024, face_rect, target_square_size=1024)
        edit_prompt = (
            f"Edit this character face to express '{clean_emo}' ({default_desc}).\n"
            + "Draw a natural, clearly open expressive mouth suitable for lip-sync.\n"
            + ("This character displays cyan/blue glowing LED eyes and mouth on a dark CRT glass screen. Keep the dark CRT screen clean and redraw ONLY the glowing eyes/eyebrows/mouth LEDs.\n" if is_crt else "")
            + "CRITICAL: Keep the head contour, hair, helmet/bezel, ears, art style, exact scale, and exact position 100% unchanged."
        )
        edited_bytes = _call_gemini_image_edit(
            image_png_bytes=crop_png,
            prompt_text=edit_prompt + extra,
            model=resolved_model,
            transport=transport,
            api_key=api_key,
        )
        # 追加指示は自由入力のため、キャッシュには定型プロンプトだけを残す。
        save_raw_edit(
            rig_dir,
            clean_emo,
            edited_bytes,
            geom=geom,
            face_rect=face_rect,
            model=cached_model,
            source_sha=source_sha,
            emotion_id=clean_emo,
            label=resolved_label,
            prompt=sanitize_secret(edit_prompt, api_key),
        )
        edited_1024 = composite_pixel_locked_face(orig_1024, edited_bytes, geom, face_rect)
    else:
        _emit_progress(f"ローカル合成で表情 '{clean_emo}' のプレビュー差分を構築しています…")
        edited_1024 = _synthesize_local_emotion_preview(orig_1024, noface_1024, face_rect, clean_emo, is_crt)

    _emit_progress("目・口 5 パーツを抽出しています…")
    updates, mouth_close_key = _extract_emotion_regions(
        edited_1024, noface_1024, face_rect, raw_regions, clean_emo, is_crt, split_tint=provider == "gemini"
    )
    eye_open_arr, eye_open_box = updates[f"{clean_emo}/eyeOpen"]

    if not is_crt and provider == "gemini" and (clean_emo == "normal" or "common/eyeClose" not in raw_regions):
        _emit_progress("キャラ画風に合わせて閉じ目パーツを生成しています…")
        close_crop_png, close_geom = prepare_square_face_crop(orig_1024, face_rect, target_square_size=1024)
        close_prompt = (
            "Edit ONLY this character's eyes to be gently and naturally closed "
            "(peaceful blinking eyelashes matching the exact art style, line weight, and eyelash color of the original illustration). "
            "Keep the mouth, eyebrows, blush, hair, head contour, scale, and position 100% unchanged."
        )
        closed_bytes = _call_gemini_image_edit(
            image_png_bytes=close_crop_png,
            prompt_text=close_prompt,
            model=resolved_model,
            transport=transport,
            api_key=api_key,
        )
        save_raw_edit(
            rig_dir,
            COMMON_EYE_CLOSE,
            closed_bytes,
            geom=close_geom,
            face_rect=face_rect,
            model=cached_model,
            source_sha=source_sha,
        )
        closed_1024 = composite_pixel_locked_face(orig_1024, closed_bytes, close_geom, face_rect)
        closed_eye = _extract_cached_closed_eye(closed_1024, noface_1024, eye_open_box)
        if closed_eye is not None:
            updates["common/eyeClose"] = closed_eye
            manifest["eyeCloseSource"] = "ai"
        elif "common/eyeClose" not in raw_regions:
            ec_arr, ec_box = _synthesize_local_humanoid_close_eye(eye_open_arr, eye_open_box)
            updates["common/eyeClose"] = (ec_arr, ec_box)
    elif "common/eyeClose" not in raw_regions:
        ec_arr, ec_box = _synthesize_local_humanoid_close_eye(eye_open_arr, eye_open_box)
        updates["common/eyeClose"] = (ec_arr, ec_box)

    for rname, (arr, box) in updates.items():
        raw_regions[rname] = (arr, box)
        save_png_atomic(_parts_cache_path(rig_dir, rname), arr)

    _register_extracted_emotion(manifest, clean_emo, resolved_label, mouth_close_key, raw_regions, updates)

    _emit_progress("パーツシートを再パッキングしています…")
    updated = repack_slot_rig(rig_dir, manifest, raw_regions)
    _emit_progress(f"感情 '{clean_emo}' の生成が完了しました。")
    return {
        "success": True,
        "manifest": updated,
        "updatedRegions": sorted(updates.keys()),
    }


def reextract_slot_emotions(
    rig_dir: Path, *, emotion_id: str | None = None, emotion_ids: list[str] | None = None
) -> dict[str, Any]:
    """Gemini の保存画像からローカルで再抽出し、完成したリグを一度だけ公開する。"""
    if emotion_ids is not None and (emotion_id is not None or not emotion_ids):
        raise InvalidInputError("再抽出する感情 ID を指定してください。")
    requested = emotion_ids if emotion_ids is not None else ([emotion_id] if emotion_id is not None else None)
    selected = None
    if requested is not None:
        priority = {"normal": 0, "neutral": 1}
        unique_ids = dict.fromkeys(emotion_cache_id(eid) for eid in requested)
        selected = sorted(unique_ids, key=lambda eid: priority.get(eid, 2))
    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    original = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)
    face_rect = _norm_face_rect(manifest.get("faceRect"), original.shape[1], original.shape[0])
    is_crt = manifest.get("characterStyle") == "nonhuman_crt"
    options = {"source_sha": source_digest(original), "source_size": original.shape[:2]}

    candidates = selected if selected is not None else list_cached_emotion_ids(rig_dir)
    regenerated_base = None
    updates: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    if selected is None and not is_crt:
        base_cache = load_raw_edit(rig_dir, BASE_NOFACE, base=True, **options)
        if base_cache is not None:
            image, meta = base_cache
            _emit_progress("保存済みのっぺらぼう画像を整列しています…")
            regenerated_base = composite_pixel_locked_face(original, image, meta["geom"], meta["faceRect"])
            updates["base"] = _trim_bgra(regenerated_base, pad=2)
    noface = regenerated_base if regenerated_base is not None else _load_or_build_base_noface(rig_dir, original, manifest)

    reextracted = []
    eye_reference = None
    for eid in candidates:
        cached = load_raw_edit(rig_dir, eid, expected_emotion=eid, **options)
        if cached is None:
            continue
        image, meta = cached
        _emit_progress(f"保存済み画像から感情 '{eid}' のパーツを再抽出しています…")
        edited = composite_pixel_locked_face(original, image, meta["geom"], meta["faceRect"])
        regions, mouth_close_key = _extract_emotion_regions(
            edited, noface, face_rect, raw_regions, eid, is_crt, split_tint=True
        )
        raw_regions.update(regions)
        updates.update(regions)
        label = manifest.get("emotions", {}).get(eid, {}).get("label") or meta.get("label") or eid
        _register_extracted_emotion(manifest, eid, label, mouth_close_key, raw_regions, regions)
        reextracted.append(eid)
        if eye_reference is None:
            eye_reference = regions[f"{eid}/eyeOpen"]

    if not reextracted and regenerated_base is None:
        target = "選択した感情の" if selected is not None else ""
        raise InvalidInputError(f"現在の立ち絵に対応する{target}保存済み AI 画像がありません。先に Gemini で生成してください。")

    if eye_reference is None:
        eye_reference = raw_regions.get("normal/eyeOpen") or raw_regions.get("neutral/eyeOpen")
    if eye_reference is not None:
        eye_arr, eye_box = eye_reference
        if not is_crt:
            closed_cache = load_raw_edit(rig_dir, COMMON_EYE_CLOSE, **options)
            if closed_cache is not None:
                image, meta = closed_cache
                closed = composite_pixel_locked_face(original, image, meta["geom"], meta["faceRect"])
                closed_eye = _extract_cached_closed_eye(closed, noface, eye_box)
                if closed_eye is not None:
                    updates["common/eyeClose"] = closed_eye
                    manifest["eyeCloseSource"] = "ai"
        if "common/eyeClose" not in updates and "common/eyeClose" not in raw_regions:
            updates["common/eyeClose"] = _synthesize_local_humanoid_close_eye(eye_arr, eye_box)

    raw_regions.update(updates)
    _emit_progress("再抽出したパーツをパーツシートへまとめています…")
    staging_dir = Path(tempfile.mkdtemp(prefix=".slot-rig-stage-", dir=rig_dir.parent))
    try:
        if regenerated_base is not None:
            save_png_atomic(staging_dir / "base_noface.png", regenerated_base)
        updated = repack_slot_rig(staging_dir, manifest, raw_regions, sequence_source_dir=rig_dir)
        _promote_staged_rig(staging_dir, rig_dir, clean_stale_parts=False)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
    return {
        "success": True,
        "manifest": updated,
        "reextractedEmotions": reextracted,
        "updatedRegions": sorted(updates),
    }


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _merge_action_face_transform(
    existing_act: dict[str, Any],
    act_metrics: dict[str, Any],
) -> dict[str, Any] | None:
    """頭の傾きと床シフトを顔パーツへ反映し、手動で調整した値を保持する。"""
    existing_ft = existing_act.get("faceTransform")
    merged = dict(existing_ft) if isinstance(existing_ft, dict) else {}
    prev_metrics = existing_act.get("alignMetrics")
    prev_metrics = prev_metrics if isinstance(prev_metrics, dict) else {}
    raw_prev_rot = prev_metrics.get("faceRotationDeg")
    try:
        prev_auto_rot = float(raw_prev_rot) if raw_prev_rot is not None else None
    except (TypeError, ValueError):
        prev_auto_rot = None

    has_manual_rotation = False
    if "rotation" in merged:
        try:
            cur_rot = float(merged["rotation"])
        except (TypeError, ValueError):
            cur_rot = None
        if cur_rot is not None and (prev_auto_rot is None or abs(cur_rot - prev_auto_rot) >= 0.05):
            has_manual_rotation = True

    if not has_manual_rotation:
        rot = 0.0
        if act_metrics.get("alignMethod") == "anime_face_landmarks":
            rot = float(act_metrics.get("faceRotationDeg", 0.0) or 0.0)
        if abs(rot) >= 0.3:
            merged["rotation"] = round(rot, 2)
        else:
            merged.pop("rotation", None)

    prev_shift = _finite_float(prev_metrics.get("groundShiftY"))
    new_shift = _finite_float(act_metrics.get("groundShiftY"))
    if act_metrics.get("faceLocked") is not False and (new_shift != 0 or prev_shift != 0):
        manual_delta_y = _finite_float(merged.get("y"), prev_shift) - prev_shift
        next_y = round(new_shift + manual_delta_y, 2)
        if abs(next_y) >= 0.05:
            merged["y"] = int(next_y) if next_y.is_integer() else next_y
        else:
            merged.pop("y", None)
    return merged or None


def _action_ground_settings(
    manifest: dict[str, Any], action_id: str, action: dict[str, Any], orig_bgra: np.ndarray,
) -> tuple[int | None, str, int]:
    target_y = None
    if action_id != "idle" and action.get("kind") != "sequence":
        target_y = resolve_idle_ground_y(manifest, orig_bgra)
    mode = "head" if action.get("groundAlign") == "head" else "ground"
    offset = round(_finite_float(action.get("groundOffsetY")))
    return target_y, mode, offset


def _encode_pose_reference(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise InvalidInputError("基準立ち絵のエンコードに失敗しました。")
    return encoded.tobytes()


def enhance_slot_pose_prompt(
    rig_dir: Path,
    *,
    action_id: str,
    label: str = "",
    idea: str = "",
    current_prompt: str = "",
    env_file: str | Path | None = None,
) -> dict[str, Any]:
    """基準立ち絵とポーズ指示を専用の Qwen i2i Enhancer ワークフロー に渡す。"""
    clean_act = validate_slot_id(action_id, "actionId")
    _, default_desc = ACTION_PROMPTS.get(clean_act, (clean_act, label or clean_act))
    instruction = current_prompt.strip()
    if idea.strip():
        instruction = f"{instruction}\n{idea.strip()}".strip()
    instruction = instruction or default_desc

    manifest = load_rig_manifest(rig_dir)
    orig = _restore_canvas_from_base_region(rig_dir, manifest, _load_raw_regions(rig_dir, manifest))
    client = ComfyUiClient(resolve_comfyui_base_url(env_file=env_file), timeout_sec=600)
    output = client.run_qwen_pose_workflow(
        _encode_pose_reference(_rgba_to_white_bgr(orig)), instruction, enhance=True,
    )
    if not isinstance(output, str):
        raise CloudApiError("comfyui", "Qwen Enhancer のテキストを取得できませんでした。")
    text = output.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = None
    prompt = result.get("rewritten_prompt") if isinstance(result, dict) else text
    if not isinstance(prompt, str) or not prompt.strip():
        raise CloudApiError("comfyui", "Qwen Enhancer の提案文を取得できませんでした。")
    if len(prompt.strip()) > 8000:
        raise CloudApiError("comfyui", "Qwen Enhancer の提案文が 8000 文字を超えています。")
    return {
        "success": True,
        "provider": "qwen-image-21-enhancer",
        "model": "Qwen-Image-2.1-PE-I2I Heretic Q4_K_M",
        "prompt": prompt.strip(),
    }


def build_slot_pose_prompt(action_id: str, prompt: str = "") -> str:
    """アプリが既定で生成先に渡すポーズ指示を組み立てる。"""
    clean_act = validate_slot_id(action_id, "actionId")
    _, default_desc = ACTION_PROMPTS.get(clean_act, (clean_act, f"perform action: {clean_act}"))
    user_desc = prompt.strip() or default_desc
    return (
        f"Keep this exact full-body character, outfit, head tilt, facing angle, proportions, and clean pure white #FFFFFF background.\n"
        f"Do NOT change to a front A-pose or alter the head shape/art style.\n"
        f"Change the arm/body pose to: {user_desc}.\n"
        "Keep the frame upright and the torso balanced. Do not roll the camera or tilt the whole character sideways. "
        "For standing poses, keep the feet grounded and the head centered naturally over the torso.\n"
        "Keep the entire face unobstructed. Keep the eyes and mouth in their same relative positions within the head, "
        "and keep hands, clothing and accessories clear of the cheeks and chin for independent facial overlays. "
        "Output the full character completely inside the frame on a pure white background."
    )


def generate_slot_action(
    rig_dir: Path,
    *,
    action_id: str,
    label: str = "",
    prompt: str = "",
    mouth_set: str = "auto",
    provider: str = "gemini",
    model: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
) -> dict[str, Any]:
    """元ポーズ向き維持のままアクション用ベースを生成・頭部整列＆顔ロックしてパーツシートへ登録する。"""
    clean_act = validate_slot_id(action_id, "actionId")
    if mouth_set != "auto":
        validate_slot_id(mouth_set, "mouthSet")
    if provider not in ("gemini", "local", "qwen-image-21"):
        raise InvalidInputError(f"未対応のアクション生成プロバイダです: {provider}")

    _emit_progress(f"アクション '{clean_act}' の基準画像を取得しています…")
    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)
    noface_1024 = _load_or_build_base_noface(rig_dir, orig_1024, manifest)
    face_rect = _norm_face_rect(manifest.get("faceRect"), orig_1024.shape[1], orig_1024.shape[0])

    default_label, _ = ACTION_PROMPTS.get(clean_act, (clean_act, clean_act))
    existing_act = manifest.get("actions", {}).get(clean_act, {})
    existing_prompts = dict(existing_act.get("prompts")) if isinstance(existing_act.get("prompts"), dict) else {}
    resolved_label = (label or existing_act.get("label") or default_label).strip()
    saved_pose_prompt = str(existing_prompts.get("pose") or "").strip()
    effective_custom_prompt = prompt.strip() or saved_pose_prompt

    actions_dir = rig_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)
    raw_path = actions_dir / f"{clean_act}_raw.png"

    remove_background = None
    detect_face_landmarks = None
    if provider != "local":
        _emit_progress("ToonOut の背景除去モデルを読み込んでいます…")
        remove_background = load_toonout_remover()
        detect_face_landmarks = load_anime_face_detector()

    white_bgr = _rgba_to_white_bgr(orig_1024)
    if provider != "local":
        image_png_bytes = _encode_pose_reference(white_bgr)
        saved_final_prompt = existing_prompts.get("poseFinal")
        action_prompt = build_slot_pose_prompt(clean_act, effective_custom_prompt)
        if provider == "qwen-image-21" and isinstance(saved_final_prompt, str) and saved_final_prompt.strip():
            action_prompt = saved_final_prompt
        if provider == "qwen-image-21":
            _emit_progress(f"ComfyUI の Qwen Image 2.1 でアクション '{clean_act}' を生成しています…")
            client = ComfyUiClient(resolve_comfyui_base_url(env_file=env_file))
            edited_bytes = client.run_qwen_pose_workflow(image_png_bytes, action_prompt)
            if not isinstance(edited_bytes, bytes):
                raise CloudApiError("comfyui", "Qwen Image 2.1 の生成画像を取得できませんでした。")
        else:
            _emit_progress(f"Gemini へアクション '{clean_act}' の全身ポーズ編集をリクエストしています…")
            edited_bytes = _call_gemini_image_edit(
                image_png_bytes=image_png_bytes,
                prompt_text=action_prompt,
                model=model,
                env_file=env_file,
                transport=transport,
            )
        decoded = cv2.imdecode(np.frombuffer(edited_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise CloudApiError("comfyui" if provider == "qwen-image-21" else provider, "返却されたアクション画像をデコードできませんでした。")
        save_png_atomic(raw_path, decoded)
    else:
        _emit_progress(f"ローカルテスト用のアクション '{clean_act}' 画像を生成しています…")
        save_png_atomic(raw_path, white_bgr)

    _emit_progress("背景除去・頭部基準整列・顔領域ピクセルロックを実行しています…")
    face_mask = np.zeros((orig_1024.shape[0], orig_1024.shape[1]), dtype=np.uint8)
    fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
    cv2.rectangle(face_mask, (fx, fy), (fx + fw, fy + fh), 255, -1)
    neck_y = int(manifest.get("neckSplitY", fy + fh))

    ground_target_y, ground_align, ground_offset_y = _action_ground_settings(
        manifest, clean_act, existing_act, orig_1024,
    )
    aligned_1024, act_metrics = align_and_build_action_base(
        raw_path,
        orig_1024,
        noface_1024,
        face_region_mask=face_mask,
        neck_split_y=neck_y,
        remove_background=remove_background,
        detect_face_landmarks=detect_face_landmarks,
        ground_target_y=ground_target_y,
        ground_align=ground_align,
        ground_offset_y=ground_offset_y,
    )
    act_patch, act_box = _trim_bgra(aligned_1024, pad=2)
    reg_name = "base" if clean_act == "idle" else f"actions/{clean_act}/base"
    raw_regions[reg_name] = (act_patch, act_box)
    save_png_atomic(_parts_cache_path(rig_dir, reg_name), act_patch)

    merged_ft = _merge_action_face_transform(existing_act, act_metrics)
    action_entry = {
        **existing_act,
        "label": resolved_label,
        "baseRegion": reg_name,
        "mouthSet": mouth_set or str(existing_act.get("mouthSet", "auto")),
        "motion": existing_act.get(
            "motion",
            {"swayAmp": 1.15 if clean_act != "idle" else 0.65, "hopAmp": 4.0 if clean_act != "idle" else 0.0, "freq": 1.35, "breathAmp": 1.0},
        ),
        "groundAlign": ground_align,
        "alignMetrics": act_metrics,
    }
    if ground_offset_y:
        action_entry["groundOffsetY"] = ground_offset_y
    else:
        action_entry.pop("groundOffsetY", None)
    if effective_custom_prompt:
        existing_prompts["pose"] = effective_custom_prompt
    if existing_prompts:
        action_entry["prompts"] = existing_prompts
    if merged_ft is not None:
        action_entry["faceTransform"] = merged_ft
    else:
        action_entry.pop("faceTransform", None)
    manifest.setdefault("actions", {})[clean_act] = action_entry

    _emit_progress("パーツシートを再パッキングしています…")
    updated = repack_slot_rig(rig_dir, manifest, raw_regions)
    _emit_progress(f"アクション '{clean_act}' の生成が完了しました。")
    return {
        "success": True,
        "manifest": updated,
        "updatedRegions": [reg_name],
        "alignMetrics": act_metrics,
    }


def reextract_slot_actions(
    rig_dir: Path,
    *,
    action_id: str | None = None,
    action_ids: list[str] | None = None,
) -> dict[str, Any]:
    """保存済みのアクション生画像 (actions/*_raw.png) から API なしで再整列・再登録する。"""
    if action_ids is not None and (action_id is not None or not action_ids):
        raise InvalidInputError("再登録するアクション ID を指定してください。")

    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)
    noface_1024 = _load_or_build_base_noface(rig_dir, orig_1024, manifest)
    face_rect = _norm_face_rect(manifest.get("faceRect"), orig_1024.shape[1], orig_1024.shape[0])

    actions_dir = rig_dir / "actions"
    requested = action_ids if action_ids is not None else ([action_id] if action_id is not None else None)
    if requested is not None:
        targets = list(dict.fromkeys(validate_slot_id(aid, "actionId") for aid in requested))
    else:
        found: list[str] = []
        if actions_dir.is_dir():
            for raw_file in sorted(actions_dir.glob("*_raw.png")):
                stem = raw_file.stem
                act_name = stem[:-4] if stem.endswith("_raw") else stem
                if act_name == "idle":
                    continue
                try:
                    found.append(validate_slot_id(act_name, "actionId"))
                except InvalidInputError:
                    continue
        targets = list(dict.fromkeys(found))

    existing_targets = [aid for aid in targets if (actions_dir / f"{aid}_raw.png").is_file()]
    if not existing_targets:
        raise InvalidInputError(
            "保存済みのアクション生画像（actions/*_raw.png）が見つかりません。先に AI でアクションを生成してください。"
        )

    face_mask = np.zeros((orig_1024.shape[0], orig_1024.shape[1]), dtype=np.uint8)
    fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
    cv2.rectangle(face_mask, (fx, fy), (fx + fw, fy + fh), 255, -1)
    neck_y = int(manifest.get("neckSplitY", fy + fh))

    # 透過済み PNG のみの再登録では ToonOut モデルを不要にし、最初の不透明画像で遅延読み込みして再利用する
    cached_remover: Callable[[np.ndarray], np.ndarray] | None = None

    def remove_background(bgr: np.ndarray) -> np.ndarray:
        nonlocal cached_remover
        if cached_remover is None:
            _emit_progress("ToonOut の背景除去モデルを読み込んでいます…")
            cached_remover = load_toonout_remover()
        return cached_remover(bgr)

    detect_face_landmarks = load_anime_face_detector()
    updates: dict[str, tuple[np.ndarray, dict[str, int]]] = {}
    reextracted: list[str] = []
    actions_map = manifest.setdefault("actions", {})

    total_targets = len(existing_targets)
    for idx, clean_act in enumerate(existing_targets, start=1):
        raw_path = actions_dir / f"{clean_act}_raw.png"
        _emit_progress(f"保存済み画像からアクション '{clean_act}' ({idx}/{total_targets}) を再整列・登録しています…")
        existing_act = actions_map.get(clean_act, {}) if isinstance(actions_map.get(clean_act), dict) else {}
        ground_target_y, ground_align, ground_offset_y = _action_ground_settings(
            manifest, clean_act, existing_act, orig_1024,
        )
        aligned_1024, act_metrics = align_and_build_action_base(
            raw_path,
            orig_1024,
            noface_1024,
            face_region_mask=face_mask,
            neck_split_y=neck_y,
            remove_background=remove_background,
            detect_face_landmarks=detect_face_landmarks,
            ground_target_y=ground_target_y,
            ground_align=ground_align,
            ground_offset_y=ground_offset_y,
        )
        act_patch, act_box = _trim_bgra(aligned_1024, pad=2)
        reg_name = "base" if clean_act == "idle" else f"actions/{clean_act}/base"
        updates[reg_name] = (act_patch, act_box)

        default_label = ACTION_PROMPTS.get(clean_act, (clean_act, ""))[0]
        merged_ft = _merge_action_face_transform(existing_act, act_metrics)
        action_entry = {
            **existing_act,
            "label": str(existing_act.get("label") or default_label).strip() or clean_act,
            "baseRegion": reg_name,
            "mouthSet": str(existing_act.get("mouthSet") or "auto"),
            "motion": existing_act.get(
                "motion",
                {"swayAmp": 1.15 if clean_act != "idle" else 0.65, "hopAmp": 4.0 if clean_act != "idle" else 0.0, "freq": 1.35, "breathAmp": 1.0},
            ),
            "groundAlign": ground_align,
            "alignMetrics": act_metrics,
        }
        if ground_offset_y:
            action_entry["groundOffsetY"] = ground_offset_y
        else:
            action_entry.pop("groundOffsetY", None)
        if merged_ft is not None:
            action_entry["faceTransform"] = merged_ft
        else:
            action_entry.pop("faceTransform", None)
        actions_map[clean_act] = action_entry
        reextracted.append(clean_act)

    raw_regions.update(updates)
    _emit_progress("再登録したアクションをパーツシートへまとめています…")
    staging_dir = Path(tempfile.mkdtemp(prefix=".slot-rig-stage-", dir=rig_dir.parent))
    try:
        updated = repack_slot_rig(staging_dir, manifest, raw_regions, sequence_source_dir=rig_dir)
        _promote_staged_rig(staging_dir, rig_dir, clean_stale_parts=False)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    _emit_progress(f"保存済み画像から {len(reextracted)} 件のアクションを再登録しました。")
    return {
        "success": True,
        "manifest": updated,
        "reextractedActions": reextracted,
        "updatedRegions": sorted(updates.keys()),
    }
