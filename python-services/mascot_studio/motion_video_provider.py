"""動的モーションアクション向けの動画生成プロバイダ（Gemini Omni）および外部生成キット出力モジュール。"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_rig import _trim_bgra
from .comfyui_client import ComfyUiClient
from .constants import (
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_COMFYUI_MINIMAX_H3_I2V_WORKFLOW,
    DEFAULT_COMFYUI_MINIMAX_H3_WORKFLOW,
    DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC,
)
from .errors import CloudApiError, InvalidInputError
from .http_client import (
    GetBytesTransportFn,
    GetJsonTransportFn,
    JsonTransportFn,
    get_bytes_with_logging,
    get_json_with_logging,
    post_json_with_logging,
    resolve_api_key,
)
from .image_io import save_png_atomic

DEFAULT_MOTION_VIDEO_MODEL = "gemini-omni-1.2-flash"
DEFAULT_OMNI_VIDEO_TIMEOUT_SEC = 300.0
SUPPORTED_OMNI_ASPECT_RATIOS: tuple[str, ...] = ("9:16", "16:9")
SUPPORTED_OMNI_RESOLUTIONS: tuple[str, ...] = ("360p", "720p", "1080p", "4k")

# 動画生成向けプリセット定義（英語: Gemini Omni API 推奨、日本語: Google Flow / Gemini Web 手動生成向け）
MOTION_VIDEO_PRESETS: dict[str, dict[str, Any]] = {
    "walk": {
        "duration_sec": 4,
        "extract_mode": "loop",
        "use_first_last_frame": True,
        "prompt_en": (
            "The first and last frames show the exact same 2D anime character facing right on a pure flat #FFFFFF white background. "
            "Animate the character walking briskly and cheerfully in place facing strictly to the right in side profile, like a smooth looping walk cycle. "
            "Keep the character centered in the frame without translating forward; only legs, arms, hair, skirt, and wings move in a steady natural walking rhythm that returns smoothly to the exact final pose. "
            "CRITICAL: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, outfit, chest badge, and shoes completely identical. "
            "Camera is 100% locked and static (no zoom, no pan, no tilt). Pure solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO text, and NO watermarks. Silent video with no audio or music. Keep the full body from hat to shoes inside the frame at all times."
        ),
        "prompt_ja": (
            "この画像のキャラクターが、右向きの真横を向いたまま、その場で軽快に歩き続ける4秒のループ動画にしてください。"
            "カメラは完全固定（動かさない、ズームしない）。キャラクターは画面中央から移動せず、その場で足と腕と髪と羽だけを一定リズムで自然に動かしてください。"
            "顔・髪・帽子・服・胸のバッジ・靴・羽のデザインと2Dアニメ調の画風は一切変えないでください。"
            "背景は真っ白な単色（#FFFFFF）のまま、床・影・台座・テキスト・余計な装飾は一切入れないでください。音声やBGMは不要です。全身が頭からつま先まで常に画面内に収まるようにしてください。"
        ),
    },
    "spin": {
        "duration_sec": 3,
        "extract_mode": "oneshot",
        "use_first_last_frame": True,
        "prompt_en": (
            "The first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background. "
            "Animate this character performing ONE true, lively, natural human 360-degree twirl spin in place, like a happy idol or dancer spinning around once (NOT a stiff figurine on a turntable, and NOT turning halfway and reversing back). "
            "Use expressive, natural arm choreography rather than keeping the arms stiffly down at her sides, following this exact single continuous counterclockwise rotation (as seen from above):\n"
            "1) 0.0s-0.5s: From the front pose, knees soften slightly in a playful wind-up while she draws both hands lightly inward toward her chest and starts turning toward viewer's RIGHT (front-right 3/4 view).\n"
            "2) 0.5s-1.2s: She passes clearly through a RIGHT-FACING side profile (nose and face pointing strictly toward the RIGHT edge of the image, wings behind her to the left), gracefully opening both arms outward near shoulder/waist height for balance as she pivots into a full pure BACK view facing straight away from the camera with skirt, hair, and wings flaring outward with centrifugal motion.\n"
            "3) 1.2s-2.2s: Continuing the EXACT SAME rotational direction without reversing, she keeps her arms gracefully extended for balance as she turns out of the back view into a clear LEFT-FACING side profile (nose and face pointing strictly toward the LEFT edge of the image, wings behind her to the right), then front-left 3/4 view.\n"
            "4) 2.2s-3.0s: She steps smoothly back to facing front with arms opening cheerfully before softly lowering to her sides, plants both feet softly, hair and skirt settle, returning cleanly to the exact final standing front pose with a cheerful smile.\n"
            "CRITICAL ANTI-REVERSE RULE: The turn MUST show BOTH a clear right-facing side profile (facing the right edge) in the first half AND a clear left-facing side profile (facing the left edge) in the second half. NEVER turn 180 degrees to the back and reverse back through the same side. "
            "CRITICAL CONSISTENCY: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, green outfit, chest badge, and shoes completely identical throughout. "
            "Camera is 100% locked and static (zero zoom, zero pan, zero tilt). Pure flat solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO props, NO text, and NO watermarks. Silent video with no audio or music. Full body from top of hat to bottom of shoes remains completely inside the frame at all times."
        ),
        "prompt_ja": (
            "この画像のキャラクターが、画面の中央で「人が実際にくるっと1回転する自然なスピン（ターン）」をする3秒の動画にしてください。"
            "フィギュアが回転台で固まったまま回る機械的なターンテーブル回転や、腕を下ろしたままの硬い動き、後ろ姿まで向いて同じ側から引き返す往復動作には絶対にしないでください。"
            "上から見て反時計回りの一方向で、腕の動きも表情豊かに次の順番を必ず通ってちょうど360度1回転します：\n"
            "1) 正面立ち姿から軽く膝をゆるめ、両手を胸元へ軽く引き寄せて勢いをつけながら画面の右方向へ回り始める\n"
            "2) 顔と鼻が画面の右端を向く明確な「右向き横顔」を通り、両腕をバランスよく横に大きく優雅に広げながら後ろ姿（遠心力で髪・スカート・羽がふわっとなびく）へ\n"
            "3) 後ろ姿から逆戻りせず同じ回転方向のまま、両腕を広げた姿勢で顔と鼻が画面の左端を向く明確な「左向き横顔」を通る\n"
            "4) 左斜め前から自然なステップで正面に戻り、両腕をふわっと広げてから柔らかく下ろしつつ両足をそろえて着地し、元の正面立ち姿へ収束する。\n"
            "前半に「画面右向き横顔」、後半に「画面左向き横顔」の両方が必ず映る完全な360度回転にしてください。"
            "カメラは完全固定（動かさない、ズームしない）。2Dアニメ調の画風・顔・髪・帽子・服・胸のバッジ・靴・羽のデザインと身長は一切変えないでください。"
            "背景は真っ白な単色（#FFFFFF）のまま、床・影・台座・テキスト・余計な装飾は一切入れないでください。音声やBGMは不要です。全身が頭からつま先まで常に画面内に収まるようにしてください。"
        ),
    },
    "jump": {
        "duration_sec": 4,
        "extract_mode": "oneshot",
        "use_first_last_frame": True,
        "prompt_en": (
            "The first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background. "
            "Animate this character performing one cheerful vertical jump in place while facing the camera. "
            "Start from the standing pose, bend knees into a brief crouch anticipation with arms pulled back, spring joyfully straight upward raising both arms with hair, skirt, and wings fluttering, land softly with a cushioned knee bend, and return cleanly to the exact final standing pose. "
            "CRITICAL: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, outfit, chest badge, and shoes completely identical. "
            "Camera is 100% locked and static (no zoom, no pan, no tilt). Pure solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO text, and NO watermarks. Silent video with no audio or music. Full body from top of hat to bottom of shoes remains completely inside the frame even at the highest apex of the jump."
        ),
        "prompt_ja": (
            "この画像のキャラクターが、正面を向いたままその場で1回嬉しそうにジャンプし、元の立ち姿に戻る4秒の動画にしてください。"
            "立ち姿から軽くしゃがんで溜めを作り、両手を上げて真上にぴょんと跳び、髪・スカート・羽がふわっと揺れたあと、柔らかく着地して元の立ち姿に戻ります。"
            "カメラは完全固定（動かさない、ズームしない）。ジャンプの最高点でも全身が頭からつま先まで常に画面内に収まるようにしてください。"
            "2Dアニメ調の画風・顔・髪・帽子・服・胸のバッジ・靴・羽のデザインは一切変えないでください。"
            "背景は真っ白な単色（#FFFFFF）のまま、床・影・台座・テキスト・余計な装飾は一切入れないでください。音声やBGMは不要です。"
        ),
    },
}


def build_video_reference_frame(
    orig_bgra: np.ndarray,
    *,
    aspect_ratio: str = "9:16",
    height_ratio: float = 0.76,
    bottom_margin_ratio: float = 0.08,
    reference_canvas_bgra: np.ndarray | None = None,
    ground_anchor: tuple[int, int] | None = None,
) -> np.ndarray:
    """透過立ち絵から動画生成 AI 向けの純白背景リファレンス画像（BGR）を生成する。"""
    if orig_bgra is None or orig_bgra.ndim != 3:
        raise InvalidInputError("基準立ち絵画像が不正です。")
    if aspect_ratio not in SUPPORTED_OMNI_ASPECT_RATIOS:
        raise InvalidInputError(f"未対応の aspect_ratio です: {aspect_ratio}")

    if aspect_ratio == "9:16":
        out_w, out_h = 720, 1280
    else:
        out_w, out_h = 1280, 720

    if orig_bgra.shape[2] == 4:
        trimmed, box = _trim_bgra(orig_bgra, pad=2)
        src_x, src_y = box["x"], box["y"]
    else:
        alpha = np.full(orig_bgra.shape[:2], 255, dtype=np.uint8)
        trimmed = np.dstack([orig_bgra[:, :, :3], alpha])
        src_x, src_y = 0, 0

    sh, sw = trimmed.shape[:2]
    max_w = out_w * 0.80
    max_h = out_h * max(0.35, min(0.90, float(height_ratio)))
    shared_canvas = reference_canvas_bgra is not None and orig_bgra.shape[:2] == reference_canvas_bgra.shape[:2]
    if shared_canvas:
        if reference_canvas_bgra.shape[2] == 4:
            _, ref_box = _trim_bgra(reference_canvas_bgra, pad=2)
        else:
            ref_box = {"x": 0, "y": 0, "w": orig_bgra.shape[1], "h": orig_bgra.shape[0]}
        scale = min(max_w / max(1, ref_box["w"]), max_h / max(1, ref_box["h"]))
        min_size = 1
    else:
        scale = min(max_w / max(1, sw), max_h / max(1, sh))
        min_size = 8
    nw = max(min_size, int(round(sw * scale)))
    nh = max(min_size, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(trimmed, (nw, nh), interpolation=interp)

    canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    px = (out_w - nw) // 2
    bottom_y = int(round(out_h * (1.0 - max(0.02, min(0.25, float(bottom_margin_ratio))))))
    py = max(8, bottom_y - nh)
    if shared_canvas:
        gx, gy = ground_anchor if ground_anchor is not None else (
            ref_box["x"] + ref_box["w"] / 2.0, ref_box["y"] + ref_box["h"],
        )
        px = int(round(out_w / 2.0 + (src_x - gx) * scale))
        py = int(round(bottom_y + (src_y - gy) * scale))

    x1, y1 = max(0, px), max(0, py)
    x2, y2 = min(out_w, px + nw), min(out_h, py + nh)
    if x2 > x1 and y2 > y1:
        sub = resized[y1 - py : y2 - py, x1 - px : x2 - px]
        a = sub[:, :, 3:4].astype(np.float32) / 255.0
        dst = canvas[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(
            sub[:, :, :3].astype(np.float32) * a + dst * (1.0 - a),
            0,
            255,
        ).astype(np.uint8)
    return canvas


def _extract_gemini_omni_video_item(data: dict[str, Any]) -> dict[str, Any]:
    """Interactions API の応答 JSON から動画出力オブジェクト（data または uri）を取り出す。"""
    # 1. REST 公式スキーマ: steps[].type == "model_output" -> content[].type == "video"
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            if not isinstance(step, dict):
                continue
            content = step.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and (
                        item.get("type") == "video"
                        or str(item.get("mime_type", "")).startswith("video/")
                    ):
                        if item.get("data") or item.get("uri"):
                            return item

    # 2. outputs 配列形式へのフォールバック
    outputs = data.get("outputs")
    if isinstance(outputs, list):
        for item in reversed(outputs):
            if isinstance(item, dict) and (
                item.get("type") == "video"
                or str(item.get("mime_type", "")).startswith("video/")
            ):
                if item.get("data") or item.get("uri"):
                    return item

    # 3. output_video ショートカット形式へのフォールバック
    out_video = data.get("output_video")
    if isinstance(out_video, dict) and (out_video.get("data") or out_video.get("uri")):
        return out_video

    status = data.get("status")
    raise CloudApiError(
        "gemini",
        f"Gemini Omni 応答に動画データが含まれていませんでした (status={status})。",
    )


def _extract_gemini_file_id(uri: str) -> str:
    """Google Files API の URI またはリソース名から FILE_ID を抽出する。"""
    m = re.search(r"files/([^/?:]+)", uri)
    if not m:
        raise CloudApiError("gemini", f"Gemini Omni 動画 URI からファイル ID を取得できませんでした: {uri}")
    return m.group(1)


def _download_gemini_omni_video_uri(
    uri: str,
    *,
    api_key: str,
    model: str,
    timeout_sec: float,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    poll_interval_sec: float = 3.0,
    max_poll_attempts: int = 40,
) -> bytes:
    """URI 配信された Gemini Omni 動画が ACTIVE になるまで待機し、バイナリを取得する。"""
    file_id = _extract_gemini_file_id(uri)
    headers = {"x-goog-api-key": api_key}
    status_url = f"https://generativelanguage.googleapis.com/v1beta/files/{file_id}"

    for attempt in range(max(1, int(max_poll_attempts))):
        meta = get_json_with_logging(
            provider="gemini",
            label="Gemini Omni",
            model=model,
            url=status_url,
            headers=headers,
            api_key=api_key,
            timeout_sec=min(60.0, timeout_sec),
            transport=get_json_transport,
            quiet=(attempt > 0),
        )
        state = str(meta.get("state") or "").upper()
        if state in ("ACTIVE", ""):
            break
        if state == "FAILED":
            err_detail = str(meta.get("error") or "")[:200]
            raise CloudApiError("gemini", f"Gemini Omni 動画ファイルの処理に失敗しました: {err_detail}")
        if attempt + 1 >= max_poll_attempts:
            raise CloudApiError("gemini", "Gemini Omni 動画ファイルの ACTIVE 待機がタイムアウトしました。", is_timeout=True)
        if poll_interval_sec > 0:
            time.sleep(poll_interval_sec)

    if uri.startswith("http://") or uri.startswith("https://"):
        download_url = uri
    else:
        download_url = f"https://generativelanguage.googleapis.com/v1beta/files/{file_id}:download?alt=media"

    return get_bytes_with_logging(
        provider="gemini",
        label="Gemini Omni",
        model=model,
        url=download_url,
        headers=headers,
        api_key=api_key,
        timeout_sec=timeout_sec,
        transport=get_bytes_transport,
    )


def _save_bytes_atomic(out_path: Path, data: bytes) -> None:
    """バイナリファイルを一時ファイル経由でアトミックに保存する。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, out_path)


def _is_full_motion_prompt(text: str) -> bool:
    """単なる短い追加メモではなく、完成済みの動画生成プロンプト本文かどうかを判定する。"""
    cleaned = text.strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return (
        len(cleaned) >= 120
        or "subject_definitions:" in lower
        or "detailed_description:" in lower
        or "<picture 1>" in lower
        or "pure flat #ffffff" in lower
        or "camera is" in lower
        or "first and last frames" in lower
    )


def generate_motion_video_gemini_omni(
    orig_1024: np.ndarray,
    *,
    action_id: str,
    label: str = "",
    out_video_path: str | Path,
    prompt_override: str = "",
    model: str = DEFAULT_MOTION_VIDEO_MODEL,
    aspect_ratio: str = "9:16",
    resolution: str = "720p",
    duration_sec: int | None = None,
    use_first_last_frame: bool | None = None,
    delivery: str | None = None,
    first_frame_bgr: np.ndarray | None = None,
    last_frame_bgr: np.ndarray | None = None,
    env_file: str | Path | None = None,
    post_transport: JsonTransportFn | None = None,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    poll_interval_sec: float = 3.0,
    max_poll_attempts: int = 40,
    timeout_sec: float = DEFAULT_OMNI_VIDEO_TIMEOUT_SEC,
) -> tuple[Path, dict[str, Any]]:
    """Gemini Omni Interactions API で動画を生成し、ローカル MP4 とメタデータを保存して返す。"""
    if aspect_ratio not in SUPPORTED_OMNI_ASPECT_RATIOS:
        raise InvalidInputError(f"未対応の aspect_ratio です: {aspect_ratio}")
    if resolution not in SUPPORTED_OMNI_RESOLUTIONS:
        raise InvalidInputError(f"未対応の resolution です: {resolution}")

    preset = MOTION_VIDEO_PRESETS.get(action_id, {})
    eff_first_last = bool(preset.get("use_first_last_frame", True)) if use_first_last_frame is None else bool(use_first_last_frame)
    eff_duration = int(preset.get("duration_sec", 4)) if duration_sec is None else int(duration_sec)
    max_dur = 10 if eff_first_last else 15
    if eff_duration < 3 or eff_duration > max_dur:
        raise InvalidInputError(
            f"duration_sec は 3〜{max_dur} 秒の範囲で指定してください（指定値: {eff_duration}）。"
        )

    action_desc = f"{label.strip()} ({action_id})" if label.strip() and label.strip() != action_id else action_id
    base_prompt = str(
        preset.get("prompt_en")
        or (
            f"The first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background. "
            f"Animate this exact 2D anime character performing the action '{action_desc}' in place and returning cleanly to the exact final standing pose. "
            "Camera is 100% locked and static (no zoom, no pan, no tilt) with no floor, no shadows, no text, and no audio. "
            "Keep the full body from head to shoes completely inside the frame at all times."
        )
    )
    extra = prompt_override.strip()
    if _is_full_motion_prompt(extra):
        prompt_text = extra
    elif extra:
        prompt_text = f"{base_prompt}\nAdditional guidance: {extra}"
    else:
        prompt_text = base_prompt

    ref_first = first_frame_bgr if first_frame_bgr is not None else build_video_reference_frame(
        orig_1024,
        aspect_ratio=aspect_ratio,
    )
    ok1, enc1 = cv2.imencode(".png", ref_first)
    if not ok1:
        raise InvalidInputError("始点リファレンス画像の PNG エンコードに失敗しました。")
    first_b64 = base64.b64encode(enc1.tobytes()).decode("ascii")

    input_items: list[dict[str, Any]] = [
        {"type": "image", "data": first_b64, "mime_type": "image/png"},
    ]
    if eff_first_last:
        if last_frame_bgr is not None:
            ok2, enc2 = cv2.imencode(".png", last_frame_bgr)
            if not ok2:
                raise InvalidInputError("終点リファレンス画像の PNG エンコードに失敗しました。")
            last_b64 = base64.b64encode(enc2.tobytes()).decode("ascii")
        else:
            last_b64 = first_b64
        input_items.append({"type": "image", "data": last_b64, "mime_type": "image/png"})
    input_items.append({"type": "text", "text": prompt_text})

    # 1080p / 4k は 4MB 超過の可能性があるため URI 配信を既定にする（公式ベストプラクティス準拠）
    eff_delivery = delivery or ("uri" if resolution in ("1080p", "4k") else "inline")
    response_format: dict[str, Any] = {
        "type": "video",
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "duration": f"{eff_duration}s",
    }
    if eff_delivery == "uri":
        response_format["delivery"] = "uri"

    payload: dict[str, Any] = {
        "model": model,
        "input": input_items,
        "response_format": response_format,
        "background": False,
        "stream": False,
        "store": eff_delivery == "uri",
    }

    api_key = resolve_api_key(
        ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
        env_file=env_file,
        required=True,
        provider_label="Gemini Omni",
    )

    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    data = post_json_with_logging(
        provider="gemini",
        label="Gemini Omni",
        model=model,
        url=url,
        headers=headers,
        payload=payload,
        api_key=api_key,
        timeout_sec=timeout_sec,
        transport=post_transport,
    )

    video_item = _extract_gemini_omni_video_item(data)
    if video_item.get("data"):
        try:
            video_bytes = base64.b64decode(video_item["data"])
        except Exception as exc:
            raise CloudApiError("gemini", f"Gemini Omni 動画 Base64 のデコードに失敗しました: {exc}") from exc
    elif video_item.get("uri"):
        video_bytes = _download_gemini_omni_video_uri(
            str(video_item["uri"]),
            api_key=api_key,
            model=model,
            timeout_sec=timeout_sec,
            get_json_transport=get_json_transport,
            get_bytes_transport=get_bytes_transport,
            poll_interval_sec=poll_interval_sec,
            max_poll_attempts=max_poll_attempts,
        )
    else:
        raise CloudApiError("gemini", "Gemini Omni 動画出力に data も uri も含まれていませんでした。")

    if not video_bytes:
        raise CloudApiError("gemini", "Gemini Omni から空の動画データが返却されました。")

    target_path = Path(out_video_path)
    _save_bytes_atomic(target_path, video_bytes)

    meta = {
        "provider": "gemini-omni",
        "model": model,
        "actionId": action_id,
        "interactionId": data.get("id"),
        "status": data.get("status"),
        "aspectRatio": aspect_ratio,
        "resolution": resolution,
        "durationSec": eff_duration,
        "useFirstLastFrame": eff_first_last,
        "delivery": eff_delivery,
        "mimeType": video_item.get("mime_type", "video/mp4"),
        "bytes": len(video_bytes),
        "videoPath": str(target_path),
        "prompt": prompt_text,
    }
    meta_path = target_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_path, meta


# ComfyUI ResolutionSelector 向けの解像度プリセット（720p はワークフロー既定 megapixels=0.4 を維持して VRAM 安全にする）
COMFYUI_RESOLUTION_MEGAPIXELS: dict[str, float | None] = {
    "360p": 0.25,
    "720p": None,
    "1080p": 0.8,
    "4k": 1.2,
}


def resolve_default_comfyui_video_workflow() -> Path:
    """MiniMax H3 R2V 用 ComfyUI API ワークフローの既定パスを解決する。"""
    env_override = os.environ.get("COMFYUI_VIDEO_WORKFLOW", "").strip()
    if env_override:
        return Path(env_override)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / DEFAULT_COMFYUI_MINIMAX_H3_WORKFLOW


def resolve_default_comfyui_i2v_workflow() -> Path:
    """MiniMax H3 I2V / FL2V 用 ComfyUI API ワークフローの既定パスを解決する。"""
    env_override = os.environ.get("COMFYUI_I2V_WORKFLOW", "").strip()
    if env_override:
        return Path(env_override)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / DEFAULT_COMFYUI_MINIMAX_H3_I2V_WORKFLOW


def resolve_comfyui_base_url(
    comfy_url: str | None = None,
    env_file: str | Path | None = None,
) -> str:
    """ComfyUI 接続先 URL を引数・環境変数・.env・既定値の優先順で解決する。"""
    if comfy_url and comfy_url.strip():
        return comfy_url.strip().rstrip("/")
    resolved = resolve_api_key(
        ("COMFYUI_BASE_URL", "COMFYUI_URL"),
        env_file=env_file,
        required=False,
        provider_label="ComfyUI",
    )
    if resolved:
        return resolved.rstrip("/")
    return DEFAULT_COMFYUI_BASE_URL


def build_minimax_h3_prompt(action_id: str, prompt_override: str = "", label: str = "") -> str:
    """MiniMax H3 Full-Reference Mode 公式 6 セクション形式（<Subject 1> / <Picture 1>）の英語プロンプトを構築する。"""
    extra = prompt_override.strip()
    if _is_full_motion_prompt(extra):
        lower = extra.lower()
        if "subject_definitions:" in lower or "<picture 1>" in lower:
            return extra
        return f"Use <Picture 1> as the exact character reference. {extra}"

    preset = MOTION_VIDEO_PRESETS.get(action_id, {})
    action_desc = f"{label.strip()} ({action_id})" if label.strip() and label.strip() != action_id else action_id
    raw_base = str(
        preset.get("prompt_en")
        or (
            f"Animate this exact 2D anime character performing the action '{action_desc}' in place on a pure flat #FFFFFF white background, "
            "starting smoothly from the standing pose and settling cleanly back into the exact same standing pose at the end."
        )
    )
    prefix = "The first and last frames show the exact same "
    body_desc = raw_base[len(prefix) :] if raw_base.startswith(prefix) else raw_base
    if extra:
        body_desc = f"{body_desc} Additional guidance: {extra}"

    return (
        "subject_definitions:\n"
        "<Subject 1> is the 2D anime character in <Picture 1>, preserving her exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, and proportions.\n"
        "<Picture 1> is the opening and ending reference frame anchor of [Shot 1], showing <Subject 1> in full body centered on a pure flat solid #FFFFFF white background.\n\n"
        "summary:\n"
        f"[keyframe completion + reference generation] The target video shows <Subject 1> performing '{action_desc}' in place on a pure flat #FFFFFF white background in a single static shot, beginning from and returning cleanly to the standing pose anchored by <Picture 1>.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>'s exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, colors, and proportions from <Picture 1> are fully retained throughout.\n"
        "<Picture 1> ([Shot 1] first and final frame anchor): fully_preserved - [Shot 1] begins from <Picture 1>'s standing pose, framing, scale, and pure flat #FFFFFF white background, and settles cleanly back into <Picture 1>'s pose and composition at the end.\n\n"
        "detailed_description:\n"
        "The target video is in a crisp 2D-animated anime illustration style on a pure flat solid #FFFFFF white background with completely flat even lighting, zero floor, zero shadows, zero reflections, zero text, and zero watermarks.\n"
        f"[Shot 1] The camera holds a static shot throughout the entire video with zero zoom, zero pan, zero tilt, and zero camera shake. The shot begins from <Picture 1>, framing <Subject 1> in full body from head to shoes centered on the pure flat #FFFFFF white background. {body_desc} Keep <Subject 1>'s entire body completely inside the frame at all times, settling cleanly back into the exact standing pose, scale, and composition established by <Picture 1> at the end of the shot.\n\n"
        "overall_soundscape:\n"
        "N/A\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )


def generate_motion_video_comfyui(
    orig_1024: np.ndarray,
    *,
    action_id: str,
    label: str = "",
    out_video_path: str | Path,
    prompt_override: str = "",
    aspect_ratio: str = "9:16",
    resolution: str = "720p",
    duration_sec: int | None = None,
    workflow_path: str | Path | None = None,
    comfy_url: str | None = None,
    seed: int | None = None,
    env_file: str | Path | None = None,
    client: ComfyUiClient | None = None,
    timeout_sec: float = DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC,
) -> tuple[Path, dict[str, Any]]:
    """ComfyUI（MiniMax H3 R2V 等）で動画を生成し、ローカル動画ファイルとメタデータを保存して返す。"""
    if aspect_ratio not in SUPPORTED_OMNI_ASPECT_RATIOS:
        raise InvalidInputError(f"未対応の aspect_ratio です: {aspect_ratio}")
    if resolution not in SUPPORTED_OMNI_RESOLUTIONS:
        raise InvalidInputError(f"未対応の resolution です: {resolution}")
    if duration_sec is not None and (int(duration_sec) < 2 or int(duration_sec) > 15):
        raise InvalidInputError(f"duration_sec は 2〜15 秒の範囲で指定してください（指定値: {duration_sec}）。")

    resolved_workflow = Path(workflow_path) if workflow_path is not None else resolve_default_comfyui_video_workflow()
    if not resolved_workflow.is_file():
        raise InvalidInputError(f"ComfyUI 動画ワークフロー JSON が見つかりません: {resolved_workflow}")

    ref_bgr = build_video_reference_frame(orig_1024, aspect_ratio=aspect_ratio)
    ok, enc = cv2.imencode(".png", ref_bgr)
    if not ok:
        raise InvalidInputError("ComfyUI 向けリファレンス画像の PNG エンコードに失敗しました。")

    prompt_text = build_minimax_h3_prompt(action_id, prompt_override, label=label)
    megapixels = COMFYUI_RESOLUTION_MEGAPIXELS.get(resolution)

    active_client = client or ComfyUiClient(
        base_url=resolve_comfyui_base_url(comfy_url, env_file=env_file),
        timeout_sec=timeout_sec,
    )
    video_bytes, comfy_meta = active_client.run_video_workflow(
        [enc.tobytes()],
        prompt_text,
        workflow_path=resolved_workflow,
        seed=seed,
        aspect_ratio=aspect_ratio,
        megapixels=megapixels,
        duration_sec=float(duration_sec) if duration_sec is not None else None,
        timeout_sec=timeout_sec,
    )

    target_path = Path(out_video_path)
    out_info = comfy_meta.get("outputVideo") or {}
    out_ext = Path(str(out_info.get("filename", ""))).suffix.lower()
    if out_ext in (".mp4", ".webm", ".mkv", ".mov") and target_path.suffix.lower() != out_ext:
        target_path = target_path.with_suffix(out_ext)

    _save_bytes_atomic(target_path, video_bytes)
    # 後段の ToonOut 背景除去で RAM 不足 (OOM) を起こさないよう ComfyUI 側のモデルキャッシュを解放する
    active_client.free_memory(unload_models=True, free_memory=True)

    meta = {
        "provider": "comfyui",
        "workflow": str(resolved_workflow),
        "actionId": action_id,
        "promptId": comfy_meta.get("promptId"),
        "seed": comfy_meta.get("seed"),
        "aspectRatio": aspect_ratio,
        "resolution": resolution,
        "megapixels": megapixels,
        "durationSec": duration_sec,
        "outputVideo": out_info,
        "bytes": len(video_bytes),
        "videoPath": str(target_path),
        "prompt": prompt_text,
    }
    meta_path = target_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_path, meta


def build_minimax_h3_i2v_prompt(
    action_id: str,
    prompt_override: str = "",
    label: str = "",
    *,
    has_last_frame: bool = False,
    duration_sec: int | None = None,
    start_label: str = "",
    end_label: str = "",
) -> str:
    """MiniMax H3 I2VA / FL2VA 公式ガイド（VIDEO_PROMPT_WRITING_GUIDE_base_en.md）準拠の英語プロンプトを構築する。"""
    eff_dur = float(duration_sec) if duration_sec is not None else 5.0
    extra = prompt_override.strip()
    lower = extra.lower()
    if "integrated_multimodal_description:" in lower or (
        _is_full_motion_prompt(extra)
        and ("for the target video," in lower or "how the reference pictures align" in lower)
    ):
        return extra

    action_desc = f"{label.strip()} ({action_id})" if label.strip() and label.strip() != action_id else action_id
    preset = MOTION_VIDEO_PRESETS.get(action_id, {})

    if _is_full_motion_prompt(extra):
        body_desc = extra
    elif has_last_frame:
        if start_label.strip() and end_label.strip() and start_label.strip() != end_label.strip():
            transition_desc = (
                f"Smoothly transition the 2D anime character from the opening pose '{start_label.strip()}' established by Picture 1 "
                f"into the ending pose '{end_label.strip()}' established by Picture 2 to perform '{action_desc}'. "
                "Show natural weight shift, balanced limb movement, and soft secondary motion in hair, skirt, and accessories as the pose progressively narrows toward and lands cleanly on the exact pose, framing, and scale established by Picture 2 at the end of the shot."
            )
        else:
            raw_preset = str(preset.get("prompt_en") or "")
            prefix = "The first and last frames show the exact same "
            base_body = raw_preset[len(prefix) :] if raw_preset.startswith(prefix) else (
                f"Animate the 2D anime character performing '{action_desc}' in place from the pose established by Picture 1, "
                "and settling cleanly back into the exact pose, spacing, and composition established by Picture 2 at the end of the shot."
            )
            transition_desc = base_body
        body_desc = f"{transition_desc} Additional guidance: {extra}" if extra else transition_desc
    else:
        raw_preset = str(preset.get("prompt_en") or "")
        prefix = "The first and last frames show the exact same "
        base_body = raw_preset[len(prefix) :] if raw_preset.startswith(prefix) else (
            f"Starting directly from the standing pose shown in <Picture 1>, the 2D anime character smoothly performs '{action_desc}' in place "
            "with natural weight shift, clear limb articulation, and soft secondary motion in hair and outfit."
        )
        body_desc = f"{base_body} Additional guidance: {extra}" if extra else base_body

    if has_last_frame:
        instruction = (
            "How the reference pictures align with the target video — "
            f"Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
            f"Picture 2 (from Shot 1) aligns with the {eff_dur:.2f}-second mark of the target video."
        )
        opening = (
            "2D-animated, crisp anime illustration style, the character begins in the exact appearance, outfit, framing, and pure flat solid #FFFFFF white background established by Picture 1. "
            "The camera holds a static shot with zero zoom, zero pan, zero tilt, and zero camera shake, keeping the full body completely inside the frame with no floor, no shadows, no text, and no watermarks. "
            f"{body_desc}"
        )
    else:
        instruction = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
        opening = (
            "2D-animated, crisp anime illustration style, the character shown in <Picture 1> remains centered on the pure flat solid #FFFFFF white background, preserving her exact appearance, face, hairstyle, outfit, accessories, proportions, and flat even lighting. "
            "The camera holds a static shot with zero zoom, zero pan, zero tilt, and zero camera shake, keeping the full body completely inside the frame with no floor, no shadows, no text, and no watermarks. "
            f"{body_desc}"
        )

    return (
        f"{instruction}\n\n"
        f"integrated_multimodal_description: [Shot 1] {opening}\n\n"
        "overall_soundscape: N/A\n\n"
        "non_diegetic_music: N/A"
    )


def generate_motion_video_comfyui_i2v(
    orig_1024: np.ndarray,
    *,
    action_id: str,
    label: str = "",
    out_video_path: str | Path,
    prompt_override: str = "",
    aspect_ratio: str = "9:16",
    resolution: str = "720p",
    duration_sec: int | None = None,
    first_frame_bgra: np.ndarray | None = None,
    last_frame_bgra: np.ndarray | None = None,
    start_label: str = "",
    end_label: str = "",
    workflow_path: str | Path | None = None,
    comfy_url: str | None = None,
    seed: int | None = None,
    env_file: str | Path | None = None,
    client: ComfyUiClient | None = None,
    timeout_sec: float = DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC,
    ground_anchor: tuple[int, int] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """ComfyUI（MiniMax H3 I2V / FL2V）で動画を生成し、ローカル動画ファイルとメタデータを保存して返す。"""
    if aspect_ratio not in SUPPORTED_OMNI_ASPECT_RATIOS:
        raise InvalidInputError(f"未対応の aspect_ratio です: {aspect_ratio}")
    if resolution not in SUPPORTED_OMNI_RESOLUTIONS:
        raise InvalidInputError(f"未対応の resolution です: {resolution}")
    if duration_sec is not None and (int(duration_sec) < 2 or int(duration_sec) > 15):
        raise InvalidInputError(f"duration_sec は 2〜15 秒の範囲で指定してください（指定値: {duration_sec}）。")

    resolved_workflow = Path(workflow_path) if workflow_path is not None else resolve_default_comfyui_i2v_workflow()
    if not resolved_workflow.is_file():
        raise InvalidInputError(f"ComfyUI I2V ワークフロー JSON が見つかりません: {resolved_workflow}")

    src_first = first_frame_bgra if first_frame_bgra is not None else orig_1024
    ref_first_bgr = build_video_reference_frame(
        src_first, aspect_ratio=aspect_ratio, reference_canvas_bgra=orig_1024, ground_anchor=ground_anchor,
    )
    ok1, enc1 = cv2.imencode(".png", ref_first_bgr)
    if not ok1:
        raise InvalidInputError("ComfyUI I2V 始点フレーム画像の PNG エンコードに失敗しました。")
    ref_png_list: list[bytes] = [enc1.tobytes()]

    has_last = last_frame_bgra is not None
    if last_frame_bgra is not None:
        ref_last_bgr = build_video_reference_frame(
            last_frame_bgra, aspect_ratio=aspect_ratio, reference_canvas_bgra=orig_1024, ground_anchor=ground_anchor,
        )
        ok2, enc2 = cv2.imencode(".png", ref_last_bgr)
        if not ok2:
            raise InvalidInputError("ComfyUI FL2V 終点フレーム画像の PNG エンコードに失敗しました。")
        ref_png_list.append(enc2.tobytes())

    prompt_text = build_minimax_h3_i2v_prompt(
        action_id,
        prompt_override,
        label=label,
        has_last_frame=has_last,
        duration_sec=duration_sec,
        start_label=start_label,
        end_label=end_label,
    )
    megapixels = COMFYUI_RESOLUTION_MEGAPIXELS.get(resolution)

    active_client = client or ComfyUiClient(
        base_url=resolve_comfyui_base_url(comfy_url, env_file=env_file),
        timeout_sec=timeout_sec,
    )
    video_bytes, comfy_meta = active_client.run_video_workflow(
        ref_png_list,
        prompt_text,
        workflow_path=resolved_workflow,
        seed=seed,
        aspect_ratio=aspect_ratio,
        megapixels=megapixels,
        duration_sec=float(duration_sec) if duration_sec is not None else None,
        timeout_sec=timeout_sec,
    )

    target_path = Path(out_video_path)
    out_info = comfy_meta.get("outputVideo") or {}
    out_ext = Path(str(out_info.get("filename", ""))).suffix.lower()
    if out_ext in (".mp4", ".webm", ".mkv", ".mov") and target_path.suffix.lower() != out_ext:
        target_path = target_path.with_suffix(out_ext)

    _save_bytes_atomic(target_path, video_bytes)
    active_client.free_memory(unload_models=True, free_memory=True)

    meta = {
        "provider": "comfyui-i2v",
        "mode": "fl2v" if has_last else "i2v",
        "workflow": str(resolved_workflow),
        "actionId": action_id,
        "startLabel": start_label or None,
        "endLabel": end_label or None,
        "promptId": comfy_meta.get("promptId"),
        "seed": comfy_meta.get("seed"),
        "aspectRatio": aspect_ratio,
        "resolution": resolution,
        "megapixels": megapixels,
        "durationSec": duration_sec,
        "outputVideo": out_info,
        "bytes": len(video_bytes),
        "videoPath": str(target_path),
        "prompt": prompt_text,
    }
    meta_path = target_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return target_path, meta


def export_external_video_prompt_kit(
    orig_1024: np.ndarray,
    *,
    out_dir: str | Path,
    actions: list[str],
    aspect_ratio: str = "9:16",
) -> dict[str, Any]:
    """有料 API 未契約ユーザー向けに Google Flow / Gemini Web 等で使えるリファレンス画像とプロンプト集を書き出す。"""
    kit_dir = Path(out_dir)
    kit_dir.mkdir(parents=True, exist_ok=True)
    ratio_tag = aspect_ratio.replace(":", "x")

    ref_img = build_video_reference_frame(orig_1024, aspect_ratio=aspect_ratio)
    front_ref_path = kit_dir / f"reference_front_{ratio_tag}.png"
    save_png_atomic(front_ref_path, ref_img)

    lines: list[str] = [
        "# 外部動画生成ツール向けプロンプト＆リファレンス画像キット",
        "",
        "有料 Gemini API（Gemini Omni）を契約していない場合でも、Google Flow / Gemini Web / Grok 等の Web ツール、またはご自身で作成した動画ファイルから同じ品質の動的アクションを作成できます。",
        "",
        "## 1. リファレンス画像",
        f"- 正面立ち絵（`{aspect_ratio}` 純白背景）: `{front_ref_path.name}`",
        "- ※ `walk`（右向き歩き）は、横向き立ち絵がある場合はそちらを使用してください。",
        "- ※ ツール側で始点フレーム・終点フレーム（First & Last Frame）を指定できる場合は、同じリファレンス画像を始点・終点の両方に指定するとループや正面復帰が安定します。",
        "",
        "## 2. アクション別プロンプト",
        "",
    ]

    for aid in actions:
        preset = MOTION_VIDEO_PRESETS.get(aid, {})
        dur = preset.get("duration_sec", 4)
        p_ja = preset.get(
            "prompt_ja",
            f"このキャラクターが「{aid}」の動きをする{dur}秒の動画にしてください。カメラ完全固定、純白背景（#FFFFFF）、影・床・音声なし。",
        )
        p_en = preset.get(
            "prompt_en",
            f"Animate this exact 2D anime character performing '{aid}' in place on a pure flat #FFFFFF white background. Locked static camera, no shadows, no floor, no audio.",
        )
        lines.extend(
            [
                f"### `{aid}`（推奨: {aspect_ratio} / {dur}秒）",
                "",
                "**日本語プロンプト（Google Flow / Gemini Web 向け）**:",
                "```text",
                str(p_ja),
                "```",
                "",
                "**英語プロンプト（より安定した制御向け）**:",
                "```text",
                str(p_en),
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. 生成・自作した動画の取り込みコマンド例",
            "",
            "ダウンロードした動画や自作動画（MP4 / WebM / MOV）をローカルへ保存し、以下のように指定してパラパラアニメ化します（何度でもオフラインでコマ数・区間を再調整できます）。",
            "",
            "```powershell",
            "$env:PYTHONPATH=\"python-services\"",
            "python-services\\.venv\\Scripts\\python.exe -m mascot_studio.demo.build_motion_action_demo `",
            "    --out-dir scratch/motion-action-demo-video `",
            "    --actions spin `",
            "    --video spin=path\\to\\your_spin_video.mp4 `",
            "    --video-frames 12",
            "```",
            "",
            "- 動画の一部区間だけ使いたい場合は `spin=path\\to\\video.mp4@0.5:3.8` のように `@開始秒:終了秒` を付けられます。",
            "",
        ]
    )

    guide_path = kit_dir / "video_generation_prompts.md"
    guide_path.write_text("\r\n".join(lines), encoding="utf-8")
    return {
        "kitDir": kit_dir,
        "guidePath": guide_path,
        "frontRefPath": front_ref_path,
    }
