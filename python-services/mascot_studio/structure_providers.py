"""Step 2 構造推定（顔枠・首ピボット・漫符アンカー）のインタフェースと各種プロバイダ実装。"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from .constants import (
    DEFAULT_CLOUD_TIMEOUT_SEC,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LMSTUDIO_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
)
from .diagnostics import composite_on_checkerboard, draw_coordinate_grid
from .errors import CloudApiError, InvalidInputError, ModelMissingError
from .http_client import JsonTransportFn, post_json_with_logging, resolve_api_key

_CASCADE_PATH = Path(__file__).resolve().parent.parent / "models" / "lbpcascade_animeface.xml"


@runtime_checkable
class StructureEstimator(Protocol):
    """任意の VLM / GLM / ローカル検出器を差し替え可能にする構造推定インタフェース。"""

    provider_id: str

    def estimate(self, norm_bgra: np.ndarray, head_split_mode: str = "simple_split") -> dict[str, Any]:
        """正規化画像から顔矩形・首ピボット・漫符アンカーの辞書を返す。"""
        ...


def _clamp(val: int, low: int, high: int) -> int:
    return max(low, min(high, val))


def _clamp_face_rect(x: int, y: int, w: int, h: int, canvas_w: int, canvas_h: int) -> dict[str, int]:
    fw = _clamp(w, 24, canvas_w)
    fh = _clamp(h, 24, canvas_h)
    fx = _clamp(x, 0, canvas_w - fw)
    fy = _clamp(y, 0, canvas_h - fh)
    return {"x": fx, "y": fy, "width": fw, "height": fh}


def _clamp_point(x: int, y: int, canvas_w: int, canvas_h: int) -> dict[str, int]:
    return {"x": _clamp(x, 0, canvas_w - 1), "y": _clamp(y, 0, canvas_h - 1)}


def _encode_png_base64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise InvalidInputError("VLM 送信用の PNG エンコードに失敗しました。")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def extract_json_object(text: str) -> dict[str, Any]:
    """素の JSON・Markdown コードフェンス・前後テキスト付き応答から JSON オブジェクトを抽出する。"""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped, re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()

    try:
        loaded = json.loads(stripped)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(stripped[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise json.JSONDecodeError("JSON オブジェクトが見つかりません", stripped, 0)


def derive_default_structure(
    face: dict[str, int],
    canvas_w: int,
    canvas_h: int,
    head_split_mode: str,
    detection_source: str,
    provider: str = "local",
    model: str | None = None,
) -> dict[str, Any]:
    """顔矩形から首ピボット・漫符アンカーの初期座標を導出する。"""
    fx, fy, fw, fh = face["x"], face["y"], face["width"], face["height"]
    cx = fx + fw // 2
    neck_y = min(canvas_h - 10, fy + fh + max(8, int(round(fh * 0.06))))

    res: dict[str, Any] = {
        "faceRect": face,
        "neckPivot": {"x": cx, "y": neck_y},
        "neckSplitY": neck_y,
        "headSplitMode": head_split_mode,
        "effectAnchors": {
            "top": {"x": cx, "y": max(16, fy - max(24, int(round(fh * 0.18))))},
            "rightTemple": {"x": min(canvas_w - 20, fx + fw + 24), "y": fy + max(16, int(round(fh * 0.22)))},
            "leftTemple": {"x": max(20, fx - 24), "y": fy + max(16, int(round(fh * 0.22)))},
        },
        "provider": provider,
        "detectionSource": detection_source,
    }
    if model:
        res["model"] = model
    return res


def _detect_face_with_local_cascade(bgra: np.ndarray, cascade_path: Path = _CASCADE_PATH) -> dict[str, int] | None:
    if not cascade_path.is_file():
        return None
    h, w = bgra.shape[:2]
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(max(48, w // 12), max(48, h // 12)),
    )
    if len(faces) == 0:
        return None
    best = max(faces, key=lambda f: f[2] * f[3] - abs((f[0] + f[2] / 2) - w / 2) * 15)
    fx, fy, fw, fh = [int(v) for v in best]
    return {"x": fx, "y": fy, "width": fw, "height": fh}


def _estimate_face_from_silhouette(bgra: np.ndarray) -> dict[str, int]:
    h, w = bgra.shape[:2]
    alpha = bgra[:, :, 3] > 16
    ys, xs = np.where(alpha)
    if len(xs) == 0:
        return {"x": w // 2 - 140, "y": int(h * 0.12), "width": 280, "height": 280}

    top_y = int(ys.min())
    bot_y = int(ys.max())
    char_h = max(120, bot_y - top_y)
    head_band_y2 = min(h, top_y + max(60, int(char_h * 0.28)))
    _, band_xs = np.where(alpha[top_y:head_band_y2, :])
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


class LocalStructureEstimator:
    """オフライン専用のローカル構造推定プロバイダ。"""

    provider_id = "local"

    def __init__(self, require_model: bool = False, cascade_path: Path | None = None) -> None:
        self.require_model = require_model
        self.cascade_path = cascade_path or _CASCADE_PATH

    def estimate(self, norm_bgra: np.ndarray, head_split_mode: str = "simple_split") -> dict[str, Any]:
        h, w = norm_bgra.shape[:2]
        cascade_face = _detect_face_with_local_cascade(norm_bgra, self.cascade_path)
        if cascade_face is not None:
            face = cascade_face
            source = "local_animeface_cascade"
        elif self.require_model:
            raise ModelMissingError("lbpcascade_animeface", str(self.cascade_path))
        else:
            face = _estimate_face_from_silhouette(norm_bgra)
            source = "silhouette_heuristic"
        return derive_default_structure(face, w, h, head_split_mode, source, provider="local")


class GeminiStructureEstimator:
    """Gemini Native API（0..1000 正規化空間検出 + responseSchema）による構造推定。"""

    provider_id = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
        transport: JsonTransportFn | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.transport = transport

    def estimate(self, norm_bgra: np.ndarray, head_split_mode: str = "simple_split") -> dict[str, Any]:
        ch, cw = norm_bgra.shape[:2]
        vis_bgr = composite_on_checkerboard(norm_bgra, tile=24)
        img_b64 = _encode_png_base64(vis_bgr)

        prompt = (
            "You are analyzing a 2D anime character illustration on a checkerboard background.\n"
            "Return exact coordinates in Gemini normalized 0..1000 space ([ymin, xmin, ymax, xmax] or [y, x]):\n"
            "1. face_box_2d: Tight bounding box around the facial surface ONLY (from top of eyebrows to chin, left cheek to right cheek). Exclude hats, hair tips, ears, and wings.\n"
            "2. neck_pivot_yx: [y, x] center of the neck right below the chin where the head rotates when tilting.\n"
            "3. anchor_top_yx: [y, x] clear space slightly above the top of the head/hat for overhead icons.\n"
            "4. anchor_right_temple_yx: [y, x] clear space just outside the right temple/hair (viewer's right) for symbols like '?' or anger mark.\n"
            "5. anchor_left_temple_yx: [y, x] clear space just outside the left temple/hair (viewer's left)."
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 2048,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "face_box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                        "neck_pivot_yx": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                        "anchor_top_yx": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                        "anchor_right_temple_yx": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                        "anchor_left_temple_yx": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                    },
                    "required": [
                        "face_box_2d",
                        "neck_pivot_yx",
                        "anchor_top_yx",
                        "anchor_right_temple_yx",
                        "anchor_left_temple_yx",
                    ],
                },
            },
        }

        data = post_json_with_logging(
            provider="gemini",
            label="Gemini",
            model=self.model,
            url=url,
            headers=headers,
            payload=payload,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            transport=self.transport,
        )
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = extract_json_object(text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise CloudApiError("gemini", "Gemini 応答から座標 JSON を取得できませんでした。") from exc

        def _to_x(v: float) -> int:
            return int(round(float(v) * cw / 1000.0))

        def _to_y(v: float) -> int:
            return int(round(float(v) * ch / 1000.0))

        try:
            ymin, xmin, ymax, xmax = parsed["face_box_2d"]
            fx, fy = _to_x(xmin), _to_y(ymin)
            fw, fh = _to_x(xmax) - fx, _to_y(ymax) - fy
            face_rect = _clamp_face_rect(fx, fy, fw, fh, cw, ch)
            npy, npx = parsed["neck_pivot_yx"]
            neck_pivot = _clamp_point(_to_x(npx), _to_y(npy), cw, ch)
            aty, atx = parsed["anchor_top_yx"]
            ary, arx = parsed["anchor_right_temple_yx"]
            aly, alx = parsed["anchor_left_temple_yx"]
        except (KeyError, TypeError, ValueError) as exc:
            raise CloudApiError("gemini", f"Gemini 座標フォーマットが不正です: {exc}") from exc

        return {
            "faceRect": face_rect,
            "neckPivot": neck_pivot,
            "neckSplitY": neck_pivot["y"],
            "headSplitMode": head_split_mode,
            "effectAnchors": {
                "top": _clamp_point(_to_x(atx), _to_y(aty), cw, ch),
                "rightTemple": _clamp_point(_to_x(arx), _to_y(ary), cw, ch),
                "leftTemple": _clamp_point(_to_x(alx), _to_y(aly), cw, ch),
            },
            "provider": "gemini",
            "model": self.model,
            "detectionSource": f"cloud_gemini:{self.model}",
        }


def _normalize_chat_completions_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


class OpenAiCompatibleStructureEstimator:
    """OpenAI・OpenRouter・LM Studio・Ollama・汎用 OpenAI 互換 VLM/GLM 共通の構造推定器。"""

    def __init__(
        self,
        provider_id: str,
        label: str,
        endpoint_url: str,
        model: str,
        api_key: str = "",
        strict_schema: bool = False,
        coord_space: str = "normalized_1000",
        timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
        extra_headers: dict[str, str] | None = None,
        transport: JsonTransportFn | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.label = label
        self.endpoint_url = _normalize_chat_completions_url(endpoint_url)
        self.model = model
        self.api_key = api_key
        self.strict_schema = strict_schema
        self.coord_space = coord_space
        self.timeout_sec = timeout_sec
        self.extra_headers = extra_headers or {}
        self.transport = transport

    def _build_prompt(self, cw: int, ch: int) -> str:
        if self.coord_space == "pixel":
            return (
                f"This image is exactly {cw}x{ch} pixels with a 100px coordinate grid drawn over it (origin 0,0 at top-left).\n"
                "Return JSON with pixel coordinates for:\n"
                "1. faceRect: {x, y, width, height} tight bounding box around the facial surface ONLY (eyebrows to chin, left cheek to right cheek). Exclude hats, hair tips, ears, and wings.\n"
                "2. neckPivot: {x, y} center of the neck right below the chin.\n"
                "3. effectAnchors: {top:{x,y}, rightTemple:{x,y}, leftTemple:{x,y}}."
            )
        return (
            "Analyze this 2D anime character illustration on a checkerboard background.\n"
            "Return a SINGLE JSON object using normalized 0..1000 integer coordinates (0=top/left, 1000=bottom/right):\n"
            "{\n"
            '  "faceRect": {"x": int, "y": int, "width": int, "height": int},\n'
            '  "neckPivot": {"x": int, "y": int},\n'
            '  "effectAnchors": {\n'
            '    "top": {"x": int, "y": int},\n'
            '    "rightTemple": {"x": int, "y": int},\n'
            '    "leftTemple": {"x": int, "y": int}\n'
            "  }\n"
            "}\n"
            "faceRect must tightly cover ONLY the facial skin/eyes/mouth area (eyebrows to chin, excluding hats, hair tips, wings). Return JSON only."
        )

    def estimate(self, norm_bgra: np.ndarray, head_split_mode: str = "simple_split") -> dict[str, Any]:
        ch, cw = norm_bgra.shape[:2]
        if self.coord_space == "pixel":
            img_bgr = draw_coordinate_grid(composite_on_checkerboard(norm_bgra, tile=24), step=100)
        else:
            img_bgr = composite_on_checkerboard(norm_bgra, tile=24)
        img_b64 = _encode_png_base64(img_bgr)

        headers: dict[str, str] = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 1000,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._build_prompt(cw, ch)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "high"},
                        },
                    ],
                }
            ],
        }

        if self.strict_schema:
            point_schema = {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
                "additionalProperties": False,
            }
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "mascot_structure",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "faceRect": {
                                "type": "object",
                                "properties": {
                                    "x": {"type": "integer"},
                                    "y": {"type": "integer"},
                                    "width": {"type": "integer"},
                                    "height": {"type": "integer"},
                                },
                                "required": ["x", "y", "width", "height"],
                                "additionalProperties": False,
                            },
                            "neckPivot": point_schema,
                            "effectAnchors": {
                                "type": "object",
                                "properties": {
                                    "top": point_schema,
                                    "rightTemple": point_schema,
                                    "leftTemple": point_schema,
                                },
                                "required": ["top", "rightTemple", "leftTemple"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["faceRect", "neckPivot", "effectAnchors"],
                        "additionalProperties": False,
                    },
                },
            }

        data = post_json_with_logging(
            provider=self.provider_id,
            label=self.label,
            model=self.model,
            url=self.endpoint_url,
            headers=headers,
            payload=payload,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            transport=self.transport,
        )

        try:
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
            parsed = extract_json_object(str(content))
            fr = parsed["faceRect"]
            np_pt = parsed["neckPivot"]
            ea = parsed["effectAnchors"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise CloudApiError(self.provider_id, f"{self.label} 応答から座標 JSON を取得できませんでした。") from exc

        def _conv_x(v: float) -> int:
            return int(round(float(v) * cw / 1000.0)) if self.coord_space == "normalized_1000" else int(round(float(v)))

        def _conv_y(v: float) -> int:
            return int(round(float(v) * ch / 1000.0)) if self.coord_space == "normalized_1000" else int(round(float(v)))

        try:
            face_rect = _clamp_face_rect(
                _conv_x(fr["x"]),
                _conv_y(fr["y"]),
                _conv_x(fr["width"]),
                _conv_y(fr["height"]),
                cw,
                ch,
            )
            neck_pivot = _clamp_point(_conv_x(np_pt["x"]), _conv_y(np_pt["y"]), cw, ch)
            anchors = {
                "top": _clamp_point(_conv_x(ea["top"]["x"]), _conv_y(ea["top"]["y"]), cw, ch),
                "rightTemple": _clamp_point(_conv_x(ea["rightTemple"]["x"]), _conv_y(ea["rightTemple"]["y"]), cw, ch),
                "leftTemple": _clamp_point(_conv_x(ea["leftTemple"]["x"]), _conv_y(ea["leftTemple"]["y"]), cw, ch),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise CloudApiError(self.provider_id, f"{self.label} 座標フォーマットが不正です: {exc}") from exc

        return {
            "faceRect": face_rect,
            "neckPivot": neck_pivot,
            "neckSplitY": neck_pivot["y"],
            "headSplitMode": head_split_mode,
            "effectAnchors": anchors,
            "provider": self.provider_id,
            "model": self.model,
            "detectionSource": f"{self.provider_id}:{self.model}",
        }


def create_structure_estimator(
    provider: str = "local",
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
    require_model: bool = False,
    coord_space: str = "auto",
    cascade_path: Path | None = None,
    transport: JsonTransportFn | None = None,
) -> StructureEstimator:
    """プロバイダ名と接続設定から StructureEstimator 実装を生成する。"""
    if provider == "local":
        return LocalStructureEstimator(require_model=require_model, cascade_path=cascade_path)

    if provider == "gemini":
        key = resolve_api_key(
            ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
            env_file=env_file,
            required=True,
            provider_label="Gemini",
        )
        return GeminiStructureEstimator(
            api_key=key,
            model=model or DEFAULT_GEMINI_MODEL,
            timeout_sec=timeout_sec,
            transport=transport,
        )

    presets: dict[str, dict[str, Any]] = {
        "openai": {
            "label": "OpenAI",
            "url": "https://api.openai.com/v1/chat/completions",
            "model": DEFAULT_OPENAI_MODEL,
            "env_keys": ("OPENAI_API_KEY",),
            "key_required": True,
            "strict_schema": True,
            "default_coord": "pixel",
        },
        "openrouter": {
            "label": "OpenRouter",
            "url": DEFAULT_OPENROUTER_BASE_URL,
            "model": DEFAULT_OPENROUTER_MODEL,
            "env_keys": ("OPENROUTER_API_KEY",),
            "key_required": True,
            "strict_schema": False,
            "default_coord": "normalized_1000",
        },
        "lmstudio": {
            "label": "LM Studio",
            "url": os.environ.get("LMSTUDIO_BASE_URL", DEFAULT_LMSTUDIO_BASE_URL),
            "model": "local-model",
            "env_keys": ("LMSTUDIO_API_KEY",),
            "key_required": False,
            "strict_schema": False,
            "default_coord": "normalized_1000",
        },
        "ollama": {
            "label": "Ollama",
            "url": os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
            "model": "qwen2.5vl",
            "env_keys": ("OLLAMA_API_KEY",),
            "key_required": False,
            "strict_schema": False,
            "default_coord": "normalized_1000",
        },
        "openai-compatible": {
            "label": "OpenAI互換VLM",
            "url": os.environ.get("CUSTOM_VLM_BASE_URL", ""),
            "model": "default",
            "env_keys": ("CUSTOM_VLM_API_KEY",),
            "key_required": False,
            "strict_schema": False,
            "default_coord": "normalized_1000",
        },
    }

    preset = presets.get(provider)
    if not preset:
        raise InvalidInputError(f"未対応の provider です: {provider}")

    endpoint = (base_url or preset["url"]).strip()
    if not endpoint:
        raise InvalidInputError(f"{preset['label']} を利用するには --base-url を指定してください。")

    env_keys = (api_key_env,) if api_key_env else preset["env_keys"]
    key_required = bool(preset["key_required"] or api_key_env)
    api_key = resolve_api_key(env_keys, env_file=env_file, required=key_required, provider_label=preset["label"])

    effective_coord = preset["default_coord"] if coord_space == "auto" else coord_space
    if effective_coord not in ("pixel", "normalized_1000"):
        raise InvalidInputError(f"不正な coord_space です: {coord_space}")

    return OpenAiCompatibleStructureEstimator(
        provider_id=provider,
        label=preset["label"],
        endpoint_url=endpoint,
        model=model or preset["model"],
        api_key=api_key,
        strict_schema=bool(preset["strict_schema"] and effective_coord == "pixel"),
        coord_space=effective_coord,
        timeout_sec=timeout_sec,
        transport=transport,
    )
