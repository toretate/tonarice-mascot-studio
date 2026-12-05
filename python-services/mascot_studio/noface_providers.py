"""Step 3 ベース顔（のっぺらぼう）生成のインタフェースと各種プロバイダ実装。"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import cv2
import numpy as np

from .comfyui_client import ComfyUiClient
from .constants import (
    DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_COMFYUI_QWEN21_UNET,
    DEFAULT_COMFYUI_TIMEOUT_SEC,
    DEFAULT_GEMINI_IMAGE_MODEL,
    DEFAULT_OPENAI_IMAGE_MODEL,
)
from .errors import CloudApiError, InvalidInputError
from .http_client import (
    GetBytesTransportFn,
    GetJsonTransportFn,
    JsonTransportFn,
    MultipartTransportFn,
    post_json_with_logging,
    post_multipart_with_logging,
    resolve_api_key,
)


@dataclass(frozen=True)
class NofaceGenerationResult:
    """のっぺらぼう生成の結果データ。"""

    full_noface_bgra: np.ndarray
    provider_id: str
    model: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_image_bytes: bytes | None = field(default=None, repr=False)


@runtime_checkable
class NofaceGenerator(Protocol):
    """ローカル補完およびクラウド画像編集を差し替え可能にするのっぺらぼう生成インタフェース。"""

    provider_id: str

    def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
        """正規化立ち絵と顔領域矩形から Pixel-lock 済みののっぺらぼう画像を生成する。"""
        ...


def generate_noface_local_array(src_bgra: np.ndarray, face_rect: dict[str, int]) -> np.ndarray:
    """顔枠内の目・口等の高コントラスト特徴を抽出し、枠外画素 100% 保持でローカル補完する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    result = src_bgra.copy()
    roi = src_bgra[fy : fy + fh, fx : fx + fw]
    alpha_mask = (roi[:, :, 3] > 24).astype(np.uint8)
    if alpha_mask.sum() < 16:
        return result

    bgr = roi[:, :, :3]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)

    inner_mask = np.zeros((fh, fw), dtype=bool)
    inner_mask[
        int(round(fh * 0.20)) : int(round(fh * 0.85)),
        int(round(fw * 0.16)) : int(round(fw * 0.84)),
    ] = True
    sample_pixels = l_ch[(alpha_mask > 0) & inner_mask]
    if len(sample_pixels) == 0:
        return result
    skin_l = float(np.percentile(sample_pixels, 75))

    dark_diff = (skin_l - l_ch) > 18.0
    blur_l = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=max(2.0, fw * 0.04))
    local_dark = (blur_l - l_ch) > 10.0
    edges = cv2.Canny(bgr, 50, 140) > 0

    parts_mask = ((dark_diff | local_dark | edges) & inner_mask & (alpha_mask > 0)).astype(np.uint8) * 255
    k_size = max(5, int(round(min(fw, fh) * 0.05)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    parts_mask = cv2.dilate(parts_mask, kernel, iterations=1)
    parts_mask[~inner_mask] = 0

    if np.any(parts_mask > 0):
        inpainted_bgr = cv2.inpaint(bgr, parts_mask, inpaintRadius=max(4, k_size // 2 + 2), flags=cv2.INPAINT_TELEA)
        soft_mask = cv2.GaussianBlur(parts_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=1.5)
        soft_mask[~inner_mask] = 0.0
        blend = soft_mask[:, :, None]
        out_bgr = (bgr.astype(np.float32) * (1.0 - blend) + inpainted_bgr.astype(np.float32) * blend).clip(0, 255)
        result[fy : fy + fh, fx : fx + fw, :3] = out_bgr.astype(np.uint8)

    outer = np.ones((h, w), dtype=bool)
    outer[fy : fy + fh, fx : fx + fw] = False
    result[outer] = src_bgra[outer]
    return result


def _resize_square(image: np.ndarray, side: int) -> np.ndarray:
    if image.shape[:2] == (side, side):
        return image
    interpolation = cv2.INTER_AREA if max(image.shape[:2]) > side else cv2.INTER_CUBIC
    return cv2.resize(image, (side, side), interpolation=interpolation)


def _square_face_reference(src_bgra: np.ndarray, geom: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    crop = src_bgra[geom["y1"]:geom["y2"], geom["x1"]:geom["x2"]]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    white_composite = (crop[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    side = geom["sqSide"]
    square = np.full((side, side, 3), 255, dtype=np.uint8)
    opaque = np.zeros((side, side), dtype=np.uint8)
    x, y = geom["offX"], geom["offY"]
    w, h = geom["cropW"], geom["cropH"]
    square[y:y + h, x:x + w] = white_composite
    opaque[y:y + h, x:x + w] = (crop[:, :, 3] > 24).astype(np.uint8) * 255
    return square, opaque


def prepare_square_face_crop(
    src_bgra: np.ndarray,
    face_rect: dict[str, int],
    target_square_size: int = 1024,
) -> tuple[bytes, dict[str, int]]:
    """顔枠＋周辺文脈を 1:1 正方形白背景 PNG として切り出し、復元用ジオメトリを返す。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    # 髪や輪郭の文脈が分かるよう顔枠の約 45% を周囲余白に確保する
    pad = max(48, int(round(max(fw, fh) * 0.45)))
    side = max(fw, fh) + pad * 2
    cx = fx + fw // 2
    cy = fy + fh // 2
    half = side // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    if x2 - x1 < side:
        x1 = max(0, x2 - side)
    if y2 - y1 < side:
        y1 = max(0, y2 - side)

    cw = max(1, x2 - x1)
    ch = max(1, y2 - y1)
    sq_side = max(cw, ch)
    geom = {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "cropW": cw,
        "cropH": ch,
        "sqSide": sq_side,
        "offX": (sq_side - cw) // 2,
        "offY": (sq_side - ch) // 2,
    }
    square, _ = _square_face_reference(src_bgra, geom)
    ok, encoded = cv2.imencode(".png", _resize_square(square, target_square_size))
    if not ok:
        raise InvalidInputError("顔クロップ画像の PNG エンコードに失敗しました。")
    return encoded.tobytes(), geom


def _outer_context_mask(
    reference: np.ndarray,
    opaque: np.ndarray,
    geom: dict[str, int],
    face_rect: dict[str, int],
) -> np.ndarray:
    # 補間で編集箇所が外周へ混ざらないよう顔枠の周りにも余白を設ける。
    side = reference.shape[0]
    ratio = side / geom["sqSide"]
    x = face_rect["x"] - geom["x1"] + geom["offX"]
    y = face_rect["y"] - geom["y1"] + geom["offY"]
    w, h = face_rect["width"], face_rect["height"]
    margin = max(2, int(np.ceil(max(w, h) * 0.04 * ratio)))
    x1 = max(0, int(np.floor(x * ratio)) - margin)
    y1 = max(0, int(np.floor(y * ratio)) - margin)
    x2 = min(side, int(np.ceil((x + w) * ratio)) + margin)
    y2 = min(side, int(np.ceil((y + h) * ratio)) + margin)

    edges = cv2.Canny(reference, 35, 100)
    edge_context = cv2.dilate(edges, np.ones((13, 13), dtype=np.uint8))
    mask = cv2.bitwise_or(opaque, edge_context)
    mask[y1:y2, x1:x2] = 0
    return mask


def _masked_correlation(reference: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> float:
    a, b = reference[mask].astype(np.float32), edited[mask].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm > 1e-6 else -1.0


def _estimate_outer_transform(reference: np.ndarray, edited: np.ndarray, outer_mask: np.ndarray) -> np.ndarray | None:
    # ECC と位相相関はどちらも基準座標から編集画像への変換を返す。
    mask = outer_mask > 0
    if np.count_nonzero(mask) < 128 or np.std(reference[mask]) < 1.0 or np.std(edited[mask]) < 1.0:
        return None
    before = _masked_correlation(reference, edited, mask)
    if before >= 0.99995:
        return None

    side = reference.shape[0]

    def improves(warp: np.ndarray) -> bool:
        aligned = cv2.warpAffine(
            edited, warp, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        return _masked_correlation(reference, aligned, mask) > before + 1e-5

    try:
        _, affine = cv2.findTransformECC(
            reference,
            edited,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-4),
            outer_mask,
            5,
        )
    except cv2.error:
        affine = None

    if affine is not None and np.isfinite(affine).all() and np.linalg.norm(affine[:, 2]) <= side * 0.12:
        linear = affine[:, :2]
        scales = np.linalg.svd(linear, compute_uv=False)
        if np.linalg.det(linear) > 0 and np.all((0.88 <= scales) & (scales <= 1.12)) and improves(affine):
            return affine

    # 外周の高周波成分を比較し、マスク境界そのものの相関を滑らかな窓で抑える。
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    distance = cv2.distanceTransform(outer_mask, cv2.DIST_L2, 3)
    window *= np.clip(distance / 6.0, 0.0, 1.0)
    ref_signal = reference.astype(np.float32)
    edit_signal = edited.astype(np.float32)
    ref_signal -= cv2.GaussianBlur(ref_signal, (0, 0), sigmaX=3)
    edit_signal -= cv2.GaussianBlur(edit_signal, (0, 0), sigmaX=3)
    try:
        shift, _ = cv2.phaseCorrelate(ref_signal, edit_signal, window)
    except cv2.error:
        return None
    if np.isfinite(shift).all() and np.linalg.norm(shift) <= side * 0.08:
        translation = np.eye(2, 3, dtype=np.float32)
        translation[:, 2] = shift
        if improves(translation):
            return translation
    return None


def align_edited_square_to_reference(
    src_bgra: np.ndarray,
    edited_bgr: np.ndarray,
    geom: dict[str, int],
    face_rect: dict[str, int],
) -> np.ndarray:
    """外周だけを評価して編集画像の微小な移動・回転・拡大を補正する。"""
    size = 1024
    small = 384
    reference, opaque = _square_face_reference(src_bgra, geom)
    reference = _resize_square(reference, size)
    edited = _resize_square(edited_bgr, size)
    ref_gray = cv2.cvtColor(_resize_square(reference, small), cv2.COLOR_BGR2GRAY)
    edit_gray = cv2.cvtColor(_resize_square(edited, small), cv2.COLOR_BGR2GRAY)
    opaque_small = cv2.resize(opaque, (small, small), interpolation=cv2.INTER_NEAREST)
    outer_mask = _outer_context_mask(ref_gray, opaque_small, geom, face_rect)
    transform = _estimate_outer_transform(ref_gray, edit_gray, outer_mask)
    if transform is None:
        return edited_bgr

    transform[:, 2] *= size / small
    return cv2.warpAffine(
        edited,
        transform,
        (size, size),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def composite_pixel_locked_face(
    src_bgra: np.ndarray,
    edited_png_bytes: bytes,
    geom: dict[str, int],
    face_rect: dict[str, int],
) -> np.ndarray:
    """編集済み正方形画像を元座標へ戻し、顔枠外ピクセル 100% 保持（Pixel-lock）で合成する。"""
    arr = np.frombuffer(edited_png_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise InvalidInputError("返却された編集画像をデコードできませんでした。")

    aligned = align_edited_square_to_reference(src_bgra, decoded, geom, face_rect)
    decoded = _resize_square(aligned, geom["sqSide"])

    off_x, off_y = geom["offX"], geom["offY"]
    cw, ch = geom["cropW"], geom["cropH"]
    x1, y1, x2, y2 = geom["x1"], geom["y1"], geom["x2"], geom["y2"]
    edited_crop_bgr = decoded[off_y : off_y + ch, off_x : off_x + cw]

    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    # 顔枠内のみフェザー付きマスクで反映し、輪郭外や顔枠外は元画素を 100% 固定する
    full_edited_bgr = src_bgra[:, :, :3].copy()
    full_edited_bgr[y1:y2, x1:x2] = edited_crop_bgr

    face_mask = np.zeros((h, w), dtype=np.float32)
    margin = max(2, min(6, min(fw, fh) // 16))
    ix1, iy1 = fx + margin, fy + margin
    ix2, iy2 = max(ix1 + 1, fx + fw - margin), max(iy1 + 1, fy + fh - margin)
    face_mask[iy1:iy2, ix1:ix2] = 1.0
    face_mask = cv2.GaussianBlur(face_mask, (0, 0), sigmaX=max(1.5, margin * 0.6))

    # 顔枠外は必ず厳密に 0.0 にして outerDiffRgba == 0.0 を保証
    outside = np.ones((h, w), dtype=bool)
    outside[fy : fy + fh, fx : fx + fw] = False
    face_mask[outside] = 0.0

    # アルファ境界も元画像の不透明シルエット内へ限定する
    alpha_gate = (src_bgra[:, :, 3] > 24).astype(np.float32)
    blend = (face_mask * alpha_gate)[:, :, None]

    result = src_bgra.copy()
    blended_bgr = (
        src_bgra[:, :, :3].astype(np.float32) * (1.0 - blend)
        + full_edited_bgr.astype(np.float32) * blend
    ).clip(0, 255)
    result[:, :, :3] = blended_bgr.astype(np.uint8)
    result[outside] = src_bgra[outside]
    return result


def _build_noface_edit_prompt(for_qwen21: bool = False) -> str:
    prefix = "Edit <image1> as an anime character face image to create a clean blank 'noface' base.\n" if for_qwen21 else (
        "Edit this anime character face image to create a clean blank 'noface' base.\n"
    )
    return (
        prefix
        + "Remove ONLY the eyebrows, eyes, eyelashes, nose, mouth, and cheek blush inside the face.\n"
        + "Fill those removed areas smoothly with matching skin tone, soft shading, and gradients.\n"
        + "CRITICAL: Keep the bangs/front hair, side hair, ears, chin outline, hat, clothes, background, "
        + "exact scale, and exact position 100% identical to the input image. Do NOT crop, zoom, or shift."
    )


class LocalNofaceGenerator:
    """オフライン専用のローカル OpenCV 簡易のっぺらぼう生成。"""

    provider_id = "local"

    def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
        out = generate_noface_local_array(src_bgra, face_rect)
        return NofaceGenerationResult(
            full_noface_bgra=out,
            provider_id="local",
            model="opencv-telea",
            metadata={"mode": "local_inpaint"},
        )


class GeminiNofaceGenerator:
    """Gemini 画像編集 API を用いた直接のっぺらぼう生成（Pixel-lock 合成付き）。"""

    provider_id = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_IMAGE_MODEL,
        timeout_sec: float = DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
        transport: JsonTransportFn | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.transport = transport

    def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
        crop_png_bytes, geom = prepare_square_face_crop(src_bgra, face_rect, target_square_size=1024)
        img_b64 = base64.b64encode(crop_png_bytes).decode("ascii")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": _build_noface_edit_prompt()},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE", "TEXT"],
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

        edited_b64 = None
        try:
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    edited_b64 = inline["data"]
                    break
        except (KeyError, IndexError, TypeError) as exc:
            raise CloudApiError("gemini", "Gemini 画像編集の応答形式が不正です。") from exc

        if not edited_b64:
            raise CloudApiError("gemini", "Gemini 画像編集の応答に画像データが含まれていません。")

        edited_bytes = base64.b64decode(edited_b64)
        composited = composite_pixel_locked_face(src_bgra, edited_bytes, geom, face_rect)
        return NofaceGenerationResult(
            full_noface_bgra=composited,
            provider_id="gemini",
            model=self.model,
            metadata={"cropGeom": geom, "pixelLocked": True},
            raw_image_bytes=edited_bytes,
        )


class OpenAiNofaceGenerator:
    """OpenAI Images Edit API (/v1/images/edits) を用いた直接のっぺらぼう生成（Pixel-lock 合成付き）。"""

    provider_id = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_IMAGE_MODEL,
        base_url: str = "https://api.openai.com/v1/images/edits",
        timeout_sec: float = DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
        multipart_transport: MultipartTransportFn | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.strip()
        self.timeout_sec = timeout_sec
        self.multipart_transport = multipart_transport

    def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
        crop_png_bytes, geom = prepare_square_face_crop(src_bgra, face_rect, target_square_size=1024)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        fields = {
            "model": self.model,
            "prompt": _build_noface_edit_prompt(),
            "size": "1024x1024",
            "output_format": "png",
        }
        files = [("image[]", "face_crop.png", "image/png", crop_png_bytes)]

        data = post_multipart_with_logging(
            provider="openai",
            label="OpenAI",
            model=self.model,
            url=self.base_url,
            headers=headers,
            fields=fields,
            files=files,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            multipart_transport=self.multipart_transport,
        )

        try:
            edited_b64 = data["data"][0]["b64_json"]
        except (KeyError, IndexError, TypeError) as exc:
            raise CloudApiError("openai", "OpenAI 画像編集の応答に b64_json が含まれていません。") from exc

        edited_bytes = base64.b64decode(edited_b64)
        composited = composite_pixel_locked_face(src_bgra, edited_bytes, geom, face_rect)
        return NofaceGenerationResult(
            full_noface_bgra=composited,
            provider_id="openai",
            model=self.model,
            metadata={"cropGeom": geom, "pixelLocked": True},
        )


class ComfyUiNofaceGenerator:
    """ローカル ComfyUI API（Qwen Image 2.1 等）を用いたのっぺらぼう生成（Pixel-lock 合成付き）。"""

    provider_id = "comfyui"

    def __init__(
        self,
        base_url: str = DEFAULT_COMFYUI_BASE_URL,
        model: str | None = None,
        workflow_path: str | Path | None = None,
        comfy_image_node: str | None = None,
        comfy_prompt_node: str | None = None,
        comfy_seed_node: str | None = None,
        seed: int | None = None,
        timeout_sec: float = DEFAULT_COMFYUI_TIMEOUT_SEC,
        json_transport: JsonTransportFn | None = None,
        multipart_transport: MultipartTransportFn | None = None,
        get_json_transport: GetJsonTransportFn | None = None,
        get_bytes_transport: GetBytesTransportFn | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url.strip()
        self.model = model
        self.workflow_path = workflow_path
        self.comfy_image_node = comfy_image_node
        self.comfy_prompt_node = comfy_prompt_node
        self.comfy_seed_node = comfy_seed_node
        self.seed = seed
        self.timeout_sec = timeout_sec
        self.client = ComfyUiClient(
            base_url=self.base_url,
            timeout_sec=timeout_sec,
            json_transport=json_transport,
            multipart_transport=multipart_transport,
            get_json_transport=get_json_transport,
            get_bytes_transport=get_bytes_transport,
            sleep_fn=sleep_fn,
        )

    def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
        crop_png_bytes, geom = prepare_square_face_crop(src_bgra, face_rect, target_square_size=1024)
        edited_bytes, wf_meta = self.client.run_workflow(
            crop_png_bytes,
            _build_noface_edit_prompt(for_qwen21=True),
            workflow_path=self.workflow_path,
            model=self.model,
            seed=self.seed,
            image_node_id=self.comfy_image_node,
            prompt_node_id=self.comfy_prompt_node,
            seed_node_id=self.comfy_seed_node,
        )
        composited = composite_pixel_locked_face(src_bgra, edited_bytes, geom, face_rect)
        resolved_model = (
            self.model
            or (Path(self.workflow_path).name if self.workflow_path is not None else DEFAULT_COMFYUI_QWEN21_UNET)
        )
        return NofaceGenerationResult(
            full_noface_bgra=composited,
            provider_id="comfyui",
            model=resolved_model,
            metadata={"cropGeom": geom, "pixelLocked": True, **wf_meta},
        )


def create_noface_generator(
    provider: str = "local",
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float | None = None,
    transport: JsonTransportFn | None = None,
    multipart_transport: MultipartTransportFn | None = None,
    workflow_path: str | Path | None = None,
    comfy_image_node: str | None = None,
    comfy_prompt_node: str | None = None,
    comfy_seed_node: str | None = None,
    seed: int | None = None,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> NofaceGenerator:
    """プロバイダ名と接続設定から NofaceGenerator 実装を生成する。"""
    if provider == "local":
        return LocalNofaceGenerator()

    effective_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else (DEFAULT_COMFYUI_TIMEOUT_SEC if provider == "comfyui" else DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC)
    )

    if provider == "gemini":
        env_keys = (api_key_env,) if api_key_env else ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY")
        key = resolve_api_key(env_keys, env_file=env_file, required=True, provider_label="Gemini")
        return GeminiNofaceGenerator(
            api_key=key,
            model=model or DEFAULT_GEMINI_IMAGE_MODEL,
            timeout_sec=effective_timeout,
            transport=transport,
        )

    if provider == "openai":
        env_keys = (api_key_env,) if api_key_env else ("OPENAI_API_KEY",)
        key = resolve_api_key(env_keys, env_file=env_file, required=True, provider_label="OpenAI")
        endpoint = base_url or "https://api.openai.com/v1/images/edits"
        return OpenAiNofaceGenerator(
            api_key=key,
            model=model or DEFAULT_OPENAI_IMAGE_MODEL,
            base_url=endpoint,
            timeout_sec=effective_timeout,
            multipart_transport=multipart_transport,
        )

    if provider == "comfyui":
        return ComfyUiNofaceGenerator(
            base_url=base_url or DEFAULT_COMFYUI_BASE_URL,
            model=model,
            workflow_path=workflow_path,
            comfy_image_node=comfy_image_node,
            comfy_prompt_node=comfy_prompt_node,
            comfy_seed_node=comfy_seed_node,
            seed=seed,
            timeout_sec=effective_timeout,
            json_transport=transport,
            multipart_transport=multipart_transport,
            get_json_transport=get_json_transport,
            get_bytes_transport=get_bytes_transport,
            sleep_fn=sleep_fn,
        )

    raise InvalidInputError(f"未対応の noface 生成プロバイダです: {provider}")
