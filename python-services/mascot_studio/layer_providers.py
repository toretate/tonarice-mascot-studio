"""Step 3 最小 2 層分離（head_noface + front_hair）のインタフェースとプロバイダ実装。"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import cv2
import numpy as np

from .comfyui_client import ComfyUiClient, load_seethrough_layers_json
from .constants import (
    DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC,
    DEFAULT_GEMINI_NANOBANANA3_MODEL,
    DEFAULT_SEETHROUGH_LAYERDIFF_MODEL,
)
from .errors import CloudApiError, InvalidInputError
from .http_client import (
    GetBytesTransportFn,
    GetJsonTransportFn,
    JsonTransportFn,
    MultipartTransportFn,
    post_json_with_logging,
    resolve_api_key,
)
from .image_io import load_validated_rgba
from .psd_reader import PsdLayer, load_psd_layers, read_psd_layers


@dataclass(frozen=True)
class FrontHairSeparationResult:
    """最小 2 層分離（ベース顔 ＋ 前髪レイヤー）の結果データ。"""

    head_noface_bgra: np.ndarray
    front_hair_bgra: np.ndarray
    body_bgra: np.ndarray | None = None
    provider_id: str = "local"
    model: str | None = None
    extracted_parts: dict[str, np.ndarray] = field(default_factory=dict)
    all_layers: list[tuple[int, str, str, np.ndarray]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class FrontHairSeparator(Protocol):
    """ローカル抽出・手動マスク・ComfyUI SeeThrough を差し替え可能にする 2 層分離インタフェース。"""

    provider_id: str

    def separate(
        self,
        src_bgra: np.ndarray,
        noface_bgra: np.ndarray,
        face_rect: dict[str, int],
        neck_split_y: int,
    ) -> FrontHairSeparationResult:
        """元立ち絵・のっぺらぼう・顔枠・首分割位置から head_noface と front_hair の 2 層を生成する。"""
        ...


def alpha_composite_bgra(base_bgra: np.ndarray, over_bgra: np.ndarray) -> np.ndarray:
    """2 枚の BGRA 画像をストレートアルファ前提で合成（base の上に over）する。"""
    dst_a = base_bgra[:, :, 3:4].astype(np.float32) / 255.0
    src_a = over_bgra[:, :, 3:4].astype(np.float32) / 255.0
    dst_rgb = base_bgra[:, :, :3].astype(np.float32)
    src_rgb = over_bgra[:, :, :3].astype(np.float32)

    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.maximum(out_a, 1e-6)
    out_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1.0 - src_a)) / safe_a
    out_rgb = np.where(out_a > 1e-4, out_rgb, 0.0)

    out = np.empty_like(base_bgra)
    out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    return out


def clip_head_and_body(
    full_bgra: np.ndarray,
    neck_split_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """首分割 Y 座標を基準に頭部と体部の BGRA 画像へ切り分ける。"""
    h = full_bgra.shape[0]
    sy = max(1, min(h - 1, int(neck_split_y)))

    body = np.zeros_like(full_bgra)
    body_top = max(0, sy - 4)
    body[body_top:, :] = full_bgra[body_top:, :]

    head = np.zeros_like(full_bgra)
    head_bottom = min(h, sy + 8)
    head[:head_bottom, :] = full_bgra[:head_bottom, :]
    return head, body


def _sample_skin_bgr(noface_bgra: np.ndarray, face_rect: dict[str, int]) -> np.ndarray:
    """のっぺらぼう顔下半分（頬〜顎）の明るい肌画素から代表 BGR 値を推定する。"""
    h, w = noface_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])
    x1 = max(0, fx + int(round(fw * 0.22)))
    x2 = min(w, fx + int(round(fw * 0.78)))
    y1 = max(0, fy + int(round(fh * 0.48)))
    y2 = min(h, fy + int(round(fh * 0.90)))
    if x2 > x1 and y2 > y1:
        roi = noface_bgra[y1:y2, x1:x2]
        valid = roi[:, :, 3] > 32
        if np.any(valid):
            pixels = roi[valid][:, :3].astype(np.float32)
            luma = pixels[:, 0] * 0.114 + pixels[:, 1] * 0.587 + pixels[:, 2] * 0.299
            thresh = np.percentile(luma, 40)
            bright = pixels[luma >= thresh]
            if len(bright) > 0:
                return np.median(bright, axis=0).astype(np.float32)
            return np.median(pixels, axis=0).astype(np.float32)
    return np.array([228.0, 226.0, 248.0], dtype=np.float32)


def _inpaint_under_front_hair(
    noface_bgra: np.ndarray,
    hair_mask_float: np.ndarray,
    face_rect: dict[str, int],
    neck_split_y: int,
) -> np.ndarray:
    """前髪に覆われた顔上部・額領域を肌色で補完した頭部ベース（全体サイズ）を返す。"""
    h, w = noface_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])
    skin_bgr = _sample_skin_bgr(noface_bgra, face_rect)

    # 補完対象は顔横幅のやや内側（横髪の外側まで肌塗りしない）かつ額上部〜顎上までに限定
    inner_x1 = max(0, fx + int(round(fw * 0.04)))
    inner_x2 = min(w, fx + fw - int(round(fw * 0.04)))
    inner_y1 = max(0, fy - int(round(fh * 0.24)))
    inner_y2 = min(h, neck_split_y - 2, fy + fh)

    gate = np.zeros((h, w), dtype=bool)
    if inner_x2 > inner_x1 and inner_y2 > inner_y1:
        gate[inner_y1:inner_y2, inner_x1:inner_x2] = True

    opaque = noface_bgra[:, :, 3] > 24
    fill_mask = ((hair_mask_float > 0.20) & gate & opaque).astype(np.uint8) * 255
    if not np.any(fill_mask > 0):
        return noface_bgra.copy()

    # 前髪と肌の境界のにじみを消すため 3px 膨張した領域を補完
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(fill_mask, kernel, iterations=1)
    dilated[~(gate & opaque)] = 0

    inpainted = cv2.inpaint(noface_bgra[:, :, :3], dilated, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (0, 0), sigmaX=2.0)
    soft[~(gate & opaque)] = 0.0

    # Telea は上部の明るい髪色を引っ張る場合があるため代表肌色を 65% ブレンドして額を均一化
    skin_layer = np.broadcast_to(skin_bgr[None, None, :], (h, w, 3))
    filled_rgb = inpainted.astype(np.float32) * 0.35 + skin_layer * 0.65

    out = noface_bgra.copy()
    blend = soft[:, :, None]
    out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * (1.0 - blend) + filled_rgb * blend, 0, 255).astype(np.uint8)
    return out


def _extract_local_front_hair_mask(
    src_bgra: np.ndarray,
    noface_bgra: np.ndarray,
    face_rect: dict[str, int],
    neck_split_y: int,
) -> np.ndarray:
    """noface 画像の Lab 色差＋消去パーツ除外＋上端クラウン連結成分により前髪マスク (0..1) を抽出する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    # 前髪 ROI: 額上部〜上瞼ライン付近までに限定し、左右端は横髪との境界をソフトフェザーする
    rx1 = max(0, fx - int(round(fw * 0.12)))
    rx2 = min(w, fx + fw + int(round(fw * 0.12)))
    ry1 = max(0, fy - int(round(fh * 0.42)))
    ry2 = min(h, neck_split_y, max(fy + 16, fy + int(round(fh * 0.46))))
    if rx2 <= rx1 or ry2 <= ry1:
        return np.zeros((h, w), dtype=np.float32)

    src_roi = src_bgra[ry1:ry2, rx1:rx2]
    nof_roi = noface_bgra[ry1:ry2, rx1:rx2]
    alpha_roi = nof_roi[:, :, 3] > 24
    if np.sum(alpha_roi) < 32:
        return np.zeros((h, w), dtype=np.float32)

    # 目・口・眉がすでに除去された noface_bgra 基準で肌色 vs 髪色の Lab 距離を判定する
    lab_roi = cv2.cvtColor(nof_roi[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)

    # 肌代表色（noface の顔中央〜下半分）
    skin_bgr = _sample_skin_bgr(noface_bgra, face_rect).astype(np.uint8)[None, None, :]
    skin_lab = cv2.cvtColor(skin_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

    # 髪代表色（faceRect 直上のクラウン帯で肌色から一定以上離れた不透明画素の中央値）
    crown_rel_y2 = max(4, min(nof_roi.shape[0], (fy + int(round(fh * 0.08))) - ry1))
    crown_band = lab_roi[:crown_rel_y2, :]
    crown_alpha = alpha_roi[:crown_rel_y2, :]
    dist_crown_skin = np.linalg.norm(crown_band - skin_lab[None, None, :], axis=2)
    hair_seed = crown_alpha & (dist_crown_skin > 16.0)
    if np.sum(hair_seed) < 16:
        hair_seed = crown_alpha
    if not np.any(hair_seed):
        return np.zeros((h, w), dtype=np.float32)
    hair_lab = np.median(crown_band[hair_seed], axis=0).astype(np.float32)

    dist_skin = np.linalg.norm(lab_roi - skin_lab[None, None, :], axis=2)
    dist_hair = np.linalg.norm(lab_roi - hair_lab[None, None, :], axis=2)

    candidate = alpha_roi & (dist_skin > 15.0) & ((dist_hair + 4.0 < dist_skin) | (dist_skin > 28.0))

    # 消去パーツ除外ガード: faceRect 内で noface 時に目・眉・口として大きく書き換わった画素は前髪から外す
    diff_removed = np.max(np.abs(src_roi[:, :, :3].astype(np.int16) - nof_roi[:, :, :3].astype(np.int16)), axis=2) > 18
    guard_y = max(0, (fy + int(round(fh * 0.14))) - ry1)
    gx1 = max(0, fx - rx1)
    gx2 = min(nof_roi.shape[1], (fx + fw) - rx1)
    if guard_y < nof_roi.shape[0] and gx2 > gx1:
        part_guard = np.zeros_like(candidate)
        part_guard[guard_y:, gx1:gx2] = diff_removed[guard_y:, gx1:gx2]
        candidate = candidate & (~part_guard)

    cand_u8 = candidate.astype(np.uint8) * 255
    cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # 上端クラウン帯に接続している連結成分のみを採用し、孤立点の誤検出を防ぐ
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cand_u8 > 0).astype(np.uint8), connectivity=8)
    seed_band_y = max(2, min(nof_roi.shape[0], (fy + int(round(fh * 0.14))) - ry1))
    keep = np.zeros_like(cand_u8)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) < 24:
            continue
        comp_mask = labels == label_id
        if np.any(comp_mask[:seed_band_y, :]):
            keep[comp_mask] = 255

    if not np.any(keep > 0):
        return np.zeros((h, w), dtype=np.float32)

    soft_roi = cv2.GaussianBlur(keep.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    # 左右端を数 px ソフトフェザーして横髪との境界を自然に馴染ませる
    roi_w = soft_roi.shape[1]
    edge_feather = min(8, max(2, roi_w // 20))
    if roi_w > edge_feather * 2:
        taper = np.linspace(0.0, 1.0, edge_feather, dtype=np.float32)[None, :]
        soft_roi[:, :edge_feather] *= taper
        soft_roi[:, -edge_feather:] *= taper[:, ::-1]
    soft_roi[~alpha_roi] = 0.0

    full_mask = np.zeros((h, w), dtype=np.float32)
    full_mask[ry1:ry2, rx1:rx2] = soft_roi
    return np.clip(full_mask, 0.0, 1.0)


def _extract_mask_from_path(path: Path, target_w: int, target_h: int) -> np.ndarray:
    """外部マスク PNG または透過前髪 PNG を読み込み、(target_h, target_w) の 0..1 マスクを返す。"""
    loaded = load_validated_rgba(path)
    bgra = loaded.bgra
    if bgra.shape[1] != target_w or bgra.shape[0] != target_h:
        bgra = cv2.resize(bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)

    if loaded.has_transparency and not np.all(bgra[:, :, 3] == 0):
        return np.clip(bgra[:, :, 3].astype(np.float32) / 255.0, 0.0, 1.0)
    gray = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return np.clip(gray, 0.0, 1.0)


class LocalFrontHairSeparator:
    """オフライン専用: Lab 色差＋クラウン連結成分による前髪 2 層分離。"""

    provider_id = "local"

    def separate(
        self,
        src_bgra: np.ndarray,
        noface_bgra: np.ndarray,
        face_rect: dict[str, int],
        neck_split_y: int,
    ) -> FrontHairSeparationResult:
        hair_mask = _extract_local_front_hair_mask(src_bgra, noface_bgra, face_rect, neck_split_y)
        h, w = src_bgra.shape[:2]
        fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

        # faceRect 内部は前髪先端の眉・まつ毛色滲みを防ぐため noface_bgra を優先し、上側は src_bgra を使用
        full_hair = src_bgra.copy()
        y1, y2 = max(0, fy), min(h, fy + fh)
        x1, x2 = max(0, fx), min(w, fx + fw)
        if y2 > y1 and x2 > x1:
            full_hair[y1:y2, x1:x2, :3] = noface_bgra[y1:y2, x1:x2, :3]
        full_hair[:, :, 3] = np.clip(noface_bgra[:, :, 3].astype(np.float32) * hair_mask, 0, 255).astype(np.uint8)

        full_head_inpainted = _inpaint_under_front_hair(noface_bgra, hair_mask, face_rect, neck_split_y)
        head_img, body_img = clip_head_and_body(full_head_inpainted, neck_split_y)
        front_hair_img, _ = clip_head_and_body(full_hair, neck_split_y)

        return FrontHairSeparationResult(
            head_noface_bgra=head_img,
            front_hair_bgra=front_hair_img,
            body_bgra=body_img,
            provider_id="local",
            model="opencv-lab-crown",
            metadata={"mode": "local_lab_crown", "hairMaskPixels": int(np.sum(hair_mask > 0.25))},
        )


class ManualFrontHairSeparator:
    """外部用意した前髪透過 PNG または前髪マスク PNG から 2 層分離を組み立てるプロバイダ。"""

    provider_id = "manual"

    def __init__(
        self,
        front_hair_image: str | Path | None = None,
        hair_mask: str | Path | None = None,
        head_noface_image: str | Path | None = None,
    ) -> None:
        if not front_hair_image and not hair_mask:
            raise InvalidInputError("manual プロバイダでは --front-hair-image または --hair-mask のいずれかが必須です。")
        self.front_hair_image = Path(front_hair_image) if front_hair_image else None
        self.hair_mask = Path(hair_mask) if hair_mask else None
        self.head_noface_image = Path(head_noface_image) if head_noface_image else None

    def separate(
        self,
        src_bgra: np.ndarray,
        noface_bgra: np.ndarray,
        face_rect: dict[str, int],
        neck_split_y: int,
    ) -> FrontHairSeparationResult:
        h, w = src_bgra.shape[:2]

        if self.front_hair_image is not None:
            loaded_hair = load_validated_rgba(self.front_hair_image)
            hair_bgra = loaded_hair.bgra
            if hair_bgra.shape[1] != w or hair_bgra.shape[0] != h:
                hair_bgra = cv2.resize(hair_bgra, (w, h), interpolation=cv2.INTER_AREA)
            hair_mask = hair_bgra[:, :, 3].astype(np.float32) / 255.0
        else:
            assert self.hair_mask is not None
            hair_mask = _extract_mask_from_path(self.hair_mask, w, h)
            hair_bgra = src_bgra.copy()
            hair_bgra[:, :, 3] = np.clip(src_bgra[:, :, 3].astype(np.float32) * hair_mask, 0, 255).astype(np.uint8)

        if self.head_noface_image is not None:
            loaded_head = load_validated_rgba(self.head_noface_image)
            head_raw = loaded_head.bgra
            if head_raw.shape[1] != w or head_raw.shape[0] != h:
                head_raw = cv2.resize(head_raw, (w, h), interpolation=cv2.INTER_AREA)
            head_img, _ = clip_head_and_body(head_raw, neck_split_y)
            _, body_img = clip_head_and_body(noface_bgra, neck_split_y)
        else:
            full_head_inpainted = _inpaint_under_front_hair(noface_bgra, hair_mask, face_rect, neck_split_y)
            head_img, body_img = clip_head_and_body(full_head_inpainted, neck_split_y)

        front_hair_img, _ = clip_head_and_body(hair_bgra, neck_split_y)
        return FrontHairSeparationResult(
            head_noface_bgra=head_img,
            front_hair_bgra=front_hair_img,
            body_bgra=body_img,
            provider_id="manual",
            model="manual-asset",
            metadata={
                "frontHairSource": str(self.front_hair_image or self.hair_mask),
                "headNofaceOverride": str(self.head_noface_image) if self.head_noface_image else None,
            },
        )


_PART_KEYWORDS = (
    "eye",
    "eyebrow",
    "brow",
    "eyewhite",
    "irides",
    "sclera",
    "mouth",
    "lip",
    "nose",
    "blush",
    "cheek",
    "pupil",
    "iris",
    "eyelash",
    "lash",
    "highlight",
    "teeth",
    "tongue",
)
_FRONT_HAIR_KEYWORDS = ("front_hair", "hair_front", "bang", "bangs", "forehead_hair", "ahoge")
_BACK_HAIR_KEYWORDS = ("back_hair", "hair_back", "rear_hair", "behind_hair")
_FACE_BASE_KEYWORDS = ("face", "head", "skin")
_FACE_BASE_EXCLUDE_KEYWORDS = ("wear", "ornament", "accessory", "clip", "ribbon", "hat")


def _render_psd_layer_to_target(layer: PsdLayer, psd_w: int, psd_h: int, target_w: int, target_h: int) -> np.ndarray:
    """PSD レイヤーを（SeeThrough 正方形 contain 余白を逆変換した上で）指定サイズへ配置変換する。"""
    canvas = layer.to_canvas_bgra(psd_w, psd_h)
    if psd_w != target_w or psd_h != target_h:
        # SeeThrough 等で正方形キャンバスへ contain 配置された場合は余白を切り出してから元比率へ復元する
        src_aspect = psd_w / max(1, psd_h)
        dst_aspect = target_w / max(1, target_h)
        if abs(src_aspect - dst_aspect) > 0.02:
            scale_fit = min(psd_w / max(1, target_w), psd_h / max(1, target_h))
            fit_w = max(1, int(round(target_w * scale_fit)))
            fit_h = max(1, int(round(target_h * scale_fit)))
            pad_x = max(0, (psd_w - fit_w) // 2)
            pad_y = max(0, (psd_h - fit_h) // 2)
            canvas = canvas[pad_y : pad_y + fit_h, pad_x : pad_x + fit_w]
        interp = cv2.INTER_AREA if (canvas.shape[1] > target_w or canvas.shape[0] > target_h) else cv2.INTER_CUBIC
        canvas = cv2.resize(canvas, (target_w, target_h), interpolation=interp)
    return canvas


def _has_keyword(name: str, keywords: tuple[str, ...]) -> bool:
    low = name.lower().replace("-", "_").replace(" ", "_")
    return any(kw in low for kw in keywords)


class ComfyUiSeeThroughSeparator:
    """ComfyUI SeeThrough_SavePSD（または既存 PSD）から前髪と顔ベース・顔パーツを分離するプロバイダ。"""

    provider_id = "comfyui-seethrough"

    def __init__(
        self,
        base_url: str = DEFAULT_COMFYUI_BASE_URL,
        psd_path: str | Path | None = None,
        workflow_path: str | Path | None = None,
        comfy_image_node: str | None = None,
        comfy_seed_node: str | None = None,
        seed: int | None = None,
        timeout_sec: float = DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC,
        seethrough_quant: str = "none",
        seethrough_offload: bool = True,
        json_transport: JsonTransportFn | None = None,
        multipart_transport: MultipartTransportFn | None = None,
        get_json_transport: GetJsonTransportFn | None = None,
        get_bytes_transport: GetBytesTransportFn | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url.strip()
        self.psd_path = Path(psd_path) if psd_path else None
        self.workflow_path = workflow_path
        self.comfy_image_node = comfy_image_node
        self.comfy_seed_node = comfy_seed_node
        self.seed = seed
        self.timeout_sec = float(timeout_sec)
        self.seethrough_quant = seethrough_quant
        self.seethrough_offload = bool(seethrough_offload)
        self.client = ComfyUiClient(
            base_url=self.base_url,
            timeout_sec=self.timeout_sec,
            json_transport=json_transport,
            multipart_transport=multipart_transport,
            get_json_transport=get_json_transport,
            get_bytes_transport=get_bytes_transport,
            sleep_fn=sleep_fn,
        )

    def separate(
        self,
        src_bgra: np.ndarray,
        noface_bgra: np.ndarray,
        face_rect: dict[str, int],
        neck_split_y: int,
    ) -> FrontHairSeparationResult:
        h, w = src_bgra.shape[:2]
        wf_meta: dict[str, Any] = {}

        if self.psd_path is not None:
            if self.psd_path.suffix.lower() == ".json":
                psd_w, psd_h, raw_layers = load_seethrough_layers_json(self.psd_path)
                wf_meta = {"layersJsonSource": str(self.psd_path)}
            else:
                psd_w, psd_h, raw_layers = load_psd_layers(self.psd_path)
                wf_meta = {"psdSource": str(self.psd_path)}
        else:
            ok, buf = cv2.imencode(".png", src_bgra)
            if not ok:
                raise InvalidInputError("SeeThrough 送信用の正規化 PNG エンコードに失敗しました。")
            psd_bytes, wf_meta = self.client.run_seethrough_workflow(
                buf.tobytes(),
                workflow_path=self.workflow_path,
                seed=self.seed,
                image_node_id=self.comfy_image_node,
                seed_node_id=self.comfy_seed_node,
                timeout_sec=self.timeout_sec,
                quant_mode=self.seethrough_quant,
                group_offload=self.seethrough_offload,
            )
            if "seethroughLayers" in wf_meta:
                psd_w, psd_h, raw_layers = wf_meta.pop("seethroughLayers")
            else:
                assert psd_bytes is not None
                psd_w, psd_h, raw_layers = read_psd_layers(psd_bytes)

        rendered: list[tuple[int, str, np.ndarray]] = []
        for idx, layer in enumerate(raw_layers):
            if not layer.visible or layer.bgra.size == 0:
                continue
            canvas = _render_psd_layer_to_target(layer, psd_w, psd_h, w, h)
            if not np.any(canvas[:, :, 3] > 8):
                continue
            rendered.append((idx, layer.name, canvas))

        # 顔パーツ抽出（head_noface からは必ず除外し、extracted_parts として保存）
        extracted_parts: dict[str, np.ndarray] = {}
        face_base_candidates: list[tuple[int, str, np.ndarray]] = []
        front_hair_candidates: list[tuple[int, str, np.ndarray]] = []
        hair_generic_candidates: list[tuple[int, str, np.ndarray]] = []

        for z_idx, name, canvas in rendered:
            is_part = _has_keyword(name, _PART_KEYWORDS)
            if is_part:
                extracted_parts[name] = canvas
                continue
            if _has_keyword(name, _FRONT_HAIR_KEYWORDS):
                front_hair_candidates.append((z_idx, name, canvas))
                continue
            if _has_keyword(name, _FACE_BASE_KEYWORDS) and not _has_keyword(name, _FACE_BASE_EXCLUDE_KEYWORDS):
                face_base_candidates.append((z_idx, name, canvas))
                continue
            if "hair" in name.lower() and not _has_keyword(name, _BACK_HAIR_KEYWORDS):
                hair_generic_candidates.append((z_idx, name, canvas))

        # front_hair_keywords が無い場合は顔上部と重なり Z 順が顔ベースより上の汎用 hair 層を採用
        fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])
        upper_y1 = max(0, fy - int(round(fh * 0.35)))
        upper_y2 = min(h, fy + int(round(fh * 0.65)))
        upper_x1 = max(0, fx)
        upper_x2 = min(w, fx + fw)
        max_face_z = max((z for z, _, _ in face_base_candidates), default=-1)

        if not front_hair_candidates and hair_generic_candidates:
            for z_idx, name, canvas in hair_generic_candidates:
                roi_alpha = canvas[upper_y1:upper_y2, upper_x1:upper_x2, 3] > 24
                if np.sum(roi_alpha) > 32 and (max_face_z < 0 or z_idx > max_face_z):
                    front_hair_candidates.append((z_idx, name, canvas))
            if not front_hair_candidates:
                front_hair_candidates.extend(hair_generic_candidates)

        # 前髪合成
        front_hair_full = np.zeros((h, w, 4), dtype=np.uint8)
        for _, _, canvas in front_hair_candidates:
            front_hair_full = alpha_composite_bgra(front_hair_full, canvas)
        front_hair_alpha = front_hair_full[:, :, 3].astype(np.float32) / 255.0

        # 顔ベース合成: noface_bgra を土台に、顔枠内および前髪で覆われた額領域へ SeeThrough 顔ベース層をブレンド
        if face_base_candidates:
            seethrough_face = np.zeros((h, w, 4), dtype=np.uint8)
            for _, _, canvas in face_base_candidates:
                seethrough_face = alpha_composite_bgra(seethrough_face, canvas)

            # 四角い枠境界が出ないよう、faceRect 上側の額は前髪マスクが覆う部分のみに限定する
            gate = np.zeros((h, w), dtype=np.float32)
            gx1 = max(0, fx - int(round(fw * 0.06)))
            gx2 = min(w, fx + fw + int(round(fw * 0.06)))
            gy1 = max(0, fy - int(round(fh * 0.28)))
            gy2 = min(h, neck_split_y, fy + fh + 4)
            gate[fy:gy2, gx1:gx2] = 1.0
            if gy1 < fy and gx2 > gx1:
                upper_hair = np.clip(front_hair_alpha[gy1:fy, gx1:gx2] * 1.4, 0.0, 1.0)
                gate[gy1:fy, gx1:gx2] = upper_hair
            gate = cv2.GaussianBlur(gate, (0, 0), sigmaX=2.5)

            st_alpha = (seethrough_face[:, :, 3].astype(np.float32) / 255.0) * gate
            blend = st_alpha[:, :, None]
            full_head = noface_bgra.copy()
            full_head[:, :, :3] = np.clip(
                noface_bgra[:, :, :3].astype(np.float32) * (1.0 - blend)
                + seethrough_face[:, :, :3].astype(np.float32) * blend,
                0,
                255,
            ).astype(np.uint8)
            full_head[:, :, 3] = np.maximum(
                noface_bgra[:, :, 3],
                np.clip(seethrough_face[:, :, 3].astype(np.float32) * gate, 0, 255).astype(np.uint8),
            )
            # SeeThrough 顔レイヤー上部（額）の前髪影を肌中央値で滑らかに均一化
            if np.any(front_hair_alpha > 0.25):
                full_head = _inpaint_under_front_hair(full_head, front_hair_alpha, face_rect, neck_split_y)
        else:
            full_head = _inpaint_under_front_hair(noface_bgra, front_hair_alpha, face_rect, neck_split_y)

        # 前髪が 0 件だった場合（層名が予想外等）でも最低限ローカル前髪フォールバックを残さず明示記録
        head_img, body_img = clip_head_and_body(full_head, neck_split_y)
        front_hair_img, _ = clip_head_and_body(front_hair_full, neck_split_y)

        front_hair_names = {name for _, name, _ in front_hair_candidates}
        face_base_names = {name for _, name, _ in face_base_candidates}
        all_layers_export: list[tuple[int, str, str, np.ndarray]] = []
        for z_idx, name, canvas in rendered:
            if name in front_hair_names:
                role = "front_hair"
            elif name in face_base_names:
                role = "face_base"
            elif name in extracted_parts:
                role = "facial_part"
            else:
                role = "other"
            all_layers_export.append((int(z_idx), name, role, canvas))

        model_name = Path(self.psd_path).name if self.psd_path else DEFAULT_SEETHROUGH_LAYERDIFF_MODEL
        return FrontHairSeparationResult(
            head_noface_bgra=head_img,
            front_hair_bgra=front_hair_img,
            body_bgra=body_img,
            provider_id="comfyui-seethrough",
            model=model_name,
            extracted_parts=extracted_parts,
            all_layers=all_layers_export,
            metadata={
                **wf_meta,
                "allLayers": [name for _, name, _ in rendered],
                "frontHairLayers": [name for _, name, _ in front_hair_candidates],
                "faceBaseLayers": [name for _, name, _ in face_base_candidates],
                "extractedPartNames": list(extracted_parts.keys()),
            },
        )


def _decode_png_bytes_to_bgra(raw_bytes: bytes, target_size: tuple[int, int]) -> np.ndarray:
    """PNG を BGRA へデコードし、縦横比を保って透明キャンバス中央へ収める。"""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise CloudApiError("gemini", "Gemini Nano Banana 3 の出力画像をデコードできませんでした。")
    if decoded.ndim == 2:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGRA)
    elif decoded.shape[2] == 3:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2BGRA)
    target_w, target_h = target_size
    if decoded.shape[1] != target_w or decoded.shape[0] != target_h:
        source_h, source_w = decoded.shape[:2]
        scale = min(target_w / source_w, target_h / source_h)
        fitted_w = max(1, min(target_w, int(round(source_w * scale))))
        fitted_h = max(1, min(target_h, int(round(source_h * scale))))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        fitted = cv2.resize(decoded, (fitted_w, fitted_h), interpolation=interpolation)
        canvas = np.zeros((target_h, target_w, 4), dtype=np.uint8)
        left = (target_w - fitted_w) // 2
        top = (target_h - fitted_h) // 2
        canvas[top : top + fitted_h, left : left + fitted_w] = fitted
        decoded = canvas
    return decoded


GEMINI_LAYER_OUTPUTS = (
    ("back_hair", "髪・頭部", "髪の後ろ側"),
    ("side_hair", "髪・頭部", "左右の横髪"),
    ("front_hair", "髪・頭部", "額や顔にかかる前髪"),
    ("headwear", "髪・頭部", "帽子、ヘッドバンド、頭部アクセサリー"),
    ("face_base", "顔パーツ", "目鼻口を除いた顔、耳、肌のベース"),
    ("eyes", "顔パーツ", "左右の目"),
    ("eyebrows", "顔パーツ", "左右の眉"),
    ("nose", "顔パーツ", "鼻"),
    ("mouth", "顔パーツ", "口"),
    ("upper_body_clothing", "体・衣装", "上半身、胴体、上着"),
    ("lower_body_clothing", "体・衣装", "下半身、ズボン、スカート"),
    ("left_arm", "体・衣装", "左腕と袖"),
    ("right_arm", "体・衣装", "右腕と袖"),
    ("left_hand", "体・衣装", "左手"),
    ("right_hand", "体・衣装", "右手"),
    ("left_leg", "体・衣装", "左脚"),
    ("right_leg", "体・衣装", "右脚"),
    ("shoes", "体・衣装", "靴と足元の装飾"),
    ("accessories", "その他", "手持ち品、装飾品など上記に当てはまらないパーツ"),
)
GEMINI_LAYER_IDS = {layer_id for layer_id, _, _ in GEMINI_LAYER_OUTPUTS}
GEMINI_LAYER_ROLES = {
    "back_hair": "back_hair",
    "side_hair": "side_hair",
    "front_hair": "front_hair",
    "headwear": "headwear",
    "face_base": "face_base",
    "eyes": "facial_part",
    "eyebrows": "facial_part",
    "nose": "facial_part",
    "mouth": "facial_part",
    "upper_body_clothing": "body_part",
    "lower_body_clothing": "body_part",
    "left_arm": "body_part",
    "right_arm": "body_part",
    "left_hand": "body_part",
    "right_hand": "body_part",
    "left_leg": "body_part",
    "right_leg": "body_part",
    "shoes": "body_part",
    "accessories": "accessory",
}
GEMINI_BODY_LAYER_IDS = frozenset({
    "upper_body_clothing", "lower_body_clothing", "left_arm", "right_arm",
    "left_hand", "right_hand", "left_leg", "right_leg", "shoes",
})


def _resolve_nanobanana3_model(model: str | None) -> str:
    """旧 UI エイリアスを Gemini API が受け付けるモデル ID に変換する。"""
    value = str(model or DEFAULT_GEMINI_NANOBANANA3_MODEL).strip()
    if value == "gemini-nano-banana-3":
        return DEFAULT_GEMINI_NANOBANANA3_MODEL
    return value or DEFAULT_GEMINI_NANOBANANA3_MODEL


def _layer_id_from_text(text: str) -> str | None:
    """Gemini が出力画像の直前に返す LAYER_ID ラベルを読み取る。"""
    normalized = text.lower()
    for layer_id in GEMINI_LAYER_IDS:
        if f"layer_id: {layer_id}" in normalized or f"layer_id={layer_id}" in normalized:
            return layer_id
    return None


def _build_nanobanana3_layer_prompt() -> str:
    """Nano Banana 向けに頭部・顔・衣装・四肢を個別出力する指示を組み立てる。"""
    output_list = "\n".join(
        f"- {layer_id}: {description}."
        for layer_id, _, description in GEMINI_LAYER_OUTPUTS
    )
    return (
        "Decompose this character into as many useful, independently movable transparent PNG layers as possible. "
        "Separate visible clothing, limbs, footwear, headwear, hair sections, and facial parts instead of merging "
        "them into one body or head layer. Preserve every pixel at the original character's canvas coordinates.\n"
        "For each output image, emit a text part immediately before it containing exactly `LAYER_ID: <id>` "
        "using one ID from this list. Keep this exact order; if a category is not visible, omit it and label all "
        "remaining images so they can still be identified.\n"
        f"{output_list}\n"
        "Each image must be a full-canvas transparent RGBA PNG. Include only pixels belonging to that part; "
        "do not add a white background, contact sheet, border, shadow, or label inside the image. Reconstruct "
        "occluded content where needed so parts remain usable when separated. Preserve the exact original canvas "
        "aspect ratio and framing. Do not zoom, crop, recompose, resize the character, or shift parts."
    )


class GeminiNanoBanana3LayerSeparator:
    # 従来の mascot_studio.cli separate-layers 用。Studio の slot_cli は4工程版を使う。
    """Gemini Nano Banana 3 (`gemini-nano-banana-3`) のレイヤー分解機能を用いたパーツ分けプロバイダ。"""

    provider_id = "gemini-nanobanana3"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_NANOBANANA3_MODEL,
        timeout_sec: float = DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
        transport: JsonTransportFn | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = _resolve_nanobanana3_model(model)
        self.timeout_sec = timeout_sec
        self.transport = transport

    def separate(
        self,
        src_bgra: np.ndarray,
        noface_bgra: np.ndarray,
        face_rect: dict[str, int],
        neck_split_y: int,
    ) -> FrontHairSeparationResult:
        """元立ち絵を Nano Banana 3 でパーツ分解し、前髪・頭部・体部および全レイヤーを返す。"""
        h, w = src_bgra.shape[:2]
        ok, enc = cv2.imencode(".png", src_bgra)
        if not ok:
            raise InvalidInputError("元画像の PNG エンコードに失敗しました。")
        img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        ratio_gcd = math.gcd(w, h)
        aspect_ratio = f"{w // ratio_gcd}:{h // ratio_gcd}"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": _build_nanobanana3_layer_prompt()},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE", "TEXT"],
                "imageConfig": {"aspectRatio": aspect_ratio},
            },
        }

        data = post_json_with_logging(
            provider="gemini",
            label="Gemini Nano Banana 3",
            model=self.model,
            url=url,
            headers=headers,
            payload=payload,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            transport=self.transport,
        )

        decoded_layers: list[tuple[str, np.ndarray]] = []
        pending_layer_id: str | None = None
        try:
            parts = data["candidates"][0]["content"]["parts"]
            for part in parts:
                text_part = part.get("text")
                if isinstance(text_part, str):
                    pending_layer_id = _layer_id_from_text(text_part) or pending_layer_id
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    raw_bytes = base64.b64decode(inline["data"])
                    output_index = len(decoded_layers)
                    fallback_id = GEMINI_LAYER_OUTPUTS[output_index][0] if output_index < len(GEMINI_LAYER_OUTPUTS) else f"part_{output_index}"
                    decoded_layers.append((pending_layer_id or fallback_id, _decode_png_bytes_to_bgra(raw_bytes, (w, h))))
                    pending_layer_id = None
        except (KeyError, IndexError, TypeError) as exc:
            raise CloudApiError("gemini", "Gemini Nano Banana 3 の応答形式が不正です。") from exc

        if not decoded_layers:
            raise CloudApiError("gemini", "Gemini Nano Banana 3 の応答にレイヤー画像が含まれていません。")

        unique_layers: list[tuple[str, np.ndarray]] = []
        used_names: set[str] = set()
        for idx, (raw_name, layer_img) in enumerate(decoded_layers):
            name = raw_name if raw_name in GEMINI_LAYER_IDS else f"part_{idx}"
            if name in used_names:
                name = f"part_{idx}"
            used_names.add(name)
            unique_layers.append((name, layer_img))

        transparent = np.zeros_like(src_bgra)
        extracted_parts = {name: image for name, image in unique_layers}
        front_hair_bgra = extracted_parts.get("front_hair", transparent.copy())
        head_noface_bgra = extracted_parts.get("face_base")
        if head_noface_bgra is None:
            head_noface_bgra = _inpaint_under_front_hair(
                noface_bgra, front_hair_bgra[:, :, 3] > 32, face_rect, neck_split_y,
            )

        body_bgra = transparent.copy()
        body_layer_count = 0
        for name, layer_img in unique_layers:
            if name in GEMINI_BODY_LAYER_IDS:
                body_bgra = alpha_composite_bgra(body_bgra, layer_img)
                body_layer_count += 1
        if body_layer_count == 0:
            _, body_bgra = clip_head_and_body(noface_bgra, neck_split_y)

        all_layers: list[tuple[int, str, str, np.ndarray]] = [
            (idx, name, GEMINI_LAYER_ROLES.get(name, "other"), layer_img)
            for idx, (name, layer_img) in enumerate(unique_layers)
        ]

        return FrontHairSeparationResult(
            head_noface_bgra=head_noface_bgra,
            front_hair_bgra=front_hair_bgra,
            body_bgra=body_bgra,
            provider_id=self.provider_id,
            model=self.model,
            extracted_parts=extracted_parts,
            all_layers=all_layers,
            metadata={
                "layerCount": len(unique_layers),
                "layerIds": [name for name, _ in unique_layers],
                "neckSplitY": int(neck_split_y),
            },
        )


def create_front_hair_separator(
    provider: str = "local",
    *,
    model: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    front_hair_image: str | Path | None = None,
    hair_mask: str | Path | None = None,
    head_noface_image: str | Path | None = None,
    psd_path: str | Path | None = None,
    workflow_path: str | Path | None = None,
    base_url: str | None = None,
    comfy_image_node: str | None = None,
    comfy_seed_node: str | None = None,
    seed: int | None = None,
    timeout_sec: float | None = None,
    seethrough_quant: str = "none",
    seethrough_offload: bool = True,
    transport: JsonTransportFn | None = None,
    multipart_transport: MultipartTransportFn | None = None,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> FrontHairSeparator:
    """プロバイダ名と設定から FrontHairSeparator 実装を生成する。"""
    if provider == "local":
        return LocalFrontHairSeparator()

    if provider == "manual":
        return ManualFrontHairSeparator(
            front_hair_image=front_hair_image,
            hair_mask=hair_mask,
            head_noface_image=head_noface_image,
        )

    if provider == "comfyui-seethrough":
        return ComfyUiSeeThroughSeparator(
            base_url=base_url or DEFAULT_COMFYUI_BASE_URL,
            psd_path=psd_path,
            workflow_path=workflow_path,
            comfy_image_node=comfy_image_node,
            comfy_seed_node=comfy_seed_node,
            seed=seed,
            timeout_sec=float(timeout_sec) if timeout_sec is not None else DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC,
            seethrough_quant=seethrough_quant,
            seethrough_offload=seethrough_offload,
            json_transport=transport,
            multipart_transport=multipart_transport,
            get_json_transport=get_json_transport,
            get_bytes_transport=get_bytes_transport,
            sleep_fn=sleep_fn,
        )

    if provider in ("gemini-nanobanana3", "nanobanana3", "gemini"):
        env_keys = (api_key_env,) if api_key_env else ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY")
        key = resolve_api_key(env_keys, env_file=env_file, required=True, provider_label="Gemini")
        return GeminiNanoBanana3LayerSeparator(
            api_key=key,
            model=model or DEFAULT_GEMINI_NANOBANANA3_MODEL,
            timeout_sec=float(timeout_sec) if timeout_sec is not None else DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
            transport=transport,
        )

    raise InvalidInputError(f"未対応のレイヤー分離プロバイダです: {provider}")
