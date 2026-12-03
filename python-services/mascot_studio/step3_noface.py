"""Step 3: ベース顔（のっぺらぼう）生成・頭体簡易分割・座標指定レタッチ処理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .constants import DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC, DEFAULT_COMFYUI_TIMEOUT_SEC
from .diagnostics import render_noface_diff
from .errors import InvalidInputError
from .http_client import GetBytesTransportFn, GetJsonTransportFn, JsonTransportFn, MultipartTransportFn
from .image_io import load_validated_rgba, save_png_atomic
from .noface_providers import NofaceGenerator, create_noface_generator
from .project_store import ProjectStore


def _compute_qa_scores(
    src_bgra: np.ndarray,
    noface_bgra: np.ndarray,
    face_rect: dict[str, int],
) -> tuple[float, float]:
    """顔中央部のエッジ残存率と、顔枠外（2px余裕外）の RGBA 差分率を算出する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    # 顔中央部（目・眉・口が存在する領域）のエッジ残存率
    ix1 = max(0, fx + int(round(fw * 0.16)))
    iy1 = max(0, fy + int(round(fh * 0.22)))
    ix2 = min(w, fx + int(round(fw * 0.84)))
    iy2 = min(h, fy + int(round(fh * 0.86)))
    if ix2 > ix1 and iy2 > iy1:
        roi_bgr = noface_bgra[iy1:iy2, ix1:ix2, :3]
        roi_alpha = noface_bgra[iy1:iy2, ix1:ix2, 3] > 16
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130) > 0
        valid_count = max(1, int(roi_alpha.sum()))
        edge_residual = float((edges & roi_alpha).sum()) / float(valid_count)
    else:
        edge_residual = 0.0

    # 顔枠外（外側領域）の画素一致検査
    outer_mask = np.ones((h, w), dtype=bool)
    ox1 = max(0, fx - 2)
    oy1 = max(0, fy - 2)
    ox2 = min(w, fx + fw + 2)
    oy2 = min(h, fy + fh + 2)
    outer_mask[oy1:oy2, ox1:ox2] = False
    if np.any(outer_mask):
        diff = np.abs(src_bgra.astype(np.int16) - noface_bgra.astype(np.int16))[outer_mask]
        outer_diff = float(diff.mean()) / 255.0
    else:
        outer_diff = 0.0

    return round(edge_residual, 6), round(outer_diff, 6)


def _generate_noface_local(src_bgra: np.ndarray, face_rect: dict[str, int]) -> np.ndarray:
    """顔枠内の目・口等の高コントラスト特徴を抽出し、枠外画素 100% 保持で補完する。"""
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

    # 中央肌色の基準色（顔上部〜頬の明るい平均領域を参考にする）
    inner_mask = np.zeros((fh, fw), dtype=bool)
    inner_mask[
        int(round(fh * 0.20)) : int(round(fh * 0.85)),
        int(round(fw * 0.16)) : int(round(fw * 0.84)),
    ] = True
    sample_pixels = l_ch[(alpha_mask > 0) & inner_mask]
    if len(sample_pixels) == 0:
        return result
    skin_l = float(np.percentile(sample_pixels, 75))

    # 肌基準より暗い領域＋局所エッジを顔パーツ候補マスクとして抽出（外周輪郭には触れないよう内側限定）
    dark_diff = (skin_l - l_ch) > 18.0
    blur_l = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=max(2.0, fw * 0.04))
    local_dark = (blur_l - l_ch) > 10.0
    edges = cv2.Canny(bgr, 50, 140) > 0

    parts_mask = ((dark_diff | local_dark | edges) & inner_mask & (alpha_mask > 0)).astype(np.uint8) * 255
    k_size = max(5, int(round(min(fw, fh) * 0.05)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    parts_mask = cv2.dilate(parts_mask, kernel, iterations=1)
    # 安全のため内側境界の 4px 外には広げない
    parts_mask[~inner_mask] = 0

    if np.any(parts_mask > 0):
        inpainted_bgr = cv2.inpaint(bgr, parts_mask, inpaintRadius=max(4, k_size // 2 + 2), flags=cv2.INPAINT_TELEA)
        soft_mask = cv2.GaussianBlur(parts_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=1.5)
        soft_mask[~inner_mask] = 0.0
        blend = soft_mask[:, :, None]
        out_bgr = (bgr.astype(np.float32) * (1.0 - blend) + inpainted_bgr.astype(np.float32) * blend).clip(0, 255)
        result[fy : fy + fh, fx : fx + fw, :3] = out_bgr.astype(np.uint8)

    # 顔枠外は元画像ピクセルを 100% そのまま固定する
    outer = np.ones((h, w), dtype=bool)
    outer[fy : fy + fh, fx : fx + fw] = False
    result[outer] = src_bgra[outer]
    return result


def _split_head_and_body(
    full_noface: np.ndarray,
    neck_split_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """簡易 2 分割: 首境界で頭パーツと体パーツに分け、頭の下端余白を少し補完する。"""
    h, w = full_noface.shape[:2]
    sy = max(1, min(h - 1, int(neck_split_y)))

    body = np.zeros_like(full_noface)
    body_top = max(0, sy - 4)
    body[body_top:, :] = full_noface[body_top:, :]

    head = np.zeros_like(full_noface)
    head_bottom = min(h, sy + 8)
    head[:head_bottom, :] = full_noface[:head_bottom, :]
    return head, body


def _sample_brush_bgr(img: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """ブラシ外周リングの非透明ピクセルから中央値 BGR をサンプリングする。"""
    h, w = img.shape[:2]
    x1, x2 = max(0, cx - radius - 8), min(w, cx + radius + 9)
    y1, y2 = max(0, cy - radius - 8), min(h, cy + radius + 9)
    roi = img[y1:y2, x1:x2]
    yy, xx = np.ogrid[y1:y2, x1:x2]
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (dist_sq >= max(1, radius - 1) ** 2) & (dist_sq <= (radius + 8) ** 2) & (roi[:, :, 3] > 24)
    if np.any(ring):
        return np.median(roi[ring][:, :3], axis=0).astype(np.float32)
    opaque = roi[:, :, 3] > 24
    if np.any(opaque):
        return np.median(roi[opaque][:, :3], axis=0).astype(np.float32)
    return np.array([240.0, 235.0, 245.0], dtype=np.float32)


def _apply_strokes(
    target_bgra: np.ndarray,
    tool: str,
    strokes: list[tuple[int, int, int]],
    face_rect: dict[str, int] | None = None,
) -> np.ndarray:
    """座標＋半径ストローク（brush または eraser）を画像へ適用する。"""
    img = target_bgra.copy()
    h, w = img.shape[:2]

    for cx, cy, r in strokes:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        if r > 2:
            soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(1.0, r / 3.0))
        else:
            soft = mask.astype(np.float32) / 255.0

        if tool == "eraser":
            keep = 1.0 - soft
            img[:, :, 3] = np.minimum(img[:, :, 3], (img[:, :, 3].astype(np.float32) * keep).clip(0, 255).astype(np.uint8))
        else:
            # 中心部は確実に消し、外縁部だけをフェザーで馴染ませる
            center_solid = np.clip(soft * 1.6, 0.0, 1.0)
            sample_color = _sample_brush_bgr(img, cx, cy, r)
            inpainted = cv2.inpaint(img[:, :, :3], mask, inpaintRadius=max(4, r // 2 + 2), flags=cv2.INPAINT_TELEA)
            fill_rgb = inpainted.astype(np.float32) * 0.65 + sample_color[None, None, :] * 0.35
            alpha_gate = (img[:, :, 3] > 16).astype(np.float32)
            blend = (center_solid * alpha_gate)[:, :, None]
            img[:, :, :3] = (img[:, :, :3].astype(np.float32) * (1.0 - blend) + fill_rgb * blend).clip(0, 255).astype(np.uint8)

    return img


def parse_strokes(strokes_raw: str) -> list[tuple[int, int, int]]:
    """'x,y,r;x2,y2,r2' 形式のストローク文字列を検証付きでパースする。"""
    items = [s.strip() for s in strokes_raw.split(";") if s.strip()]
    if not items:
        raise InvalidInputError("ストロークが 1 件も指定されていません。")
    if len(items) > 200:
        raise InvalidInputError("1 回のリタッチで指定できるストローク数は最大 200 件です。")

    parsed: list[tuple[int, int, int]] = []
    for item in items:
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 3:
            raise InvalidInputError(f"ストローク形式は 'x,y,r' で指定してください: {item}")
        try:
            x, y, r = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError as exc:
            raise InvalidInputError(f"ストローク座標は整数で指定してください: {item}") from exc
        if r < 1 or r > 200:
            raise InvalidInputError(f"ブラシ半径は 1〜200 px の範囲で指定してください: {r}")
        parsed.append((x, y, r))
    return parsed


def run_generate_noface(
    store: ProjectStore,
    engine: str | None = None,
    expected_revision: int | None = None,
    provider: str = "local",
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float | None = None,
    transport: JsonTransportFn | None = None,
    multipart_transport: MultipartTransportFn | None = None,
    generator: NofaceGenerator | None = None,
    workflow_path: str | Path | None = None,
    comfy_image_node: str | None = None,
    comfy_prompt_node: str | None = None,
    comfy_seed_node: str | None = None,
    seed: int | None = None,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Step 3 のっぺらぼう生成・頭体分離・スコア計算・3 面比較診断 PNG 出力を NofaceGenerator 経由で実行する。"""
    effective_provider = engine or provider
    effective_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else (DEFAULT_COMFYUI_TIMEOUT_SEC if effective_provider == "comfyui" else DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC)
    )
    active_generator = generator or create_noface_generator(
        provider=effective_provider,
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        env_file=env_file,
        timeout_sec=effective_timeout,
        transport=transport,
        multipart_transport=multipart_transport,
        workflow_path=workflow_path,
        comfy_image_node=comfy_image_node,
        comfy_prompt_node=comfy_prompt_node,
        comfy_seed_node=comfy_seed_node,
        seed=seed,
        get_json_transport=get_json_transport,
        get_bytes_transport=get_bytes_transport,
        sleep_fn=sleep_fn,
    )

    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        step2 = data.get("step2_structure", {})
        if not step1.get("output") or not step2.get("faceRect"):
            raise InvalidInputError("Step 1 および Step 2 が完了していないため Step 3 を実行できません。")

        src_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))
        face_rect = step2["faceRect"]
        split_mode = step2.get("headSplitMode", "simple_split")
        neck_split_y = int(step2.get("neckSplitY", step2["neckPivot"]["y"]))

        gen_result = active_generator.generate(src_loaded.bgra, face_rect)
        noface_full = gen_result.full_noface_bgra
        edge_score, outer_diff = _compute_qa_scores(src_loaded.bgra, noface_full, face_rect)

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            full_rel = f"{rel_dir}/full_noface.png"
            full_sha = save_png_atomic(store.resolve_rel(full_rel), noface_full)

            layers: list[dict[str, Any]] = []
            head_rel: str | None = None
            body_rel: str | None = None

            if split_mode == "simple_split":
                head_img, body_img = _split_head_and_body(noface_full, neck_split_y)
                body_rel = f"{rel_dir}/body.png"
                head_rel = f"{rel_dir}/head_noface.png"
                body_sha = save_png_atomic(store.resolve_rel(body_rel), body_img)
                head_sha = save_png_atomic(store.resolve_rel(head_rel), head_img)
                layers = [
                    {"id": "body", "zIndex": 10, "parent": "root", "path": body_rel, "sha256": body_sha},
                    {"id": "head_noface", "zIndex": 20, "parent": "neckPivot", "path": head_rel, "sha256": head_sha},
                ]
            else:
                layers = [
                    {"id": "full_noface", "zIndex": 10, "parent": "root", "path": full_rel, "sha256": full_sha},
                ]

            diag_rel = f"{rel_dir}/step3_noface_diff.png"
            render_noface_diff(
                src_loaded.bgra,
                noface_full,
                face_rect,
                edge_score,
                outer_diff,
                store.resolve_rel(diag_rel),
            )

            step3_entry: dict[str, Any] = {
                "generation": gen_num,
                "dependsOn": {
                    "step1": step1.get("generation"),
                    "step2": step2.get("generation"),
                },
                "engine": gen_result.provider_id,
                "provider": gen_result.provider_id,
                "model": gen_result.model,
                "headSplitMode": split_mode,
                "fullNofacePath": full_rel,
                "headImage": head_rel,
                "bodyImage": body_rel,
                "layers": layers,
                "retouchStrokes": [],
                "edgeResidualScore": edge_score,
                "outerDiffRgbaScore": outer_diff,
                "diagnostic": diag_rel,
                "stale": False,
            }
            if isinstance(gen_result.metadata, dict) and gen_result.metadata.get("workflow"):
                step3_entry["workflow"] = gen_result.metadata["workflow"]
            data["step3_noface"] = step3_entry
            store.mark_downstream_stale(data, from_step=3)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "generate-noface",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step3": saved["step3_noface"],
        "scores": {"edgeResidual": edge_score, "outerDiffRgba": outer_diff},
        "diagnostic": str(store.resolve_rel(saved["step3_noface"]["diagnostic"])),
    }


def run_retouch_noface(
    store: ProjectStore,
    tool: str,
    strokes: list[tuple[int, int, int]],
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """既存ののっぺらぼう画像へ座標＋半径ストロークを適用し、新世代へ保存する。"""
    if tool not in ("brush", "eraser"):
        raise InvalidInputError(f"不正なツール指定です: {tool}（brush / eraser のみ許可）")

    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        step2 = data.get("step2_structure", {})
        step3 = data.get("step3_noface", {})
        if not step3.get("fullNofacePath") or not step1.get("output") or not step2.get("faceRect"):
            raise InvalidInputError("Step 3 が未生成のためリタッチできません。")

        src_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))
        prev_full = load_validated_rgba(store.resolve_rel(step3["fullNofacePath"]))
        face_rect = step2["faceRect"]
        h, w = prev_full.bgra.shape[:2]

        for cx, cy, _ in strokes:
            if not (0 <= cx < w and 0 <= cy < h):
                raise InvalidInputError(f"ストローク座標がキャンバス範囲外です: ({cx}, {cy})")

        updated_full = _apply_strokes(prev_full.bgra, tool, strokes, face_rect)
        edge_score, outer_diff = _compute_qa_scores(src_loaded.bgra, updated_full, face_rect)

        split_mode = step3.get("headSplitMode", "simple_split")
        neck_split_y = int(step2.get("neckSplitY", step2["neckPivot"]["y"]))

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            full_rel = f"{rel_dir}/full_noface.png"
            full_sha = save_png_atomic(store.resolve_rel(full_rel), updated_full)

            layers: list[dict[str, Any]] = []
            head_rel: str | None = None
            body_rel: str | None = None
            if split_mode == "simple_split":
                head_img, body_img = _split_head_and_body(updated_full, neck_split_y)
                body_rel = f"{rel_dir}/body.png"
                head_rel = f"{rel_dir}/head_noface.png"
                body_sha = save_png_atomic(store.resolve_rel(body_rel), body_img)
                head_sha = save_png_atomic(store.resolve_rel(head_rel), head_img)
                layers = [
                    {"id": "body", "zIndex": 10, "parent": "root", "path": body_rel, "sha256": body_sha},
                    {"id": "head_noface", "zIndex": 20, "parent": "neckPivot", "path": head_rel, "sha256": head_sha},
                ]
            else:
                layers = [
                    {"id": "full_noface", "zIndex": 10, "parent": "root", "path": full_rel, "sha256": full_sha},
                ]

            diag_rel = f"{rel_dir}/step3_noface_diff.png"
            render_noface_diff(
                src_loaded.bgra,
                updated_full,
                face_rect,
                edge_score,
                outer_diff,
                store.resolve_rel(diag_rel),
            )

            history = list(step3.get("retouchStrokes", []))
            history.append({"tool": tool, "strokes": [{"x": x, "y": y, "r": r} for x, y, r in strokes]})

            data["step3_noface"] = {
                **step3,
                "generation": gen_num,
                "fullNofacePath": full_rel,
                "headImage": head_rel,
                "bodyImage": body_rel,
                "layers": layers,
                "retouchStrokes": history,
                "edgeResidualScore": edge_score,
                "outerDiffRgbaScore": outer_diff,
                "diagnostic": diag_rel,
                "stale": False,
            }
            store.mark_downstream_stale(data, from_step=3)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "retouch-noface",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step3": saved["step3_noface"],
        "scores": {"edgeResidual": edge_score, "outerDiffRgba": outer_diff},
        "diagnostic": str(store.resolve_rel(saved["step3_noface"]["diagnostic"])),
    }
