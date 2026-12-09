"""Step 3 最小 2 層分離（head_noface + front_hair ＋ 眉レイヤー方針）の実行処理。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .constants import DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC, EYEBROW_MODES
from .diagnostics import render_layer_sandwich_preview
from .errors import InvalidInputError
from .http_client import GetBytesTransportFn, GetJsonTransportFn, JsonTransportFn, MultipartTransportFn
from .image_io import load_validated_rgba, save_png_atomic
from .layer_providers import (
    FrontHairSeparator,
    alpha_composite_bgra,
    clip_head_and_body,
    create_front_hair_separator,
)
from .noface_providers import generate_noface_local_array
from .project_store import ProjectStore


def _safe_part_filename(name: str, used: set[str]) -> str:
    """パーツ名を安全な PNG ファイル名へ変換する。"""
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_") or "part"
    candidate = f"{base}.png"
    idx = 2
    while candidate in used:
        candidate = f"{base}_{idx}.png"
        idx += 1
    used.add(candidate)
    return candidate


def _premultiply_bgra(bgra: np.ndarray) -> np.ndarray:
    """完全透明画素の隠れ RGB 差を無視するため、プリマルチプライ済み 4ch float32 配列を返す。"""
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    rgb_premult = bgra[:, :, :3].astype(np.float32) * alpha
    return np.concatenate([rgb_premult, bgra[:, :, 3:4].astype(np.float32)], axis=-1)


def _compute_layer_qa_scores(
    src_bgra: np.ndarray,
    head_noface_bgra: np.ndarray,
    front_hair_bgra: np.ndarray,
    body_bgra: np.ndarray,
    face_rect: dict[str, int],
) -> dict[str, float]:
    """前髪被覆率・外側 RGBA 差分率・ベース顔エッジ残存率を算出する。"""
    h, w = src_bgra.shape[:2]
    fx, fy, fw, fh = int(face_rect["x"]), int(face_rect["y"]), int(face_rect["width"]), int(face_rect["height"])

    # 1. 前髪被覆率: 顔上半分〜額領域に占める前髪アルファ割合
    cy1 = max(0, fy - int(round(fh * 0.25)))
    cy2 = min(h, fy + int(round(fh * 0.55)))
    cx1 = max(0, fx)
    cx2 = min(w, fx + fw)
    if cy2 > cy1 and cx2 > cx1:
        roi_hair = front_hair_bgra[cy1:cy2, cx1:cx2, 3] > 24
        roi_src_alpha = src_bgra[cy1:cy2, cx1:cx2, 3] > 24
        denom = max(1, int(np.sum(roi_src_alpha)))
        coverage = float(np.sum(roi_hair & roi_src_alpha)) / float(denom)
    else:
        coverage = 0.0

    # 2. ベース顔中央部のエッジ残存率
    ix1 = max(0, fx + int(round(fw * 0.16)))
    iy1 = max(0, fy + int(round(fh * 0.22)))
    ix2 = min(w, fx + int(round(fw * 0.84)))
    iy2 = min(h, fy + int(round(fh * 0.86)))
    if ix2 > ix1 and iy2 > iy1:
        roi_bgr = head_noface_bgra[iy1:iy2, ix1:ix2, :3]
        roi_alpha = head_noface_bgra[iy1:iy2, ix1:ix2, 3] > 16
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130) > 0
        edge_residual = float((edges & roi_alpha).sum()) / float(max(1, int(roi_alpha.sum())))
    else:
        edge_residual = 0.0

    # 3. 顔枠＋前髪対象外領域での合成後 RGBA 差分率（完全透明画素の hidden RGB を除外）
    merged = alpha_composite_bgra(body_bgra, head_noface_bgra)
    merged = alpha_composite_bgra(merged, front_hair_bgra)
    outer_mask = np.ones((h, w), dtype=bool)
    ox1 = max(0, fx - int(round(fw * 0.35)))
    oy1 = max(0, fy - int(round(fh * 0.45)))
    ox2 = min(w, fx + fw + int(round(fw * 0.35)))
    oy2 = min(h, fy + fh + 4)
    outer_mask[oy1:oy2, ox1:ox2] = False
    if np.any(outer_mask):
        src_pre = _premultiply_bgra(src_bgra)
        merged_pre = _premultiply_bgra(merged)
        diff = np.abs(src_pre - merged_pre)[outer_mask]
        outer_diff = float(diff.mean()) / 255.0
    else:
        outer_diff = 0.0

    return {
        "frontHairCoverage": round(coverage, 6),
        "headNofaceEdgeResidual": round(edge_residual, 6),
        "outerDiffRgba": round(outer_diff, 6),
    }


def run_separate_layers(
    store: ProjectStore,
    *,
    provider: str = "local",
    eyebrow_mode: str = "sandwich_translucent",
    eyebrow_opacity: float = 0.65,
    expected_revision: int | None = None,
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
    model: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
    multipart_transport: MultipartTransportFn | None = None,
    get_json_transport: GetJsonTransportFn | None = None,
    get_bytes_transport: GetBytesTransportFn | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    separator: FrontHairSeparator | None = None,
) -> dict[str, Any]:
    """Step 3 最小 2 層分離（head_noface z=20 / front_hair z=40）を実行し、サンドイッチ契約と診断 PNG を保存する。"""
    if eyebrow_mode not in EYEBROW_MODES:
        raise InvalidInputError(f"未対応の eyebrow-mode です: {eyebrow_mode}（候補: {', '.join(EYEBROW_MODES)}）")
    opacity = float(eyebrow_opacity)
    if not (0.0 <= opacity <= 1.0):
        raise InvalidInputError(f"eyebrow-opacity は 0.0〜1.0 の範囲で指定してください: {opacity}")

    effective_timeout = float(timeout_sec) if timeout_sec is not None else DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC
    active_separator = separator or create_front_hair_separator(
        provider=provider,
        model=model,
        api_key_env=api_key_env,
        env_file=env_file,
        front_hair_image=front_hair_image,
        hair_mask=hair_mask,
        head_noface_image=head_noface_image,
        psd_path=psd_path,
        workflow_path=workflow_path,
        base_url=base_url,
        comfy_image_node=comfy_image_node,
        comfy_seed_node=comfy_seed_node,
        seed=seed,
        timeout_sec=effective_timeout,
        seethrough_quant=seethrough_quant,
        seethrough_offload=seethrough_offload,
        transport=transport,
        multipart_transport=multipart_transport,
        get_json_transport=get_json_transport,
        get_bytes_transport=get_bytes_transport,
        sleep_fn=sleep_fn,
    )

    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        step2 = data.get("step2_structure", {})
        prev_step3 = data.get("step3_noface", {})
        if not step1.get("output") or not step2.get("faceRect"):
            raise InvalidInputError("Step 1 および Step 2 が完了していないため 2 層分離を実行できません。")

        src_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))
        face_rect = step2["faceRect"]
        neck_split_y = int(step2.get("neckSplitY", step2["neckPivot"]["y"]))

        if prev_step3.get("fullNofacePath"):
            noface_bgra = load_validated_rgba(store.resolve_rel(prev_step3["fullNofacePath"])).bgra
        else:
            noface_bgra = generate_noface_local_array(src_loaded.bgra, face_rect)

        sep_result = active_separator.separate(src_loaded.bgra, noface_bgra, face_rect, neck_split_y)
        head_img = sep_result.head_noface_bgra
        front_hair_img = sep_result.front_hair_bgra
        if sep_result.body_bgra is not None:
            body_img = sep_result.body_bgra
        else:
            _, body_img = clip_head_and_body(noface_bgra, neck_split_y)

        scores = _compute_layer_qa_scores(src_loaded.bgra, head_img, front_hair_img, body_img, face_rect)
        eyebrow_z = 35 if eyebrow_mode == "behind_front_hair" else 50

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            full_rel = f"{rel_dir}/full_noface.png"
            save_png_atomic(store.resolve_rel(full_rel), noface_bgra)

            body_rel = f"{rel_dir}/body.png"
            head_rel = f"{rel_dir}/head_noface.png"
            hair_rel = f"{rel_dir}/front_hair.png"
            body_sha = save_png_atomic(store.resolve_rel(body_rel), body_img)
            head_sha = save_png_atomic(store.resolve_rel(head_rel), head_img)
            hair_sha = save_png_atomic(store.resolve_rel(hair_rel), front_hair_img)

            parts_dir_rel: str | None = None
            saved_parts: list[dict[str, str]] = []
            if sep_result.extracted_parts:
                parts_dir_rel = f"{rel_dir}/seethrough_parts"
                used_names: set[str] = set()
                for part_name, part_bgra in sep_result.extracted_parts.items():
                    fname = _safe_part_filename(part_name, used_names)
                    part_rel = f"{parts_dir_rel}/{fname}"
                    part_sha = save_png_atomic(store.resolve_rel(part_rel), part_bgra)
                    saved_parts.append({"name": part_name, "file": fname, "path": part_rel, "sha256": part_sha})
                manifest_path = store.resolve_rel(f"{parts_dir_rel}/parts_manifest.json")
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(
                    json.dumps({"parts": saved_parts, "metadata": sep_result.metadata}, ensure_ascii=False, indent=4),
                    encoding="utf-8",
                )

            all_layers_dir_rel: str | None = None
            saved_all_layers: list[dict[str, Any]] = []
            if sep_result.all_layers:
                all_layers_dir_rel = f"{rel_dir}/seethrough_layers"
                used_layer_names: set[str] = set()
                for seq_idx, (z_idx, layer_name, role, layer_bgra) in enumerate(sep_result.all_layers):
                    raw_fname = _safe_part_filename(f"{seq_idx:02d}_{layer_name}", used_layer_names)
                    layer_rel = f"{all_layers_dir_rel}/{raw_fname}"
                    layer_sha = save_png_atomic(store.resolve_rel(layer_rel), layer_bgra)
                    saved_all_layers.append(
                        {
                            "zIndex": int(z_idx),
                            "name": layer_name,
                            "role": role,
                            "file": raw_fname,
                            "path": layer_rel,
                            "sha256": layer_sha,
                        }
                    )
                all_manifest_path = store.resolve_rel(f"{all_layers_dir_rel}/layers_manifest.json")
                all_manifest_path.parent.mkdir(parents=True, exist_ok=True)
                all_manifest_path.write_text(
                    json.dumps({"layers": saved_all_layers, "metadata": sep_result.metadata}, ensure_ascii=False, indent=4),
                    encoding="utf-8",
                )

            diag_rel = f"{rel_dir}/step3_layers_preview.png"
            render_layer_sandwich_preview(
                src_loaded.bgra,
                head_img,
                front_hair_img,
                face_rect,
                eyebrow_mode,
                opacity,
                scores,
                store.resolve_rel(diag_rel),
            )

            layers = [
                {"id": "body", "zIndex": 10, "parent": "root", "path": body_rel, "sha256": body_sha},
                {"id": "head_noface", "zIndex": 20, "parent": "neckPivot", "path": head_rel, "sha256": head_sha},
                {"id": "front_hair", "zIndex": 40, "parent": "neckPivot", "path": hair_rel, "sha256": hair_sha},
            ]
            eyebrow_config = {
                "mode": eyebrow_mode,
                "zIndex": eyebrow_z,
                "opacity": round(opacity, 3),
            }
            part_slots = {
                "eyes": 30,
                "mouth": 30,
                "eyebrows": eyebrow_z,
            }
            layer_separation = {
                "generation": gen_num,
                "provider": sep_result.provider_id,
                "model": sep_result.model,
                "diagnostic": diag_rel,
                "scores": scores,
                "extractedPartsDir": parts_dir_rel,
                "extractedPartsCount": len(saved_parts),
                "allLayersDir": all_layers_dir_rel,
                "allLayersCount": len(saved_all_layers),
                "metadata": sep_result.metadata,
            }

            updated_step3 = dict(prev_step3) if isinstance(prev_step3, dict) else {}
            updated_step3.update(
                {
                    "generation": gen_num,
                    "dependsOn": {
                        "step1": step1.get("generation"),
                        "step2": step2.get("generation"),
                    },
                    "engine": updated_step3.get("engine") or "local",
                    "provider": updated_step3.get("provider") or "local",
                    "headSplitMode": "front_hair_sandwich",
                    "layeringMode": "front_hair_sandwich",
                    "fullNofacePath": updated_step3.get("fullNofacePath") or full_rel,
                    "headImage": head_rel,
                    "bodyImage": body_rel,
                    "frontHairImage": hair_rel,
                    "layers": layers,
                    "eyebrowConfig": eyebrow_config,
                    "partSlots": part_slots,
                    "layerSeparation": layer_separation,
                    "diagnostic": diag_rel,
                    "stale": False,
                }
            )
            data["step3_noface"] = updated_step3
            store.mark_downstream_stale(data, from_step=3)
            saved = store.save_atomic(data)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "separate-layers",
        "projectId": saved["projectId"],
        "revision": saved["revision"],
        "generation": gen_num,
        "step3": saved["step3_noface"],
        "scores": scores,
        "diagnostic": str(store.resolve_rel(diag_rel)),
    }
