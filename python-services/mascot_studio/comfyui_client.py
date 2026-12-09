"""ComfyUI HTTP クライアントと API ワークフロー差し替えモジュール。"""

from __future__ import annotations

import copy
import json
import random
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .constants import (
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_COMFYUI_POLL_INTERVAL_SEC,
    DEFAULT_COMFYUI_QWEN21_CLIP,
    DEFAULT_COMFYUI_QWEN21_LORA,
    DEFAULT_COMFYUI_QWEN21_UNET,
    DEFAULT_COMFYUI_QWEN21_VAE,
    DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC,
    DEFAULT_COMFYUI_TIMEOUT_SEC,
    DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC,
    DEFAULT_SEETHROUGH_DEPTH_MODEL,
    DEFAULT_SEETHROUGH_LAYERDIFF_MODEL,
)
from .errors import CloudApiError, InvalidInputError
from .http_client import (
    GetBytesTransportFn,
    GetJsonTransportFn,
    JsonTransportFn,
    MultipartTransportFn,
    get_bytes_with_logging,
    get_json_with_logging,
    post_json_with_logging,
    post_multipart_with_logging,
)
from .psd_reader import PsdLayer


def build_default_qwen21_noface_workflow(
    uploaded_image: str,
    prompt_text: str,
    seed: int,
    unet_name: str = DEFAULT_COMFYUI_QWEN21_UNET,
    clip_name: str = DEFAULT_COMFYUI_QWEN21_CLIP,
    vae_name: str = DEFAULT_COMFYUI_QWEN21_VAE,
    lora_name: str | None = DEFAULT_COMFYUI_QWEN21_LORA,
) -> dict[str, Any]:
    """Qwen Image 2.1 を用いたのっぺらぼう生成用 API ワークフローを構築する。"""
    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": unet_name,
                "weight_dtype": "default",
            },
            "_meta": {"title": "Load Diffusion Model"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": clip_name,
                "type": "qwen_image",
                "device": "default",
            },
            "_meta": {"title": "Load CLIP"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": vae_name,
            },
            "_meta": {"title": "Load VAE"},
        },
        "10": {
            "class_type": "LoadImage",
            "inputs": {
                "image": uploaded_image,
            },
            "_meta": {"title": "Load Image"},
        },
        "20": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "prompt": prompt_text,
                "negative_prompt": "",
                "resolution": 1024,
                "images.image_1": ["10", 0],
            },
            "_meta": {"title": "TextEncodeQwenImage21"},
        },
    }

    model_ref: list[Any] = ["1", 0]
    steps = 25
    if lora_name:
        graph["4"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": model_ref,
                "lora_name": lora_name,
                "strength_model": 1.0,
            },
            "_meta": {"title": "LoraLoaderModelOnly"},
        }
        model_ref = ["4", 0]
        steps = 8

    graph["5"] = {
        "class_type": "QwenImage21Cache",
        "inputs": {
            "model": model_ref,
            "device": "auto",
            "dtype": "default",
        },
        "_meta": {"title": "QwenImage21Cache"},
    }
    graph["30"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": int(seed),
            "steps": steps,
            "cfg": 1,
            "sampler_name": "deis_2m",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["5", 0],
            "positive": ["20", 0],
            "negative": ["20", 1],
            "latent_image": ["20", 2],
        },
        "_meta": {"title": "KSampler"},
    }
    graph["40"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["30", 0],
            "vae": ["3", 0],
        },
        "_meta": {"title": "VAE Decode"},
    }
    graph["50"] = {
        "class_type": "SaveImage",
        "inputs": {
            "filename_prefix": "mascot_studio_noface",
            "images": ["40", 0],
        },
        "_meta": {"title": "Save Image"},
    }
    return graph


def build_default_seethrough_workflow(
    uploaded_image: str,
    seed: int,
    layerdiff_model: str = DEFAULT_SEETHROUGH_LAYERDIFF_MODEL,
    depth_model: str = DEFAULT_SEETHROUGH_DEPTH_MODEL,
    resolution: int | None = None,
    steps: int | None = None,
    auto_download: bool = True,
    quant_mode: str = "none",
    group_offload: bool = True,
) -> dict[str, Any]:
    """SeeThrough_SavePSD を含む立ち絵レイヤー分解用 API ワークフローを構築する。"""
    resolved_seed = int(seed)
    layerdiff_nf4 = quant_mode == "nf4"
    # NF4 は LayerDiff のみ。Windows で完走した構成を既定にする。
    # LayerDiff は CLIP の埋め込みをキャッシュし、Marigold は BF16 で実行する。
    resolved_resolution = resolution if resolution is not None else (768 if layerdiff_nf4 else 1024)
    resolved_steps = steps if steps is not None else (24 if layerdiff_nf4 else 30)
    return {
        "10": {
            "class_type": "LoadImage",
            "inputs": {
                "image": uploaded_image,
            },
            "_meta": {"title": "Load Image"},
        },
        "20": {
            "class_type": "SeeThrough_LoadLayerDiffModel",
            "inputs": {
                "model": layerdiff_model,
                "vae_ckpt": "",
                "unet_ckpt": "",
                "quant_mode": quant_mode,
                "cache_tag_embeds": True,
                "group_offload": bool(group_offload) and not layerdiff_nf4,
                "auto_download": bool(auto_download),
            },
            "_meta": {"title": "SeeThrough Load LayerDiff Model"},
        },
        "21": {
            "class_type": "SeeThrough_LoadDepthModel",
            "inputs": {
                "model": depth_model,
                "quant_mode": "none",
                "cache_tag_embeds": not layerdiff_nf4,
                "group_offload": bool(group_offload),
                "auto_download": bool(auto_download),
            },
            "_meta": {"title": "SeeThrough Load Depth Model"},
        },
        "30": {
            "class_type": "SeeThrough_GenerateLayers",
            "inputs": {
                "image": ["10", 0],
                "layerdiff_model": ["20", 0],
                "seed": resolved_seed,
                "resolution": int(resolved_resolution),
                "num_inference_steps": int(resolved_steps),
            },
            "_meta": {"title": "SeeThrough Generate Layers"},
        },
        "31": {
            "class_type": "SeeThrough_GenerateDepth",
            "inputs": {
                "layers": ["30", 0],
                "depth_model": ["21", 0],
                "seed": resolved_seed,
                "resolution_depth": -1,
            },
            "_meta": {"title": "SeeThrough Generate Depth"},
        },
        "40": {
            "class_type": "SeeThrough_PostProcess",
            "inputs": {
                "layers_depth": ["31", 0],
                "tblr_split": True,
                "use_lama": True,
            },
            "_meta": {"title": "SeeThrough PostProcess"},
        },
        "50": {
            "class_type": "SeeThrough_SavePSD",
            "inputs": {
                "parts": ["40", 0],
                "filename_prefix": "mascot_studio_seethrough",
            },
            "_meta": {"title": "SeeThrough Save PSD"},
        },
    }


def _resolve_node(graph: dict[str, Any], node_id: str, role: str) -> dict[str, Any]:
    """指定されたノード ID（':' 区切り対応）をワークフロー辞書から解決する。"""
    node = graph.get(node_id)
    if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
        raise InvalidInputError(f"ComfyUI ワークフロー内に指定された {role} ノードが見つかりません: {node_id}")
    return node


def _find_prompt_target_node(graph: dict[str, Any], prompt_node_id: str | None) -> tuple[str, str]:
    """プロンプト差し替え先のノード ID と入力キー名 ('prompt' または 'text') を決定する。"""
    if prompt_node_id:
        node = _resolve_node(graph, prompt_node_id, "プロンプト")
        inputs = node["inputs"]
        if "prompt" in inputs:
            return prompt_node_id, "prompt"
        if "text" in inputs:
            return prompt_node_id, "text"
        raise InvalidInputError(f"指定されたノード {prompt_node_id} に prompt / text 入力がありません。")

    # 1. TextEncodeQwenImage21 を最優先
    for nid, node in graph.items():
        if isinstance(node, dict) and node.get("class_type") == "TextEncodeQwenImage21":
            return str(nid), "prompt"

    # 2. TextEncodeQwenImageEditPlus / TextEncodeQwenImageEdit（Positive または非空優先）
    qwen_edit_nodes = [
        (str(nid), node)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") in ("TextEncodeQwenImageEditPlus", "TextEncodeQwenImageEdit")
    ]
    if qwen_edit_nodes:
        for nid, node in qwen_edit_nodes:
            title = str(node.get("_meta", {}).get("title", "")).lower()
            if "positive" in title:
                return nid, "prompt"
        for nid, node in qwen_edit_nodes:
            if str(node.get("inputs", {}).get("prompt", "")).strip():
                return nid, "prompt"
        return qwen_edit_nodes[0][0], "prompt"

    # 3. CLIPTextEncode（Positive 優先）
    clip_nodes = [
        (str(nid), node)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "CLIPTextEncode"
    ]
    if clip_nodes:
        for nid, node in clip_nodes:
            title = str(node.get("_meta", {}).get("title", "")).lower()
            if "positive" in title and "negative" not in title:
                return nid, "text"
        return clip_nodes[0][0], "text"

    raise InvalidInputError(
        "ワークフローからプロンプト入力ノードを特定できませんでした。--comfy-prompt-node を指定してください。"
    )


def load_and_patch_comfy_workflow(
    workflow_path: str | Path,
    uploaded_image: str,
    prompt_text: str | None = None,
    seed: int | None = None,
    image_node_id: str | None = None,
    prompt_node_id: str | None = None,
    seed_node_id: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """ComfyUI API ワークフロー JSON を読み込み、画像・プロンプト・シードを差し替えて返す。"""
    path = Path(workflow_path)
    if not path.is_file():
        raise InvalidInputError(f"ComfyUI ワークフロー JSON が見つかりません: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"ComfyUI ワークフロー JSON の読み込みに失敗しました: {path}") from exc

    if not isinstance(raw, dict):
        raise InvalidInputError("ComfyUI ワークフロー JSON のルートはオブジェクトである必要があります。")

    if isinstance(raw.get("nodes"), list):
        raise InvalidInputError(
            "UI 形式のワークフロー JSON は直接実行できません。"
            "ComfyUI の API 形式（Save (API Format)）で出力した JSON を指定してください。"
        )

    graph = copy.deepcopy(raw)

    # 1. 画像入力ノード (LoadImage) 差し替え
    target_image_id: str | None = None
    if image_node_id:
        img_node = _resolve_node(graph, image_node_id, "画像入力")
        img_node["inputs"]["image"] = uploaded_image
        target_image_id = image_node_id
    else:
        for nid, node in graph.items():
            if isinstance(node, dict) and node.get("class_type") == "LoadImage" and isinstance(node.get("inputs"), dict):
                node["inputs"]["image"] = uploaded_image
                target_image_id = str(nid)
                break
        if target_image_id is None:
            raise InvalidInputError(
                "ワークフロー内に LoadImage ノードが見つかりません。--comfy-image-node を指定してください。"
            )

    # 2. プロンプトノード差し替え（prompt_text が None の場合は差し替えない）
    if prompt_text is not None:
        p_nid, p_key = _find_prompt_target_node(graph, prompt_node_id)
        _resolve_node(graph, p_nid, "プロンプト")["inputs"][p_key] = prompt_text

    # 3. シード差し替え（KSampler / KSamplerAdvanced / RandomNoise / SeeThrough_Generate*）
    resolved_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
    if seed_node_id:
        s_node = _resolve_node(graph, seed_node_id, "シード")
        s_inputs = s_node["inputs"]
        if "seed" in s_inputs:
            s_inputs["seed"] = resolved_seed
        elif "noise_seed" in s_inputs:
            s_inputs["noise_seed"] = resolved_seed
        else:
            raise InvalidInputError(f"指定されたシードノード {seed_node_id} に seed / noise_seed 入力がありません。")
    else:
        for _, node in graph.items():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            ctype = node.get("class_type")
            if ctype in (
                "KSampler",
                "KSamplerAdvanced",
                "RandomNoise",
                "SeeThrough_GenerateLayers",
                "SeeThrough_GenerateDepth",
            ):
                inputs = node["inputs"]
                if "seed" in inputs:
                    inputs["seed"] = resolved_seed
                elif "noise_seed" in inputs:
                    inputs["noise_seed"] = resolved_seed

    # 4. 出力ノード候補一覧（SaveImage / SeeThrough_SavePSD 優先、次に PreviewImage）
    save_nodes = [
        str(nid)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") in ("SaveImage", "SeeThrough_SavePSD")
    ]
    preview_nodes = [
        str(nid)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "PreviewImage"
    ]
    output_node_ids = save_nodes + preview_nodes
    return graph, output_node_ids


_COMFY_RESOLUTION_ASPECT_MAP: dict[str, str] = {
    "9:16": "9:16 (Portrait Widescreen)",
    "16:9": "16:9 (Widescreen)",
    "1:1": "1:1 (Square)",
    "3:4": "3:4 (Portrait Standard)",
    "4:3": "4:3 (Standard)",
    "2:3": "2:3 (Portrait Photo)",
    "3:2": "3:2 (Photo)",
    "21:9": "21:9 (Ultrawide)",
}

_COMFY_VIDEO_EXTENSIONS = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v")


def _is_node_referenced(graph: dict[str, Any], target_node_id: str) -> bool:
    """グラフ内の他ノード入力から指定ノード ID が参照されているかを判定する。"""
    for nid, node in graph.items():
        if str(nid) == target_node_id or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for val in inputs.values():
            if isinstance(val, list) and len(val) >= 1 and str(val[0]) == target_node_id:
                return True
    return False


def _patch_string_node_or_input(
    graph: dict[str, Any],
    node: dict[str, Any],
    input_key: str,
    text: str,
) -> bool:
    """指定入力が直接文字列なら上書きし、ノード参照なら接続先 Primitive 文字列ノードを上書きする。"""
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or input_key not in inputs:
        return False
    val = inputs[input_key]
    if isinstance(val, list) and len(val) >= 1:
        ref_node = graph.get(str(val[0]))
        if isinstance(ref_node, dict) and isinstance(ref_node.get("inputs"), dict):
            ref_inputs = ref_node["inputs"]
            for candidate_key in ("value", "prompt", "text"):
                if candidate_key in ref_inputs:
                    ref_inputs[candidate_key] = text
                    return True
    inputs[input_key] = text
    return True


def _patch_duration_node(
    graph: dict[str, Any],
    video_node: dict[str, Any] | None,
    duration_sec: float,
) -> bool:
    """MiniMax H3 ワークフローの秒数ノード（Float (Duration) 等）を上書きする。"""
    # 1. video_node.inputs.length -> ComfyMathExpression.values.a -> PrimitiveFloat.value のリンクを辿る
    if isinstance(video_node, dict) and isinstance(video_node.get("inputs"), dict):
        length_val = video_node["inputs"].get("length")
        visited: set[str] = set()
        queue: list[str] = []
        if isinstance(length_val, list) and len(length_val) >= 1:
            queue.append(str(length_val[0]))
        while queue:
            cur_id = queue.pop(0)
            if cur_id in visited:
                continue
            visited.add(cur_id)
            cur_node = graph.get(cur_id)
            if not isinstance(cur_node, dict) or not isinstance(cur_node.get("inputs"), dict):
                continue
            ctype = str(cur_node.get("class_type", ""))
            cur_inputs = cur_node["inputs"]
            if ctype in ("PrimitiveFloat", "PrimitiveInt") and "value" in cur_inputs:
                cur_inputs["value"] = float(duration_sec) if ctype == "PrimitiveFloat" else int(round(duration_sec))
                return True
            for v in cur_inputs.values():
                if isinstance(v, list) and len(v) >= 1:
                    queue.append(str(v[0]))

    # 2. フォールバック: タイトルに duration を含む PrimitiveFloat / PrimitiveInt ノード
    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        ctype = str(node.get("class_type", ""))
        title = str(node.get("_meta", {}).get("title", "")).lower()
        if ctype in ("PrimitiveFloat", "PrimitiveInt") and "duration" in title and "value" in node["inputs"]:
            node["inputs"]["value"] = float(duration_sec) if ctype == "PrimitiveFloat" else int(round(duration_sec))
            return True
    return False


def load_and_patch_comfy_video_workflow(
    workflow_path: str | Path,
    uploaded_images: list[str],
    prompt_text: str | None = None,
    *,
    seed: int | None = None,
    aspect_ratio: str | None = None,
    megapixels: float | None = None,
    duration_sec: float | None = None,
    image_node_id: str | None = None,
    prompt_node_id: str | None = None,
    seed_node_id: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """ComfyUI 動画生成 API ワークフロー（MiniMax H3 R2V 等）を読み込み、参照画像・プロンプト・解像度・秒数・シードを差し替える。"""
    if not uploaded_images:
        raise InvalidInputError("ComfyUI 動画ワークフローへ渡す参照画像が指定されていません。")

    path = Path(workflow_path)
    if not path.is_file():
        raise InvalidInputError(f"ComfyUI ワークフロー JSON が見つかりません: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"ComfyUI ワークフロー JSON の読み込みに失敗しました: {path}") from exc

    if not isinstance(raw, dict):
        raise InvalidInputError("ComfyUI ワークフロー JSON のルートはオブジェクトである必要があります。")

    if isinstance(raw.get("nodes"), list):
        raise InvalidInputError(
            "UI 形式のワークフロー JSON は直接実行できません。"
            "ComfyUI の API 形式（Save (API Format)）で出力した JSON を指定してください。"
        )

    graph = copy.deepcopy(raw)

    # MiniMaxH3ReferenceToVideo / MiniMaxH3ImageToVideo ノードを探索
    r2v_node: dict[str, Any] | None = None
    i2v_node: dict[str, Any] | None = None
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        if ctype == "MiniMaxH3ReferenceToVideo" and r2v_node is None:
            r2v_node = node
        elif ctype == "MiniMaxH3ImageToVideo" and i2v_node is None:
            i2v_node = node
    video_cond_node = r2v_node or i2v_node

    def _allocate_node_id(base: int = 9900) -> str:
        cand = base
        while str(cand) in graph:
            cand += 1
        return str(cand)

    # 1. 参照画像・始点/終点フレームノードの差し替え
    if image_node_id:
        img_node = _resolve_node(graph, image_node_id, "画像入力")
        img_node["inputs"]["image"] = uploaded_images[0]
    elif i2v_node is not None and isinstance(i2v_node.get("inputs"), dict):
        i2v_inputs = i2v_node["inputs"]
        first_ref = i2v_inputs.get("first_frame")
        first_nid = str(first_ref[0]) if isinstance(first_ref, list) and len(first_ref) >= 1 else None
        if first_nid and isinstance(graph.get(first_nid), dict) and isinstance(graph[first_nid].get("inputs"), dict):
            graph[first_nid]["inputs"]["image"] = uploaded_images[0]
        else:
            new_first_id = _allocate_node_id(9901)
            graph[new_first_id] = {
                "inputs": {"image": uploaded_images[0]},
                "class_type": "LoadImage",
                "_meta": {"title": "Load First Frame"},
            }
            i2v_inputs["first_frame"] = [new_first_id, 0]

        last_ref = i2v_inputs.get("last_frame")
        last_nid = str(last_ref[0]) if isinstance(last_ref, list) and len(last_ref) >= 1 else None
        if len(uploaded_images) >= 2:
            if last_nid and isinstance(graph.get(last_nid), dict) and isinstance(graph[last_nid].get("inputs"), dict):
                graph[last_nid]["inputs"]["image"] = uploaded_images[1]
            else:
                new_last_id = _allocate_node_id(9902)
                graph[new_last_id] = {
                    "inputs": {"image": uploaded_images[1]},
                    "class_type": "LoadImage",
                    "_meta": {"title": "Load Last Frame"},
                }
                i2v_inputs["last_frame"] = [new_last_id, 0]
        elif "last_frame" in i2v_inputs:
            del i2v_inputs["last_frame"]
    elif r2v_node is not None and isinstance(r2v_node.get("inputs"), dict):
        r2v_inputs = r2v_node["inputs"]
        ref_keys = sorted(
            (k for k in r2v_inputs.keys() if k.startswith("ref_images.ref_image_")),
            key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 999,
        )
        if not ref_keys:
            raise InvalidInputError("MiniMaxH3ReferenceToVideo ノードに ref_images 入力が見つかりません。")

        orphan_candidates: list[str] = []
        for idx, ref_key in enumerate(ref_keys):
            ref_val = r2v_inputs.get(ref_key)
            ref_nid = str(ref_val[0]) if isinstance(ref_val, list) and len(ref_val) >= 1 else None
            if idx < len(uploaded_images):
                if ref_nid and isinstance(graph.get(ref_nid), dict) and isinstance(graph[ref_nid].get("inputs"), dict):
                    graph[ref_nid]["inputs"]["image"] = uploaded_images[idx]
            else:
                del r2v_inputs[ref_key]
                if ref_nid:
                    orphan_candidates.append(ref_nid)

        for orphan_id in orphan_candidates:
            orphan_node = graph.get(orphan_id)
            if (
                isinstance(orphan_node, dict)
                and orphan_node.get("class_type") == "LoadImage"
                and not _is_node_referenced(graph, orphan_id)
            ):
                del graph[orphan_id]
    else:
        patched_img = False
        for node in graph.values():
            if isinstance(node, dict) and node.get("class_type") == "LoadImage" and isinstance(node.get("inputs"), dict):
                node["inputs"]["image"] = uploaded_images[0]
                patched_img = True
                break
        if not patched_img:
            raise InvalidInputError("ワークフロー内に LoadImage ノードが見つかりません。")

    # 2. プロンプト差し替え
    if prompt_text is not None:
        if prompt_node_id:
            p_node = _resolve_node(graph, prompt_node_id, "プロンプト")
            p_inputs = p_node["inputs"]
            for key in ("value", "prompt", "text"):
                if key in p_inputs:
                    p_inputs[key] = prompt_text
                    break
            else:
                raise InvalidInputError(f"指定されたノード {prompt_node_id} に value / prompt / text 入力がありません。")
        elif video_cond_node is not None and _patch_string_node_or_input(graph, video_cond_node, "prompt", prompt_text):
            pass
        else:
            p_nid, p_key = _find_prompt_target_node(graph, None)
            _resolve_node(graph, p_nid, "プロンプト")["inputs"][p_key] = prompt_text

    # 3. 解像度・アスペクト比差し替え（ResolutionSelector）
    if aspect_ratio or megapixels is not None:
        mapped_ratio = _COMFY_RESOLUTION_ASPECT_MAP.get(aspect_ratio or "", aspect_ratio) if aspect_ratio else None
        for node in graph.values():
            if not isinstance(node, dict) or node.get("class_type") != "ResolutionSelector":
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, dict):
                continue
            if mapped_ratio and "aspect_ratio" in inputs:
                inputs["aspect_ratio"] = mapped_ratio
            if megapixels is not None and "megapixels" in inputs:
                inputs["megapixels"] = float(megapixels)

    # 4. 秒数差し替え
    if duration_sec is not None:
        _patch_duration_node(graph, video_cond_node, float(duration_sec))

    # 5. シード差し替え
    resolved_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
    if seed_node_id:
        s_node = _resolve_node(graph, seed_node_id, "シード")
        s_inputs = s_node["inputs"]
        if "seed" in s_inputs:
            s_inputs["seed"] = resolved_seed
        elif "noise_seed" in s_inputs:
            s_inputs["noise_seed"] = resolved_seed
        else:
            raise InvalidInputError(f"指定されたシードノード {seed_node_id} に seed / noise_seed 入力がありません。")
    else:
        for node in graph.values():
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                continue
            if node.get("class_type") in ("KSampler", "KSamplerAdvanced", "RandomNoise"):
                inputs = node["inputs"]
                if "seed" in inputs:
                    inputs["seed"] = resolved_seed
                elif "noise_seed" in inputs:
                    inputs["noise_seed"] = resolved_seed

    # 6. 動画出力ノード候補一覧（SaveVideo / VHS_VideoCombine 優先）と未接続孤立ノードの除去
    video_output_nodes = [
        str(nid)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") in ("SaveVideo", "VHS_VideoCombine")
    ]
    if video_output_nodes:
        reachable: set[str] = set()
        queue = list(video_output_nodes)
        while queue:
            cur = queue.pop(0)
            if cur in reachable:
                continue
            node = graph.get(cur)
            if not isinstance(node, dict):
                continue
            reachable.add(cur)
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                for val in inputs.values():
                    if isinstance(val, list) and len(val) >= 1:
                        src_id = str(val[0])
                        if src_id in graph and src_id not in reachable:
                            queue.append(src_id)
        for nid in list(graph.keys()):
            if str(nid) not in reachable:
                del graph[nid]

    return graph, video_output_nodes


def _extract_video_ref_from_history(
    history_entry: dict[str, Any],
    preferred_output_ids: list[str],
) -> dict[str, Any] | None:
    """履歴エントリの outputs から生成動画メタ情報（{filename, subfolder, type}）を抽出する。"""
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return None

    def _find_in_node_output(node_out: Any, require_video_ext: bool) -> dict[str, Any] | None:
        if not isinstance(node_out, dict):
            return None
        for key in ("videos", "gifs", "images"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("filename", "")).strip()
                if not fname:
                    continue
                if not require_video_ext or fname.lower().endswith(_COMFY_VIDEO_EXTENSIONS):
                    return item
        return None

    for nid in preferred_output_ids:
        found = _find_in_node_output(outputs.get(nid), require_video_ext=False)
        if found is not None:
            return found

    for node_out in outputs.values():
        found = _find_in_node_output(node_out, require_video_ext=True)
        if found is not None:
            return found
    return None


def _extract_image_ref_from_history(
    history_entry: dict[str, Any],
    preferred_output_ids: list[str],
) -> dict[str, Any] | None:
    """履歴エントリの outputs から生成画像メタ情報を抽出する。"""
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return None

    for nid in preferred_output_ids:
        node_out = outputs.get(nid)
        if isinstance(node_out, dict):
            images = node_out.get("images")
            if isinstance(images, list) and images and isinstance(images[0], dict):
                return images[0]

    for node_out in outputs.values():
        if isinstance(node_out, dict):
            images = node_out.get("images")
            if isinstance(images, list) and images and isinstance(images[0], dict):
                return images[0]
    return None


def _collect_psd_candidates(obj: Any, found: list[dict[str, Any] | str]) -> None:
    """outputs 内の辞書・リスト・文字列から PSD 参照候補を再帰収集する。"""
    if isinstance(obj, dict):
        fname = obj.get("filename")
        if isinstance(fname, str) and fname.lower().endswith(".psd"):
            found.append(obj)
            return
        for key in ("psd", "psd_path", "file", "path", "info_file"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                found.append(val.strip())
        for val in obj.values():
            if isinstance(val, (dict, list, str)):
                _collect_psd_candidates(val, found)
    elif isinstance(obj, list):
        for item in obj:
            _collect_psd_candidates(item, found)
    elif isinstance(obj, str):
        stripped = obj.strip()
        if not stripped:
            return
        if stripped.lower().endswith(".psd"):
            found.append(stripped)
        elif stripped.lower().endswith(".json"):
            json_path = Path(stripped)
            if json_path.is_file():
                try:
                    parsed = json.loads(json_path.read_text(encoding="utf-8"))
                    _collect_psd_candidates(parsed, found)
                except (OSError, json.JSONDecodeError):
                    pass
        elif stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                _collect_psd_candidates(parsed, found)
            except json.JSONDecodeError:
                pass


def _extract_psd_ref_from_history(
    history_entry: dict[str, Any],
    preferred_output_ids: list[str],
) -> dict[str, Any] | str | None:
    """履歴エントリから PSD 参照（{filename, subfolder, type} またはファイルパス）を抽出する。"""
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        return None

    candidates: list[dict[str, Any] | str] = []
    for nid in preferred_output_ids:
        if nid in outputs:
            _collect_psd_candidates(outputs[nid], candidates)
    for nid, node_out in outputs.items():
        if nid not in preferred_output_ids:
            _collect_psd_candidates(node_out, candidates)

    psd_items: list[dict[str, Any] | str] = []
    for item in candidates:
        name = str(item.get("filename", "")) if isinstance(item, dict) else str(item)
        if name.lower().endswith(".psd"):
            psd_items.append(item)

    if not psd_items:
        return None

    # depth 用の PSD よりも通常レイヤー PSD を最優先する
    for item in psd_items:
        name = str(item.get("filename", "")) if isinstance(item, dict) else str(item)
        if "depth" not in Path(name).name.lower():
            return item
    return psd_items[0]


def _decode_png_bytes_bgra(png_bytes: bytes) -> np.ndarray:
    """PNG バイト列を BGRA ndarray へデコードする。"""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise CloudApiError("comfyui", "SeeThrough レイヤー PNG をデコードできませんでした。")
    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGRA)
    if decoded.shape[2] == 3:
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2BGRA)
    return decoded


def load_seethrough_layers_json(json_path: str | Path) -> tuple[int, int, list[PsdLayer]]:
    """SeeThrough_SavePSD が出力した *_layers.json と同ディレクトリの PNG 群を読み込む。"""
    target = Path(json_path)
    if not target.is_file():
        raise InvalidInputError(f"SeeThrough layers.json が見つかりません: {target}")
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"SeeThrough layers.json の解析に失敗しました: {target}") from exc

    canvas_w = int(manifest.get("width", 1024))
    canvas_h = int(manifest.get("height", 1024))
    raw_layers = manifest.get("layers")
    if not isinstance(raw_layers, list):
        raise InvalidInputError("SeeThrough layers.json に layers 配列が含まれていません。")

    base_dir = target.parent
    layers: list[PsdLayer] = []
    for entry in raw_layers:
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("filename", "")).strip()
        if not fname:
            continue
        img_path = base_dir / fname
        if not img_path.is_file():
            continue
        bgra = _decode_png_bytes_bgra(img_path.read_bytes())
        layers.append(
            PsdLayer(
                name=str(entry.get("name", fname)),
                left=int(entry.get("left", 0)),
                top=int(entry.get("top", 0)),
                right=int(entry.get("right", bgra.shape[1])),
                bottom=int(entry.get("bottom", bgra.shape[0])),
                opacity=255,
                visible=True,
                bgra=bgra,
            )
        )
    return canvas_w, canvas_h, layers


def build_birefnet_rmbg_batch_workflow(
    uploaded_images: list[str], *, model: str = "BiRefNet_toonout",
) -> tuple[dict[str, Any], str]:
    """入力順の画像バッチを BiRefNet で透過して PNG 出力する。"""
    if not uploaded_images:
        raise InvalidInputError("背景除去する画像がありません。")
    graph = {
        str(index): {"class_type": "LoadImage", "inputs": {"image": image}}
        for index, image in enumerate(uploaded_images, start=1)
    }
    previous = "1"
    for index in range(2, len(uploaded_images) + 1):
        batch_id = str(len(graph) + 1)
        graph[batch_id] = {"class_type": "ImageBatch", "inputs": {"image1": [previous, 0], "image2": [str(index), 0]}}
        previous = batch_id
    remover_id = str(len(graph) + 1)
    graph[remover_id] = {
        "class_type": "BiRefNetRMBG",
        "inputs": {"model": model, "mask_blur": 0, "mask_offset": 0, "invert_output": False,
                   "refine_foreground": False, "background": "Alpha", "background_color": "#222222",
                   "image": [previous, 0]},
    }
    output_id = str(len(graph) + 1)
    graph[output_id] = {"class_type": "SaveImage", "inputs": {"images": [remover_id, 0], "filename_prefix": "mascot_studio_rmbg"}}
    return graph, output_id


class ComfyUiClient:
    """ComfyUI の HTTP API（upload / prompt / history / view）を実行するクライアント。"""

    def __init__(
        self,
        base_url: str = DEFAULT_COMFYUI_BASE_URL,
        timeout_sec: float = DEFAULT_COMFYUI_TIMEOUT_SEC,
        poll_interval_sec: float = DEFAULT_COMFYUI_POLL_INTERVAL_SEC,
        json_transport: JsonTransportFn | None = None,
        multipart_transport: MultipartTransportFn | None = None,
        get_json_transport: GetJsonTransportFn | None = None,
        get_bytes_transport: GetBytesTransportFn | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.poll_interval_sec = float(poll_interval_sec)
        self.json_transport = json_transport
        self.multipart_transport = multipart_transport
        self.get_json_transport = get_json_transport
        self.get_bytes_transport = get_bytes_transport
        self.sleep_fn = sleep_fn or time.sleep

    def _node_info(self, node_name: str, timeout_sec: float) -> dict[str, Any]:
        try:
            return get_json_with_logging(
                provider="comfyui", label="ComfyUI", model=node_name,
                url=f"{self.base_url}/object_info/{urllib.parse.quote(node_name, safe='')}",
                headers={}, api_key="", timeout_sec=timeout_sec, transport=self.get_json_transport, quiet=True,
            )
        except CloudApiError:
            return {}

    def has_node(self, node_name: str, *, timeout_sec: float = 3.0) -> bool:
        return node_name in self._node_info(node_name, timeout_sec)

    def has_birefnet_rmbg_model(self, model_name: str = "BiRefNet_toonout", *, timeout_sec: float = 3.0) -> bool:
        info = self._node_info("BiRefNetRMBG", timeout_sec)
        try:
            choices = info["BiRefNetRMBG"]["input"]["required"]["model"][0]
            return isinstance(choices, list) and model_name in choices
        except (KeyError, IndexError, TypeError):
            return False

    def run_rmbg_batch_workflow(
        self,
        png_bytes_list: list[bytes],
        *,
        model: str = "BiRefNet_toonout",
        chunk_size: int = 4,
        timeout_sec: float | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[bytes]:
        """順序を維持しながら VRAM に収まるチャンクで背景を除去する。"""
        total = len(png_bytes_list)
        size = max(1, int(chunk_size))
        if min(size, total) > 1 and not self.has_node("ImageBatch"):
            size = 1
        result = []
        for start in range(0, total, size):
            names = [self._upload_workflow_image(data, model) for data in png_bytes_list[start:start + size]]
            graph, output_id = build_birefnet_rmbg_batch_workflow(names, model=model)

            def extract_images(entry: dict[str, Any]) -> list[dict[str, Any]] | None:
                output = entry.get("outputs", {}).get(output_id)
                return output.get("images") if isinstance(output, dict) else None

            images, _ = self._run_graph(graph, model, extract_images, timeout_sec=timeout_sec)
            if not isinstance(images, list) or len(images) != len(names) or any(not isinstance(ref, dict) for ref in images):
                raise CloudApiError("comfyui", "背景除去の出力枚数が入力と一致しません。")
            for ref in images:
                result.append(self._download_workflow_image(ref, model))
                if progress_cb is not None:
                    progress_cb(len(result), total)
        return result

    def run_workflow(
        self,
        png_bytes: bytes,
        prompt_text: str,
        *,
        workflow_path: str | Path | None = None,
        model: str | None = None,
        seed: int | None = None,
        image_node_id: str | None = None,
        prompt_node_id: str | None = None,
        seed_node_id: str | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """顔クロップ画像を ComfyUI へアップロードし、ワークフロー実行後の画像バイナリを返す。"""
        effective_model = model or (Path(workflow_path).name if workflow_path else DEFAULT_COMFYUI_QWEN21_UNET)
        uploaded_ref = self._upload_workflow_image(png_bytes, effective_model)

        # 2. ワークフロー構築またはカスタム JSON 差し込み
        resolved_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        if workflow_path is not None:
            graph, preferred_outputs = load_and_patch_comfy_workflow(
                workflow_path=workflow_path,
                uploaded_image=uploaded_ref,
                prompt_text=prompt_text,
                seed=resolved_seed,
                image_node_id=image_node_id,
                prompt_node_id=prompt_node_id,
                seed_node_id=seed_node_id,
            )
            workflow_label = str(workflow_path)
        else:
            graph = build_default_qwen21_noface_workflow(
                uploaded_image=uploaded_ref,
                prompt_text=prompt_text,
                seed=resolved_seed,
                unet_name=model or DEFAULT_COMFYUI_QWEN21_UNET,
            )
            preferred_outputs = ["50"]
            workflow_label = "builtin:qwen_image_2.1"

        image_ref, prompt_id = self._run_graph(
            graph, effective_model, lambda entry: _extract_image_ref_from_history(entry, preferred_outputs)
        )

        edited_bytes = self._download_workflow_image(image_ref, effective_model)
        metadata = {
            "promptId": prompt_id,
            "seed": resolved_seed,
            "workflow": workflow_label,
            "outputImage": image_ref,
        }
        return edited_bytes, metadata

    def _upload_workflow_image(self, png_bytes: bytes, effective_model: str) -> str:
        upload_filename = f"mascot_face_{uuid.uuid4().hex[:12]}.png"

        # 1. 画像アップロード
        upload_res = post_multipart_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=f"{self.base_url}/upload/image",
            headers={},
            fields={"overwrite": "true"},
            files=[("image", upload_filename, "image/png", png_bytes)],
            api_key="",
            timeout_sec=min(self.timeout_sec, 30.0),
            multipart_transport=self.multipart_transport,
        )
        uploaded_name = str(upload_res.get("name", "")).strip()
        if not uploaded_name:
            raise CloudApiError("comfyui", "ComfyUI 画像アップロード応答にファイル名が含まれていません。")
        subfolder = str(upload_res.get("subfolder", "")).strip()
        return f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name

    def _run_graph(
        self,
        graph: dict[str, Any],
        effective_model: str,
        extract_output: Callable[[dict[str, Any]], Any],
        *,
        timeout_sec: float | None = None,
    ) -> tuple[Any, str]:
        timeout = self.timeout_sec if timeout_sec is None else float(timeout_sec)
        # プロンプト投入
        client_id = uuid.uuid4().hex
        prompt_res = post_json_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=f"{self.base_url}/prompt",
            headers={"Content-Type": "application/json"},
            payload={"prompt": graph, "client_id": client_id},
            api_key="",
            timeout_sec=min(timeout, 30.0),
            transport=self.json_transport,
        )
        node_errors = prompt_res.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            summary = json.dumps(node_errors, ensure_ascii=False)[:260]
            raise CloudApiError("comfyui", f"ComfyUI ノード検証エラーが発生しました: {summary}")
        prompt_id = str(prompt_res.get("prompt_id", "")).strip()
        if not prompt_id:
            raise CloudApiError("comfyui", "ComfyUI /prompt 応答に prompt_id が含まれていません。")

        # 履歴ポーリング待機
        deadline = time.monotonic() + timeout
        history_url = f"{self.base_url}/history/{urllib.parse.quote(prompt_id)}"
        while True:
            hist = get_json_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=history_url,
                headers={},
                api_key="",
                timeout_sec=min(timeout, 30.0),
                transport=self.get_json_transport,
                quiet=True,
            )
            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if isinstance(entry, dict):
                status_info = entry.get("status")
                if isinstance(status_info, dict) and status_info.get("status_str") == "error":
                    raise CloudApiError(
                        "comfyui",
                        "ComfyUI ワークフローの実行中にエラーが発生しました。",
                        details={"status": status_info},
                    )
                output = extract_output(entry)
                if output is not None:
                    return output, prompt_id
                if isinstance(status_info, dict) and status_info.get("completed"):
                    raise CloudApiError("comfyui", "ComfyUI の実行結果に指定された出力がありません。")

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[cloud_http] ComfyUIとの接続タイムアウト", file=sys.stderr)
                raise CloudApiError("comfyui", "ComfyUIとの接続タイムアウト", is_timeout=True)
            self.sleep_fn(min(self.poll_interval_sec, max(0.01, remaining)))

    def run_qwen_pose_workflow(self, png_bytes: bytes, prompt_text: str, *, enhance: bool = False) -> bytes | str:
        """ポーズ生成用または Enhancer 専用の API ワークフローを実行する。"""
        workflow_dir = Path(__file__).resolve().parents[2] / "aiservice/image/comfy_workflows"
        if enhance:
            path = workflow_dir / "API_Qwen_image_2_1_i2i_prompt_enhancer.json"
            uploaded_ref = self._upload_workflow_image(png_bytes, path.name)
            graph, _ = load_and_patch_comfy_workflow(
                path, uploaded_image=uploaded_ref, prompt_text=prompt_text, prompt_node_id="2", seed_node_id="2",
            )

            def extract_text(entry: dict[str, Any]) -> str | None:
                values = entry.get("outputs", {}).get("24", {}).get("text")
                return values[0] if isinstance(values, list) and values and isinstance(values[0], str) else None

            text, _ = self._run_graph(graph, path.name, extract_text)
            return text

        path = workflow_dir / "API_Qwen_Image_2_1_i2i.json"
        data, _ = self.run_workflow(png_bytes, prompt_text, workflow_path=path)
        return data

    def _download_workflow_image(self, image_ref: dict[str, Any], effective_model: str) -> bytes:
        # 生成画像バイナリ取得
        query = urllib.parse.urlencode(
            {
                "filename": str(image_ref.get("filename", "")),
                "subfolder": str(image_ref.get("subfolder", "")),
                "type": str(image_ref.get("type", "output")),
            }
        )
        view_url = f"{self.base_url}/view?{query}"
        return get_bytes_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=view_url,
            headers={},
            api_key="",
            timeout_sec=min(self.timeout_sec, 60.0),
            transport=self.get_bytes_transport,
        )

    def _fetch_seethrough_layers_via_view(
        self,
        effective_model: str,
        effective_timeout: float,
    ) -> tuple[int, int, list[PsdLayer], str] | None:
        """outputs が空の SeeThrough_SavePSD 出力から seethrough_psd_info.log と layers.json 経由でレイヤーを取得する。"""
        info_url = f"{self.base_url}/view?{urllib.parse.urlencode({'filename': 'seethrough_psd_info.log', 'subfolder': '', 'type': 'output'})}"
        try:
            log_bytes = get_bytes_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=info_url,
                headers={},
                api_key="",
                timeout_sec=min(effective_timeout, 30.0),
                transport=self.get_bytes_transport,
            )
        except CloudApiError:
            return None

        json_filename = log_bytes.decode("utf-8", errors="replace").strip().splitlines()[-1].strip() if log_bytes else ""
        if not json_filename.lower().endswith(".json"):
            return None

        json_url = f"{self.base_url}/view?{urllib.parse.urlencode({'filename': json_filename, 'subfolder': '', 'type': 'output'})}"
        json_bytes = get_bytes_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=json_url,
            headers={},
            api_key="",
            timeout_sec=min(effective_timeout, 30.0),
            transport=self.get_bytes_transport,
        )
        try:
            manifest = json.loads(json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CloudApiError("comfyui", f"SeeThrough layers.json の解析に失敗しました: {json_filename}") from exc

        canvas_w = int(manifest.get("width", 1024))
        canvas_h = int(manifest.get("height", 1024))
        layers: list[PsdLayer] = []
        for entry in manifest.get("layers", []):
            if not isinstance(entry, dict):
                continue
            fname = str(entry.get("filename", "")).strip()
            if not fname:
                continue
            part_url = f"{self.base_url}/view?{urllib.parse.urlencode({'filename': fname, 'subfolder': '', 'type': 'output'})}"
            part_bytes = get_bytes_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=part_url,
                headers={},
                api_key="",
                timeout_sec=min(effective_timeout, 30.0),
                transport=self.get_bytes_transport,
            )
            bgra = _decode_png_bytes_bgra(part_bytes)
            layers.append(
                PsdLayer(
                    name=str(entry.get("name", fname)),
                    left=int(entry.get("left", 0)),
                    top=int(entry.get("top", 0)),
                    right=int(entry.get("right", bgra.shape[1])),
                    bottom=int(entry.get("bottom", bgra.shape[0])),
                    opacity=255,
                    visible=True,
                    bgra=bgra,
                )
            )
        return canvas_w, canvas_h, layers, json_filename

    def run_seethrough_workflow(
        self,
        png_bytes: bytes,
        *,
        workflow_path: str | Path | None = None,
        seed: int | None = None,
        image_node_id: str | None = None,
        seed_node_id: str | None = None,
        timeout_sec: float | None = None,
        quant_mode: str = "none",
        group_offload: bool = True,
    ) -> tuple[bytes | None, dict[str, Any]]:
        """立ち絵を ComfyUI へアップロードし、SeeThrough ワークフローから PSD またはレイヤー JSON 群を取得する。"""
        effective_timeout = float(timeout_sec) if timeout_sec is not None else max(self.timeout_sec, DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC)
        effective_model = Path(workflow_path).name if workflow_path else DEFAULT_SEETHROUGH_LAYERDIFF_MODEL
        upload_filename = f"mascot_seethrough_{uuid.uuid4().hex[:12]}.png"

        # 1. 画像アップロード
        upload_res = post_multipart_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=f"{self.base_url}/upload/image",
            headers={},
            fields={"overwrite": "true"},
            files=[("image", upload_filename, "image/png", png_bytes)],
            api_key="",
            timeout_sec=min(effective_timeout, 30.0),
            multipart_transport=self.multipart_transport,
        )
        uploaded_name = str(upload_res.get("name", "")).strip()
        if not uploaded_name:
            raise CloudApiError("comfyui", "ComfyUI 画像アップロード応答にファイル名が含まれていません。")
        subfolder = str(upload_res.get("subfolder", "")).strip()
        uploaded_ref = f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name

        # 2. ワークフロー構築
        resolved_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        if workflow_path is not None:
            graph, preferred_outputs = load_and_patch_comfy_workflow(
                workflow_path=workflow_path,
                uploaded_image=uploaded_ref,
                prompt_text=None,
                seed=resolved_seed,
                image_node_id=image_node_id,
                prompt_node_id=None,
                seed_node_id=seed_node_id,
            )
            workflow_label = str(workflow_path)
        else:
            graph = build_default_seethrough_workflow(
                uploaded_image=uploaded_ref,
                seed=resolved_seed,
                quant_mode=quant_mode,
                group_offload=group_offload,
            )
            preferred_outputs = ["50"]
            workflow_label = "builtin:seethrough"

        # 3. プロンプト投入
        client_id = uuid.uuid4().hex
        prompt_res = post_json_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=f"{self.base_url}/prompt",
            headers={"Content-Type": "application/json"},
            payload={"prompt": graph, "client_id": client_id},
            api_key="",
            timeout_sec=min(effective_timeout, 30.0),
            transport=self.json_transport,
        )
        node_errors = prompt_res.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            summary = json.dumps(node_errors, ensure_ascii=False)[:260]
            raise CloudApiError("comfyui", f"ComfyUI ノード検証エラーが発生しました: {summary}")
        prompt_id = str(prompt_res.get("prompt_id", "")).strip()
        if not prompt_id:
            raise CloudApiError("comfyui", "ComfyUI /prompt 応答に prompt_id が含まれていません。")

        # 4. 履歴ポーリング待機（SeeThrough_SavePSD は completed または出力ノードの出現で検知）
        deadline = time.monotonic() + effective_timeout
        history_url = f"{self.base_url}/history/{urllib.parse.quote(prompt_id)}"
        completed_entry: dict[str, Any] | None = None

        while True:
            hist = get_json_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=history_url,
                headers={},
                api_key="",
                timeout_sec=min(effective_timeout, 30.0),
                transport=self.get_json_transport,
                quiet=True,
            )
            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if isinstance(entry, dict):
                status_info = entry.get("status")
                if isinstance(status_info, dict) and status_info.get("status_str") == "error":
                    raise CloudApiError(
                        "comfyui",
                        "ComfyUI SeeThrough ワークフローの実行中にエラーが発生しました。",
                        details={"status": status_info},
                    )
                outputs = entry.get("outputs")
                has_pref = isinstance(outputs, dict) and any(
                    nid in outputs and bool(outputs[nid]) for nid in preferred_outputs
                )
                is_completed = isinstance(status_info, dict) and bool(status_info.get("completed"))
                if has_pref or is_completed or _extract_psd_ref_from_history(entry, preferred_outputs) is not None:
                    completed_entry = entry
                    break

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[cloud_http] ComfyUIとの接続タイムアウト", file=sys.stderr)
                raise CloudApiError("comfyui", "ComfyUIとの接続タイムアウト", is_timeout=True)
            self.sleep_fn(min(self.poll_interval_sec, max(0.01, remaining)))

        psd_ref = _extract_psd_ref_from_history(completed_entry, preferred_outputs)
        if psd_ref is None:
            view_layers = self._fetch_seethrough_layers_via_view(effective_model, effective_timeout)
            if view_layers is not None:
                cw, ch, layers, json_name = view_layers
                return None, {
                    "promptId": prompt_id,
                    "seed": resolved_seed,
                    "workflow": workflow_label,
                    "layersJson": json_name,
                    "seethroughLayers": (cw, ch, layers),
                }
            outputs_summary = json.dumps(completed_entry.get("outputs", {}), ensure_ascii=False)[:320]
            raise CloudApiError(
                "comfyui",
                f"SeeThrough の実行完了後に PSD 出力を特定できませんでした (outputs={outputs_summary})。",
            )

        # 5. PSD バイナリ取得（/view 経由またはローカルファイルパス）
        if isinstance(psd_ref, dict):
            query = urllib.parse.urlencode(
                {
                    "filename": str(psd_ref.get("filename", "")),
                    "subfolder": str(psd_ref.get("subfolder", "")),
                    "type": str(psd_ref.get("type", "output")),
                }
            )
            view_url = f"{self.base_url}/view?{query}"
            psd_bytes = get_bytes_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=view_url,
                headers={},
                api_key="",
                timeout_sec=min(effective_timeout, 60.0),
                transport=self.get_bytes_transport,
            )
        else:
            psd_file = Path(psd_ref)
            if psd_file.is_file():
                psd_bytes = psd_file.read_bytes()
            else:
                query = urllib.parse.urlencode({"filename": psd_file.name, "subfolder": "", "type": "output"})
                view_url = f"{self.base_url}/view?{query}"
                psd_bytes = get_bytes_with_logging(
                    provider="comfyui",
                    label="ComfyUI",
                    model=effective_model,
                    url=view_url,
                    headers={},
                    api_key="",
                    timeout_sec=min(effective_timeout, 60.0),
                    transport=self.get_bytes_transport,
                )

        metadata = {
            "promptId": prompt_id,
            "seed": resolved_seed,
            "workflow": workflow_label,
            "psdRef": psd_ref,
        }
        return psd_bytes, metadata

    def run_video_workflow(
        self,
        reference_png_list: list[bytes],
        prompt_text: str,
        *,
        workflow_path: str | Path,
        seed: int | None = None,
        aspect_ratio: str | None = None,
        megapixels: float | None = None,
        duration_sec: float | None = None,
        image_node_id: str | None = None,
        prompt_node_id: str | None = None,
        seed_node_id: str | None = None,
        timeout_sec: float | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """参照画像群を ComfyUI へアップロードし、動画生成ワークフロー（MiniMax H3 R2V 等）を実行して動画バイナリを返す。"""
        if not reference_png_list:
            raise InvalidInputError("ComfyUI 動画生成へ渡す参照画像が空です。")

        effective_timeout = (
            float(timeout_sec)
            if timeout_sec is not None
            else max(self.timeout_sec, DEFAULT_COMFYUI_VIDEO_TIMEOUT_SEC)
        )
        effective_model = Path(workflow_path).name

        # 1. 参照画像アップロード
        uploaded_refs: list[str] = []
        for idx, png_bytes in enumerate(reference_png_list):
            upload_filename = f"mascot_motion_ref{idx}_{uuid.uuid4().hex[:12]}.png"
            upload_res = post_multipart_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=f"{self.base_url}/upload/image",
                headers={},
                fields={"overwrite": "true"},
                files=[("image", upload_filename, "image/png", png_bytes)],
                api_key="",
                timeout_sec=min(effective_timeout, 30.0),
                multipart_transport=self.multipart_transport,
            )
            uploaded_name = str(upload_res.get("name", "")).strip()
            if not uploaded_name:
                raise CloudApiError("comfyui", "ComfyUI 画像アップロード応答にファイル名が含まれていません。")
            subfolder = str(upload_res.get("subfolder", "")).strip()
            uploaded_refs.append(f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name)

        # 2. ワークフロー差し替え
        resolved_seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
        graph, preferred_outputs = load_and_patch_comfy_video_workflow(
            workflow_path=workflow_path,
            uploaded_images=uploaded_refs,
            prompt_text=prompt_text,
            seed=resolved_seed,
            aspect_ratio=aspect_ratio,
            megapixels=megapixels,
            duration_sec=duration_sec,
            image_node_id=image_node_id,
            prompt_node_id=prompt_node_id,
            seed_node_id=seed_node_id,
        )

        # 3. プロンプト投入
        client_id = uuid.uuid4().hex
        prompt_res = post_json_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=f"{self.base_url}/prompt",
            headers={"Content-Type": "application/json"},
            payload={"prompt": graph, "client_id": client_id},
            api_key="",
            timeout_sec=min(effective_timeout, 30.0),
            transport=self.json_transport,
        )
        node_errors = prompt_res.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            summary = json.dumps(node_errors, ensure_ascii=False)[:260]
            raise CloudApiError("comfyui", f"ComfyUI ノード検証エラーが発生しました: {summary}")
        prompt_id = str(prompt_res.get("prompt_id", "")).strip()
        if not prompt_id:
            raise CloudApiError("comfyui", "ComfyUI /prompt 応答に prompt_id が含まれていません。")

        # 4. 履歴ポーリング待機
        deadline = time.monotonic() + effective_timeout
        history_url = f"{self.base_url}/history/{urllib.parse.quote(prompt_id)}"
        video_ref: dict[str, Any] | None = None

        while True:
            hist = get_json_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=history_url,
                headers={},
                api_key="",
                timeout_sec=min(effective_timeout, 30.0),
                transport=self.get_json_transport,
                quiet=True,
            )
            entry = hist.get(prompt_id) if isinstance(hist, dict) else None
            if isinstance(entry, dict):
                status_info = entry.get("status")
                if isinstance(status_info, dict) and status_info.get("status_str") == "error":
                    raise CloudApiError(
                        "comfyui",
                        "ComfyUI 動画ワークフローの実行中にエラーが発生しました。",
                        details={"status": status_info},
                    )
                video_ref = _extract_video_ref_from_history(entry, preferred_outputs)
                if video_ref is not None:
                    break
                if isinstance(status_info, dict) and bool(status_info.get("completed")):
                    outputs_summary = json.dumps(entry.get("outputs", {}), ensure_ascii=False)[:320]
                    raise CloudApiError(
                        "comfyui",
                        f"ComfyUI 動画ワークフローは完了しましたが動画出力が見つかりませんでした (outputs={outputs_summary})。",
                    )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[cloud_http] ComfyUIとの接続タイムアウト", file=sys.stderr)
                raise CloudApiError("comfyui", "ComfyUIとの接続タイムアウト", is_timeout=True)
            self.sleep_fn(min(self.poll_interval_sec, max(0.01, remaining)))

        # 5. 生成動画バイナリ取得
        query = urllib.parse.urlencode(
            {
                "filename": str(video_ref.get("filename", "")),
                "subfolder": str(video_ref.get("subfolder", "")),
                "type": str(video_ref.get("type", "output")),
            }
        )
        view_url = f"{self.base_url}/view?{query}"
        video_bytes = get_bytes_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=view_url,
            headers={},
            api_key="",
            timeout_sec=min(effective_timeout, 120.0),
            transport=self.get_bytes_transport,
        )
        if not video_bytes:
            raise CloudApiError("comfyui", "ComfyUI から空の動画データが返却されました。")

        metadata = {
            "promptId": prompt_id,
            "seed": resolved_seed,
            "workflow": str(workflow_path),
            "outputVideo": video_ref,
        }
        return video_bytes, metadata

    def free_memory(self, *, unload_models: bool = True, free_memory: bool = True) -> bool:
        """ComfyUI の /free API を呼び出し、推論済みモデルと RAM/VRAM キャッシュを解放する（ベストエフォート）。"""
        try:
            post_json_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model="free",
                url=f"{self.base_url}/free",
                headers={"Content-Type": "application/json"},
                payload={
                    "unload_models": bool(unload_models),
                    "free_memory": bool(free_memory),
                },
                api_key="",
                timeout_sec=10.0,
                transport=self.json_transport,
            )
            return True
        except Exception as exc:
            print(f"[comfyui] /free 解放スキップ: {exc}", file=sys.stderr, flush=True)
            return False
