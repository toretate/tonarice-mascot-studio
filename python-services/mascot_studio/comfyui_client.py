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

from .constants import (
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_COMFYUI_POLL_INTERVAL_SEC,
    DEFAULT_COMFYUI_QWEN21_CLIP,
    DEFAULT_COMFYUI_QWEN21_LORA,
    DEFAULT_COMFYUI_QWEN21_UNET,
    DEFAULT_COMFYUI_QWEN21_VAE,
    DEFAULT_COMFYUI_TIMEOUT_SEC,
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
    prompt_text: str,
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

    # 2. プロンプトノード差し替え
    p_nid, p_key = _find_prompt_target_node(graph, prompt_node_id)
    _resolve_node(graph, p_nid, "プロンプト")["inputs"][p_key] = prompt_text

    # 3. シード差し替え（KSampler / KSamplerAdvanced / RandomNoise）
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
            if ctype in ("KSampler", "KSamplerAdvanced", "RandomNoise"):
                inputs = node["inputs"]
                if "seed" in inputs:
                    inputs["seed"] = resolved_seed
                elif "noise_seed" in inputs:
                    inputs["noise_seed"] = resolved_seed

    # 4. 出力ノード候補一覧（SaveImage 優先、次に PreviewImage）
    save_nodes = [
        str(nid)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "SaveImage"
    ]
    preview_nodes = [
        str(nid)
        for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "PreviewImage"
    ]
    output_node_ids = save_nodes + preview_nodes
    return graph, output_node_ids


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
        uploaded_ref = f"{subfolder}/{uploaded_name}" if subfolder else uploaded_name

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
            timeout_sec=min(self.timeout_sec, 30.0),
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
        deadline = time.monotonic() + self.timeout_sec
        history_url = f"{self.base_url}/history/{urllib.parse.quote(prompt_id)}"
        image_ref: dict[str, Any] | None = None

        while True:
            hist = get_json_with_logging(
                provider="comfyui",
                label="ComfyUI",
                model=effective_model,
                url=history_url,
                headers={},
                api_key="",
                timeout_sec=min(self.timeout_sec, 30.0),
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
                image_ref = _extract_image_ref_from_history(entry, preferred_outputs)
                if image_ref is not None:
                    break

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[cloud_http] ComfyUIとの接続タイムアウト", file=sys.stderr)
                raise CloudApiError("comfyui", "ComfyUIとの接続タイムアウト", is_timeout=True)
            self.sleep_fn(min(self.poll_interval_sec, max(0.01, remaining)))

        # 5. 生成画像バイナリ取得
        query = urllib.parse.urlencode(
            {
                "filename": str(image_ref.get("filename", "")),
                "subfolder": str(image_ref.get("subfolder", "")),
                "type": str(image_ref.get("type", "output")),
            }
        )
        view_url = f"{self.base_url}/view?{query}"
        edited_bytes = get_bytes_with_logging(
            provider="comfyui",
            label="ComfyUI",
            model=effective_model,
            url=view_url,
            headers={},
            api_key="",
            timeout_sec=min(self.timeout_sec, 60.0),
            transport=self.get_bytes_transport,
        )
        metadata = {
            "promptId": prompt_id,
            "seed": resolved_seed,
            "workflow": workflow_label,
            "outputImage": image_ref,
        }
        return edited_bytes, metadata
