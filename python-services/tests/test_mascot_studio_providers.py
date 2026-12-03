"""StructureEstimator / NofaceGenerator インタフェースおよび各種プロバイダのオフラインテスト。"""

from __future__ import annotations

import base64
import json
import urllib.error
from pathlib import Path

import cv2
import numpy as np
import pytest

from mascot_studio.cli import main as cli_main
from mascot_studio.comfyui_client import load_and_patch_comfy_workflow
from mascot_studio.constants import EXIT_OK
from mascot_studio.errors import CloudApiError, InvalidInputError
from mascot_studio.image_io import save_png_atomic
from mascot_studio.noface_providers import NofaceGenerationResult, NofaceGenerator
from mascot_studio.project_store import ProjectStore
from mascot_studio.step2_structure import run_detect_structure
from mascot_studio.step3_noface import run_generate_noface
from mascot_studio.structure_providers import StructureEstimator


def _create_sample_png(path: Path, width: int = 800, height: int = 1000) -> Path:
    """テスト用の透過立ち絵 PNG（目・口あり）を生成する。"""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.rectangle(img, (280, 460), (520, 880), (250, 180, 196, 255), -1)
    cv2.ellipse(img, (400, 300), (140, 140), 0, 0, 360, (245, 225, 232, 255), -1)
    cv2.circle(img, (345, 285), 16, (40, 30, 30, 255), -1)
    cv2.circle(img, (455, 285), 16, (40, 30, 30, 255), -1)
    save_png_atomic(path, img)
    return path


def _init_project(tmp_path: Path, project_id: str = "proj_if") -> ProjectStore:
    ws = tmp_path / "work"
    src = _create_sample_png(tmp_path / "input.png")
    code = cli_main(
        ["--workspace", str(ws), "--owner", "usr_1", "--project", project_id, "init", "--image", str(src)]
    )
    assert code == EXIT_OK
    return ProjectStore(ws, "usr_1", project_id)


def _make_blank_face_png_b64(size: int = 1024, bgr_color: tuple[int, int, int] = (232, 225, 245)) -> str:
    """テスト用の編集後 PNG 画像 Base64 を生成する。"""
    img = np.full((size, size, 3), bgr_color, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_structure_estimator_カスタムプロバイダ実装を差し替えてStep2を実行できる(tmp_path: Path) -> None:
    store = _init_project(tmp_path)

    class DummyCustomGlmEstimator:
        provider_id = "custom_glm"

        def estimate(self, norm_bgra: np.ndarray, head_split_mode: str = "simple_split") -> dict:
            return {
                "faceRect": {"x": 420, "y": 240, "width": 180, "height": 120},
                "neckPivot": {"x": 510, "y": 370},
                "neckSplitY": 370,
                "headSplitMode": head_split_mode,
                "effectAnchors": {
                    "top": {"x": 510, "y": 70},
                    "rightTemple": {"x": 640, "y": 250},
                    "leftTemple": {"x": 380, "y": 250},
                },
                "detectionSource": "custom_glm:v1",
            }

    estimator: StructureEstimator = DummyCustomGlmEstimator()
    assert isinstance(estimator, StructureEstimator)

    res = run_detect_structure(store, estimator=estimator)

    assert res["success"] is True
    assert res["step2"]["provider"] == "custom_glm"
    assert res["step2"]["faceRect"] == {"x": 420, "y": 240, "width": 180, "height": 120}
    assert Path(res["diagnostic"]).is_file()


@pytest.mark.parametrize(
    "provider,extra_kwargs",
    [
        ("openrouter", {"model": "qwen/qwen2.5-vl-72b-instruct"}),
        ("lmstudio", {"model": "glm-4v-local"}),
        ("ollama", {"model": "qwen2.5vl:7b"}),
        ("openai-compatible", {"base_url": "http://127.0.0.1:8080/v1", "model": "glm-edge"}),
    ],
)
def test_detect_structure_openrouter_lmstudio_ollama_openai_compatibleでJSONフェンス応答を0から1000座標変換できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, extra_kwargs: dict
) -> None:
    store = _init_project(tmp_path, project_id=f"proj_{provider.replace('-', '_')}")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-dummy-key")
    captured: dict = {}

    def fake_transport(url: str, headers: dict, payload: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        fenced = (
            "Here is the structure:\n```json\n"
            + json.dumps(
                {
                    "faceRect": {"x": 400, "y": 200, "width": 200, "height": 100},
                    "neckPivot": {"x": 500, "y": 320},
                    "effectAnchors": {
                        "top": {"x": 500, "y": 60},
                        "rightTemple": {"x": 650, "y": 220},
                        "leftTemple": {"x": 350, "y": 220},
                    },
                }
            )
            + "\n```"
        )
        return 200, {"choices": [{"message": {"content": fenced}}]}

    res = run_detect_structure(store, provider=provider, transport=fake_transport, **extra_kwargs)

    assert res["success"] is True
    assert captured["url"].endswith("/chat/completions")
    assert res["step2"]["provider"] == provider
    assert res["step2"]["faceRect"] == {"x": 410, "y": 256, "width": 205, "height": 128}
    assert res["step2"]["neckPivot"] == {"x": 512, "y": 410}


def test_noface_generator_カスタムプロバイダ実装を差し替えてStep3を実行できる(tmp_path: Path) -> None:
    store = _init_project(tmp_path)
    cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "set-structure", "--face", "350,190,320,300", "--neck-pivot", "512,520",
        ]
    )

    class DummyNofaceGenerator:
        provider_id = "custom_comfy"

        def generate(self, src_bgra: np.ndarray, face_rect: dict[str, int]) -> NofaceGenerationResult:
            out = src_bgra.copy()
            fx, fy, fw, fh = face_rect["x"], face_rect["y"], face_rect["width"], face_rect["height"]
            out[fy + 20 : fy + fh - 20, fx + 20 : fx + fw - 20, :3] = (230, 225, 245)
            return NofaceGenerationResult(full_noface_bgra=out, provider_id=self.provider_id, model="custom-inpaint")

    gen: NofaceGenerator = DummyNofaceGenerator()
    assert isinstance(gen, NofaceGenerator)

    res = run_generate_noface(store, generator=gen)

    assert res["success"] is True
    assert res["step3"]["provider"] == "custom_comfy"
    assert res["step3"]["model"] == "custom-inpaint"
    assert res["scores"]["outerDiffRgba"] == 0.0
    assert Path(res["diagnostic"]).is_file()


def test_generate_noface_gemini_画像編集応答を顔枠内へPixel_lock合成し枠外差分ゼロを維持できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key")
    cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "set-structure", "--face", "350,190,320,300", "--neck-pivot", "512,520",
        ]
    )
    edited_b64 = _make_blank_face_png_b64(1024, (232, 225, 245))
    captured: dict = {}

    def fake_gemini_image(url: str, headers: dict, payload: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "ok"},
                            {"inlineData": {"mimeType": "image/png", "data": edited_b64}},
                        ]
                    }
                }
            ]
        }

    res = run_generate_noface(store, provider="gemini", transport=fake_gemini_image)

    assert res["success"] is True
    assert res["step3"]["provider"] == "gemini"
    assert res["scores"]["outerDiffRgba"] == 0.0
    assert "IMAGE" in captured["payload"]["generationConfig"]["responseModalities"]
    assert Path(res["diagnostic"]).is_file()


def test_generate_noface_openai_multipart編集応答を顔枠内へPixel_lock合成し枠外差分ゼロを維持できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "set-structure", "--face", "350,190,320,300", "--neck-pivot", "512,520",
        ]
    )
    edited_b64 = _make_blank_face_png_b64(1024, (232, 225, 245))
    captured: dict = {}

    def fake_openai_multipart(url: str, headers: dict, fields: dict, files: list, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["fields"] = fields
        captured["files"] = files
        return 200, {"data": [{"b64_json": edited_b64}]}

    res = run_generate_noface(store, provider="openai", multipart_transport=fake_openai_multipart)

    assert res["success"] is True
    assert res["step3"]["provider"] == "openai"
    assert res["scores"]["outerDiffRgba"] == 0.0
    assert captured["url"] == "https://api.openai.com/v1/images/edits"
    assert captured["fields"]["size"] == "1024x1024"
    assert captured["files"][0][0] == "image[]"
    assert Path(res["diagnostic"]).is_file()


def test_generate_noface_comfyui_既定ワークフローでアップロードから履歴ポーリング取得とPixel_lock合成まで完了できる(
    tmp_path: Path,
) -> None:
    store = _init_project(tmp_path, project_id="proj_comfy_ok")
    cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "set-structure", "--face", "350,190,320,300", "--neck-pivot", "512,520",
        ]
    )

    edited_img = np.full((1024, 1024, 3), (232, 225, 245), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", edited_img)
    assert ok
    edited_png_bytes = buf.tobytes()

    captured: dict = {"history_calls": 0}

    def fake_upload(url: str, headers: dict, fields: dict, files: list, timeout: float):
        captured["upload_url"] = url
        captured["upload_fields"] = fields
        captured["upload_files"] = files
        return 200, {"name": "uploaded_face.png", "subfolder": "", "type": "input"}

    def fake_prompt(url: str, headers: dict, payload: dict, timeout: float):
        captured["prompt_url"] = url
        captured["prompt_payload"] = payload
        return 200, {"prompt_id": "pid-123", "number": 1, "node_errors": {}}

    def fake_history(url: str, headers: dict, timeout: float):
        captured["history_calls"] += 1
        captured["history_url"] = url
        if captured["history_calls"] == 1:
            return 200, {}
        return 200, {
            "pid-123": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {
                    "50": {
                        "images": [
                            {"filename": "out_face.png", "subfolder": "sub", "type": "output"}
                        ]
                    }
                },
            }
        }

    def fake_view(url: str, headers: dict, timeout: float):
        captured["view_url"] = url
        return 200, edited_png_bytes

    res = run_generate_noface(
        store,
        provider="comfyui",
        seed=42,
        multipart_transport=fake_upload,
        transport=fake_prompt,
        get_json_transport=fake_history,
        get_bytes_transport=fake_view,
        sleep_fn=lambda _: None,
    )

    assert res["success"] is True
    assert res["step3"]["provider"] == "comfyui"
    assert res["step3"]["workflow"] == "builtin:qwen_image_2.1"
    assert res["scores"]["outerDiffRgba"] == 0.0
    assert captured["upload_url"].endswith("/upload/image")
    assert captured["prompt_url"].endswith("/prompt")
    assert captured["history_calls"] == 2
    assert "filename=out_face.png" in captured["view_url"]
    assert "subfolder=sub" in captured["view_url"]
    assert captured["prompt_payload"]["prompt"]["10"]["inputs"]["image"] == "uploaded_face.png"
    assert "<image1>" in captured["prompt_payload"]["prompt"]["20"]["inputs"]["prompt"]
    assert captured["prompt_payload"]["prompt"]["30"]["inputs"]["seed"] == 42
    assert Path(res["diagnostic"]).is_file()


def test_comfyui_workflow_コロン区切りノードIDのカスタムAPIワークフローへ画像とプロンプトとシードを差し込める(
    tmp_path: Path,
) -> None:
    wf_path = tmp_path / "custom_api.json"
    wf_path.write_text(
        json.dumps(
            {
                "9": {
                    "class_type": "SaveImage",
                    "inputs": {"filename_prefix": "out", "images": ["29:40", 0]},
                },
                "41": {
                    "class_type": "LoadImage",
                    "inputs": {"image": "old.png"},
                },
                "29:68": {
                    "class_type": "TextEncodeQwenImageEditPlus",
                    "inputs": {"prompt": "old prompt"},
                    "_meta": {"title": "TextEncodeQwenImageEditPlus (Positive)"},
                },
                "29:65": {
                    "class_type": "KSampler",
                    "inputs": {"seed": 1, "steps": 4},
                },
            }
        ),
        encoding="utf-8",
    )

    graph, out_ids = load_and_patch_comfy_workflow(
        wf_path,
        uploaded_image="cropped.png",
        prompt_text="new noface prompt",
        seed=777,
        image_node_id="41",
        prompt_node_id="29:68",
        seed_node_id="29:65",
    )

    assert graph["41"]["inputs"]["image"] == "cropped.png"
    assert graph["29:68"]["inputs"]["prompt"] == "new noface prompt"
    assert graph["29:65"]["inputs"]["seed"] == 777
    assert out_ids == ["9"]


def test_comfyui_workflow_UI形式ワークフローJSONは入力不正エラーで拒否される(tmp_path: Path) -> None:
    ui_path = tmp_path / "ui_workflow.json"
    ui_path.write_text(
        json.dumps({"nodes": [{"id": 1, "type": "LoadImage"}], "links": []}),
        encoding="utf-8",
    )

    with pytest.raises(InvalidInputError) as exc_info:
        load_and_patch_comfy_workflow(
            ui_path,
            uploaded_image="cropped.png",
            prompt_text="remove face",
            seed=123,
        )

    assert "API 形式" in exc_info.value.message


def test_generate_noface_comfyui_接続エラーとタイムアウトを分離してCloudApiErrorを送出する(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _init_project(tmp_path, project_id="proj_comfy_err")
    cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "set-structure", "--face", "350,190,320,300", "--neck-pivot", "512,520",
        ]
    )

    def fail_conn(url: str, headers: dict, fields: dict, files: list, timeout: float):
        raise urllib.error.URLError("connection refused")

    with pytest.raises(CloudApiError) as err_conn:
        run_generate_noface(store, provider="comfyui", multipart_transport=fail_conn)
    assert err_conn.value.code == "CLOUD_API_ERROR"
    assert "ComfyUIとの接続エラー" in err_conn.value.message

    def fail_timeout(url: str, headers: dict, fields: dict, files: list, timeout: float):
        raise TimeoutError("timed out")

    with pytest.raises(CloudApiError) as err_timeout:
        run_generate_noface(store, provider="comfyui", multipart_transport=fail_timeout)
    assert err_timeout.value.code == "CLOUD_API_TIMEOUT"
    assert "ComfyUIとの接続タイムアウト" in err_timeout.value.message

    stderr_text = capsys.readouterr().err
    assert "ComfyUIとの接続エラー" in stderr_text
    assert "ComfyUIとの接続タイムアウト" in stderr_text
