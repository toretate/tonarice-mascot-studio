"""スタンドアロン版の Qwen Image 2.1 ポーズ用グラフを検証する。"""

from __future__ import annotations

import pytest

from mascot_studio import slot_ai_pipeline
from mascot_studio.comfyui_client import ComfyUiClient


@pytest.mark.parametrize("enhance", [False, True])
def test_run_qwen_pose_workflow_画像生成と相談で必要なノードだけを実行する(enhance):
    captured = {}

    def submit(_url, _headers, payload, _timeout):
        captured.update(payload["prompt"])
        return 200, {"prompt_id": "job"}

    def history(_url, _headers, _timeout):
        outputs = (
            {"24": {"text": ["A standing mascot waves."]}}
            if enhance else {"507": {"images": [{"filename": "pose.webp", "type": "output"}]}}
        )
        return 200, {"job": {"outputs": outputs, "status": {"completed": True}}}

    def download(url, _headers, _timeout):
        assert not enhance
        assert "filename=pose.webp" in url
        return 200, b"pose-webp"

    client = ComfyUiClient(
        multipart_transport=lambda *_: (200, {"name": "reference.png", "subfolder": "editor"}),
        json_transport=submit,
        get_json_transport=history,
        get_bytes_transport=download,
    )
    result = client.run_qwen_pose_workflow(b"reference-png", "Wave with one hand.", enhance=enhance)
    if enhance:
        assert set(captured) == {"2", "12", "22", "23", "24"}
        assert captured["12"]["inputs"]["image"] == "editor/reference.png"
        assert captured["22"]["inputs"]["model"] == "i2i - heretic"
        assert captured["22"]["inputs"]["backend.quant"] == "Q4_K_M"
        assert captured["2"]["inputs"]["prompt"] == "Wave with one hand."
        assert captured["24"]["inputs"]["source"] == ["2", 0]
        assert result == "A standing mascot waves."
    else:
        assert captured["470"]["inputs"]["image"] == "editor/reference.png"
        assert not any("MTP" in node["class_type"] for node in captured.values())
        assert captured["459_474"]["inputs"]["prompt"] == "Wave with one hand."
        assert result == b"pose-webp"


def test_enhance_slot_pose_prompt_公式JSONから提案文だけを返す(monkeypatch, tmp_path):
    monkeypatch.setattr(slot_ai_pipeline, "load_rig_manifest", lambda *_: {})
    monkeypatch.setattr(slot_ai_pipeline, "_load_raw_regions", lambda *_: {})
    monkeypatch.setattr(slot_ai_pipeline, "_restore_canvas_from_base_region", lambda *_: None)
    monkeypatch.setattr(slot_ai_pipeline, "_rgba_to_white_bgr", lambda *_: None)
    monkeypatch.setattr(slot_ai_pipeline, "_encode_pose_reference", lambda *_: b"reference")

    def run(_self, reference, instruction, *, enhance):
        assert enhance
        assert reference == b"reference"
        assert instruction == "Wave.\nRaise the left hand."
        return '{"rewritten_prompt": "Raise the left hand and wave.", "ratio_follow": "<image1>"}'

    monkeypatch.setattr(ComfyUiClient, "run_qwen_pose_workflow", run)
    result = slot_ai_pipeline.enhance_slot_pose_prompt(
        tmp_path, action_id="wave", current_prompt="Wave.", idea="Raise the left hand."
    )
    assert result["prompt"] == "Raise the left hand and wave."
