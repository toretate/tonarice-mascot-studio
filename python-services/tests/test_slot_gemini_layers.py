"""本番 Nano Banana 3 出力の検品と公開を確認する。"""

import base64
import json
import re
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from mascot_studio import slot_gemini_layers as gemini
from mascot_studio import slot_layers_pipeline as pipeline
from mascot_studio.layer_checkpoints import latest_attempt
from mascot_studio.errors import QaFailedError
from mascot_studio.image_io import load_validated_rgba, save_png_atomic
from mascot_studio.slot_layer_review import recheck_layer_attempt


def _png(image):
    ok, data = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(data).decode("ascii")


def test_decode_layer_全画像を換算して部位の相対座標を保つ():
    image = np.zeros((32, 24, 4), np.uint8)
    image[4:8, 6:10, 3] = 255

    normalized = gemini._decode_layer(_png(image), "face_base", (48, 64))

    ys, xs = np.where(normalized[:, :, 3] >= 128)
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == (12, 8, 19, 15)
    with pytest.raises(QaFailedError, match="透過 PNG"):
        gemini._decode_layer(_png(image[:, :, :3]), "face_base", (48, 64))
    with pytest.raises(QaFailedError, match="縦横比"):
        gemini._decode_layer(_png(image), "face_base", (64, 64))


def test_request_pass_ラベル欠落や重複を順序で補わない(monkeypatch):
    image = np.zeros((32, 24, 4), np.uint8)
    image[4:8, 6:10, 3] = 255
    inline = {"inlineData": {"data": _png(image)}}
    label = {"text": "LAYER_ID: face_base"}
    phase = (gemini.PARTS["face_base"],)
    for blocks in ([inline], [label, inline, label, inline]):
        monkeypatch.setattr(
            gemini, "post_json_with_logging",
            lambda **kwargs: {"candidates": [{"content": {"parts": blocks}}]},
        )
        with pytest.raises(QaFailedError, match="一意"):
            gemini._request_pass(phase, "source", "fake", "model", (24, 32), 1)


def test_validate_positions_左右違いと原画から離れた部位を拒否する():
    source = np.zeros((100, 100, 4), np.uint8)
    source[10:90, 20:80, 3] = 255
    face = {"x": 40, "y": 10, "width": 20, "height": 30}
    part = np.zeros_like(source)
    part[50:70, 65:75, 3] = 255
    with pytest.raises(QaFailedError, match="左右"):
        gemini._validate_positions({"left_arm": part}, source, face)
    part = np.roll(part, 25, axis=1)
    with pytest.raises(QaFailedError, match="重なり"):
        gemini._validate_positions({"right_arm": part}, source, face)


def test_separate_slot_layers_検品失敗時は既存画像とマニフェストを維持する(tmp_path, monkeypatch):
    rig = tmp_path / "slot_rig"
    folder = rig / "layers"
    folder.mkdir(parents=True)
    previous = folder / "00_previous.png"
    previous.write_bytes(b"previous")
    manifest = folder / "layers_manifest.json"
    manifest.write_text('{"version":1}', encoding="utf-8")
    (rig / "slot_rig.json").write_text(json.dumps({
        "canvas": {"width": 32, "height": 32},
        "faceRect": {"x": 10, "y": 3, "width": 10, "height": 10},
        "regions": {},
    }), encoding="utf-8")
    src = rig / "orig_standing.png"
    save_png_atomic(src, np.zeros((32, 32, 4), np.uint8))

    def reject(*_args, **_kwargs):
        raise QaFailedError("検品失敗")

    monkeypatch.setattr(pipeline, "separate_production_layers", reject)
    with pytest.raises(QaFailedError, match="検品失敗"):
        pipeline.separate_slot_layers(rig, base_image_path=src, provider="gemini-nanobanana3")
    assert {path.name for path in folder.iterdir()} == {manifest.name, previous.name}
    assert manifest.read_text(encoding="utf-8") == '{"version":1}'
    assert previous.read_bytes() == b"previous"


def test_separate_production_layers_失敗した工程だけ再実行し元の失敗画像も残す(tmp_path, monkeypatch):
    source = np.zeros((96, 96, 4), np.uint8)
    source[8:92, 8:88, 3] = 255
    face = {"x": 36, "y": 10, "width": 24, "height": 22}
    calls = []
    monkeypatch.setattr(gemini, "_studio_face", lambda *_args: [])
    monkeypatch.setattr(gemini, "resolve_api_key", lambda *_args, **_kwargs: "test")

    def post(**kwargs):
        prompt = kwargs["payload"]["contents"][0]["parts"][0]["text"]
        parts = re.findall(r"^- ([a-z_]+):", prompt, re.MULTILINE)
        calls.append(parts[0])
        blocks = []
        for part in parts:
            image = source.copy()
            if part.startswith("left_"):
                image[:, 48:] = 0
            if part.startswith("right_"):
                image[:, :48] = 0
            if part == "left_arm" and calls.count("left_arm") == 1:
                image = image[:, :, :3]
            blocks.extend([
                {"text": f"LAYER_ID: {part}"},
                {"inlineData": {"data": _png(image)}},
            ])
        return {"candidates": [{"content": {"parts": blocks}}]}

    monkeypatch.setattr(gemini, "post_json_with_logging", post)
    with pytest.raises(QaFailedError, match="left_arm"):
        gemini.separate_production_layers(tmp_path, {}, source, face)
    assert len(calls) == 4
    session = next(path for path in (tmp_path / "layer_attempts").iterdir() if path.is_dir())
    assert np.array_equal(load_validated_rgba(session / "source.png").bgra, source)
    failed_dir, failed = latest_attempt(session, "arms")
    assert failed["status"] == "failed"
    assert len(failed["images"]) == 4
    assert cv2.imdecode(np.frombuffer((failed_dir / failed["images"][0]["file"]).read_bytes(), np.uint8), -1).shape[2] == 3
    assert recheck_layer_attempt(tmp_path, session.name)["review"]["checks"]["arms"]["passed"] is False
    assert len(calls) == 4

    _, layers, _, session_id = gemini.separate_production_layers(tmp_path, {}, source, face)
    assert calls[4:] == ["left_arm"]
    assert len(layers) == 16
    assert session_id == session.name
    assert (failed_dir / "attempt.json").is_file()
    assert latest_attempt(session, "arms")[1]["status"] == "passed"
    assert recheck_layer_attempt(tmp_path, session.name)["review"]["checks"]["composite"]["passed"] is True
    assert len(calls) == 5

    gemini.separate_production_layers(tmp_path, {}, source, face, retry_phase="legs")
    assert calls[5:] == ["left_leg"]


def test_separate_slot_layers_SeeThroughの公開失敗後に保存画像から再開する(tmp_path, monkeypatch):
    rig = tmp_path / "slot_rig"
    rig.mkdir()
    (rig / "slot_rig.json").write_text(json.dumps({
        "canvas": {"width": 64, "height": 64},
        "faceRect": {"x": 8, "y": 4, "width": 24, "height": 20},
        "regions": {},
    }), encoding="utf-8")
    image = np.zeros((64, 64, 4), np.uint8)
    image[10:60, 8:58, 3] = 255
    source = rig / "orig_standing.png"
    save_png_atomic(source, image)
    calls = []

    def fake_separator(**kwargs):
        calls.append(kwargs["provider"])
        return SimpleNamespace(separate=lambda *_args: SimpleNamespace(
            model="test-model", all_layers=[(0, "headwear", "other", image)],
        ))

    def fail_save(*_args):
        raise OSError("出力先書き込み失敗")

    monkeypatch.setattr(pipeline, "create_front_hair_separator", fake_separator)
    monkeypatch.setattr(pipeline, "save_png_atomic", fail_save)
    with pytest.raises(OSError, match="書き込み失敗"):
        pipeline.separate_slot_layers(rig, base_image_path=source, provider="comfyui-seethrough")
    assert not (rig / "layers/layers_manifest.json").exists()

    monkeypatch.setattr(pipeline, "save_png_atomic", save_png_atomic)
    result = pipeline.separate_slot_layers(rig, base_image_path=source, provider="comfyui-seethrough")
    assert calls == ["comfyui-seethrough"]
    assert result["manifest"]["layers"][0]["id"] == "headwear"

    # 他方を採用中の再生成は、SeeThrough 候補だけを更新する。
    active_path = rig / "layers/layers_manifest.json"
    active = {**result["manifest"], "provider": "gemini-nanobanana3"}
    active_path.write_text(json.dumps(active), encoding="utf-8")
    second = pipeline.separate_slot_layers(rig, base_image_path=source, provider="comfyui-seethrough")
    assert second["activeProvider"] == "gemini-nanobanana3"
    assert json.loads(active_path.read_text(encoding="utf-8")) == active
    assert (rig / "layer_results/gemini-nanobanana3.json").is_file()
    assert (rig / "layer_results/comfyui-seethrough.json").is_file()
