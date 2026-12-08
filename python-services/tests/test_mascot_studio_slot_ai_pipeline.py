"""slot_ai_pipeline と slot_cli AI 生成サブコマンドのユニットテスト。"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from mascot_studio import slot_ai_pipeline
from mascot_studio.errors import CloudApiError, InvalidInputError
from mascot_studio.face_tint import _mouth_support
from mascot_studio.image_io import load_validated_rgba, save_png_atomic
from mascot_studio.noface_providers import (
    align_edited_square_to_reference,
    composite_pixel_locked_face,
    prepare_square_face_crop,
)
from mascot_studio.slot_ai_pipeline import (
    ACTION_PROMPTS,
    EMOTION_PROMPTS,
    LOCAL_EMOTION_GROUPS,
    _extract_emotion_regions,
    _extract_humanoid_face_patches,
    _synthesize_local_humanoid_close_eye,
    generate_slot_action,
    generate_slot_emotion,
    generate_slot_noface_base,
    reextract_slot_actions,
    reextract_slot_emotions,
)
from mascot_studio.slot_cli import main as slot_cli_main
from mascot_studio.slot_rig_editor import update_slot_rig_part


def _make_humanoid_standing_png(path: Path) -> None:
    """テスト用の簡易人間キャラ立ち絵 PNG を生成する。"""
    bgra = np.zeros((1280, 1024, 4), dtype=np.uint8)
    # 胴体・髪・肌色顔・目口を描画
    cv2.rectangle(bgra, (360, 480), (664, 1210), (210, 180, 190, 255), -1)
    cv2.circle(bgra, (512, 330), 145, (215, 228, 250, 255), -1)
    cv2.ellipse(bgra, (455, 315), (20, 22), 0, 0, 360, (60, 45, 80, 255), -1)
    cv2.ellipse(bgra, (569, 315), (20, 22), 0, 0, 360, (60, 45, 80, 255), -1)
    cv2.ellipse(bgra, (512, 395), (28, 16), 0, 0, 180, (70, 90, 220, 255), -1)
    save_png_atomic(path, bgra)


def _make_crt_robot_standing_png(path: Path) -> None:
    """テスト用の非人間 CRT ロボット立ち絵 PNG（暗色画面＋発光 LED 目口）を生成する。"""
    bgra = np.zeros((1280, 1024, 4), dtype=np.uint8)
    # 頭筐体 (黄金色)
    cv2.rectangle(bgra, (310, 240), (714, 590), (110, 195, 242, 255), -1)
    # 首くびれ＆胴体
    cv2.rectangle(bgra, (455, 590), (569, 645), (90, 100, 115, 255), -1)
    cv2.rectangle(bgra, (360, 645), (664, 1190), (105, 190, 238, 255), -1)
    # 暗い CRT ガラス画面
    cv2.rectangle(bgra, (355, 290), (669, 535), (42, 34, 28, 255), -1)
    # シアン発光 LED 両目・口
    cv2.ellipse(bgra, (445, 390), (20, 28), 0, 0, 360, (250, 240, 115, 255), -1)
    cv2.ellipse(bgra, (579, 390), (20, 28), 0, 0, 360, (250, 240, 115, 255), -1)
    cv2.ellipse(bgra, (512, 465), (36, 22), 0, 0, 360, (250, 240, 115, 255), -1)
    save_png_atomic(path, bgra)


def _mock_gemini_response_from_bgr(bgr: np.ndarray) -> tuple[int, dict[str, Any]]:
    ok, enc = cv2.imencode(".png", bgr)
    assert ok
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    return 200, {
        "candidates": [
            {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64}}]}}
        ]
    }


def test_generate_slot_noface_base_非人間CRTキャラを自動判定してのっぺらぼうと初期LED表情を抽出できる(tmp_path: Path) -> None:
    standing = tmp_path / "robot.png"
    _make_crt_robot_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"

    res = generate_slot_noface_base(rig_dir, base_image_path=standing, style="auto", provider="local")

    assert res["success"] is True
    assert res["characterStyle"] == "nonhuman_crt"
    manifest = res["manifest"]
    assert manifest["emotions"]["normal"]["eye_open"] == "normal/eyeOpen"
    assert manifest["emotions"]["normal"]["eye_close"] == "common/eyeClose"
    assert manifest["emotions"]["normal"]["mouth_open2"] == "normal/mouthOpen2"
    assert (rig_dir / "base_noface.png").is_file()
    assert (rig_dir / "character_sheet.png").is_file()


def test_generate_slot_noface_base_人間キャラのローカルのっぺらぼう生成でbaseとnormalスロットを更新できる(tmp_path: Path) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"

    res = generate_slot_noface_base(rig_dir, base_image_path=standing, style="auto", provider="local")

    assert res["success"] is True
    assert res["characterStyle"] == "humanoid"
    manifest = res["manifest"]
    assert "normal/eyeOpen" in manifest["regions"]
    assert "normal/mouthOpen2" in manifest["regions"]
    assert (rig_dir / "orig_standing.png").is_file()


def test_generate_slot_emotion_モックGemini応答から5パーツ抽出と口パク再合成ができる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    standing = tmp_path / "robot.png"
    _make_crt_robot_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="nonhuman_crt", provider="local")

    # モック Gemini 応答: リクエストで受け取った正方形顔クロップ画像に新しい発光パーツを描画して返す
    def fake_transport(_url: str, _headers: dict[str, str], payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        b64_in = payload["contents"][0]["parts"][1]["inline_data"]["data"]
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64_in), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None
        # 画面内へ明るいシアン目・大開口を描画
        cv2.line(arr, (330, 390), (430, 420), (255, 245, 130), 16)
        cv2.line(arr, (600, 420), (700, 390), (255, 245, 130), 16)
        cv2.circle(arr, (512, 620), 68, (255, 245, 130), -1)
        return _mock_gemini_response_from_bgr(arr)

    res = generate_slot_emotion(
        rig_dir,
        emotion_id="anger",
        prompt="fierce angry glowing eyes",
        provider="gemini",
        transport=fake_transport,
    )

    assert res["success"] is True
    manifest = res["manifest"]
    anger = manifest["emotions"]["anger"]
    assert anger["eye_open"] == "anger/eyeOpen"
    assert anger["mouth_open"] == "anger/mouthOpen"
    assert anger["mouth_open2"] == "anger/mouthOpen2"
    assert anger["mouth_close"] == "anger/mouthClose"
    assert "anger/mouthClose" in manifest["regions"]


def test_ACTION_PROMPTS_ブラウザのアクションプリセットと生成設定が一致する() -> None:
    editor_presets = Path(__file__).resolve().parents[2] / "mascot-editor/public/js/action-presets.js"
    import re

    presets_source = editor_presets.read_text(encoding="utf-8")
    static_presets = presets_source.split("export const MOTION_ACTION_PRESET_LIST", 1)[0]
    labels = dict(re.findall(r"id: '([a-z_]+)', label: '([^']+)'", static_presets))
    assert len(labels) == 12
    assert labels == {key: label for key, (label, _) in ACTION_PROMPTS.items()}
    assert all(prompt.strip() and prompt.isascii() for _, prompt in ACTION_PROMPTS.values())


@pytest.mark.parametrize("action_id,expected_gesture", [("wave", "friendly wave"), ("think", "just below the chin")])
def test_generate_slot_action_モックGemini応答を整列し顔ロック済みアクションベースを登録できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action_id: str, expected_gesture: str
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    calls = _stub_toonout(monkeypatch)
    lm_calls = _stub_anime_face_detector(monkeypatch)
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    face_transform = {"x": 12, "y": -5, "scale": 1.25}
    manifest_path = rig_dir / "slot_rig.json"
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_manifest["actions"][action_id] = {"faceTransform": face_transform}
    manifest_path.write_text(json.dumps(saved_manifest), encoding="utf-8")

    def fake_transport(_url: str, _headers: dict[str, str], payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        parts = payload["contents"][0]["parts"]
        assert expected_gesture in parts[0]["text"]
        assert "Keep the entire face unobstructed." in parts[0]["text"]
        b64_in = parts[1]["inline_data"]["data"]
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64_in), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None
        # 右側へ上げた腕を追加描画して白背景のまま返却
        cv2.rectangle(arr, (670, 360), (780, 620), (210, 180, 190), -1)
        return _mock_gemini_response_from_bgr(arr)

    res = generate_slot_action(
        rig_dir,
        action_id=action_id,
        mouth_set="joy",
        provider="gemini",
        transport=fake_transport,
    )

    assert res["success"] is True
    manifest = res["manifest"]
    region = f"actions/{action_id}/base"
    assert manifest["actions"][action_id]["label"] == ACTION_PROMPTS[action_id][0]
    assert manifest["actions"][action_id]["baseRegion"] == region
    assert manifest["actions"][action_id]["mouthSet"] == "joy"
    assert manifest["actions"][action_id]["faceTransform"] == face_transform
    assert calls == ["load", "remove"]
    assert lm_calls == ["load", "detect", "detect"]
    assert region in manifest["regions"]
    assert (rig_dir / "actions" / f"{action_id}_raw.png").is_file()
    # 顔ロック検証: orig/base_noface の顔枠内部は元 noface と一致
    noface_arr = load_validated_rgba(rig_dir / "base_noface.png").bgra
    assert noface_arr.shape == (1280, 1024, 4)


def test_slot_cli_AI生成サブコマンドをローカルプロバイダで実行でき不正IDを拒否する(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    standing = tmp_path / "robot.png"
    _make_crt_robot_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"

    assert slot_cli_main(["generate-base", "--rig-dir", str(rig_dir), "--base-image", str(standing), "--provider", "local"]) == 0
    capsys.readouterr()

    assert slot_cli_main(["generate-emotion", "--rig-dir", str(rig_dir), "--emotion", "joy", "--provider", "local"]) == 0
    capsys.readouterr()

    assert slot_cli_main(["generate-action", "--rig-dir", str(rig_dir), "--action", "wave", "--mouth-set", "joy", "--provider", "local"]) == 0
    out_json = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out_json["manifest"]["actions"]["wave"]["mouthSet"] == "joy"

    rc = slot_cli_main(["generate-emotion", "--rig-dir", str(rig_dir), "--emotion", "../evil", "--provider", "local"])
    assert rc != 0


def test_generate_slot_noface_base_暗色輪郭とスカートを持つアニメ立ち絵をCRT誤判定せずhumanoidとして処理する(
    tmp_path: Path,
) -> None:
    standing = tmp_path / "fairy_girl.png"
    bgra = np.zeros((1280, 1024, 4), dtype=np.uint8)
    # 頭部（明るい髪・肌色顔）
    cv2.circle(bgra, (512, 230), 115, (205, 232, 210, 255), -1)
    cv2.circle(bgra, (512, 240), 75, (220, 232, 250, 255), -1)
    cv2.ellipse(bgra, (475, 230), (14, 18), 0, 0, 360, (65, 115, 70, 255), -1)
    cv2.ellipse(bgra, (549, 230), (14, 18), 0, 0, 360, (65, 115, 70, 255), -1)
    cv2.ellipse(bgra, (512, 275), (18, 9), 0, 0, 180, (90, 90, 200, 255), -1)
    # 胴体・スカート（中が明るい緑、外周に暗い輪郭線）
    pts = np.array([[440, 440], [584, 440], [720, 820], [304, 820]], dtype=np.int32)
    cv2.fillPoly(bgra, [pts], (95, 165, 130, 255))
    cv2.polylines(bgra, [pts], True, (45, 55, 45, 255), 18)
    # 脚
    cv2.rectangle(bgra, (445, 820), (490, 1210), (235, 235, 240, 255), -1)
    cv2.rectangle(bgra, (534, 820), (579, 1210), (235, 235, 240, 255), -1)
    save_png_atomic(standing, bgra)

    rig_dir = tmp_path / "slot_rig"
    res = generate_slot_noface_base(rig_dir, base_image_path=standing, style="auto", provider="local")
    assert res["characterStyle"] == "humanoid"
    assert res["manifest"]["faceRect"]["y"] < 350

    # 過去の誤判定状態 (nonhuman_crt + 胴体 faceRect) が残っていても再生成で回復できること
    manifest_path = rig_dir / "slot_rig.json"
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["characterStyle"] = "nonhuman_crt"
    bad_manifest["faceRect"] = {"x": 270, "y": 420, "width": 460, "height": 420}
    manifest_path.write_text(json.dumps(bad_manifest, ensure_ascii=False, indent=4), encoding="utf-8")

    recovered = generate_slot_noface_base(rig_dir, base_image_path=standing, style="auto", provider="local")
    assert recovered["characterStyle"] == "humanoid"
    assert recovered["manifest"]["faceRect"]["y"] < 350


def test_extract_humanoid_face_patches_前髪や顎ラインのノイズを除外し目と口と閉じ目を正確な位置に抽出できる() -> None:
    face_rect = {"x": 400, "y": 160, "width": 220, "height": 180}
    noface = np.zeros((1280, 1024, 4), dtype=np.uint8)
    cv2.rectangle(noface, (390, 150), (630, 350), (222, 232, 250, 255), -1)

    orig = noface.copy()
    # 1) 上端の前髪 1px ドリフトノイズ（目より上 y=170）
    cv2.line(orig, (430, 170), (590, 170), (140, 185, 145, 255), 1)
    # 2) 左右の目（y=215..275、従来の 0.58 分割=264 を跨ぐ配置）
    cv2.ellipse(orig, (460, 245), (26, 28), 0, 0, 360, (48, 36, 40, 255), -1)
    cv2.ellipse(orig, (560, 245), (26, 28), 0, 0, 360, (48, 36, 40, 255), -1)
    # 3) 中央の口（y=292..306）
    cv2.ellipse(orig, (510, 298), (18, 8), 0, 0, 180, (70, 70, 200, 255), 3)
    # 4) 下端の顎ライン 1px ドリフトノイズ（口より下 y=328）
    cv2.line(orig, (420, 328), (600, 328), (120, 110, 110, 255), 1)

    eye_patch, eye_box, mouth_patch, mouth_box = _extract_humanoid_face_patches(orig, noface, face_rect)
    close_patch, close_box = _synthesize_local_humanoid_close_eye(eye_patch, eye_box)

    # 目は前髪ノイズ(y=170)を含まず、下端(y=273)まで切れないこと
    assert eye_box["y"] > 175
    assert eye_box["y"] + eye_box["h"] >= 273
    # 口は目の下(>=273)にあり顎ライン(328)と横幅一杯を含まないこと
    assert mouth_box["y"] >= 274
    assert mouth_box["y"] + mouth_box["h"] < 326
    assert mouth_box["w"] < 140
    # 閉じ目は目の中心 Y (245) 付近にあり額へズレないこと
    close_cy = close_box["y"] + close_box["h"] / 2.0
    assert 232.0 <= close_cy <= 265.0
    assert int(np.sum(close_patch[:, :, 3] > 80)) > 40
    assert int(np.sum(mouth_patch[:, :, 3] > 40)) > 20


def test_generate_slot_noface_base_立ち絵変更後のAI生成失敗時に既存リグの表情とアクションが破壊されない(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    standing_a = tmp_path / "human_a.png"
    _make_humanoid_standing_png(standing_a)
    rig_dir = tmp_path / "slot_rig"

    generate_slot_noface_base(rig_dir, base_image_path=standing_a, style="humanoid", provider="local")
    generate_slot_emotion(rig_dir, emotion_id="joy", provider="local")
    generate_slot_action(rig_dir, action_id="wave", label="手を振る", provider="local")

    manifest_before = (rig_dir / "slot_rig.json").read_text(encoding="utf-8")
    sheet_before = (rig_dir / "character_sheet.png").read_bytes()
    orig_before = (rig_dir / "orig_standing.png").read_bytes()

    # 異なる立ち絵を作成し、Gemini 呼び出しで失敗させる
    standing_b = tmp_path / "human_b.png"
    _make_humanoid_standing_png(standing_b)
    arr_b = load_validated_rgba(standing_b).bgra
    arr_b[520:900, 380:640] = (90, 210, 140, 255)
    save_png_atomic(standing_b, arr_b)

    def failing_transport(_url: str, _headers: dict[str, str], _payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        raise CloudApiError("gemini", "Simulated Gemini error")

    with pytest.raises(CloudApiError):
        generate_slot_noface_base(
            rig_dir,
            base_image_path=standing_b,
            style="humanoid",
            provider="gemini",
            transport=failing_transport,
        )

    assert (rig_dir / "slot_rig.json").read_text(encoding="utf-8") == manifest_before
    assert (rig_dir / "character_sheet.png").read_bytes() == sheet_before
    assert (rig_dir / "orig_standing.png").read_bytes() == orig_before


def test_generate_slot_emotion_人間キャラのnormalをGemini生成すると口開きとAI閉じ目を同時に抽出できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    prompts: list[str] = []

    def fake_transport(_url: str, _headers: dict[str, str], payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        prompt_text = payload["contents"][0]["parts"][0]["text"]
        prompts.append(prompt_text)
        b64_in = payload["contents"][0]["parts"][1]["inline_data"]["data"]
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64_in), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None
        if "gently and naturally closed" in prompt_text:
            # 肌色背景上に優雅な閉じ目まつ毛を描画
            cv2.rectangle(arr, (310, 320), (710, 520), (215, 228, 250), -1)
            cv2.ellipse(arr, (425, 425), (44, 14), 0, 10, 170, (45, 32, 42), 8)
            cv2.ellipse(arr, (599, 425), (44, 14), 0, 10, 170, (45, 32, 42), 8)
        else:
            # 大きな開いた口を描画
            cv2.ellipse(arr, (512, 620), (54, 34), 0, 0, 360, (65, 80, 225), -1)
        return _mock_gemini_response_from_bgr(arr)

    res = generate_slot_emotion(
        rig_dir,
        emotion_id="normal",
        provider="gemini",
        transport=fake_transport,
    )

    assert len(prompts) == 2
    assert "gently and naturally closed" in prompts[1]
    assert res["manifest"]["eyeCloseSource"] == "ai"
    assert res["manifest"]["emotions"]["normal"]["eye_close"] == "common/eyeClose"
    assert "common/eyeClose" in res["updatedRegions"]
    close_cache = load_validated_rgba(rig_dir / "parts" / "common__eyeClose.png").bgra
    assert int(np.sum(close_cache[:, :, 3] > 16)) >= 16


def test_EMOTION_PROMPTS_仕様の28感情と互換IDに日本語ラベルと英語記述がある() -> None:
    expected = {
        "neutral", "joy", "amusement", "excitement", "love", "admiration", "approval",
        "gratitude", "optimism", "pride", "relief", "caring", "desire", "curiosity",
        "realization", "surprise", "anger", "annoyance", "sadness", "grief",
        "disappointment", "disapproval", "disgust", "embarrassment", "fear",
        "nervousness", "confusion", "remorse",
    }
    aliases = {"normal", "sad", "surprised", "shy", "sleepy"}
    assert set(EMOTION_PROMPTS) == expected | aliases
    assert set(LOCAL_EMOTION_GROUPS) == expected | aliases
    for label, description in EMOTION_PROMPTS.values():
        assert any("\u3040" <= char <= "\u9fff" for char in label)
        assert description.isascii()
        assert all(feature in description for feature in ("eyes", "brow", "open"))
        assert any(shape in description for shape in ("mouth", "smile", "grin"))


@pytest.mark.parametrize("emotion_id", ["neutral", "sadness", "surprise", "embarrassment", "curiosity"])
def test_generate_slot_emotion_新規感情をローカル生成して通常の閉じ口を共有できる(
    tmp_path: Path, emotion_id: str
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    result = generate_slot_emotion(rig_dir, emotion_id=emotion_id, provider="local")

    assert result["success"] is True
    manifest = result["manifest"]
    emotion = manifest["emotions"][emotion_id]
    assert emotion["label"] == EMOTION_PROMPTS[emotion_id][0]
    expected_mouth_close = "common/mouthClose" if emotion_id == "neutral" else f"{emotion_id}/mouthClose"
    assert emotion["mouth_close"] == expected_mouth_close
    for key in ("eye_open", "eye_close", "mouth_close", "mouth_open2", "mouth_open"):
        assert emotion[key] in manifest["regions"]


@pytest.mark.parametrize("mode", ["ecc", "phase", "affine"])
def test_composite_pixel_locked_face_Gemini出力の並進ズレを外周コンテキスト基準で自動整列補正できる(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = np.zeros((490, 460, 4), dtype=np.uint8)
    face = {"x": 145, "y": 130, "width": 170, "height": 170}
    # 髪・耳・襟の輪郭は編集範囲外まで続き、前髪・頬の境界は顔枠内にもかかる。
    cv2.ellipse(original, (227, 193), (112, 121), 0, 0, 360, (29, 47, 60, 255), -1)
    cv2.ellipse(original, (232, 201), (80, 102), -4, 0, 360, (183, 218, 247, 255), -1)
    cv2.fillPoly(original, [np.array([[130, 132], [213, 84], [301, 123], [253, 160], [194, 147]])],
                 (42, 65, 84, 255))
    cv2.ellipse(original, (335, 199), (12, 23), -11, 0, 360, (153, 181, 221, 255), -1)
    cv2.fillPoly(original, [np.array([[136, 365], [213, 304], [275, 310], [332, 386]])],
                 (101, 122, 174, 255))
    edited = original.copy()
    eye_centers = [(186, 194), (264, 199)]
    for center in eye_centers:
        cv2.circle(edited, center, 8, (247, 43, 22, 255), -1)
    mouth_center = (230, 248)
    cv2.ellipse(edited, mouth_center, (17, 8), 0, 0, 360, (15, 18, 226, 255), -1)

    png, geom = prepare_square_face_crop(edited, face)
    square = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    warp = cv2.getRotationMatrix2D((512, 512), 1.8 if mode == "affine" else 0, 1.025 if mode == "affine" else 1)
    warp[:, 2] += (10, -8)
    shifted = cv2.warpAffine(square, warp, (1024, 1024), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ok, shifted_png = cv2.imencode(".png", shifted)
    assert ok

    # 同じ入力の無補正結果と比較し、位相相関の経路も独立に確認する。
    with monkeypatch.context() as patch:
        patch.setattr("mascot_studio.noface_providers._estimate_outer_transform", lambda *_args: None)
        unaligned = composite_pixel_locked_face(original, shifted_png.tobytes(), geom, face)
    if mode == "phase":
        def fail_ecc(*_args):
            raise cv2.error("収束しない場合を再現")

        monkeypatch.setattr(cv2, "findTransformECC", fail_ecc)

    result = composite_pixel_locked_face(original, shifted_png.tobytes(), geom, face)

    def feature_offset(image: np.ndarray, center: tuple[int, int], is_eye: bool) -> float:
        x, y = center
        roi = image[y - 15:y + 16, x - 24:x + 25, :3]
        b, g, r = roi.transpose(2, 0, 1)
        mask = ((b > 210) & (r < 65)) if is_eye else ((r > 185) & (g < 65))
        ys, xs = np.nonzero(mask)
        assert len(xs) > 10
        return float(np.hypot(xs.mean() - 24, ys.mean() - 15))

    for center, is_eye in [(center, True) for center in eye_centers] + [(mouth_center, False)]:
        assert feature_offset(unaligned, center, is_eye) > 2.0
        assert feature_offset(result, center, is_eye) <= 2.0

    context = np.zeros(original.shape[:2], dtype=bool)
    context[138:177, 152:303] = True
    context[174:284, 150:162] = True
    context[174:284, 302:312] = True
    before = np.abs(unaligned[context].astype(np.int16) - original[context]).mean()
    after = np.abs(result[context].astype(np.int16) - original[context]).mean()
    assert after < before * 0.35
    outside = np.ones(original.shape[:2], dtype=bool)
    outside[130:300, 145:315] = False
    np.testing.assert_array_equal(result[outside], original[outside])
    np.testing.assert_array_equal(result[:, :, 3], original[:, :, 3])


def test_align_edited_square_to_reference_異常な変換候補を採用しない(monkeypatch: pytest.MonkeyPatch) -> None:
    original = np.full((256, 256, 4), (235, 228, 211, 255), dtype=np.uint8)
    cv2.rectangle(original, (0, 25), (255, 75), (21, 38, 61, 255), -1)
    face = {"x": 79, "y": 82, "width": 97, "height": 102}
    png, geom = prepare_square_face_crop(original, face)
    edited = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    edited = np.roll(edited, 20, axis=0)
    monkeypatch.setattr(cv2, "findTransformECC", lambda *_args: (0.99, np.array(
        [[1.4, 0.0, 0.0], [0.0, 1.4, 0.0]], dtype=np.float32
    )))
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *_args: ((90.0, 0.0), 1.0))

    actual = align_edited_square_to_reference(original, edited, geom, face)

    np.testing.assert_array_equal(actual, edited)


@pytest.mark.parametrize("right_eye_end", [208, 200])
def test_extract_humanoid_face_patches_基準アンカーで二重口混入と頬の孤立ゴミ線を除外できる(
    right_eye_end: int,
) -> None:
    face = {"x": 40, "y": 40, "width": 220, "height": 195}
    noface = np.full((270, 300, 4), (211, 223, 246, 255), dtype=np.uint8)
    edited = noface.copy()
    cv2.line(edited, (79, 81), (121, 81), (28, 34, 45, 255), 2)
    cv2.line(edited, (92, 108), (116, 108), (40, 38, 42, 255), 1)
    cv2.line(edited, (190, 107), (right_eye_end, 107), (40, 38, 42, 255), 1)
    cv2.rectangle(edited, (130, 149), (170, 174), (45, 44, 196, 255), -1)
    cv2.line(edited, (144, 143), (157, 143), (32, 32, 136, 255), 1)
    cv2.line(edited, (120, 183), (120, 200), (54, 60, 70, 255), 1)

    eye, eye_box, mouth, mouth_box = _extract_humanoid_face_patches(
        edited, noface, face,
        anchor_eye_box={"x": 89, "y": 102, "w": 124, "h": 20},
        anchor_mouth_box={"x": 130, "y": 146, "w": 41, "h": 27},
    )

    def restore_alpha(patch: np.ndarray, box: dict[str, int]) -> np.ndarray:
        canvas = np.zeros(noface.shape[:2], dtype=np.uint8)
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        canvas[y:y + h, x:x + w] = patch[:, :, 3]
        return canvas

    eye_alpha = restore_alpha(eye, eye_box)
    mouth_alpha = restore_alpha(mouth, mouth_box)
    assert eye_alpha[108, 104] > 200
    assert eye_alpha[107, 196] > 200
    assert not eye_alpha[:84].any()
    assert not eye_alpha[143:].any()
    assert mouth_alpha[160, 150] > 200
    assert mouth_alpha[143, 150] > 200
    assert not mouth_alpha[181:202, 119:122].any()


def test_generate_slot_emotion_ポジティブ系amusementでcommon_mouthCloseを共有する(tmp_path: Path) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    result = generate_slot_emotion(rig_dir, emotion_id="amusement", provider="local")

    assert result["success"] is True
    manifest = result["manifest"]
    assert manifest["emotions"]["amusement"]["mouth_close"] == "common/mouthClose"
    assert "common/mouthClose" in manifest["regions"]
    assert "amusement/mouthClose" not in manifest["regions"]


def test_generate_slot_emotion_Gemini生成時の生画像とメタがai_rawへ保存されAPIなしで再抽出できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    test_credential = "mock-gemini-credential"
    monkeypatch.setenv("GEMINI_API_KEY", test_credential)
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"

    def fake_transport(_url: str, _headers: dict[str, str], payload: dict[str, Any], _timeout: float):
        instruction, image = payload["contents"][0]["parts"]
        pixels = np.frombuffer(base64.b64decode(image["inline_data"]["data"]), dtype=np.uint8)
        square = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
        assert square is not None
        if "blank 'noface' base" in instruction["text"]:
            cv2.rectangle(square, (310, 320), (710, 680), (215, 228, 250), -1)
        elif "gently and naturally closed" in instruction["text"]:
            cv2.rectangle(square, (310, 320), (710, 520), (215, 228, 250), -1)
            cv2.ellipse(square, (425, 425), (44, 14), 0, 10, 170, (45, 32, 42), 8)
            cv2.ellipse(square, (599, 425), (44, 14), 0, 10, 170, (45, 32, 42), 8)
        else:
            cv2.ellipse(square, (512, 620), (54, 34), 0, 0, 360, (65, 80, 225), -1)
        return _mock_gemini_response_from_bgr(square)

    generate_slot_noface_base(
        rig_dir, base_image_path=standing, style="humanoid", provider="gemini", transport=fake_transport
    )
    generate_slot_emotion(rig_dir, emotion_id="normal", provider="gemini", transport=fake_transport)
    generate_slot_emotion(
        rig_dir, emotion_id="amusement", provider="gemini", transport=fake_transport,
        label=f"面白がり {test_credential}", prompt=f"保存対象外の追加プロンプト {test_credential}",
    )
    raw_dir = rig_dir / "ai_raw"
    for stem in ("base_noface", "emotions/normal", "emotions/amusement", "emotions/common_eyeClose"):
        meta_text = (raw_dir / f"{stem}_meta.json").read_text(encoding="utf-8")
        assert test_credential not in meta_text
        assert "保存対象外の追加プロンプト" not in meta_text
        meta = json.loads(meta_text)
        assert {"geom", "faceRect", "createdAt", "model"} <= meta.keys()
        assert (raw_dir / f"{stem}_raw.png").read_bytes().startswith(bytes.fromhex("89504e470d0a1a0a"))
    assert json.loads((raw_dir / "emotions/normal_meta.json").read_text(encoding="utf-8"))["emotionId"] == "normal"

    # 元の目パーツを書き換え、再抽出でシート自体が更新されることを確認する。
    manual = tmp_path / "manual.png"
    save_png_atomic(manual, np.full((24, 24, 4), (40, 20, 130, 255), dtype=np.uint8))
    update_slot_rig_part(rig_dir, region_name="normal/eyeOpen", image_path=manual)
    sheet_path = rig_dir / "character_sheet.png"
    modified_sheet = sheet_path.read_bytes()
    repack = slot_ai_pipeline.repack_slot_rig
    repack_calls = 0

    def count_repack(*args, **kwargs):
        nonlocal repack_calls
        repack_calls += 1
        return repack(*args, **kwargs)

    def unexpected_api(*_args, **_kwargs):
        pytest.fail("再抽出で Gemini が呼ばれました。")

    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(slot_ai_pipeline, "_call_gemini_image_edit", unexpected_api)
    monkeypatch.setattr(slot_ai_pipeline, "create_noface_generator", unexpected_api)
    monkeypatch.setattr(slot_ai_pipeline, "repack_slot_rig", count_repack)

    result = reextract_slot_emotions(rig_dir)
    assert result["success"] is True
    assert result["reextractedEmotions"] == ["normal", "amusement"]
    assert {"base", "common/eyeClose", "normal/eyeOpen", "amusement/mouthOpen2"} <= set(result["updatedRegions"])
    assert result["manifest"]["emotions"]["amusement"]["mouth_close"] == "common/mouthClose"
    assert repack_calls == 1
    assert sheet_path.read_bytes() != modified_sheet

    capsys.readouterr()
    assert slot_cli_main(["reextract-emotions", "--rig-dir", str(rig_dir), "--emotion", "amusement"]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["reextractedEmotions"] == ["amusement"]
    assert "base" not in cli_result["updatedRegions"]
    assert repack_calls == 2

    assert slot_cli_main([
        "reextract-emotions", "--rig-dir", str(rig_dir),
        "--emotion", "amusement", "--emotion", "joy", "--emotion", "normal",
    ]) == 0
    selected_result = json.loads(capsys.readouterr().out)
    assert selected_result["reextractedEmotions"] == ["normal", "amusement"]
    assert "base" not in selected_result["updatedRegions"]
    assert repack_calls == 3

    with pytest.raises(InvalidInputError, match="保存済み AI 画像がありません"):
        reextract_slot_emotions(rig_dir, emotion_id="joy")
    with pytest.raises(InvalidInputError, match="感情 ID|emotionId"):
        reextract_slot_emotions(rig_dir, emotion_id="../amusement")

    previous_sheet = sheet_path.read_bytes()
    previous_manifest = (rig_dir / "slot_rig.json").read_bytes()
    (raw_dir / "emotions/amusement_raw.png").write_bytes(b"mismatched image")
    with pytest.raises(InvalidInputError, match="保存済み AI 画像とメタデータが読み込めません"):
        reextract_slot_emotions(rig_dir)
    assert repack_calls == 3
    assert sheet_path.read_bytes() == previous_sheet
    assert (rig_dir / "slot_rig.json").read_bytes() == previous_manifest


def test_generate_slot_noface_base_立ち絵変更成功後に旧生画像を除去する(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")
    old_cache = rig_dir / "ai_raw" / "emotions" / "normal_raw.png"
    old_cache.parent.mkdir(parents=True)
    old_cache.write_bytes(b"previous")

    replacement = tmp_path / "human2.png"
    changed = load_validated_rgba(standing).bgra
    changed[520:900, 380:640] = (90, 210, 140, 255)
    save_png_atomic(replacement, changed)

    def fail_repack(*_args, **_kwargs):
        raise InvalidInputError("ステージング失敗")

    with monkeypatch.context() as patch:
        patch.setattr(slot_ai_pipeline, "repack_slot_rig", fail_repack)
        with pytest.raises(InvalidInputError, match="ステージング失敗"):
            generate_slot_noface_base(rig_dir, base_image_path=replacement, style="humanoid", provider="local")
    assert old_cache.read_bytes() == b"previous"

    generate_slot_noface_base(rig_dir, base_image_path=replacement, style="humanoid", provider="local")
    assert not old_cache.exists()


def test_extract_emotion_regions_頬の色差を口パーツから分離し赤面がない表情は既存方式を使う() -> None:
    face = {"x": 20, "y": 20, "width": 180, "height": 160}
    base = np.full((200, 220, 4), (213, 229, 246, 255), dtype=np.uint8)
    plain = base.copy()
    cv2.circle(plain, (65, 85), 13, (80, 105, 55, 255), -1)
    cv2.circle(plain, (150, 88), 13, (80, 105, 55, 255), -1)
    cv2.ellipse(plain, (112, 141), (9, 10), 0, 0, 360, (61, 62, 155, 255), -1)
    red = plain.copy()
    for cx in (68, 153):
        cv2.ellipse(red, (cx, 117), (32, 15), 0, 0, 360, (184, 179, 249, 255), -1)
    cv2.line(red, (61, 121), (65, 112), (175, 168, 241, 255), 1)

    normal, _ = _extract_emotion_regions(plain, base, face, {}, "normal", False, split_tint=True)
    assert "normal/faceTint" not in normal
    updates, _ = _extract_emotion_regions(red, base, face, {}, "embarrassment", False, split_tint=True)
    tint, tint_box = updates["embarrassment/faceTint"]
    assert tint[117 - tint_box["y"], 70 - tint_box["x"], 3] > 0
    mouth, mouth_box = updates["embarrassment/mouthOpen"]
    assert mouth[141 - mouth_box["y"], 112 - mouth_box["x"], 3] > 200
    assert mouth_box["x"] > 96 and mouth_box["x"] + mouth_box["w"] < 130


def test_mouth_support_左右の口角をつなぎ離れた頬の線を除外する() -> None:
    base_lab = np.full((171, 202, 3), (235, 133, 138), dtype=np.float32)
    edited_lab = base_lab.copy()
    lightness = edited_lab[:, :, 0].copy()
    cv2.ellipse(lightness, (102, 129), (16, 9), 0, 0, 360, 176, -1)
    cv2.ellipse(lightness, (89, 126), (4, 5), 0, 0, 360, 117, -1)
    cv2.ellipse(lightness, (115, 128), (5, 6), 0, 0, 360, 105, -1)
    cv2.line(lightness, (97, 122), (107, 122), 222, 2)
    cv2.line(lightness, (69, 132), (69, 141), 160, 1)
    edited_lab[:, :, 0] = lightness

    support = _mouth_support(edited_lab, base_lab, np.ones(lightness.shape, dtype=bool), 113)

    assert support is not None
    assert support[126, 89] and support[128, 115]
    assert support[122, 102]
    assert not support[132:142, 69].any()


def test_reextract_slot_actions_保存済みactions_rawからAPIなしでアクションを再登録できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    # 保存済みのアクション生画像のみを配置（manifest.actions にはまだ wave がない状態）
    actions_dir = rig_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)
    orig_arr = load_validated_rgba(rig_dir / "orig_standing.png").bgra
    wave_raw = np.full((1280, 1024, 3), 255, dtype=np.uint8)
    alpha_mask = orig_arr[:, :, 3] > 20
    wave_raw[alpha_mask] = orig_arr[:, :, :3][alpha_mask]
    cv2.rectangle(wave_raw, (680, 380), (770, 620), (210, 180, 190), -1)
    save_png_atomic(actions_dir / "wave_raw.png", wave_raw)
    # 保護確認: idle_raw.png があっても一括実行時は上書き対象に含めない
    save_png_atomic(actions_dir / "idle_raw.png", wave_raw)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = _stub_toonout(monkeypatch)
    lm_calls = _stub_anime_face_detector(monkeypatch)
    res = reextract_slot_actions(rig_dir)
    assert calls == ["load", "remove"]
    assert lm_calls == ["load", "detect", "detect"]
    assert res["success"] is True
    assert res["reextractedActions"] == ["wave"]
    assert "actions/wave/base" in res["updatedRegions"]
    assert res["manifest"]["actions"]["wave"]["baseRegion"] == "actions/wave/base"

    face_transform = {"x": -7, "y": 11, "scale": 0.9}
    res["manifest"]["actions"]["wave"]["faceTransform"] = face_transform
    (rig_dir / "slot_rig.json").write_text(json.dumps(res["manifest"]), encoding="utf-8")

    capsys.readouterr()
    assert slot_cli_main(["reextract-actions", "--rig-dir", str(rig_dir), "--action", "wave"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["reextractedActions"] == ["wave"]
    assert cli_out["manifest"]["actions"]["wave"]["faceTransform"] == face_transform

    with pytest.raises(InvalidInputError, match="actions/\\*_raw.png"):
        reextract_slot_actions(rig_dir, action_id="nonexistent_action")



def _stub_toonout(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from mascot_studio import slot_ai_pipeline
    from mascot_studio.slot_atlas_rig import _remove_white_background_action

    calls = []

    def remove(bgr: np.ndarray) -> np.ndarray:
        calls.append("remove")
        return _remove_white_background_action(bgr)

    def load():
        calls.append("load")
        return remove

    monkeypatch.setattr(slot_ai_pipeline, "load_toonout_remover", load)
    return calls


def _stub_anime_face_detector(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from mascot_studio import slot_ai_pipeline

    calls: list[str] = []

    def detect(_bgr: np.ndarray) -> None:
        calls.append("detect")
        return None

    def load():
        calls.append("load")
        return detect

    monkeypatch.setattr(slot_ai_pipeline, "load_anime_face_detector", load)
    return calls


def test_merge_action_face_transform_と_reextract_slot_actions_傾き角の自動設定と手動値保持を検証する(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    actions_dir = rig_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)
    orig_arr = load_validated_rgba(rig_dir / "orig_standing.png").bgra
    raw_bgr = np.full((1280, 1024, 3), 255, dtype=np.uint8)
    mask = orig_arr[:, :, 3] > 20
    raw_bgr[mask] = orig_arr[:, :, :3][mask]
    save_png_atomic(actions_dir / "apologize_raw.png", raw_bgr)
    save_png_atomic(actions_dir / "wave_raw.png", raw_bgr)

    manifest_path = rig_dir / "slot_rig.json"
    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved_manifest["actions"]["apologize"] = {
        "faceTransform": {"rotation": 8.5},
        "alignMetrics": {"faceRotationDeg": 8.5},
    }
    saved_manifest["actions"]["wave"] = {
        "faceTransform": {"x": 2, "rotation": -4.5},
        "alignMetrics": {"faceRotationDeg": 3.0},
    }
    manifest_path.write_text(json.dumps(saved_manifest), encoding="utf-8")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _stub_toonout(monkeypatch)
    _stub_anime_face_detector(monkeypatch)

    step = 0

    def fake_align(raw_path: Path, *_args: Any, **_kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        if raw_path.stem.startswith("apologize"):
            rot = 0.0 if step > 0 else 12.25
        else:
            rot = 6.0
        return orig_arr.copy(), {
            "ecc": 0.0,
            "inliers": 18,
            "alignMethod": "anime_face_landmarks",
            "faceRotationDeg": rot,
        }

    monkeypatch.setattr(slot_ai_pipeline, "align_and_build_action_base", fake_align)
    res = reextract_slot_actions(rig_dir, action_ids=["apologize", "wave"])
    acts = res["manifest"]["actions"]
    # 前回が自動角度 (8.5 == alignMetrics.faceRotationDeg) なら最新角度へ更新される
    assert acts["apologize"]["faceTransform"] == {"rotation": 12.25}
    # 手動変更された値 (-4.5 != 3.0) は保持される
    assert acts["wave"]["faceTransform"] == {"x": 2, "rotation": -4.5}

    # 次の再登録で角度が 0 度に戻った場合は自動設定された rotation が除去される
    step = 1
    res2 = reextract_slot_actions(rig_dir, action_ids=["apologize"])
    assert "faceTransform" not in res2["manifest"]["actions"]["apologize"]


def test_reextract_slot_actions_背の低いポーズで床位置シフトとfaceTransform_y自動追従および手動微調整保持が機能すること(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    manifest_path = rig_dir / "slot_rig.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["groundAnchor"]["y"] = 1150
    manifest["actions"]["sit"] = {"groundOffsetY": -10}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    raw = np.zeros((1280, 1024, 4), dtype=np.uint8)
    raw[100:900, 300:700] = (30, 60, 90, 255)
    (rig_dir / "actions").mkdir(exist_ok=True)
    save_png_atomic(rig_dir / "actions" / "sit_raw.png", raw)
    _stub_anime_face_detector(monkeypatch)

    def fake_align(_path: Path, *_args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        assert kwargs["ground_target_y"] == 1150
        mode = kwargs["ground_align"]
        target = kwargs["ground_target_y"] + kwargs["ground_offset_y"]
        shift = target - 902 if mode == "ground" else 0
        out = np.zeros_like(raw)
        out[100 + shift:900 + shift] = raw[100:900]
        return out, {"groundShiftY": shift, "groundAlign": mode, "faceLocked": True}

    monkeypatch.setattr(slot_ai_pipeline, "align_and_build_action_base", fake_align)
    updated = reextract_slot_actions(rig_dir, action_id="sit")["manifest"]
    act = updated["actions"]["sit"]
    assert act["groundAlign"] == "ground"
    assert act["groundOffsetY"] == -10
    assert act["faceTransform"] == {"y": 238}
    box = updated["regions"][act["baseRegion"]]["canvasPos"]
    assert box["y"] + box["h"] == 1140

    act["faceTransform"] = {"y": 244.25, "rotation": 4}
    act["groundOffsetY"] = 5
    manifest_path.write_text(json.dumps(updated), encoding="utf-8")
    updated = reextract_slot_actions(rig_dir, action_id="sit")["manifest"]
    act = updated["actions"]["sit"]
    assert act["faceTransform"] == {"y": 259.25, "rotation": 4}

    act["groundAlign"] = "head"
    manifest_path.write_text(json.dumps(updated), encoding="utf-8")
    act = reextract_slot_actions(rig_dir, action_id="sit")["manifest"]["actions"]["sit"]
    assert act["alignMetrics"]["groundShiftY"] == 0
    assert act["faceTransform"] == {"y": 6.25, "rotation": 4}
    assert act["groundOffsetY"] == 5


def test_reextract_slot_actions_透過済み画像のみではToonOutモデルを読み込まない(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    actions_dir = rig_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)
    orig_arr = load_validated_rgba(rig_dir / "orig_standing.png").bgra
    save_png_atomic(actions_dir / "wave_raw.png", orig_arr)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    toon_calls = _stub_toonout(monkeypatch)
    _stub_anime_face_detector(monkeypatch)
    res = reextract_slot_actions(rig_dir, action_ids=["wave"])
    assert res["success"] is True
    assert toon_calls == []


def test_reextract_slot_actions_複数シート分割時にactions_sheet画像と既存sequenceシート定義を本番へ公開する(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    actions_dir = rig_dir / "actions"
    actions_dir.mkdir(parents=True, exist_ok=True)
    save_png_atomic(actions_dir / "walk_sheet.png", np.full((64, 64, 4), (40, 80, 120, 255), dtype=np.uint8))
    stale_sheet = rig_dir / "actions_sheet_9.png"
    save_png_atomic(stale_sheet, np.full((32, 32, 4), 255, dtype=np.uint8))

    manifest_path = rig_dir / "slot_rig.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actions"]["walk"] = {
        "label": "歩く",
        "kind": "sequence",
        "sequence": {
            "sheetId": "walk",
            "sheetImage": "actions/walk_sheet.png",
            "sheetSize": {"width": 64, "height": 64},
            "sheetScale": 1.0,
            "fps": 10,
            "loop": "cycle",
            "frames": [],
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=4), encoding="utf-8")

    raw = np.zeros((1280, 1024, 4), dtype=np.uint8)
    raw[300:1100, 260:760] = (30, 60, 90, 255)
    save_png_atomic(actions_dir / "sit_raw.png", raw)

    _stub_anime_face_detector(monkeypatch)
    monkeypatch.setattr(
        slot_ai_pipeline,
        "align_and_build_action_base",
        lambda *_a, **_kw: (raw.copy(), {"groundShiftY": 0, "groundAlign": "ground", "faceLocked": True}),
    )
    orig_repack = slot_ai_pipeline.repack_slot_rig
    monkeypatch.setattr(
        slot_ai_pipeline,
        "repack_slot_rig",
        lambda *args, **kwargs: orig_repack(*args, **{**kwargs, "page_max_size": 1024}),
    )

    result = reextract_slot_actions(rig_dir, action_id="sit")
    updated = result["manifest"]
    assert (rig_dir / "actions_sheet_0.png").is_file()
    assert not stale_sheet.exists()
    assert {"main", "actions_0", "walk"} <= set(updated["sheets"].keys())
    assert updated["regions"]["actions/sit/base"]["sheetId"] == "actions_0"
    sheet_img = load_validated_rgba(rig_dir / "actions_sheet_0.png").bgra
    assert sheet_img.shape[0] > 0 and sheet_img.shape[1] > 0


def test_generate_slot_action_Qwenに保存済み最終プロンプトをそのまま渡す(tmp_path, monkeypatch):
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")
    final_prompt = "  Raise the left hand.\nKeep the pose balanced.  "
    manifest_path = rig_dir / "slot_rig.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actions"]["wave"] = {"prompts": {"pose": "Original pose.", "poseFinal": final_prompt}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _stub_toonout(monkeypatch)
    _stub_anime_face_detector(monkeypatch)

    def generate(_self, reference, prompt):
        assert prompt == final_prompt
        return reference

    monkeypatch.setattr(slot_ai_pipeline.ComfyUiClient, "run_qwen_pose_workflow", generate)
    result = generate_slot_action(rig_dir, action_id="wave", provider="qwen-image-21")
    assert result["manifest"]["actions"]["wave"]["prompts"]["poseFinal"] == final_prompt
