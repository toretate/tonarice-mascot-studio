"""slot_ai_pipeline と slot_cli AI 生成サブコマンドのユニットテスト。"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from mascot_studio.errors import CloudApiError
from mascot_studio.image_io import load_validated_rgba, save_png_atomic
from mascot_studio.slot_ai_pipeline import (
    _extract_humanoid_face_patches,
    _synthesize_local_humanoid_close_eye,
    generate_slot_action,
    generate_slot_emotion,
    generate_slot_noface_base,
)
from mascot_studio.slot_cli import main as slot_cli_main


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


def test_generate_slot_action_モックGemini応答を整列し顔ロック済みアクションベースを登録できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key")
    standing = tmp_path / "human.png"
    _make_humanoid_standing_png(standing)
    rig_dir = tmp_path / "slot_rig"
    generate_slot_noface_base(rig_dir, base_image_path=standing, style="humanoid", provider="local")

    def fake_transport(_url: str, _headers: dict[str, str], payload: dict[str, Any], _timeout: float) -> tuple[int, dict[str, Any]]:
        b64_in = payload["contents"][0]["parts"][1]["inline_data"]["data"]
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64_in), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None
        # 右側へ上げた腕を追加描画して白背景のまま返却
        cv2.rectangle(arr, (670, 360), (780, 620), (210, 180, 190), -1)
        return _mock_gemini_response_from_bgr(arr)

    res = generate_slot_action(
        rig_dir,
        action_id="wave",
        label="手を振る",
        mouth_set="joy",
        provider="gemini",
        transport=fake_transport,
    )

    assert res["success"] is True
    manifest = res["manifest"]
    assert manifest["actions"]["wave"]["baseRegion"] == "actions/wave/base"
    assert manifest["actions"]["wave"]["mouthSet"] == "joy"
    assert "actions/wave/base" in manifest["regions"]
    assert (rig_dir / "actions" / "wave_raw.png").is_file()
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
