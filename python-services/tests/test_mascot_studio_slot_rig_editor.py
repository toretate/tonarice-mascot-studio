"""slot_rig_editor と slot_cli のユニットテスト。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from mascot_studio.errors import InvalidInputError
from mascot_studio.image_io import save_png_atomic
from mascot_studio.slot_cli import main as slot_cli_main
from mascot_studio.slot_rig_editor import (
    init_empty_slot_rig,
    repack_slot_rig,
    resynthesize_emotion_mouths,
    update_slot_rig_part,
)


def _make_standing_png(path: Path) -> None:
    """テスト用の簡易立ち絵 PNG を生成する。"""
    bgra = np.zeros((768, 512, 4), dtype=np.uint8)
    cv2.rectangle(bgra, (150, 80), (362, 720), (220, 200, 180, 255), -1)
    cv2.circle(bgra, (256, 190), 90, (240, 225, 210, 255), -1)
    save_png_atomic(path, bgra)


def _make_part_png(path: Path, color: tuple[int, int, int, int], w: int = 80, h: int = 44) -> None:
    """テスト用の表情パーツまたはポーズ PNG を生成する。"""
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.ellipse(bgra, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, color, -1)
    save_png_atomic(path, bgra)


def test_init_empty_slot_rig_立ち絵から最小スロットリグを生成できる(tmp_path: Path) -> None:
    base_png = tmp_path / "standing.png"
    _make_standing_png(base_png)
    rig_dir = tmp_path / "slot_rig"

    manifest = init_empty_slot_rig(rig_dir, base_image_path=base_png, name="テスト猫ロボ")

    assert (rig_dir / "slot_rig.json").is_file()
    assert (rig_dir / "character_sheet.png").is_file()
    assert {p.name for p in rig_dir.iterdir() if p.is_file()} == {
        "character_sheet.png",
        "orig_standing.png",
        "slot_rig.json",
    }
    assert manifest["format"] == "tonarice_slot_rig_v1"
    assert manifest["sheetImage"] == "character_sheet.png"
    assert manifest["name"] == "テスト猫ロボ"
    assert "base" in manifest["regions"]
    assert "sheet" in manifest["regions"]["base"]
    assert manifest["actions"]["idle"]["baseRegion"] == "base"
    assert manifest["lipSyncDefault"] == {"includeClose": False, "frames": ["open2", "open"]}
    assert manifest["sheetSize"]["width"] <= 2048
    assert manifest["sheetSize"]["height"] <= 2048


def test_update_slot_rig_part_表情パーツ差し替えと口パク自動再合成でアトラスが再パッキングされる(tmp_path: Path) -> None:
    base_png = tmp_path / "standing.png"
    _make_standing_png(base_png)
    rig_dir = tmp_path / "slot_rig"
    init_empty_slot_rig(rig_dir, base_image_path=base_png)

    mouth_png = tmp_path / "happy_mouth.png"
    _make_part_png(mouth_png, (90, 120, 240, 255), w=72, h=46)

    res = update_slot_rig_part(
        rig_dir,
        region_name="joy/mouthOpen",
        image_path=mouth_png,
        emotion_id="joy",
        slot_kind="mouth_open",
        resynthesize_mouth=True,
    )

    assert res["success"] is True
    assert "joy/mouthOpen" in res["updatedRegions"]
    assert "joy/mouthOpen2" in res["updatedRegions"]
    manifest = res["manifest"]
    assert manifest["emotions"]["joy"]["mouth_open"] == "joy/mouthOpen"
    assert manifest["emotions"]["joy"]["mouth_open2"] == "joy/mouthOpen2"
    assert "joy/mouthOpen2" in manifest["regions"]
    assert "sheet" in manifest["regions"]["joy/mouthOpen2"]
    assert {p.name for p in rig_dir.iterdir() if p.is_file()} == {
        "character_sheet.png",
        "orig_standing.png",
        "slot_rig.json",
    }


def test_update_slot_rig_part_アクション追加で新規ベースリージョンが登録される(tmp_path: Path) -> None:
    base_png = tmp_path / "standing.png"
    _make_standing_png(base_png)
    rig_dir = tmp_path / "slot_rig"
    init_empty_slot_rig(rig_dir, base_image_path=base_png)

    wave_png = tmp_path / "wave.png"
    _make_part_png(wave_png, (200, 180, 140, 255), w=420, h=900)

    res = update_slot_rig_part(
        rig_dir,
        region_name="actions/wave/base",
        image_path=wave_png,
        action_id="wave",
        action_label="手を振る",
    )

    manifest = res["manifest"]
    assert manifest["actions"]["wave"]["label"] == "手を振る"
    assert manifest["actions"]["wave"]["baseRegion"] == "actions/wave/base"
    assert "actions/wave/base" in manifest["regions"]


def test_resynthesize_emotion_mouths_怒り感情の閉口と中口を再合成しても共通閉口を壊さない(tmp_path: Path) -> None:
    base_png = tmp_path / "standing.png"
    _make_standing_png(base_png)
    rig_dir = tmp_path / "slot_rig"
    init_empty_slot_rig(rig_dir, base_image_path=base_png)

    common_mc = tmp_path / "common_mc.png"
    _make_part_png(common_mc, (20, 20, 20, 255), w=48, h=18)
    update_slot_rig_part(
        rig_dir,
        region_name="common/mouthClose",
        image_path=common_mc,
        emotion_id="normal",
        slot_kind="mouth_close",
    )

    anger_mo = tmp_path / "anger_mo.png"
    _make_part_png(anger_mo, (50, 70, 230, 255), w=76, h=48)
    update_slot_rig_part(
        rig_dir,
        region_name="anger/mouthOpen",
        image_path=anger_mo,
        emotion_id="anger",
        slot_kind="mouth_open",
        resynthesize_mouth=False,
    )

    res = resynthesize_emotion_mouths(rig_dir, emotion_id="anger", include_close=True)
    manifest = res["manifest"]
    assert manifest["emotions"]["normal"]["mouth_close"] == "common/mouthClose"
    assert manifest["emotions"]["anger"]["mouth_open2"] == "anger/mouthOpen2"
    assert manifest["emotions"]["anger"]["mouth_close"] == "anger/mouthClose"
    assert "anger/mouthClose" in manifest["regions"]


def test_slot_cli_不正なリージョン名やパストラバーサルを拒否する(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_png = tmp_path / "standing.png"
    _make_standing_png(base_png)
    rig_dir = tmp_path / "slot_rig"
    assert slot_cli_main(["init", "--rig-dir", str(rig_dir), "--base-image", str(base_png)]) == 0
    capsys.readouterr()

    part_png = tmp_path / "part.png"
    _make_part_png(part_png, (255, 0, 0, 255))

    exit_code = slot_cli_main(
        [
            "update-part",
            "--rig-dir",
            str(rig_dir),
            "--region",
            "../../evil",
            "--image",
            str(part_png),
        ]
    )
    assert exit_code != 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["success"] is False

    with pytest.raises(InvalidInputError):
        update_slot_rig_part(rig_dir, region_name="../bad", image_path=part_png)


def test_repack_slot_rig_2048に収まらない多数リージョンを4096パーツシートへ等倍パッキングできる(tmp_path: Path) -> None:
    full_body = np.full((1230, 680, 4), 255, dtype=np.uint8)
    face_part = np.full((44, 80, 4), 255, dtype=np.uint8)
    raw_regions = {
        f"action{i}/base": (full_body, {"x": 0, "y": 0, "w": 680, "h": 1230})
        for i in range(6)
    }
    raw_regions.update({
        f"emotion{i}/eyeOpen": (face_part, {"x": 10, "y": 20, "w": 80, "h": 44})
        for i in range(120)
    })

    result = repack_slot_rig(tmp_path, {"regions": {}}, raw_regions)

    width, height = result["sheetSize"]["width"], result["sheetSize"]["height"]
    assert 2048 < max(width, height) <= 4096
    assert result["sheetScale"] == 1.0
    assert len(result["regions"]) == 126
    assert result["regions"]["action0/base"]["sheet"]["h"] == 1230


def test_repack_slot_rig_静止アクションが2048を超える場合actions複数シートへ等倍分割し復元できる(tmp_path: Path) -> None:
    """actions/<id>/base が多数あって 2048x2048 に収まらない場合、actions_0 / actions_1 へ等倍自動分割され parts 削除後も復元できる。"""
    from mascot_studio.slot_rig_editor import _load_raw_regions

    full_body = np.full((1200, 680, 4), 255, dtype=np.uint8)
    face_part = np.full((64, 96, 4), 255, dtype=np.uint8)
    raw_regions = {
        "base": (full_body.copy(), {"x": 170, "y": 50, "w": 680, "h": 1200}),
        "normal/eyeOpen": (face_part.copy(), {"x": 460, "y": 240, "w": 96, "h": 64}),
    }
    for i in range(5):
        raw_regions[f"actions/act{i}/base"] = (full_body.copy(), {"x": 170, "y": 50, "w": 680, "h": 1200})

    result = repack_slot_rig(tmp_path, {"regions": {}, "emotions": {}, "actions": {}}, raw_regions)

    sheets = result.get("sheets") or {}
    assert "main" in sheets
    assert "actions_0" in sheets
    assert "actions_1" in sheets
    assert sheets["main"]["scale"] == 1.0
    assert sheets["actions_0"]["scale"] == 1.0
    assert (tmp_path / "character_sheet.png").is_file()
    assert (tmp_path / "actions_sheet_0.png").is_file()
    assert (tmp_path / "actions_sheet_1.png").is_file()
    assert result["regions"]["base"]["sheetId"] == "main"
    assert result["regions"]["actions/act0/base"]["sheetId"].startswith("actions_")

    # parts キャッシュを消しても複数シート PNG から全リージョンを復元できる
    shutil.rmtree(tmp_path / "parts", ignore_errors=True)
    restored = _load_raw_regions(tmp_path, result)
    assert set(restored.keys()) == set(raw_regions.keys())
    assert restored["actions/act4/base"][0].shape == (1200, 680, 4)

