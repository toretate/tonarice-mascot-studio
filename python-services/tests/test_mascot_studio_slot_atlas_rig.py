"""Spine 互換スロットアタッチメント式リグ（アトラスパッキング・.atlas生成・合成）の単体テスト。"""

from __future__ import annotations

import numpy as np

from mascot_studio.slot_atlas_rig import (
    compose_emotion_eye_patch,
    format_spine_atlas,
    pack_regions_to_atlas,
    render_slot_rig_frame,
    synthesize_mouth_close,
    synthesize_mouth_open2,
)


def _rect_overlaps(a: dict[str, int], b: dict[str, int]) -> bool:
    return not (
        a["x"] + a["w"] <= b["x"]
        or b["x"] + b["w"] <= a["x"]
        or a["y"] + a["h"] <= b["y"]
        or b["y"] + b["h"] <= a["y"]
    )


def test_pack_regions_to_atlas_複数パッチを2の累乗アトラスへ重複なく配置できること() -> None:
    regions = {
        "base": np.full((300, 200, 4), 255, dtype=np.uint8),
        "joy/eyeOpen": np.full((80, 140, 4), 200, dtype=np.uint8),
        "joy/mouthOpen": np.full((50, 70, 4), 180, dtype=np.uint8),
        "common/eyeClose": np.full((24, 130, 4), 160, dtype=np.uint8),
    }
    atlas, placements = pack_regions_to_atlas(regions, pad=2, max_size=2048)

    ah, aw = atlas.shape[:2]
    assert aw in (512, 1024, 2048)
    assert ah in (512, 1024, 2048)
    assert set(placements.keys()) == set(regions.keys())

    names = list(placements.keys())
    for i in range(len(names)):
        pa = placements[names[i]]
        assert pa["x"] >= 0 and pa["y"] >= 0
        assert pa["x"] + pa["w"] <= aw
        assert pa["y"] + pa["h"] <= ah
        for j in range(i + 1, len(names)):
            assert not _rect_overlaps(pa, placements[names[j]])


def test_format_spine_atlas_Spine互換のテキスト形式を生成できること() -> None:
    text = format_spine_atlas(
        "character_atlas.png",
        1024,
        1024,
        {
            "base": {"x": 2, "y": 2, "w": 400, "h": 600},
            "joy/eyeOpen": {"x": 404, "y": 2, "w": 120, "h": 64},
        },
    )
    assert "character_atlas.png\n" in text
    assert "size: 1024,1024\n" in text
    assert "format: RGBA8888\n" in text
    assert "filter: Linear,Linear\n" in text
    assert "base\n  rotate: false\n  xy: 2, 2\n  size: 400, 600\n" in text
    assert "joy/eyeOpen\n" in text


def test_synthesize_mouth_open2_大開口から自然な中開口サイズと配置を生成できること() -> None:
    mo = np.zeros((100, 120, 4), dtype=np.uint8)
    mo[10:90, 15:105] = (255, 220, 80, 255)
    mo2, bx2 = synthesize_mouth_open2(mo, {"x": 450, "y": 500, "w": 120, "h": 100})

    assert 40 <= bx2["w"] <= 115
    assert 30 <= bx2["h"] <= 70
    assert bx2["x"] >= 450
    assert np.any(mo2[:, :, 3] > 200)


def test_synthesize_mouth_close_と_render_slot_rig_frame_感情別閉口と別感情口セット指定で合成できること() -> None:
    mo = np.zeros((100, 120, 4), dtype=np.uint8)
    mo[15:85, 20:100] = (255, 210, 70, 255)
    mc, bx_mc = synthesize_mouth_close(mo, {"x": 450, "y": 500, "w": 120, "h": 100})
    assert 20 <= bx_mc["h"] <= 48
    assert 50 <= bx_mc["w"] <= 105
    assert np.any(mc[:, :, 3] > 200)

    base = np.full((240, 200, 4), (40, 180, 220, 255), dtype=np.uint8)
    anger_eye = np.full((30, 80, 4), (10, 20, 240, 255), dtype=np.uint8)
    joy_mouth = np.full((30, 50, 4), (255, 255, 80, 255), dtype=np.uint8)
    anger_mouth = np.full((30, 50, 4), (30, 30, 220, 255), dtype=np.uint8)
    atlas, pls = pack_regions_to_atlas(
        {"base": base, "anger/eyeOpen": anger_eye, "anger/mouthClose": anger_mouth, "joy/mouthOpen": joy_mouth},
        pad=2,
        max_size=1024,
    )
    manifest = {
        "canvas": {"width": 1024, "height": 1280},
        "emotions": {
            "anger": {"eye_open": "anger/eyeOpen", "eye_close": "anger/eyeOpen", "mouth_close": "anger/mouthClose", "mouth_open": "anger/mouthClose"},
            "joy": {"eye_open": "anger/eyeOpen", "eye_close": "anger/eyeOpen", "mouth_close": "joy/mouthOpen", "mouth_open": "joy/mouthOpen"},
        },
        "actions": {"idle": {"baseRegion": "base"}},
        "regions": {
            "base": {"atlas": pls["base"], "canvasPos": {"x": 380, "y": 300, "w": 200, "h": 240}},
            "anger/eyeOpen": {"atlas": pls["anger/eyeOpen"], "canvasPos": {"x": 420, "y": 420, "w": 80, "h": 30}},
            "anger/mouthClose": {"atlas": pls["anger/mouthClose"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
            "joy/mouthOpen": {"atlas": pls["joy/mouthOpen"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
        },
    }
    frame = render_slot_rig_frame(atlas, manifest, action="idle", emotion="anger", eye_state="open", mouth_state="open", mouth_emotion="joy")
    # 目は anger の赤 (BGR=10,20,240)、口は joy 固定のシアン (BGR=255,255,80) が合成されること
    assert int(frame[430, 440, 2]) == 240
    assert int(frame[500, 480, 0]) == 255


def test_compose_emotion_eye_patch_と_render_slot_rig_frame_アトラス座標通り合成できること() -> None:
    eye_r = np.full((30, 40, 4), 255, dtype=np.uint8)
    eye_l = np.full((30, 40, 4), 255, dtype=np.uint8)
    combined, comb_box = compose_emotion_eye_patch(
        [(eye_r, {"x": 400, "y": 420, "w": 40, "h": 30}), (eye_l, {"x": 540, "y": 420, "w": 40, "h": 30})],
        canvas_w=1024,
        canvas_h=1280,
    )
    assert comb_box["w"] >= 180
    assert comb_box["h"] >= 30

    base = np.full((240, 200, 4), (40, 180, 220, 255), dtype=np.uint8)
    mouth = np.full((30, 50, 4), (255, 255, 80, 255), dtype=np.uint8)
    atlas, pls = pack_regions_to_atlas(
        {"base": base, "actions/wave/base": base.copy(), "joy/eyeOpen": combined, "joy/mouthOpen": mouth},
        pad=2,
        max_size=1024,
    )
    manifest = {
        "canvas": {"width": 1024, "height": 1280},
        "emotions": {
            "joy": {
                "eye_open": "joy/eyeOpen",
                "eye_close": "joy/eyeOpen",
                "mouth_close": "joy/mouthOpen",
                "mouth_open2": "joy/mouthOpen",
                "mouth_open": "joy/mouthOpen",
            }
        },
        "actions": {
            "idle": {"baseRegion": "base"},
            "wave": {"baseRegion": "actions/wave/base"},
        },
        "regions": {
            "base": {"atlas": pls["base"], "canvasPos": {"x": 380, "y": 300, "w": 200, "h": 240}},
            "actions/wave/base": {"atlas": pls["actions/wave/base"], "canvasPos": {"x": 360, "y": 300, "w": 200, "h": 240}},
            "joy/eyeOpen": {"atlas": pls["joy/eyeOpen"], "canvasPos": comb_box},
            "joy/mouthOpen": {"atlas": pls["joy/mouthOpen"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
        },
    }

    frame = render_slot_rig_frame(atlas, manifest, action="wave", emotion="joy", eye_state="open", mouth_state="open")
    assert frame.shape == (1280, 1024, 4)
    assert int(frame[435, 420, 3]) == 255
    assert int(frame[500, 485, 0]) == 255
