"""スロットアタッチメント式リグ（パーツシートパッキング・口パク再合成・フレーム合成）の単体テスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mascot_studio.action_background import _apply_toonout
from mascot_studio.anime_face_landmarks import AnimeFaceLandmarks
from mascot_studio.slot_atlas_rig import (
    _action_face_lock_weights,
    _derive_upright_body_transform,
    _estimate_landmark_head_transform,
    _is_valid_action_head_transform,
    _landmark_face_lock_weights,
    _limit_action_roll,
    _warp_action_head,
    align_and_build_action_base,
    compose_emotion_eye_patch,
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
            "base": {"sheet": pls["base"], "canvasPos": {"x": 380, "y": 300, "w": 200, "h": 240}},
            "anger/eyeOpen": {"sheet": pls["anger/eyeOpen"], "canvasPos": {"x": 420, "y": 420, "w": 80, "h": 30}},
            "anger/mouthClose": {"sheet": pls["anger/mouthClose"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
            "joy/mouthOpen": {"sheet": pls["joy/mouthOpen"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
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
            "base": {"sheet": pls["base"], "canvasPos": {"x": 380, "y": 300, "w": 200, "h": 240}},
            "actions/wave/base": {"sheet": pls["actions/wave/base"], "canvasPos": {"x": 360, "y": 300, "w": 200, "h": 240}},
            "joy/eyeOpen": {"sheet": pls["joy/eyeOpen"], "canvasPos": comb_box},
            "joy/mouthOpen": {"sheet": pls["joy/mouthOpen"], "canvasPos": {"x": 465, "y": 490, "w": 50, "h": 30}},
        },
    }

    frame = render_slot_rig_frame(atlas, manifest, action="wave", emotion="joy", eye_state="open", mouth_state="open")
    assert frame.shape == (1280, 1024, 4)
    assert int(frame[435, 420, 3]) == 255
    assert int(frame[500, 485, 0]) == 255



def test_limit_action_roll_顔中心を保ったまま全身の回転を制限する() -> None:
    import cv2

    pivot = (512.0, 320.0)
    center = np.array([*pivot, 1.0])
    for angle in (-12.0, 1.0, 12.0):
        transform = cv2.getRotationMatrix2D(pivot, angle, 1.1)
        corrected = _limit_action_roll(transform, pivot, max_degrees=3.0)
        expected_angle = max(-3.0, min(3.0, angle))
        np.testing.assert_allclose(corrected, cv2.getRotationMatrix2D(pivot, expected_angle, 1.1))
        np.testing.assert_allclose(corrected @ center, transform @ center)



def test_warp_action_head_頭を拡縮移動しても首から下と頭の外側は元画像のまま() -> None:
    canvas = np.zeros((120, 120, 4), dtype=np.uint8)
    canvas[20:32, 52:64] = (20, 40, 60, 255)
    canvas[65:108, 49:76] = (100, 110, 120, 255)
    canvas[20:32, 3:15] = (30, 50, 70, 255)
    transform = np.array([[1.25, 0, -6], [0, 1.25, 1]])
    result = _warp_action_head(canvas, transform, (120, 120), (48, 18, 24, 36), 60)
    np.testing.assert_array_equal(result[60:], canvas[60:])
    np.testing.assert_array_equal(result[:, :15], canvas[:, :15])
    np.testing.assert_array_equal(result[35, 70], canvas[25, 60])
    assert result[32, 55, 3] == 0



def test_action_face_lock_weights_顎側と顔枠の境界で滑らかに合成を終える() -> None:
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:98, 18:102] = 255
    weights = _action_face_lock_weights(mask, 90)
    assert weights[45, 60] == 1
    assert 0 < weights[84, 60] < 1
    assert weights[89, 60] == 0
    assert np.all(weights[90:] == 0)
    assert weights[45, 18] == 0
    assert 0 < weights[45, 22] < 1



def test_is_valid_action_head_transform_座りポーズで生じた極端な縮小を拒否する() -> None:
    assert _is_valid_action_head_transform(np.array([[1.1, 0, 50], [0, 1.1, 100]]), 1.1)
    assert not _is_valid_action_head_transform(np.array([[0.0001, 0, 393], [0, 0.0001, 147]]), 1.1)


def _make_sample_landmarks(scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> AnimeFaceLandmarks:
    pts = np.zeros((28, 3), dtype=np.float32)
    pts[:, 2] = 0.95
    base_xy = np.array(
        [
            [420, 260], [450, 310], [500, 340], [550, 310], [580, 260],  # 顎 0..4
            [435, 205], [455, 200], [475, 205],  # 左眉 5..7
            [525, 205], [545, 200], [565, 205],  # 右眉 8..10
            [440, 230], [455, 224], [470, 230], [470, 240], [455, 245], [440, 240],  # 左目 11..16
            [530, 230], [545, 224], [560, 230], [560, 240], [545, 245], [530, 240],  # 右目 17..22
            [500, 275],  # 鼻 23
            [482, 305], [500, 298], [518, 305], [500, 316],  # 口 24..27
        ],
        dtype=np.float32,
    )
    pts[:, 0] = base_xy[:, 0] * scale + dx
    pts[:, 1] = base_xy[:, 1] * scale + dy
    bbox = np.array([400 * scale + dx, 180 * scale + dy, 600 * scale + dx, 360 * scale + dy, 0.98], dtype=np.float32)
    return AnimeFaceLandmarks(bbox=bbox, raw_bbox=bbox.copy(), keypoints=pts)


def test_estimate_landmark_head_transform_眉や口が動いても目鼻顎で正しく整列する() -> None:
    ref_lm = _make_sample_landmarks(scale=1.0, dx=0.0, dy=0.0)
    raw_lm = _make_sample_landmarks(scale=0.8, dx=40.0, dy=80.0)
    # 眉と口が大きく動いても、整列に使う 18 点（目・鼻・顎）から元の逆変換を復元できること
    raw_lm.keypoints[5:11, 1] -= 30.0
    raw_lm.keypoints[24:28, 1] += 35.0

    est_res = _estimate_landmark_head_transform(raw_lm, ref_lm, canvas_scale=1.0)
    assert est_res is not None
    mat, inliers = est_res
    assert inliers >= 16
    expected = np.array([[1.25, 0.0, -50.0], [0.0, 1.25, -100.0]], dtype=np.float64)
    np.testing.assert_allclose(mat, expected, atol=1e-3)


def test_landmark_face_lock_weights_顎輪郭を避けつつ口領域を完全に保護する() -> None:
    ref_lm = _make_sample_landmarks(scale=1.0, dx=0.0, dy=0.0)
    mask = np.zeros((420, 1024), dtype=np.uint8)
    mask[180:360, 400:600] = 255

    weights = _landmark_face_lock_weights(mask, ref_lm, neck_y=390)
    assert weights is not None
    # 口の中心は重み 1.0 で完全に元 noface へ置換されること
    assert weights[307, 500] == 1.0
    # 顎先 (y=340) より下は 0.0 で基準画像の顎輪郭線を重ねないこと
    assert weights[340, 500] == 0.0
    assert np.all(weights[342:, 500] == 0.0)


def test_resolve_idle_ground_y_groundAnchorとbase領域と透過画像から優先順に床位置を算出する() -> None:
    from mascot_studio.slot_atlas_rig import resolve_idle_ground_y

    orig = np.zeros((240, 200, 4), dtype=np.uint8)
    orig[20:200, 60:140, 3] = 255
    manifest = {
        "canvas": {"height": 240},
        "groundAnchor": {"y": 225.6},
        "regions": {"base": {"canvasPos": {"y": 20, "h": 191}}},
    }
    assert resolve_idle_ground_y(manifest, orig) == 226
    manifest["groundAnchor"]["y"] = float("nan")
    assert resolve_idle_ground_y(manifest, orig) == 211
    del manifest["regions"]
    assert resolve_idle_ground_y(manifest, orig) == 202
    assert resolve_idle_ground_y(manifest, np.zeros_like(orig)) == 217
    assert resolve_idle_ground_y(manifest) == 217


def test_align_and_build_action_base_座りポーズが待機ポーズの床位置へ接地シフトされること(
    tmp_path: Path,
) -> None:
    from mascot_studio.body_rig import _trim_bgra
    from mascot_studio.image_io import save_png_atomic
    from mascot_studio.slot_atlas_rig import resolve_idle_ground_y

    orig = np.zeros((240, 200, 4), dtype=np.uint8)
    orig[20:220, 60:140] = (200, 210, 220, 255)
    raw = np.zeros_like(orig)
    raw[20:140, 70:130] = (180, 190, 200, 255)
    raw_path = tmp_path / "sitting_raw.png"
    save_png_atomic(raw_path, raw)

    target = resolve_idle_ground_y({"canvas": {"height": 240}}, orig)
    head, head_metrics = align_and_build_action_base(raw_path, orig, orig, neck_split_y=90)
    shifted, metrics = align_and_build_action_base(
        raw_path, orig, orig, neck_split_y=90, ground_target_y=target, ground_offset_y=-5,
    )
    _, box = _trim_bgra(shifted, pad=2)
    assert box["y"] + box["h"] == target - 5
    assert metrics["groundShiftY"] == 75
    assert metrics["groundTargetY"] == target - 5
    assert head_metrics["groundShiftY"] == 0
    assert "groundTargetY" not in head_metrics
    np.testing.assert_array_equal(shifted[75:], head[:-75])
    for key in ("transformRawToCanvas", "transformBodyToCanvas"):
        assert metrics[key][1][2] == head_metrics[key][1][2] + 75

    head_again, metrics = align_and_build_action_base(
        raw_path, orig, orig, neck_split_y=90, ground_target_y=target, ground_align="head",
    )
    np.testing.assert_array_equal(head_again, head)
    assert metrics["groundShiftY"] == 0


def test_align_and_build_action_base_半透明の画素があっても外周が不透明なら背景を除去する(tmp_path: Path) -> None:
    import cv2

    from mascot_studio.image_io import save_png_atomic

    orig = np.zeros((240, 200, 4), dtype=np.uint8)
    orig[20:220, 60:140] = (180, 190, 200, 255)
    qwen_output = np.full_like(orig, 255)
    qwen_output[20:220, 60:140] = (180, 190, 200, 195)
    ok, webp = cv2.imencode(".webp", qwen_output, [cv2.IMWRITE_WEBP_QUALITY, 101])
    assert ok
    raw_path = tmp_path / "wave_raw.png"
    save_png_atomic(raw_path, cv2.imdecode(webp, cv2.IMREAD_UNCHANGED))

    calls = []

    def remove_background(bgr):
        calls.append(bgr)
        return orig.copy()

    aligned, _ = align_and_build_action_base(raw_path, orig, orig, remove_background=remove_background)
    assert len(calls) == 1
    assert np.count_nonzero(aligned[:, :, 3]) < aligned.shape[0] * aligned.shape[1]
    assert np.any(aligned[:, :, 3] == 255)

    save_png_atomic(raw_path, orig)
    align_and_build_action_base(raw_path, orig, orig, remove_background=remove_background)
    assert len(calls) == 1


def test_align_and_build_action_base_SIFTとECC失敗時にcanvas_fallbackへフォールバックする(tmp_path: Path) -> None:
    import cv2

    orig = np.zeros((240, 200, 4), dtype=np.uint8)
    orig[20:220, 60:140] = (200, 210, 220, 255)
    noface = orig.copy()
    raw_path = tmp_path / "sitting_raw.png"
    # 単色で特徴点のない座り姿勢（背が低い前景）
    raw = np.full((240, 200, 4), (0, 0, 0, 0), dtype=np.uint8)
    raw[100:220, 70:130] = (180, 190, 200, 255)
    cv2.imwrite(str(raw_path), raw)

    face_mask = np.zeros((240, 200), dtype=np.uint8)
    face_mask[30:90, 70:130] = 255
    aligned, metrics = align_and_build_action_base(
        raw_path,
        orig,
        noface,
        face_region_mask=face_mask,
        neck_split_y=90,
        detect_face_landmarks=lambda _bgr: None,
    )
    assert metrics["alignMethod"] == "canvas_fallback"
    assert metrics["faceLocked"] is False
    np.testing.assert_allclose(metrics["transformRawToCanvas"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-5)
    assert aligned.shape == (240, 200, 4)
    # 顔ロックを行わないため、透明のまま残るべき顔枠位置へ肌パッチが浮いて貼り付かないこと
    assert np.all(aligned[30:90, 70:130, 3] == 0)


def test_apply_toonout_透過画素のRGBをゼロクリアする() -> None:
    class _FakeToonSession:
        def run(self, _outputs: list[str], _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            mask = np.zeros((1, 1, 1024, 1024), dtype=np.float32)
            mask[0, 0, 256:768, 256:768] = 1.0
            return [mask]

    bgr = np.full((64, 64, 3), 255, dtype=np.uint8)
    bgr[16:48, 16:48] = (40, 120, 200)
    out = _apply_toonout(bgr, session=_FakeToonSession())
    assert out.shape == (64, 64, 4)
    assert np.all(out[out[:, :, 3] == 0, :3] == 0)


def test_derive_upright_body_transform_顔中心と倍率を保ち回転をゼロにする() -> None:
    import cv2

    pivot = (512.0, 250.0)
    head = cv2.getRotationMatrix2D(pivot, -3.0, 1.15)
    head[0, 2] += 18.0
    head[1, 2] -= 24.0

    body = _derive_upright_body_transform(head, pivot)
    assert abs(body[0, 1]) < 1e-9
    assert abs(body[1, 0]) < 1e-9
    np.testing.assert_allclose(body[0, 0], 1.15, atol=1e-6)
    np.testing.assert_allclose(body[1, 1], 1.15, atol=1e-6)

    inv_head = cv2.invertAffineTransform(head)
    raw_pivot = inv_head @ np.array([*pivot, 1.0])
    np.testing.assert_allclose(body @ np.array([raw_pivot[0], raw_pivot[1], 1.0]), pivot, atol=1e-5)


def test_warp_action_head_base_transform指定時は首から下をその基準配置で保つ() -> None:
    canvas = np.zeros((120, 120, 4), dtype=np.uint8)
    canvas[25:35, 55:65] = (40, 80, 120, 255)
    canvas[70:105, 50:70] = (150, 160, 170, 255)
    base_transform = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -10.0]], dtype=np.float64)
    head_transform = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -10.0]], dtype=np.float64)

    result = _warp_action_head(
        canvas,
        head_transform,
        (120, 120),
        (48, 18, 24, 36),
        60,
        base_transform=base_transform,
    )
    # 首より下は base_transform (dy=-10) で配置された画素と一致すること
    np.testing.assert_array_equal(result[60:95, 50:70], canvas[70:105, 50:70])
    # 顔中心は head_transform (dx=+4, dy=-10) へ移動していること
    np.testing.assert_array_equal(result[20, 64], canvas[30, 60])


def test_align_and_build_action_base_時計回り12度傾いた頭で正しいfaceRotationDegと顔ロック回転を得る(tmp_path: Path) -> None:
    import cv2

    ref_lm = _make_sample_landmarks(scale=1.0, dx=0.0, dy=0.0)
    pivot = (500.0, 270.0)
    # raw が時計回り +12 度傾いているときの座標変換 (raw = R_cw(+12) @ ref)
    rot_cw12 = cv2.getRotationMatrix2D(pivot, -12.0, 1.0)
    raw_pts = ref_lm.keypoints.copy()
    ones = np.ones((28, 1), dtype=np.float32)
    raw_xy = (rot_cw12 @ np.hstack((ref_lm.keypoints[:, :2], ones)).T).T
    raw_pts[:, :2] = raw_xy
    from mascot_studio.anime_face_landmarks import AnimeFaceLandmarks

    raw_lm = AnimeFaceLandmarks(bbox=ref_lm.bbox.copy(), raw_bbox=ref_lm.raw_bbox.copy(), keypoints=raw_pts)

    orig = np.zeros((420, 1024, 4), dtype=np.uint8)
    orig[140:380, 380:620] = (210, 225, 240, 255)
    noface = orig.copy()
    # noface 内の口周辺だけ別の肌色トーンにして、顔ロックの回転追従先を確認する
    noface[295:320, 485:515] = (190, 210, 235, 255)

    raw_img = cv2.warpAffine(orig, rot_cw12, (1024, 420), flags=cv2.INTER_NEAREST)
    # raw の中央に一時的な口色を入れて、回転した顔ロックで上書き消去されることを確認
    rot_pt = rot_cw12 @ np.array([500.0, 307.0, 1.0])
    cv2.circle(raw_img, (int(round(rot_pt[0])), int(round(rot_pt[1]))), 6, (50, 50, 230, 255), -1)
    raw_path = tmp_path / "tilted_raw.png"
    cv2.imwrite(str(raw_path), raw_img)

    face_mask = np.zeros((420, 1024), dtype=np.uint8)
    face_mask[180:360, 400:600] = 255

    calls = 0

    def fake_detect(_bgr: np.ndarray) -> AnimeFaceLandmarks:
        nonlocal calls
        calls += 1
        return raw_lm if calls == 1 else ref_lm

    aligned, metrics = align_and_build_action_base(
        raw_path,
        orig,
        noface,
        face_region_mask=face_mask,
        neck_split_y=360,
        detect_face_landmarks=fake_detect,
    )
    assert metrics["alignMethod"] == "anime_face_landmarks"
    assert abs(metrics["faceRotationDeg"] - 12.0) < 0.5
    # 時計回りに回転した口位置が赤のまま残らず、回転した noface 肌色で覆われていること
    px = aligned[int(round(rot_pt[1])), int(round(rot_pt[0]))]
    assert int(px[2]) > 220 and int(px[0]) > 170


def test_render_slot_rig_frame_faceTransformの回転と移動倍率を顔中心基準で適用する() -> None:
    base = np.full((300, 300, 4), (40, 80, 120, 255), dtype=np.uint8)
    # faceRect (100, 100, 100, 100) -> center (150, 150)
    # 目パッチを center 右側 (170, 145, 10, 10) に置く -> +90度回転で下側 (145, 170) へ回る
    eye = np.full((10, 10, 4), (10, 240, 20, 255), dtype=np.uint8)
    mouth = np.full((10, 10, 4), (240, 20, 10, 255), dtype=np.uint8)
    atlas, pls = pack_regions_to_atlas(
        {"actions/tilt/base": base, "normal/eyeOpen": eye, "normal/mouthClose": mouth},
        pad=2,
        max_size=1024,
    )
    manifest = {
        "canvas": {"width": 300, "height": 300},
        "faceRect": {"x": 100, "y": 100, "width": 100, "height": 100},
        "emotions": {
            "normal": {
                "eye_open": "normal/eyeOpen",
                "eye_close": "normal/eyeOpen",
                "mouth_close": "normal/mouthClose",
                "mouth_open": "normal/mouthClose",
            }
        },
        "actions": {
            "idle": {"baseRegion": "actions/tilt/base"},
            "tilt": {"baseRegion": "actions/tilt/base", "faceTransform": {"x": 5, "y": -5, "scale": 1.0, "rotation": 90}},
        },
        "regions": {
            "actions/tilt/base": {"sheet": pls["actions/tilt/base"], "canvasPos": {"x": 0, "y": 0, "w": 300, "h": 300}},
            "normal/eyeOpen": {"sheet": pls["normal/eyeOpen"], "canvasPos": {"x": 170, "y": 145, "w": 10, "h": 10}},
            "normal/mouthClose": {"sheet": pls["normal/mouthClose"], "canvasPos": {"x": 145, "y": 145, "w": 10, "h": 10}},
        },
    }
    frame = render_slot_rig_frame(atlas, manifest, action="tilt", emotion="normal", eye_state="open", mouth_state="close")
    # 中心 (150, 150) + (5, -5) = (155, 145) に口、右側 (175, 150) が +90度時計回りして (155, 170) に目
    assert int(frame[145, 155, 0]) > 200
    assert int(frame[170, 155, 1]) > 200
