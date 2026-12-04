"""全身多関節リグ・方式A（2ボーン腕メッシュ）・方式B（差し替え腕抽出）のユニットテスト。"""

from __future__ import annotations

import numpy as np

from mascot_studio.arm_mesh_rig import ARM_BONE_DEFS, build_arm_mesh_grid, render_bent_arm_to_canvas
from mascot_studio.body_rig import (
    CANVAS_H,
    CANVAS_W,
    _split_legs_and_shoes,
    _split_topwear_and_wings,
    composite_fullbody_frame,
    infer_rig_geometry_from_seethrough,
)
from mascot_studio.wave_arm_extractor import _remove_white_background


def _make_dummy_arm_patch(w: int = 210, h: int = 309) -> np.ndarray:
    """肘テスト用の対角線状不透明袖パッチ (BGRA) を生成する。"""
    arm = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(12, h - 12):
        u = (y - 12) / float(max(1, h - 25))
        cx = int(round(w * 0.80 * (1.0 - u) + w * 0.20 * u))
        x1 = max(4, cx - 22)
        x2 = min(w - 4, cx + 22)
        arm[y, x1:x2] = (110, 165, 130, 255)
    return arm


def test_build_arm_mesh_grid_肩側ウェイト0で手首側ウェイト1へ単調増加すること() -> None:
    """肩側行から手首側行へ向けて肘ウェイト w が 0.0 から 1.0 へ単調非減少になることを確認する。"""
    box = {"x": 272, "y": 387, "w": 210, "h": 309}
    grid = build_arm_mesh_grid(box, ARM_BONE_DEFS["arm_r"])
    cols = grid["cols"]
    rows = grid["rows"]
    stride = cols + 1
    row_weights = [grid["vertices"][r * stride]["w"] for r in range(rows + 1)]

    assert row_weights[0] == 0.0
    assert row_weights[-1] == 1.0
    assert all(row_weights[i] <= row_weights[i + 1] for i in range(len(row_weights) - 1))


def test_render_bent_arm_to_canvas_肘0度と肘86度曲げで非透明画素が破綻せず描画されること() -> None:
    """肘 0 度と 86 度曲げの双方で非透明画素数が保たれ、前腕重心が上方向へ移動することを確認する。"""
    box = {"x": 272, "y": 387, "w": 210, "h": 309}
    patch = _make_dummy_arm_patch(box["w"], box["h"])
    identity = np.eye(3, dtype=np.float64)

    canvas_0 = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    render_bent_arm_to_canvas(canvas_0, patch, box, ARM_BONE_DEFS["arm_r"], identity, 42.0, 0.0)
    nz_0 = int((canvas_0[:, :, 3] > 128).sum())

    canvas_86 = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    render_bent_arm_to_canvas(canvas_86, patch, box, ARM_BONE_DEFS["arm_r"], identity, 42.0, 86.0)
    nz_86 = int((canvas_86[:, :, 3] > 128).sum())

    ys_0 = np.where(canvas_0[:, :, 3] > 128)[0]
    ys_86 = np.where(canvas_86[:, :, 3] > 128)[0]
    assert nz_0 > 3000
    assert abs(nz_86 - nz_0) < nz_0 * 0.35
    assert float(ys_86.mean()) < float(ys_0.mean())


def test_split_topwear_and_wings_襟を胴体側へ残しつつ左右羽根を分離できること() -> None:
    """topwear 分離時に中央の襟が胴体側へ残り、外側の羽根領域が左右へ分かれることを確認する。"""
    topwear = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    # 襟〜胴体中央 (x=445..610, y=380..540)
    topwear[380:540, 445:610] = (120, 170, 140, 255)
    # 右羽根（画面左 x=260..415）と左羽根（画面右 x=640..795）
    topwear[320:560, 260:415] = (190, 225, 210, 255)
    topwear[320:560, 640:795] = (190, 225, 210, 255)

    torso, wing_r, wing_l = _split_topwear_and_wings(topwear)

    assert int((torso[390:425, 480:570, 3] > 200).sum()) > 1000
    assert int((torso[:, 260:415, 3] > 20).sum()) == 0
    assert int((torso[:, 640:795, 3] > 20).sum()) == 0
    assert int((wing_r[:, :420, 3] > 200).sum()) > 5000
    assert int((wing_r[:, 480:, 3] > 20).sum()) == 0
    assert int((wing_l[:, 630:, 3] > 200).sum()) > 5000
    assert int((wing_l[:, :570, 3] > 20).sum()) == 0


def test_split_legs_and_shoes_左右脚分離時に境界の孤立ゴミピクセルが除去されること() -> None:
    """x=522 分割境界の反対側に飛んだ小さな孤立ピクセルが最大連結成分フィルタで除去されることを確認する。"""
    legwear = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    footwear = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)

    # 本体脚（右脚 x=430..495, 左脚 x=545..610）
    legwear[660:1150, 430:495] = (230, 230, 235, 255)
    legwear[660:1150, 545:610] = (230, 230, 235, 255)
    # 靴＋分割境界 (x=522 付近) に残った 2x3 の微小ゴミ
    footwear[1140:1210, 435:495] = (70, 90, 120, 255)
    footwear[1140:1210, 545:605] = (70, 90, 120, 255)
    footwear[1180:1184, 519:525] = (70, 90, 120, 255)

    leg_r, leg_l = _split_legs_and_shoes(legwear, footwear)

    assert int((leg_r[660:1210, 430:495, 3] > 200).sum()) > 10000
    assert int((leg_l[660:1210, 545:610, 3] > 200).sum()) > 10000
    assert int((leg_r[:, 516:522, 3] > 10).sum()) == 0
    assert int((leg_l[:, 522:528, 3] > 10).sum()) == 0


def test_composite_fullbody_frame_方式Aと方式Bの切替で右腕パーツが差し替わること() -> None:
    """armMode='method_a' と 'method_b' の切替で arm_r と arm_r_wave が排他描画されることを確認する。"""
    dummy_box = {"x": 500, "y": 500, "w": 10, "h": 10}
    tiny = np.zeros((10, 10, 4), dtype=np.uint8)
    arm_r_img = _make_dummy_arm_patch(210, 309)
    arm_r_box = {"x": 272, "y": 387, "w": 210, "h": 309}

    # 方式 B 用差し替えパーツは明らかに上位置 (y=260..320) に描画される赤色ブロックとする
    wave_img = np.zeros((120, 120, 4), dtype=np.uint8)
    wave_img[10:70, 10:70] = (40, 40, 230, 255)
    wave_box = {"x": 240, "y": 260, "w": 120, "h": 120}

    body_parts = {
        "wing_r": tiny,
        "wing_l": tiny,
        "back_hair": tiny,
        "leg_r": tiny,
        "leg_l": tiny,
        "arm_r": arm_r_img,
        "arm_l": _make_dummy_arm_patch(203, 324),
        "arm_r_wave": wave_img,
        "bottomwear": tiny,
        "torso": tiny,
        "neck": tiny,
    }
    body_boxes = {
        "wing_r": dummy_box,
        "wing_l": dummy_box,
        "back_hair": dummy_box,
        "leg_r": dummy_box,
        "leg_l": dummy_box,
        "arm_r": arm_r_box,
        "arm_l": {"x": 576, "y": 386, "w": 203, "h": 324},
        "arm_r_wave": wave_box,
        "bottomwear": dummy_box,
        "torso": dummy_box,
        "neck": dummy_box,
    }
    head_empty = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)

    frame_a = composite_fullbody_frame(
        body_parts,
        body_boxes,
        head_empty,
        {"armMode": "method_a", "armRDeg": 0.0, "armRElbowDeg": 45.0},
    )
    frame_b = composite_fullbody_frame(
        body_parts,
        body_boxes,
        head_empty,
        {"armMode": "method_b", "armRWaveDeg": 0.0},
    )

    assert int((frame_a[270:330, 250:310, 3] > 200).sum()) == 0
    assert int((frame_b[270:330, 250:310, 3] > 200).sum()) > 3000
    assert int((frame_a[520:660, 290:410, 3] > 200).sum()) > 1000
    assert int((frame_b[520:660, 290:410, 3] > 200).sum()) == 0


def test_remove_white_background_純白背景が透過除去され前景が保持されること() -> None:
    """純白背景上の着色領域に対して四隅からの白背景のみ透過され前景中央が不透明で残ることを確認する。"""
    bgr = np.full((80, 80, 3), 255, dtype=np.uint8)
    bgr[20:60, 20:60] = (100, 160, 120)

    rgba = _remove_white_background(bgr)

    assert rgba[5, 5, 3] == 0
    assert rgba[75, 75, 3] == 0
    assert int(rgba[40, 40, 3]) >= 254


def test_infer_rig_geometry_from_seethrough_任意位置のレイヤーから顔枠と脚分割と腕ボーンを自動推定できること() -> None:
    """右寄りのキャラクター立ち絵を模したダミーレイヤー群から顔枠・脚分割X・両腕ボーンが自動推定されることを確認する。"""
    def _blank() -> np.ndarray:
        return np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)

    eyelash_r = _blank()
    eyelash_r[250:285, 510:565] = (40, 40, 40, 255)
    eyelash_l = _blank()
    eyelash_l[254:289, 605:660] = (40, 40, 40, 255)
    mouth = _blank()
    mouth[312:326, 568:602] = (120, 120, 180, 255)
    face = _blank()
    face[170:350, 500:670] = (220, 230, 245, 255)
    neck = _blank()
    neck[320:390, 560:610] = (210, 220, 240, 255)
    back_hair = _blank()
    back_hair[90:380, 420:740] = (180, 220, 190, 255)
    topwear = _blank()
    topwear[350:740, 440:730] = (60, 60, 60, 255)
    bottomwear = _blank()
    bottomwear[530:830, 370:800] = (50, 50, 50, 255)
    arm_r = _blank()
    arm_r[390:690, 340:530] = (70, 70, 70, 255)
    arm_l = _blank()
    arm_l[390:690, 640:830] = (70, 70, 70, 255)
    legwear = _blank()
    legwear[660:1150, 470:545] = (230, 230, 235, 255)
    legwear[660:1150, 625:700] = (230, 230, 235, 255)
    footwear = _blank()
    footwear[1140:1220, 480:545] = (40, 40, 40, 255)
    footwear[1140:1220, 625:690] = (40, 40, 40, 255)

    layers = {
        "eyelash-r": eyelash_r,
        "eyelash-l": eyelash_l,
        "mouth": mouth,
        "face": face,
        "neck": neck,
        "back hair": back_hair,
        "topwear": topwear,
        "bottomwear": bottomwear,
        "handwear-r": arm_r,
        "handwear-l": arm_l,
        "legwear": legwear,
        "footwear": footwear,
    }
    geom = infer_rig_geometry_from_seethrough(layers)

    assert 490 <= geom["faceRect"]["x"] <= 510
    assert 560 <= geom["neckPivot"]["x"] <= 610
    assert 546 <= geom["legSplitX"] <= 624
    assert geom["armBones"]["arm_r"]["shoulder"]["x"] < geom["armBones"]["arm_l"]["shoulder"]["x"]
    assert geom["pivots"]["hip"]["x"] >= 560
