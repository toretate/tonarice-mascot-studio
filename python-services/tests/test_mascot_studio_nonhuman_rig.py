"""非人間・CRTモニター型キャラクター分離・LED表情抽出・ロボット腕ボーン推定の単体テスト。"""

from __future__ import annotations

import cv2
import numpy as np

from mascot_studio.body_rig import CANVAS_H, CANVAS_W, _estimate_arm_bone_from_layer, infer_rig_geometry_from_seethrough
from mascot_studio.nonhuman_rig import (
    extract_crt_screen_and_emissive_face,
    has_humanoid_face_layers,
    split_monolithic_topwear_head_neck_torso,
)


def _make_synthetic_crt_topwear() -> np.ndarray:
    """テスト用の統合 topwear レイヤー（CRT頭＋シアン目口＋細首＋胴体）を生成する。"""
    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    # 頭ベゼル (金色) y=200..660, x=320..700
    cv2.rectangle(canvas, (320, 200), (700, 660), (95, 190, 240, 255), -1)
    # 黒外枠を簡易描画
    cv2.rectangle(canvas, (320, 200), (700, 660), (20, 20, 20, 255), 8)
    # 暗い CRT ガラス面 x=370..650, y=380..600
    cv2.rectangle(canvas, (370, 380), (650, 600), (45, 34, 28, 255), -1)
    # シアン発光の両目（上半分）
    cv2.ellipse(canvas, (450, 465), (16, 26), 0, 0, 360, (255, 245, 90, 255), -1)
    cv2.ellipse(canvas, (570, 465), (16, 26), 0, 0, 360, (255, 245, 90, 255), -1)
    # シアン発光の閉口（下半分）
    cv2.ellipse(canvas, (510, 540), (36, 12), 0, 0, 180, (255, 245, 90, 255), 6)
    # 首くびれ y=661..695, x=435..585
    cv2.rectangle(canvas, (435, 661), (585, 695), (60, 60, 60, 255), -1)
    # 胴体 y=696..980, x=360..660
    cv2.rectangle(canvas, (360, 696), (660, 980), (95, 190, 240, 255), -1)
    return canvas


def test_has_humanoid_face_layers_人間顔レイヤーの有無を正しく判定できること() -> None:
    empty = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    assert has_humanoid_face_layers({"topwear": _make_synthetic_crt_topwear(), "handwear-r": empty}) is False

    face = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    face[250:320, 450:550] = (200, 210, 240, 255)
    assert has_humanoid_face_layers({"face": face, "topwear": _make_synthetic_crt_topwear()}) is True


def test_split_monolithic_topwear_head_neck_torso_首くびれ位置で頭と首と胴体に分離できること() -> None:
    topwear = _make_synthetic_crt_topwear()
    split = split_monolithic_topwear_head_neck_torso(topwear)

    assert 655 <= split["neckSplitY"] <= 700
    assert np.any(split["head_raw"][300:640, 400:600, 3] > 200)
    assert not np.any(split["head_raw"][730:, :, 3] > 20)
    assert np.any(split["torso"][730:950, 400:600, 3] > 200)
    assert np.any(split["neck"][660:700, 460:560, 3] > 200)


def test_extract_crt_screen_and_emissive_face_暗いCRT画面からのっぺらぼうと発光LED目口を抽出できること() -> None:
    topwear = _make_synthetic_crt_topwear()
    split = split_monolithic_topwear_head_neck_torso(topwear)
    crt = extract_crt_screen_and_emissive_face(split["head_raw"])

    sb = crt["screenBbox"]
    assert 240 <= sb["w"] <= 300
    assert 190 <= sb["h"] <= 240

    # のっぺらぼう画面では元のシアン目中心が高彩度シアンでなくなっていること
    nf_eye_px = crt["head_noface"][465, 450, :3]
    assert int(nf_eye_px[0]) < 120 and int(nf_eye_px[1]) < 120

    parts = crt["neutralParts"]
    assert parts["irides-r"][1]["w"] >= 20
    assert parts["irides-l"][1]["w"] >= 20
    assert parts["mouth_open"][1]["w"] >= 40
    assert crt["eyesClosedRBox"]["w"] >= 20
    assert crt["eyesClosedLBox"]["w"] >= 20


def test_estimate_arm_bone_from_layer_前曲げポーズ腕でも肩肘手首ボーンを推定できること() -> None:
    arm = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    # 右腕（画面左）で肩 (410, 710) -> 肘 (340, 840) -> 拳 (230, 790) の前曲げシルエットを描画
    cv2.line(arm, (410, 710), (340, 840), (95, 190, 240, 255), 34)
    cv2.line(arm, (340, 840), (230, 790), (95, 190, 240, 255), 44)
    cv2.circle(arm, (230, 790), 38, (70, 70, 80, 255), -1)

    bone = _estimate_arm_bone_from_layer(arm, is_right_arm=True)
    assert bone["shoulder"]["x"] > bone["elbow"]["x"] > bone["wrist"]["x"]
    assert bone["elbow"]["y"] > bone["shoulder"]["y"]


def test_infer_rig_geometry_from_seethrough_非人間キャラは羽根なし幾何として自動推定されること() -> None:
    arm_r = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    cv2.line(arm_r, (350, 710), (250, 820), (100, 180, 230, 255), 32)
    arm_l = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    cv2.line(arm_l, (665, 710), (740, 960), (100, 180, 230, 255), 32)
    legs = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    legs[980:1200, 380:460] = (100, 180, 230, 255)
    legs[980:1200, 560:640] = (100, 180, 230, 255)

    geom = infer_rig_geometry_from_seethrough(
        {
            "topwear": _make_synthetic_crt_topwear(),
            "handwear-r": arm_r,
            "handwear-l": arm_l,
            "legwear": legs,
        }
    )
    assert geom["isNonhuman"] is True
    assert geom["hasWings"] is False
    assert 465 <= geom["legSplitX"] <= 555
