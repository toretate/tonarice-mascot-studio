"""本家 hysts/anime-face-detector ONNX 推論モジュールの単体テスト。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mascot_studio import anime_face_landmarks as afl
from mascot_studio.errors import ModelMissingError, StudioError


class _FakeSession:
    """テスト用の最小 ONNX InferenceSession スタブ。"""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append({k: v.copy() for k, v in feeds.items()})
        return self._handler(output_names, feeds)


def test_load_anime_face_detector_モデル未配置時のrequired切替を検証する(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_det = tmp_path / "missing_det.onnx"
    missing_lm = tmp_path / "missing_lm.onnx"
    monkeypatch.setenv("MASCOT_STUDIO_ANIME_FACE_DETECTOR_MODEL", str(missing_det))
    monkeypatch.setenv("MASCOT_STUDIO_ANIME_FACE_LANDMARK_MODEL", str(missing_lm))

    assert afl.load_anime_face_detector(required=False) is None
    with pytest.raises(ModelMissingError):
        afl.load_anime_face_detector(required=True)


def test_preprocess_yolov3_と_decode_yolov3_outputs_前処理とアンカー復号とNMSを検証する() -> None:
    img = np.zeros((1280, 1024, 3), dtype=np.uint8)
    tensor, scale_factor = afl._preprocess_yolov3(img)

    # 1024x1280 -> max_edge=608: (486, 608) -> 32 の倍数パディングで (512, 608)
    assert tensor.shape == (1, 3, 608, 512)
    assert tensor.dtype == np.float32
    np.testing.assert_allclose(scale_factor[:2], [486.0 / 1024.0, 608.0 / 1280.0], atol=1e-5)

    # stride=32 (19x16) に 2 つの重複ボックスと 1 つの別ボックスを仕込む
    p32 = np.full((1, 18, 19, 16), -12.0, dtype=np.float32)
    p16 = np.full((1, 18, 38, 32), -12.0, dtype=np.float32)
    p8 = np.full((1, 18, 76, 64), -12.0, dtype=np.float32)

    # grid (8, 5): anchor 0 (116x90) と十分重なるよう anchor 1 を少し縮小して重ね、NMS で 1 件に絞られることを確認
    p32[0, 0:6, 5, 8] = [0.0, 0.0, 0.0, 0.0, 2.2, 2.2]
    p32[0, 6:12, 5, 8] = [0.0, 0.0, -0.3, -0.7, 0.85, 0.85]
    # 離れた grid (2, 12), anchor 1
    p32[0, 6:12, 12, 2] = [0.0, 0.0, 0.0, 0.0, 1.5, 1.5]

    dets = afl._decode_yolov3_outputs([p32, p16, p8], scale_factor)
    assert dets.shape == (2, 5)
    assert dets[0, 4] > dets[1, 4] > 0.6

    # +1 を含めた box_scale_factor=1.1 の拡張が一致すること
    raw_box = np.array([100.0, 200.0, 199.0, 299.0, 0.95], dtype=np.float32)
    scaled = afl._scale_face_box(raw_box, 1.1)
    np.testing.assert_allclose(scaled[:4], [94.5, 194.5, 204.5, 304.5], atol=1e-4)


def test_flip_back_と_decode_hrnet_heatmaps_反転シフトとDARK復号を検証する() -> None:
    hm_flip = np.zeros((1, 28, 64, 64), dtype=np.float32)
    # インデックス 0（左顎）と 4（右顎）のスワップ＋水平反転＋1px 右シフト
    hm_flip[0, 4, 20, 10] = 1.0
    restored = afl._flip_back(hm_flip, afl._FLIP_PAIRS)
    # 63 - 10 = 53 -> 1px 右シフトで x=54
    assert restored[0, 0, 20, 54] == 1.0
    assert restored[0, 0, 20, 53] == 0.0

    # ガウスピークを置いたヒートマップからサブピクセル座標を正しく復元できること
    yy, xx = np.mgrid[:64, :64].astype(np.float32)
    peak_x, peak_y = 31.4, 24.6
    hm = np.zeros((1, 28, 64, 64), dtype=np.float32)
    for k in range(28):
        hm[0, k] = np.exp(-((xx - peak_x) ** 2 + (yy - peak_y) ** 2) / (2.0 * 2.0 ** 2))
    center = np.array([500.0, 300.0], dtype=np.float32)
    scale = np.array([1.28, 1.28], dtype=np.float32)
    kpts = afl._decode_hrnet_heatmaps(hm, center, scale)
    assert kpts.shape == (28, 3)
    expected_x = peak_x * (1.28 * 200.0 / 64.0) + 500.0 - 1.28 * 100.0
    expected_y = peak_y * (1.28 * 200.0 / 64.0) + 300.0 - 1.28 * 100.0
    np.testing.assert_allclose(kpts[0, :2], [expected_x, expected_y], atol=0.35)
    assert kpts[0, 2] > 0.9


def test_detect_primary_anime_face_スタブセッションで検出と推論エラーを検証する() -> None:
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:64, :64].astype(np.float32)
    gauss = np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 8.0).astype(np.float32)

    def handle_det(_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        h, w = feeds["image"].shape[2:]
        p32 = np.full((1, 18, h // 32, w // 32), -12.0, dtype=np.float32)
        p16 = np.full((1, 18, h // 16, w // 16), -12.0, dtype=np.float32)
        p8 = np.full((1, 18, h // 8, w // 8), -12.0, dtype=np.float32)
        p32[0, 0:6, 8, 9] = [0.0, 0.0, 0.5, 0.5, 3.0, 3.0]
        return [p32, p16, p8]

    def handle_lm(_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = feeds["image"].shape[0]
        out = np.tile(gauss[None, None], (batch, 28, 1, 1))
        return [out]

    det_sess: Any = _FakeSession(handle_det)
    lm_sess: Any = _FakeSession(handle_lm)
    res = afl.detect_primary_anime_face(img, detector_session=det_sess, landmark_session=lm_sess)
    assert res is not None
    assert res.bbox.shape == (5,)
    assert res.keypoints.shape == (28, 3)
    assert lm_sess.calls[0]["image"].shape == (2, 3, 256, 256)

    def fail_det(_names: list[str], _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        raise RuntimeError("boom")

    with pytest.raises(StudioError, match="アニメ顔検出モデルの推論に失敗"):
        afl.detect_primary_anime_face(img, detector_session=_FakeSession(fail_det), landmark_session=lm_sess)
