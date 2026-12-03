"""Step 4 Lite モード（局所 4 枚透過差分・3x3 独立性検品・2 トラック時刻表・CLI）のテスト。"""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import cv2
import numpy as np

from mascot_studio.cli import main as cli_main
from mascot_studio.constants import EXIT_OK, EXIT_QA_FAILED, EXIT_REVISION_CONFLICT
from mascot_studio.image_io import save_png_atomic
from mascot_studio.lite_diff import (
    LiteDiffResult,
    build_default_face_masks,
    build_lite_diff_from_triptych,
    compose_lite_frame,
    detect_chin_protect_mask,
    verify_lite_3x3_independence,
)
from mascot_studio.lite_timeline import (
    BlinkTimingConfig,
    LipSyncConfig,
    build_mouth_timeline_from_rms,
    build_mouth_timeline_from_wav,
    build_section8_verification_schedule,
    evaluate_eye_state,
    evaluate_mouth_state,
)
from mascot_studio.project_store import ProjectStore
from mascot_studio.step4_lite import run_build_lite_diff


def _make_sample_character_png(path: Path) -> tuple[Path, dict[str, int]]:
    """完全透明画素に非ゼロ hidden RGB を含むテスト用立ち絵 RGBA PNG を生成する。"""
    img = np.empty((640, 512, 4), dtype=np.uint8)
    img[:, :] = (237, 237, 237, 0)
    # 体と頭肌
    cv2.rectangle(img, (180, 320), (332, 580), (220, 170, 180, 255), -1)
    cv2.ellipse(img, (256, 200), (95, 100), 0, 0, 360, (225, 232, 248, 255), -1)
    # 左右目（開眼）と閉口・鼻・ほくろ
    cv2.circle(img, (216, 196), 14, (65, 165, 95, 255), -1)
    cv2.circle(img, (296, 196), 14, (65, 165, 95, 255), -1)
    cv2.circle(img, (256, 208), 2, (120, 125, 150, 255), -1)
    cv2.ellipse(img, (256, 234), (12, 4), 0, 0, 180, (70, 60, 80, 255), 2)
    # 前髪（固定特徴）
    cv2.ellipse(img, (256, 130), (96, 48), 0, 180, 360, (145, 200, 160, 255), -1)
    save_png_atomic(path, img)
    face_rect = {"x": 182, "y": 168, "width": 148, "height": 84}
    return path, face_rect


def _make_sample_triptych_png(path: Path, base_png: Path) -> Path:
    """開眼・閉じ目・開口の 3 コマ横並び合成画像を生成する。"""
    base_bgra = cv2.imdecode(np.frombuffer(base_png.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    alpha = base_bgra[:, :, 3:4].astype(np.float32) / 255.0
    base_white = np.clip(
        base_bgra[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    left = base_white[70:310, 136:376].copy()

    mid_full = base_white.copy()
    cv2.circle(mid_full, (216, 196), 16, (225, 232, 248), -1)
    cv2.circle(mid_full, (296, 196), 16, (225, 232, 248), -1)
    cv2.ellipse(mid_full, (216, 198), (15, 5), 0, 0, 180, (55, 45, 55), 2)
    cv2.ellipse(mid_full, (296, 198), (15, 5), 0, 0, 180, (55, 45, 55), 2)
    middle = mid_full[70:310, 136:376].copy()

    right_full = base_white.copy()
    cv2.rectangle(right_full, (238, 224), (274, 244), (225, 232, 248), -1)
    cv2.ellipse(right_full, (256, 233), (12, 8), 0, 0, 180, (140, 120, 210), -1)
    cv2.ellipse(right_full, (256, 233), (12, 8), 0, 0, 180, (65, 55, 70), 1)
    right = right_full[70:310, 136:376].copy()

    trip = np.hstack([left, middle, right])
    ok, buf = cv2.imencode(".png", trip)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return path


def _write_test_pcm_wav(path: Path, segment_amplitudes: list[tuple[int, float]], framerate: int = 8000) -> Path:
    """(duration_ms, amplitude 0..1) 列からテスト用 16bit PCM WAV を書き出す。"""
    samples: list[int] = []
    idx = 0
    for dur_ms, amp in segment_amplitudes:
        n_samples = int(round(framerate * dur_ms / 1000.0))
        for _ in range(n_samples):
            val = amp * math.sin(2.0 * math.pi * 440.0 * idx / framerate)
            samples.append(int(max(-32767, min(32767, round(val * 32767.0)))))
            idx += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(framerate)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return path


def test_compose_lite_frame_透明部の隠れRGBを保持しマスク外が完全一致すること() -> None:
    base = np.empty((120, 120, 4), dtype=np.uint8)
    base[:, :] = (237, 237, 237, 0)
    base[20:100, 20:100] = (200, 210, 220, 255)

    eye_ov = np.zeros_like(base)
    eye_ov[35:45, 35:50] = (50, 60, 70, 255)
    mouth_ov = np.zeros_like(base)
    mouth_ov[70:80, 50:65] = (120, 110, 190, 255)

    out = compose_lite_frame(base, eye_ov, mouth_ov)
    outside = (eye_ov[:, :, 3] == 0) & (mouth_ov[:, :, 3] == 0)
    assert np.array_equal(out[outside], base[outside])
    assert tuple(out[0, 0]) == (237, 237, 237, 0)
    assert tuple(out[40, 40]) == (50, 60, 70, 255)
    assert tuple(out[75, 55]) == (120, 110, 190, 255)


def test_verify_lite_3x3_independence_全9通りで差分0かつ重複検出が機能すること() -> None:
    h, w = 160, 160
    base = np.empty((h, w, 4), dtype=np.uint8)
    base[:, :] = (237, 237, 237, 0)
    base[20:140, 20:140] = (220, 225, 240, 255)

    face_rect = {"x": 30, "y": 30, "width": 100, "height": 90}
    eye_f, mouth_f, _ = build_default_face_masks(h, w, face_rect)

    def _overlay(mask_f: np.ndarray, bgr: tuple[int, int, int]) -> np.ndarray:
        ov = np.zeros((h, w, 4), dtype=np.uint8)
        ov[:, :, 0] = bgr[0]
        ov[:, :, 1] = bgr[1]
        ov[:, :, 2] = bgr[2]
        ov[:, :, 3] = np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)
        ov[ov[:, :, 3] == 0] = 0
        return ov

    good = LiteDiffResult(
        eyes_half_bgra=_overlay(eye_f, (90, 90, 90)),
        eyes_closed_bgra=_overlay(eye_f, (40, 40, 40)),
        mouth_small_bgra=_overlay(mouth_f, (130, 120, 210)),
        mouth_wide_bgra=_overlay(mouth_f, (100, 90, 220)),
        eye_mask_u8=np.clip(eye_f * 255.0, 0, 255).astype(np.uint8),
        mouth_mask_u8=np.clip(mouth_f * 255.0, 0, 255).astype(np.uint8),
        track_bounds={"eyes": {"x": 30, "y": 30, "width": 100, "height": 50}, "mouth": {"x": 55, "y": 80, "width": 50, "height": 40}},
    )
    qa, matrix = verify_lite_3x3_independence(base, good)
    assert len(matrix) == 3 and len(matrix[0]) == 3
    assert qa["passed"] is True
    assert qa["openClosedVsOrigRgbaDiff"] == 0.0
    assert qa["maxOuterRgbaDiff"] == 0.0
    assert qa["maxRowOutsideMouthDiff"] == 0.0
    assert qa["maxColOutsideEyeDiff"] == 0.0
    assert qa["eyeMouthOverlapPixels"] == 0

    # 目差分と意図的に重複させると不合格を検出できること
    bad_mouth = good.mouth_wide_bgra.copy()
    bad_mouth[eye_f > 0.5] = (10, 10, 200, 255)
    bad = LiteDiffResult(
        eyes_half_bgra=good.eyes_half_bgra,
        eyes_closed_bgra=good.eyes_closed_bgra,
        mouth_small_bgra=good.mouth_small_bgra,
        mouth_wide_bgra=bad_mouth,
        eye_mask_u8=good.eye_mask_u8,
        mouth_mask_u8=good.mouth_mask_u8,
        track_bounds=good.track_bounds,
    )
    qa_bad, _ = verify_lite_3x3_independence(base, bad)
    assert qa_bad["passed"] is False
    assert qa_bad["eyeMouthOverlapPixels"] > 0


def test_evaluate_eye_state_160ms標準瞬きの境界値遷移が正しいこと() -> None:
    cfg = BlinkTimingConfig()
    starts = [320]
    assert evaluate_eye_state(319, starts, cfg) == "open"
    assert evaluate_eye_state(320, starts, cfg) == "half"
    assert evaluate_eye_state(359, starts, cfg) == "half"
    assert evaluate_eye_state(360, starts, cfg) == "closed"
    assert evaluate_eye_state(419, starts, cfg) == "closed"
    assert evaluate_eye_state(420, starts, cfg) == "half"
    assert evaluate_eye_state(479, starts, cfg) == "half"
    assert evaluate_eye_state(480, starts, cfg) == "open"


def test_build_mouth_timeline_from_rms_ヒステリシスで境界ノイズのばたつきを抑えること() -> None:
    cfg = LipSyncConfig(
        frame_ms=20,
        open_small_rms=0.06,
        close_small_rms=0.035,
        open_wide_rms=0.18,
        close_wide_rms=0.12,
        min_hold_ms=40,
    )
    # open_small (0.06) と close_small (0.035) の中間 0.048 で上下しても small 維持、
    # 20ms の一瞬低下を吸収し、close_wide (0.12) 未満で small へ落ちることを検証
    rms = [0.01, 0.01, 0.08, 0.048, 0.050, 0.20, 0.01, 0.14, 0.09, 0.02, 0.02]
    segs = build_mouth_timeline_from_rms(rms, cfg)
    states_at = [evaluate_mouth_state(segs, i * 20) for i in range(len(rms))]
    assert states_at[0] == "closed"
    assert states_at[2] == "small"
    assert states_at[3] == "small"
    assert states_at[4] == "small"
    assert states_at[5] == "wide"
    assert states_at[6] == "wide"   # min_hold_ms=40ms により直後の 1 フレーム急落を保持
    assert states_at[7] == "wide"   # close_wide_rms=0.12 以上のため wide 維持
    assert states_at[8] == "small"  # close_wide_rms 未満で small へ移行
    assert states_at[9] == "small"  # min_hold_ms=40ms で 1 フレーム保持
    assert states_at[10] == "closed"


def test_build_mouth_timeline_from_wav_PCM音声から3段階口形を抽出すること(tmp_path: Path) -> None:
    wav_path = _write_test_pcm_wav(
        tmp_path / "voice.wav",
        [
            (100, 0.0),    # 無音 -> closed
            (120, 0.14),   # RMS ≈ 0.099 -> small
            (120, 0.45),   # RMS ≈ 0.318 -> wide
            (120, 0.0),    # 無音 -> closed
        ],
    )
    segs = build_mouth_timeline_from_wav(wav_path)
    assert evaluate_mouth_state(segs, 40) == "closed"
    assert evaluate_mouth_state(segs, 160) == "small"
    assert evaluate_mouth_state(segs, 280) == "wide"
    assert evaluate_mouth_state(segs, 420) == "closed"


def test_evaluate_mouth_state_シークおよび閉眼中音声停止で目トラックと独立すること() -> None:
    sched = build_section8_verification_schedule()
    blinks = sched["blinkStartsMs"]
    mouth_segs = sched["mouthSegments"]
    stop_ms = sched["audioStopMs"]

    # 工程 4: 発話と瞬きの独立重畳
    assert (evaluate_eye_state(0, blinks), evaluate_mouth_state(mouth_segs, 0, audio_stop_ms=stop_ms)) == ("open", "closed")
    assert (evaluate_eye_state(360, blinks), evaluate_mouth_state(mouth_segs, 360, audio_stop_ms=stop_ms)) == ("closed", "small")
    assert (evaluate_eye_state(380, blinks), evaluate_mouth_state(mouth_segs, 380, audio_stop_ms=stop_ms)) == ("closed", "wide")
    assert (evaluate_eye_state(420, blinks), evaluate_mouth_state(mouth_segs, 420, audio_stop_ms=stop_ms)) == ("half", "wide")

    # 完成の判定 3: 閉眼中 (920..1080 のうち 960ms) に音声停止 (970ms) -> 口のみ即 closed、目は 1020ms half -> 1080ms open
    assert (evaluate_eye_state(960, blinks), evaluate_mouth_state(mouth_segs, 960, audio_stop_ms=stop_ms)) == ("closed", "wide")
    assert (evaluate_eye_state(970, blinks), evaluate_mouth_state(mouth_segs, 970, audio_stop_ms=stop_ms)) == ("closed", "closed")
    assert (evaluate_eye_state(1020, blinks), evaluate_mouth_state(mouth_segs, 1020, audio_stop_ms=stop_ms)) == ("half", "closed")
    assert (evaluate_eye_state(1080, blinks), evaluate_mouth_state(mouth_segs, 1080, audio_stop_ms=stop_ms)) == ("open", "closed")


def test_run_build_lite_diff_manual入力とCLI実行で世代管理と楽観ロックが動作すること(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    char_png, face_rect = _make_sample_character_png(tmp_path / "char.png")
    assert (
        cli_main(
            [
                "--workspace",
                str(ws),
                "--owner",
                "u1",
                "--project",
                "p_manual",
                "init",
                "--image",
                str(char_png),
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "--workspace",
                str(ws),
                "--owner",
                "u1",
                "--project",
                "p_manual",
                "set-structure",
                "--face",
                f"{face_rect['x']},{face_rect['y']},{face_rect['width']},{face_rect['height']}",
                "--neck-pivot",
                "256,285",
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()

    base_bgra = cv2.imdecode(np.frombuffer(char_png.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    norm_w, norm_h = 1024, 1280
    # manual 用に閉眼・小開口 PNG（1024x1280 で自動配置）を準備
    ec_path = tmp_path / "eyes_closed_in.png"
    ms_path = tmp_path / "mouth_small_in.png"
    ec_img = np.full((norm_h, norm_w, 4), (225, 232, 248, 255), dtype=np.uint8)
    cv2.line(ec_img, (400, 420), (470, 420), (50, 40, 50, 255), 3)
    cv2.line(ec_img, (550, 420), (620, 420), (50, 40, 50, 255), 3)
    save_png_atomic(ec_path, ec_img)

    ms_img = np.full((norm_h, norm_w, 4), (225, 232, 248, 255), dtype=np.uint8)
    cv2.ellipse(ms_img, (512, 480), (20, 12), 0, 0, 180, (140, 120, 210, 255), -1)
    save_png_atomic(ms_path, ms_img)

    wav_path = _write_test_pcm_wav(tmp_path / "talk.wav", [(80, 0.0), (100, 0.30), (80, 0.0)])

    rc = cli_main(
        [
            "--workspace",
            str(ws),
            "--owner",
            "u1",
            "--project",
            "p_manual",
            "build-lite-diff",
            "--provider",
            "manual",
            "--eyes-closed",
            str(ec_path),
            "--mouth-small",
            str(ms_path),
            "--wav",
            str(wav_path),
            "--strict-qa",
        ]
    )
    assert rc == EXIT_OK
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["success"] is True
    assert out_json["qa"]["passed"] is True
    step4 = out_json["step4_blinkLipsync"]
    assert step4["mode"] == "lite_local_diff"
    assert step4["stale"] is False
    assert step4["wavTimelineCount"] > 0

    store = ProjectStore(ws, "u1", "p_manual")
    assert store.resolve_rel(step4["parts"]["eyes_half"]["path"]).is_file()
    assert store.resolve_rel(step4["parts"]["mouth_wide"]["path"]).is_file()
    assert store.resolve_rel(step4["diagnostics"]["matrix3x3"]).is_file()
    assert store.resolve_rel(step4["diagnostics"]["timelineStrip"]).is_file()
    assert store.resolve_rel(step4["preview"]["webp"]).is_file()
    assert store.resolve_rel(step4["preview"]["html"]).is_file()

    # 楽観ロック不一致で EXIT_REVISION_CONFLICT (3)
    rc_conflict = cli_main(
        [
            "--workspace",
            str(ws),
            "--owner",
            "u1",
            "--project",
            "p_manual",
            "build-lite-diff",
            "--provider",
            "manual",
            "--eyes-closed",
            str(ec_path),
            "--mouth-small",
            str(ms_path),
            "--expected-revision",
            "999",
        ]
    )
    assert rc_conflict == EXIT_REVISION_CONFLICT
    assert base_bgra.shape[0] == 640


def test_run_build_lite_diff_triptych入力から3x3一致検品とプレビューを生成すること(tmp_path: Path) -> None:
    ws = tmp_path / "work"
    char_png, face_rect = _make_sample_character_png(tmp_path / "char.png")
    trip_png = _make_sample_triptych_png(tmp_path / "trip.png", char_png)

    assert (
        cli_main(
            [
                "--workspace",
                str(ws),
                "--owner",
                "u1",
                "--project",
                "p_trip",
                "init",
                "--image",
                str(char_png),
            ]
        )
        == EXIT_OK
    )
    # orig (512x640) -> normalized (1024x1280) のスケールはちょうど 2.0 倍
    assert (
        cli_main(
            [
                "--workspace",
                str(ws),
                "--owner",
                "u1",
                "--project",
                "p_trip",
                "set-structure",
                "--face",
                f"{face_rect['x']*2},{face_rect['y']*2},{face_rect['width']*2},{face_rect['height']*2}",
                "--neck-pivot",
                "512,570",
            ]
        )
        == EXIT_OK
    )

    store = ProjectStore(ws, "u1", "p_trip")
    res = run_build_lite_diff(
        store,
        provider="triptych",
        triptych_image=trip_png,
        strict_qa=True,
    )
    assert res["qa"]["passed"] is True
    assert res["qa"]["openClosedVsOrigRgbaDiff"] == 0.0
    assert res["qa"]["maxOuterRgbaDiff"] == 0.0
    assert res["qa"]["eyeMouthOverlapPixels"] == 0
    assert EXIT_QA_FAILED == 5


def test_detect_chin_protect_mask_口パク差分で顎の輪郭線が保護され消えないこと(tmp_path: Path) -> None:
    # 明るい首/頬の下に濃い顎輪郭線を持つキャラ画像を生成
    img = np.empty((640, 512, 4), dtype=np.uint8)
    img[:, :] = (237, 237, 237, 0)
    # 首と頭肌（顎より下に首を伸ばし、その上に濃い顎の輪郭線を置く）
    cv2.rectangle(img, (216, 246), (296, 560), (200, 210, 228, 255), -1)
    cv2.ellipse(img, (256, 198), (92, 62), 0, 0, 360, (225, 232, 248, 255), -1)
    # 目・鼻・閉口
    cv2.circle(img, (216, 192), 14, (65, 165, 95, 255), -1)
    cv2.circle(img, (296, 192), 14, (65, 165, 95, 255), -1)
    cv2.circle(img, (256, 206), 2, (120, 125, 150, 255), -1)
    cv2.ellipse(img, (256, 226), (11, 3), 0, 0, 180, (70, 60, 80, 255), 2)
    # 濃い顎の輪郭線 (y ≈ 250..254)
    cv2.ellipse(img, (256, 224), (72, 28), 0, 25, 155, (45, 42, 68, 255), 3)
    # 前髪
    cv2.ellipse(img, (256, 150), (92, 34), 0, 180, 360, (145, 200, 160, 255), -1)

    char_path = tmp_path / "chin_char.png"
    save_png_atomic(char_path, img)
    face_rect = {"x": 182, "y": 168, "width": 148, "height": 84}

    # 3コマ（右コマで顎付近に色変化が及ぶように開口＋位置ズレ風エッジを置く）
    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
    white = np.clip(img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    left = white[70:310, 136:376].copy()
    mid_full = white.copy()
    cv2.circle(mid_full, (216, 192), 16, (225, 232, 248), -1)
    cv2.circle(mid_full, (296, 192), 16, (225, 232, 248), -1)
    cv2.ellipse(mid_full, (216, 194), (15, 4), 0, 0, 180, (55, 45, 55), 2)
    cv2.ellipse(mid_full, (296, 194), (15, 4), 0, 0, 180, (55, 45, 55), 2)
    middle = mid_full[70:310, 136:376].copy()

    right_full = white.copy()
    cv2.rectangle(right_full, (238, 220), (274, 242), (225, 232, 248), -1)
    cv2.ellipse(right_full, (256, 229), (12, 8), 0, 0, 180, (140, 120, 210), -1)
    right = right_full[70:310, 136:376].copy()

    trip_path = tmp_path / "chin_trip.png"
    ok, buf = cv2.imencode(".png", np.hstack([left, middle, right]))
    assert ok
    trip_path.write_bytes(buf.tobytes())

    chin_mask = detect_chin_protect_mask(img, face_rect)
    # 顎線中央 (x=244..268, y=250..254) が保護されていること
    chin_band = np.zeros_like(chin_mask)
    chin_band[250:255, 244:268] = True
    gray = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY)
    chin_line_pixels = chin_band & (gray < 120)
    assert np.any(chin_line_pixels)
    assert bool(np.all(chin_mask[chin_line_pixels]))

    res = build_lite_diff_from_triptych(img, trip_path, face_rect)
    assert int(res.mouth_small_bgra[:, :, 3][chin_line_pixels].max()) == 0
    assert int(res.mouth_wide_bgra[:, :, 3][chin_line_pixels].max()) == 0

    comp_small = compose_lite_frame(img, None, res.mouth_small_bgra)
    comp_wide = compose_lite_frame(img, None, res.mouth_wide_bgra)
    assert np.array_equal(comp_small[chin_line_pixels], img[chin_line_pixels])
    assert np.array_equal(comp_wide[chin_line_pixels], img[chin_line_pixels])
