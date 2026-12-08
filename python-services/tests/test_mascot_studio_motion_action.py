"""動的モーションアクションパイプラインおよび仮デモビルダーのユニットテスト。"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from mascot_studio.demo.build_motion_action_demo import build_motion_action_demo
from mascot_studio.image_io import load_validated_rgba, save_png_atomic
from mascot_studio.motion_action import (
    detect_loop_cycle,
    extract_frames_from_video,
    normalize_sequence_frames,
    pack_motion_action_sequence,
    remove_frame_backgrounds,
    select_active_motion_frames,
    split_sprite_grid,
)
from mascot_studio.motion_video_provider import (
    build_video_reference_frame,
    export_external_video_prompt_kit,
    generate_motion_video_gemini_omni,
)
from mascot_studio.slot_rig_editor import init_empty_slot_rig


def _find_ffmpeg() -> str | None:
    """テストで利用可能な ffmpeg パスを返す。"""
    found = shutil.which("ffmpeg")
    if found:
        return found
    win_path = Path("C:/Free/ffmpeg/bin/ffmpeg.exe")
    if win_path.is_file():
        return str(win_path)
    return None


def _make_character_rgba(width: int = 320, height: int = 440, *, x_shift: int = 0, crouch: float = 1.0) -> np.ndarray:
    """テスト用の簡易キャラクター BGRA 画像を生成する。"""
    bgra = np.zeros((height, width, 4), dtype=np.uint8)
    cx = width // 2 + x_shift
    body_h = int(round(180 * crouch))
    foot_y = height - 20
    torso_top = foot_y - body_h
    head_cy = max(55, torso_top - 55)

    # 足・胴体・頭・目を描画
    cv2.rectangle(bgra, (cx - 32, foot_y - 70), (cx - 8, foot_y), (120, 140, 200, 255), -1)
    cv2.rectangle(bgra, (cx + 8, foot_y - 70), (cx + 32, foot_y), (120, 140, 200, 255), -1)
    cv2.rectangle(bgra, (cx - 48, torso_top), (cx + 48, foot_y - 60), (95, 175, 130, 255), -1)
    cv2.circle(bgra, (cx, head_cy), 48, (215, 228, 250, 255), -1)
    cv2.circle(bgra, (cx - 16, head_cy - 5), 6, (40, 50, 70, 255), -1)
    cv2.circle(bgra, (cx + 16, head_cy - 5), 6, (40, 50, 70, 255), -1)
    return bgra


def test_split_sprite_grid_谷スナップで偏った4x2グリッドを8コマ分割し端ノイズを除去できる() -> None:
    """理想分割線から少しズレた配置でも谷スナップで欠けなく 8 分割でき、端ノイズが消える。"""
    sheet_w, sheet_h = 1600, 800
    sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    # 各セルの中心をやや偏らせて配置（col0 を広め、row0 を少し上寄せ）
    x_centers = [180, 580, 990, 1410]
    y_centers = [185, 595]
    cell_colors = [
        (40, 80, 200), (50, 140, 210), (70, 180, 90), (190, 140, 50),
        (160, 70, 180), (60, 170, 190), (200, 90, 110), (90, 110, 210),
    ]
    for r in range(2):
        for c in range(4):
            idx = r * 4 + c
            cx = x_centers[c]
            cy = y_centers[r]
            cv2.rectangle(sheet, (cx - 95, cy - 125), (cx + 95, cy + 125), cell_colors[idx], -1)

    # セル(0,0)の右端に隣接由来の微小ノイズ片を 1 つ置く
    cv2.rectangle(sheet, (376, 150), (382, 162), (30, 30, 30), -1)

    cells = split_sprite_grid(sheet, cols=4, rows=2, trim_border_noise=True)
    assert len(cells) == 8

    for idx, cell in enumerate(cells):
        # 主体ブロックが切り欠けずに残っていることを確認（元幅 191px）
        non_white = np.any(cell < 240, axis=2)
        ys, xs = np.where(non_white)
        assert len(xs) > 10000
        assert (xs.max() - xs.min() + 1) >= 185

    # セル0の右端ノイズが除去されていることを確認
    assert np.all(cells[0][150:162, -10:] >= 245)


def test_detect_loop_cycle_3周期合成フレームから正確な周期8と8インデックスを検出できる() -> None:
    """周期 8 の循環アニメーション 24 フレームから周期 8 と等間隔 8 枚を検出できる。"""
    frames: list[np.ndarray] = []
    for i in range(24):
        phase = i % 8
        img = np.full((128, 128, 3), 255, dtype=np.uint8)
        cx = 64 + int(round(26 * np.sin(2.0 * np.pi * phase / 8.0)))
        cy = 64 + int(round(18 * np.cos(2.0 * np.pi * phase / 8.0)))
        cv2.circle(img, (cx, cy), 18, (60, 160, 90), -1)
        frames.append(img)

    res = detect_loop_cycle(frames, min_period=6, max_period=12, target_frames=8)
    assert res["period"] == 8
    assert len(res["indices"]) == 8
    assert res["indices"] == sorted(res["indices"])
    assert len(set(res["indices"])) == 8
    assert res["loopError"] < 0.02


def test_select_active_motion_frames_前後の静止区間を除いて動作区間を等間隔抽出できる() -> None:
    """前後に静止フレームを含むワンショット動画から、動作区間だけを等間隔で抽出できる。"""
    frames: list[np.ndarray] = []
    # 前半 8 フレームは静止
    for _ in range(8):
        img = np.full((128, 128, 3), 255, dtype=np.uint8)
        cv2.circle(img, (64, 96), 16, (60, 160, 90), -1)
        frames.append(img)
    # 中間 16 フレームで上下ジャンプ
    for i in range(16):
        img = np.full((128, 128, 3), 255, dtype=np.uint8)
        y = 96 - int(round(50 * np.sin(np.pi * i / 15.0)))
        cv2.circle(img, (64, y), 16, (60, 160, 90), -1)
        frames.append(img)
    # 後半 8 フレームも静止
    for _ in range(8):
        img = np.full((128, 128, 3), 255, dtype=np.uint8)
        cv2.circle(img, (64, 96), 16, (60, 160, 90), -1)
        frames.append(img)

    res = select_active_motion_frames(frames, target_frames=12)
    assert res["start"] >= 6
    assert res["end"] <= 26
    assert len(res["indices"]) == 12
    assert res["indices"] == sorted(res["indices"])
    assert len(set(res["indices"])) == 12


def test_extract_frames_from_video_実ffmpegで合成MP4を展開しループ検出まで通せる(tmp_path: Path, monkeypatch) -> None:
    """実 ffmpeg で一時 MP4 を生成し、フレーム展開からループ周期検出まで一気通貫で動く。"""
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is None:
        pytest.skip("ffmpeg が利用できない環境のためスキップ")

    frame_dir = tmp_path / "src_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for i in range(24):
        phase = i % 8
        img = np.full((160, 160, 3), 255, dtype=np.uint8)
        cx = 80 + int(round(34 * np.cos(2.0 * np.pi * phase / 8.0)))
        cy = 80 + int(round(22 * np.sin(2.0 * np.pi * phase / 8.0)))
        cv2.circle(img, (cx, cy), 22, (40, 130, 210), -1)
        cv2.imwrite(str(frame_dir / f"f_{i:03d}.png"), img)

    mp4_path = tmp_path / "loop.mp4"
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            "8",
            "-i",
            str(frame_dir / "f_%03d.png"),
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"テスト用 MP4 生成に失敗: {proc.stderr}")

    extracted = extract_frames_from_video(mp4_path, max_fps=8.0, max_frames=32, ffmpeg_bin=ffmpeg_exe)
    assert len(extracted) >= 16
    loop_info = detect_loop_cycle(extracted, min_period=6, max_period=12, target_frames=8)
    assert loop_info["period"] in (7, 8, 9)
    assert len(loop_info["indices"]) == 8

    from mascot_studio import motion_action

    with monkeypatch.context() as patch:
        patch.setattr(motion_action, "extract_frames_from_video", lambda *_a, **_kw: pytest.fail("ffmpeg フォールバックが呼ばれました"))
        selected, info = motion_action.extract_selected_frames_from_video(
            mp4_path, lambda signatures: motion_action.detect_loop_signatures(
                signatures, min_period=6, max_period=12, target_frames=8,
            ), max_fps=8, max_frames=32,
        )
    assert info["period"] == loop_info["period"]
    assert len(selected) == 8
    assert all(frame.shape == (160, 160, 3) for frame in selected)


def test_remove_frame_backgrounds_透過済みフレームをスキップし不透明フレームのみ背景除去できる() -> None:
    """透過済み BGRA には背景除去器を呼ばず、不透明フレームのみ remover を呼んでゴミ除去する。"""
    transparent = _make_character_rgba()
    opaque = np.full((440, 320, 3), 255, dtype=np.uint8)
    cv2.rectangle(opaque, (110, 80), (210, 400), (80, 160, 110), -1)

    called = 0

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        nonlocal called
        called += 1
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        white = np.all(bgr >= 245, axis=2)
        bgra[white] = 0
        # 右上に微小孤立ゴミを追加して除去されるか確認
        bgra[5:9, 5:9] = (20, 20, 20, 255)
        return bgra

    cleaned = remove_frame_backgrounds([transparent, opaque], remover=fake_remover)
    assert called == 1
    assert len(cleaned) == 2
    assert int(np.max(cleaned[1][5:9, 5:9, 3])) == 0


def test_normalize_sequence_frames_groundモードでサイズ差のあるコマを基準身長と接地ラインへ揃えられる() -> None:
    """大きさが異なるコマ群を ground モードで目標身長と groundAnchor.y に接地揃えできる。"""
    f1 = _make_character_rgba(300, 400)
    f2 = cv2.resize(_make_character_rgba(300, 400), (210, 280), interpolation=cv2.INTER_AREA)

    normalized = normalize_sequence_frames(
        [f1, f2],
        canvas_w=1024,
        canvas_h=1280,
        ground_anchor=(512, 1257),
        ref_height=960,
        anchor_mode="ground",
        center_mode="body",
    )
    assert len(normalized) == 2
    for item in normalized:
        assert abs((item["footBottomY"] - item["headTopY"]) - 960) <= 12
        assert abs(item["footBottomY"] - 1257) <= 3


def test_normalize_sequence_frames_jumpモードでしゃがみコマを過大拡大せず統一スケールに保てる() -> None:
    """jump モードではしゃがみコマを立ち身長まで拡大せず、元の比率を保ったまま配置する。"""
    stand = _make_character_rgba(320, 460, crouch=1.0)
    crouch = _make_character_rgba(320, 460, crouch=0.55)
    # 空中コマ（セル上方に移動）
    air = np.zeros((460, 320, 4), dtype=np.uint8)
    fg = stand[80:440, 80:240]
    air[10 : 10 + fg.shape[0], 80 : 80 + fg.shape[1]] = fg

    normalized = normalize_sequence_frames(
        [stand, crouch, air],
        canvas_w=1024,
        canvas_h=1280,
        ground_anchor=(512, 1257),
        ref_height=900,
        anchor_mode="jump",
        center_mode="body",
    )
    stand_h = normalized[0]["canvasPos"]["h"]
    crouch_h = normalized[1]["canvasPos"]["h"]
    assert crouch_h < stand_h * 0.85
    assert abs(normalized[0]["footBottomY"] - 1257) <= 3
    assert normalized[2]["footBottomY"] < normalized[0]["footBottomY"] - 40


def test_pack_motion_action_sequence_専用シートPNGとsequence定義を正しく生成できる(tmp_path: Path) -> None:
    """正規化済み 8 フレームを専用シートへパッキングし、sequence スキーマを返す。"""
    frames = [_make_character_rgba(260, 380, x_shift=(i % 4) * 4) for i in range(8)]
    normalized = normalize_sequence_frames(
        frames,
        ground_anchor=(512, 1257),
        ref_height=920,
        anchor_mode="ground",
    )
    sheet_path = tmp_path / "actions" / "walk_sheet.png"
    entry = pack_motion_action_sequence(
        sheet_path,
        "walk",
        "歩く（右向き）",
        normalized,
        fps=10,
        loop="cycle",
        locomotion={"vx": 150, "facing": "right", "allowMirror": True},
    )
    assert sheet_path.is_file()
    loaded = load_validated_rgba(sheet_path)
    assert loaded.width >= 512 and loaded.height >= 512
    assert entry["kind"] == "sequence"
    seq = entry["sequence"]
    assert seq["sheetImage"] == "actions/walk_sheet.png"
    assert len(seq["frames"]) == 8
    assert seq["locomotion"]["vx"] == 150
    for f in seq["frames"]:
        assert "headTopY" in f and "canvasPos" in f and "sheet" in f


def test_build_motion_action_demo_localプロバイダでHTML仮デモとコンタクトシートを生成できる(tmp_path: Path) -> None:
    """ローカル合成プロバイダで簡易リグから仮デモ HTML・コンタクトシート・マニフェストを生成できる。"""
    rig_dir = tmp_path / "rig"
    out_dir = tmp_path / "demo_out"
    stand_png = tmp_path / "standing.png"
    char = _make_character_rgba(1024, 1280)
    save_png_atomic(stand_png, char)
    init_empty_slot_rig(rig_dir, base_image_path=stand_png, name="テストちゃん")

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        white = np.all(bgr >= 245, axis=2)
        bgra[white] = 0
        return bgra

    result = build_motion_action_demo(
        rig_dir=rig_dir,
        out_dir=out_dir,
        actions=["walk", "spin", "jump"],
        provider="local",
        remover=fake_remover,
    )
    html_path = result["htmlPath"]
    assert html_path.is_file()
    assert result["contactPath"].is_file()
    assert result["manifestPath"].is_file()

    manifest = json.loads(result["manifestPath"].read_text(encoding="utf-8"))
    assert set(manifest["actions"].keys()) == {"walk", "spin", "jump"}

    html_text = html_path.read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*?)</script>", html_text)
    assert m is not None
    # Node.js が存在する場合は埋め込み JS の構文も検査する
    node_exe = shutil.which("node")
    if node_exe:
        js_file = tmp_path / "demo_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        proc = subprocess.run([node_exe, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_build_video_reference_frame_基準立ち絵指定時は座りポーズを拡大せず共通スケールと床位置で配置すること() -> None:
    standing = np.zeros((400, 300, 4), dtype=np.uint8)
    sitting = np.zeros_like(standing)
    standing[20:360, 100:200] = (20, 40, 60, 255)
    sitting[180:360, 125:225] = (20, 40, 60, 255)

    def bounds(image: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(image[:, :, 0] < 128)
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    kwargs = {"reference_canvas_bgra": standing, "ground_anchor": (150, 362)}
    x1, y1, x2, y2 = bounds(build_video_reference_frame(standing, **kwargs))
    sx1, sy1, sx2, sy2 = bounds(build_video_reference_frame(sitting, **kwargs))
    assert abs((sx2 - sx1) - (x2 - x1)) <= 1
    assert abs(sy2 - y2) <= 1
    assert abs(y2 - 1172) <= 1
    assert abs((sy2 - sy1) / (y2 - y1) - 180 / 340) < 0.01
    assert sx1 > x1
    assert bounds(build_video_reference_frame(sitting, reference_canvas_bgra=standing)) == (sx1, sy1, sx2, sy2)


def test_build_video_reference_frame_9対16と16対9の純白背景リファレンス画像を余白付きで生成できる() -> None:
    """透過立ち絵から 9:16 (720x1280) と 16:9 (1280x720) の純白背景リファレンス画像を正しく生成できる。"""
    char = _make_character_rgba(640, 960)
    ref_portrait = build_video_reference_frame(char, aspect_ratio="9:16")
    assert ref_portrait.shape == (1280, 720, 3)
    assert np.all(ref_portrait[:10, :10] == 255)
    assert np.any(ref_portrait < 240)

    ref_landscape = build_video_reference_frame(char, aspect_ratio="16:9")
    assert ref_landscape.shape == (720, 1280, 3)
    assert np.all(ref_landscape[:10, :10] == 255)
    assert np.any(ref_landscape < 240)


def test_generate_motion_video_gemini_omni_インラインBase64応答をローカルMP4とメタJSONへ保存できる(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini Omni のインライン base64 動画応答をローカル MP4 と .meta.json へ保存できる。"""
    monkeypatch.setenv("GEMINI_API_KEY", "test-omni-key")
    char = _make_character_rgba(400, 600)
    out_mp4 = tmp_path / "raw" / "spin_video.mp4"
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42fake-video-payload"
    captured: dict[str, object] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, object], timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "id": "v1_test_inline",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "video",
                            "mime_type": "video/mp4",
                            "data": base64.b64encode(fake_mp4).decode("ascii"),
                        }
                    ],
                }
            ],
        }

    saved_path, meta = generate_motion_video_gemini_omni(
        char,
        action_id="spin",
        out_video_path=out_mp4,
        aspect_ratio="9:16",
        resolution="720p",
        duration_sec=4,
        post_transport=fake_post,
    )
    assert saved_path == out_mp4
    assert out_mp4.read_bytes() == fake_mp4
    meta_path = out_mp4.with_suffix(".meta.json")
    assert meta_path.is_file()
    assert meta["interactionId"] == "v1_test_inline"
    assert meta["resolution"] == "720p"
    assert meta["durationSec"] == 4

    sent_payload = captured["payload"]
    assert isinstance(sent_payload, dict)
    assert sent_payload["model"] == "gemini-omni-1.2-flash"
    assert sent_payload["response_format"] == {
        "type": "video",
        "aspect_ratio": "9:16",
        "resolution": "720p",
        "duration": "4s",
    }
    # First & Last Frame Interpolation のため画像 2 枚＋テキスト 1 件が送られる
    sent_input = sent_payload["input"]
    assert isinstance(sent_input, list)
    assert [item["type"] for item in sent_input] == ["image", "image", "text"]


def test_generate_motion_video_gemini_omni_URI配信応答をACTIVE待機後にダウンロードしてローカル保存できる(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1080p 指定時に delivery=uri・store=true で送信し、PROCESSING→ACTIVE 待機後に MP4 を保存できる。"""
    monkeypatch.setenv("GEMINI_API_KEY", "test-omni-key")
    char = _make_character_rgba(400, 600)
    out_mp4 = tmp_path / "raw" / "spin_1080p.mp4"
    fake_mp4 = b"\x00\x00\x00\x18ftypisom1080p-stream"
    poll_states = iter([{"state": "PROCESSING"}, {"state": "ACTIVE"}])
    captured: dict[str, object] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, object], timeout: float):
        captured["payload"] = payload
        return 200, {
            "id": "v1_test_uri",
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "video",
                            "mime_type": "video/mp4",
                            "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc-123:download?alt=media",
                        }
                    ],
                }
            ],
        }

    def fake_get_json(url: str, headers: dict[str, str], timeout: float):
        assert url.endswith("/v1beta/files/abc-123")
        return 200, next(poll_states)

    def fake_get_bytes(url: str, headers: dict[str, str], timeout: float):
        assert "files/abc-123:download" in url
        return 200, fake_mp4

    saved_path, meta = generate_motion_video_gemini_omni(
        char,
        action_id="spin",
        out_video_path=out_mp4,
        aspect_ratio="9:16",
        resolution="1080p",
        duration_sec=4,
        post_transport=fake_post,
        get_json_transport=fake_get_json,
        get_bytes_transport=fake_get_bytes,
        poll_interval_sec=0.0,
    )
    assert saved_path == out_mp4
    assert out_mp4.read_bytes() == fake_mp4
    assert meta["delivery"] == "uri"
    sent_payload = captured["payload"]
    assert isinstance(sent_payload, dict)
    assert sent_payload["store"] is True
    assert sent_payload["response_format"]["delivery"] == "uri"


def test_export_external_video_prompt_kit_外部ツール向けリファレンス画像と日本語英語プロンプト集を出力できる(
    tmp_path: Path,
) -> None:
    """有料 API 未契約ユーザー向けに 9:16 リファレンス PNG とプロンプトガイド Markdown を出力できる。"""
    char = _make_character_rgba(640, 960)
    kit = export_external_video_prompt_kit(
        char,
        out_dir=tmp_path / "video_kit",
        actions=["walk", "spin", "jump"],
        aspect_ratio="9:16",
    )
    assert kit["frontRefPath"].is_file()
    assert kit["guidePath"].is_file()
    md_text = kit["guidePath"].read_text(encoding="utf-8")
    assert "Google Flow" in md_text
    assert "### `spin`" in md_text
    assert "ターンテーブル" in md_text


def test_build_motion_action_demo_gemini_omniでローカル保存した動画からreuse_rawでAPI再呼び出しせず再生成できる(
    tmp_path: Path,
) -> None:
    """gemini-omni で初回生成してローカル保存した MP4 を使い、--reuse-raw で API 再呼び出しなしに別コマ数で再生成できる。"""
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is None:
        pytest.skip("ffmpeg が利用できない環境のためスキップ")

    rig_dir = tmp_path / "rig"
    out_dir = tmp_path / "demo_omni"
    stand_png = tmp_path / "standing.png"
    save_png_atomic(stand_png, _make_character_rgba(1024, 1280))
    init_empty_slot_rig(rig_dir, base_image_path=stand_png, name="テストちゃん")

    # テスト用合成 MP4 を事前生成
    src_frames_dir = tmp_path / "src_frames"
    src_frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(24):
        img = np.full((320, 180, 3), 255, dtype=np.uint8)
        shift = int(round(20 * np.sin(2.0 * np.pi * i / 23.0)))
        cv2.rectangle(img, (65 + shift, 70), (115 + shift, 280), (70, 165, 110), -1)
        cv2.imwrite(str(src_frames_dir / f"f_{i:03d}.png"), img)

    sample_mp4 = tmp_path / "sample_spin.mp4"
    proc = subprocess.run(
        [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", "12", "-i", str(src_frames_dir / "f_%03d.png"),
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(sample_mp4),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"テスト用 MP4 生成に失敗: {proc.stderr}")

    gen_calls = 0

    def fake_video_gen(orig_1024: np.ndarray, *, out_video_path: Path, **kwargs: object):
        nonlocal gen_calls
        gen_calls += 1
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample_mp4, out_video_path)
        return out_video_path, {"bytes": out_video_path.stat().st_size}

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        bgra[np.all(bgr >= 245, axis=2)] = 0
        return bgra

    # 1 回目: API 経由で動画生成し raw/spin_video.mp4 へ保存
    res1 = build_motion_action_demo(
        rig_dir=rig_dir,
        out_dir=out_dir,
        actions=["spin"],
        provider="gemini-omni",
        video_frames=8,
        video_generator=fake_video_gen,
        remover=fake_remover,
    )
    assert gen_calls == 1
    assert (out_dir / "raw" / "spin_video.mp4").is_file()
    assert len(res1["manifest"]["actions"]["spin"]["sequence"]["frames"]) == 8

    # 2 回目: reuse_raw=True でローカル MP4 から 12 コマへ再生成（API は呼ばれない）
    res2 = build_motion_action_demo(
        rig_dir=rig_dir,
        out_dir=out_dir,
        actions=["spin"],
        provider="gemini-omni",
        reuse_raw=True,
        video_frames=12,
        video_generator=fake_video_gen,
        remover=fake_remover,
    )
    assert gen_calls == 1
    assert len(res2["manifest"]["actions"]["spin"]["sequence"]["frames"]) == 12


def test_slot_motion_pipeline_動的アクション生成とrepack保持と外部動画取込とキット出力が動作する(
    tmp_path: Path,
) -> None:
    """slot_motion_pipeline で local 生成・repack 後の sequence シート保持・外部動画取込・動画キット出力が一貫動作する。"""
    from mascot_studio.slot_motion_pipeline import (
        export_slot_video_kit,
        generate_slot_motion_action,
        import_slot_motion_video,
    )
    from mascot_studio.slot_rig_editor import _load_raw_regions, repack_slot_rig

    rig_dir = tmp_path / "slot_rig"
    stand_png = tmp_path / "standing.png"
    save_png_atomic(stand_png, _make_character_rgba(1024, 1280))
    init_empty_slot_rig(rig_dir, base_image_path=stand_png, name="テストちゃん")

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        bgra[np.all(bgr >= 245, axis=2)] = 0
        return bgra

    gen_res = generate_slot_motion_action(
        rig_dir,
        action_id="spin",
        label="くるっと回転",
        provider="local",
        remover=fake_remover,
    )
    assert gen_res["success"] is True
    manifest = gen_res["manifest"]
    assert manifest["actions"]["spin"]["kind"] == "sequence"
    assert manifest["actions"]["spin"]["sequence"]["sheetId"] == "spin"
    assert manifest["sheets"]["spin"]["image"] == "actions/spin_sheet.png"
    assert (rig_dir / "actions" / "spin_sheet.png").is_file()

    # repack_slot_rig を実行しても動的モーション専用シート定義が維持される
    repacked = repack_slot_rig(rig_dir, manifest, _load_raw_regions(rig_dir, manifest))
    assert "spin" in repacked["sheets"]
    assert repacked["sheets"]["spin"]["image"] == "actions/spin_sheet.png"

    # 外部動画キット出力
    kit_res = export_slot_video_kit(rig_dir, out_dir=tmp_path / "kit", actions=["spin"], aspect_ratio="9:16")
    assert kit_res["success"] is True
    assert Path(kit_res["guidePath"]).is_file()
    assert Path(kit_res["frontRefPath"]).is_file()

    # ffmpeg があれば外部動画取り込み＆ローカルキャッシュ保存も検証
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe is not None:
        src_dir = tmp_path / "vid_src"
        src_dir.mkdir(parents=True, exist_ok=True)
        for i in range(16):
            img = np.full((320, 180, 3), 255, dtype=np.uint8)
            dx = int(round(16 * np.sin(2.0 * np.pi * i / 15.0)))
            cv2.rectangle(img, (65 + dx, 70), (115 + dx, 280), (70, 165, 110), -1)
            cv2.imwrite(str(src_dir / f"f_{i:03d}.png"), img)
        user_mp4 = tmp_path / "user_walk.mp4"
        proc = subprocess.run(
            [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", "12", "-i", str(src_dir / "f_%03d.png"),
                "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(user_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            imp = import_slot_motion_video(
                rig_dir,
                action_id="walk",
                video_path=user_mp4,
                video_frames=8,
                remover=fake_remover,
            )
            assert imp["success"] is True
            assert Path(imp["cachedVideo"]).is_file()
            assert imp["manifest"]["actions"]["walk"]["kind"] == "sequence"
            assert (rig_dir / "actions" / "walk_sheet.png").is_file()


def test_load_and_patch_comfy_video_workflow_MiniMaxH3の1枚参照で未使用参照ノードを除去し解像度と秒数とプロンプトを差し替える() -> None:
    """実ワークフロー API_video_minimax_h3_r2v.json で 1 枚参照時の未使用 LoadImage 除去・プロンプト・9:16・秒数・シード差し替えを検証する。"""
    from mascot_studio.comfyui_client import load_and_patch_comfy_video_workflow
    from mascot_studio.motion_video_provider import resolve_default_comfyui_video_workflow

    wf_path = resolve_default_comfyui_video_workflow()
    assert wf_path.is_file(), f"ワークフロー JSON が見つかりません: {wf_path}"

    graph, out_nodes = load_and_patch_comfy_video_workflow(
        workflow_path=wf_path,
        uploaded_images=["shiro_ref_0.png"],
        prompt_text="Use <Picture 1> as the exact character reference. Spin 360 degrees.",
        seed=123456789,
        aspect_ratio="9:16",
        megapixels=None,
        duration_sec=4.0,
    )

    assert graph["137"]["inputs"]["image"] == "shiro_ref_0.png"
    assert "ref_images.ref_image_0" in graph["136"]["inputs"]
    assert "ref_images.ref_image_1" not in graph["136"]["inputs"]
    assert "139" not in graph
    assert graph["138"]["inputs"]["value"] == "Use <Picture 1> as the exact character reference. Spin 360 degrees."
    assert graph["115"]["inputs"]["aspect_ratio"] == "9:16 (Portrait Widescreen)"
    assert graph["115"]["inputs"]["megapixels"] == 0.4
    assert graph["132"]["inputs"]["value"] == 4.0
    assert graph["129"]["inputs"]["noise_seed"] == 123456789
    assert out_nodes == ["92"]


def test_generate_motion_video_comfyui_MiniMaxH3モック実行で動画を保存しPicture1タグ付きプロンプトを送る(
    tmp_path: Path,
) -> None:
    """generate_motion_video_comfyui が参照画像アップロード・<Picture 1> プロンプト投入・SaveVideo 取得・MP4/メタ保存を一貫実行する。"""
    from mascot_studio.comfyui_client import ComfyUiClient
    from mascot_studio.motion_video_provider import (
        build_minimax_h3_prompt,
        generate_motion_video_comfyui,
    )

    h3_spin_prompt = build_minimax_h3_prompt("spin")
    for required_section in (
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
        "<Subject 1>",
        "<Picture 1>",
        "fully_preserved",
        "[Shot 1]",
    ):
        assert required_section in h3_spin_prompt

    captured: dict[str, object] = {}
    fake_mp4 = b"\x00\x00\x00\x20ftypisom_fake_minimax_h3_video"

    def fake_multipart(url: str, headers: dict, fields: dict, files: list, timeout: float):
        captured["upload_url"] = url
        captured["upload_count"] = int(captured.get("upload_count", 0)) + 1
        return 200, {"name": "uploaded_shiro.png", "subfolder": ""}

    def fake_post_json(url: str, headers: dict, payload: dict, timeout: float):
        if url.endswith("/free"):
            captured["free_payload"] = payload
            return 200, {}
        captured["prompt_url"] = url
        captured["prompt_graph"] = payload["prompt"]
        return 200, {"prompt_id": "prompt-h3-001", "node_errors": {}}

    def fake_get_json(url: str, headers: dict, timeout: float):
        captured["history_url"] = url
        return 200, {
            "prompt-h3-001": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {
                    "92": {
                        "images": [
                            {"filename": "MiniMax_H3_00001_.mp4", "subfolder": "video", "type": "output"}
                        ]
                    }
                },
            }
        }

    def fake_get_bytes(url: str, headers: dict, timeout: float):
        captured["view_url"] = url
        return 200, fake_mp4

    client = ComfyUiClient(
        base_url="http://127.0.0.1:8188",
        json_transport=fake_post_json,
        multipart_transport=fake_multipart,
        get_json_transport=fake_get_json,
        get_bytes_transport=fake_get_bytes,
        sleep_fn=lambda _: None,
    )

    out_video = tmp_path / "ai_raw" / "motion" / "spin_video.mp4"
    saved_path, meta = generate_motion_video_comfyui(
        _make_character_rgba(1024, 1280),
        action_id="spin",
        out_video_path=out_video,
        prompt_override="happy energetic twirl",
        aspect_ratio="9:16",
        resolution="720p",
        duration_sec=5,
        seed=42,
        client=client,
    )

    assert saved_path == out_video
    assert saved_path.read_bytes() == fake_mp4
    assert saved_path.with_suffix(".meta.json").is_file()
    assert meta["provider"] == "comfyui"
    assert meta["promptId"] == "prompt-h3-001"
    assert captured["upload_count"] == 1
    assert "MiniMax_H3_00001_.mp4" in str(captured["view_url"])

    sent_graph = captured["prompt_graph"]
    assert isinstance(sent_graph, dict)
    assert "139" not in sent_graph
    assert "<Picture 1>" in sent_graph["138"]["inputs"]["value"]
    assert "happy energetic twirl" in sent_graph["138"]["inputs"]["value"]
    assert sent_graph["115"]["inputs"]["aspect_ratio"] == "9:16 (Portrait Widescreen)"
    assert captured["free_payload"] == {"unload_models": True, "free_memory": True}


def test_assist_action_prompt_CloudGeminiとローカルLMStudioの両方でプロンプト作成とモデル自動検出ができる(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """assist_action_prompt が Cloud AI (Gemini) とローカル LLM (LM Studio) の両方で動作し非ループバック URL を拒否する。"""
    from mascot_studio.errors import InvalidInputError
    from mascot_studio.prompt_assistant import assist_action_prompt

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-12345")

    gemini_calls: list[dict[str, object]] = []

    def fake_gemini_post(url: str, headers: dict, payload: dict, timeout: float):
        gemini_calls.append({"url": url, "payload": payload})
        body = json.dumps(
            {
                "prompt": "Use <Picture 1> as the exact character reference. Cast a sparkling spell cleanly on #FFFFFF background.",
                "notesJa": "0〜1秒で構え、1〜3.5秒で光の魔法を放ち、5秒で立ち姿に戻る構成です。",
                "recommendedDurationSec": 5,
                "recommendedExtractMode": "oneshot",
                "recommendedLoop": "oneshot",
            },
            ensure_ascii=False,
        )
        return 200, {"candidates": [{"content": {"parts": [{"text": body}]}}]}

    res_cloud = assist_action_prompt(
        mode="motion",
        action_id="cast_magic",
        label="魔法を使う",
        idea="杖を振ってキラキラした光を放つ",
        target_engine="comfyui",
        llm_provider="gemini",
        transport=fake_gemini_post,
    )
    assert res_cloud["success"] is True
    assert res_cloud["provider"] == "gemini"
    assert "<Picture 1>" in res_cloud["prompt"]
    assert res_cloud["recommendedDurationSec"] == 5
    assert res_cloud["recommendedExtractMode"] == "oneshot"
    assert res_cloud["recommendedLoop"] == "oneshot"
    # comfyui 向けシステムプロンプトが MiniMax-H3 Full-Reference 6 セクション仕様を含むこと
    sent_sys = gemini_calls[0]["payload"]["systemInstruction"]["parts"][0]["text"]
    for token in ("subject_definitions:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:", "The camera holds a static shot"):
        assert token in sent_sys

    # ローカル LLM (LM Studio): モデル名省略時に /v1/models から自動検出する
    local_urls: list[str] = []

    def fake_local_get(url: str, headers: dict, timeout: float):
        local_urls.append(url)
        return 200, {"data": [{"id": "qwen2.5-14b-instruct"}]}

    def fake_local_post(url: str, headers: dict, payload: dict, timeout: float):
        local_urls.append(url)
        assert payload["model"] == "qwen2.5-14b-instruct"
        return 200, {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "prompt": "Raise both hands gently to cast a small glowing magic sparkle in front of chest.",
                                "notesJa": "ローカル LLM がポーズ向けに整理しました。",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }

    res_local = assist_action_prompt(
        mode="pose",
        action_id="cast_magic",
        label="魔法を使う",
        idea="両手で小さな魔法の光を出すポーズ",
        llm_provider="lmstudio",
        llm_base_url="http://127.0.0.1:1234",
        transport=fake_local_post,
        get_transport=fake_local_get,
    )
    assert res_local["success"] is True
    assert res_local["provider"] == "lmstudio"
    assert res_local["model"] == "qwen2.5-14b-instruct"
    assert local_urls[0].endswith("/v1/models")
    assert local_urls[1].endswith("/v1/chat/completions")

    # 非ループバックの任意 URL は拒否される
    with pytest.raises(InvalidInputError):
        assist_action_prompt(
            mode="motion",
            action_id="cast_magic",
            llm_provider="lmstudio",
            llm_base_url="http://example.com:1234",
        )


def test_slot_motion_pipeline_アクション毎の保存プロンプトが再生成時に保持され完全プロンプトが優先適用される(
    tmp_path: Path,
) -> None:
    """slot_rig.json に保存済みの prompts.motion / motionIdea が生成後も保持され、完全プロンプトは重複追記されず採用される。"""
    from mascot_studio.motion_video_provider import build_minimax_h3_prompt
    from mascot_studio.slot_motion_pipeline import generate_slot_motion_action

    full_prompt = (
        "Use <Picture 1> as the exact character reference. <Picture 1> raises a wand and casts a gentle light spell "
        "on a pure flat #FFFFFF white background. Camera is 100% locked and static with no floor and no shadows."
    )
    assert build_minimax_h3_prompt("cast_magic", full_prompt, label="魔法を使う") == full_prompt
    assert "魔法を使う" in build_minimax_h3_prompt("cast_magic", "", label="魔法を使う")

    rig_dir = tmp_path / "slot_rig"
    stand_png = tmp_path / "standing.png"
    save_png_atomic(stand_png, _make_character_rgba(1024, 1280))
    manifest = init_empty_slot_rig(rig_dir, base_image_path=stand_png, name="テストちゃん")
    manifest["actions"]["cast_magic"] = {
        "label": "魔法を使う",
        "baseRegion": "base",
        "prompts": {
            "motion": full_prompt,
            "motionIdea": "杖を振って光の魔法を使う",
            "pose": "hold magic wand gently",
        },
    }
    (rig_dir / "slot_rig.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=4), encoding="utf-8")

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        bgra[np.all(bgr >= 245, axis=2)] = 0
        return bgra

    res = generate_slot_motion_action(
        rig_dir,
        action_id="cast_magic",
        provider="local",
        remover=fake_remover,
    )
    saved_prompts = res["manifest"]["actions"]["cast_magic"].get("prompts")
    assert saved_prompts == {
        "motion": full_prompt,
        "motionIdea": "杖を振って光の魔法を使う",
        "pose": "hold magic wand gently",
    }


def test_load_and_patch_comfy_video_workflow_MiniMaxH3I2Vの単体I2Vと2枚FL2Vで孤立ノード除去とlast_frame接続を行う() -> None:
    """実ワークフロー API_video_minimax_h3_i2v.json で I2V (1枚)・FL2V (2枚)・孤立ノード 119/120 除去・:区切り ID を検証する。"""
    from mascot_studio.comfyui_client import load_and_patch_comfy_video_workflow
    from mascot_studio.motion_video_provider import resolve_default_comfyui_i2v_workflow

    wf_path = resolve_default_comfyui_i2v_workflow()
    assert wf_path.is_file(), f"I2V ワークフロー JSON が見つかりません: {wf_path}"

    # 1. I2V (1枚のみ)
    g_i2v, outs_i2v = load_and_patch_comfy_video_workflow(
        workflow_path=wf_path,
        uploaded_images=["stand_pose.png"],
        prompt_text="I2V test prompt",
        seed=777,
        aspect_ratio="9:16",
        megapixels=None,
        duration_sec=4.0,
    )
    assert outs_i2v == ["92"]
    assert g_i2v["114"]["inputs"]["image"] == "stand_pose.png"
    assert "last_frame" not in g_i2v["105:104"]["inputs"]
    assert g_i2v["105:104"]["inputs"]["prompt"] == "I2V test prompt"
    assert g_i2v["115"]["inputs"]["aspect_ratio"] == "9:16 (Portrait Widescreen)"
    assert g_i2v["115"]["inputs"]["megapixels"] == 0.4
    assert g_i2v["105:111"]["inputs"]["value"] == 4.0
    assert g_i2v["105:15"]["inputs"]["noise_seed"] == 777
    # 未接続の孤立ノード 119 / 120 が除去されていること
    assert "119" not in g_i2v
    assert "120" not in g_i2v

    # 2. FL2V (始点 + 終点の2枚: 例 立つ -> 座る)
    g_fl2v, outs_fl2v = load_and_patch_comfy_video_workflow(
        workflow_path=wf_path,
        uploaded_images=["stand_pose.png", "sit_pose.png"],
        prompt_text="FL2V stand to sit prompt",
        seed=888,
        aspect_ratio="9:16",
    )
    assert outs_fl2v == ["92"]
    assert g_fl2v["114"]["inputs"]["image"] == "stand_pose.png"
    last_ref = g_fl2v["105:104"]["inputs"]["last_frame"]
    assert isinstance(last_ref, list) and len(last_ref) == 2
    last_loader_id = str(last_ref[0])
    assert g_fl2v[last_loader_id]["class_type"] == "LoadImage"
    assert g_fl2v[last_loader_id]["inputs"]["image"] == "sit_pose.png"
    assert "119" not in g_fl2v
    assert "120" not in g_fl2v


def test_generate_motion_video_comfyui_i2v_立つから座るFL2V公式プロンプトと2枚アップロードが動作する(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generate_motion_video_comfyui_i2v と assist_action_prompt (comfyui-i2v) が公式 I2VA/FL2VA 形式で動作する。"""
    from mascot_studio.comfyui_client import ComfyUiClient
    from mascot_studio.motion_video_provider import (
        build_minimax_h3_i2v_prompt,
        generate_motion_video_comfyui_i2v,
    )
    from mascot_studio.prompt_assistant import assist_action_prompt

    fl_prompt = build_minimax_h3_i2v_prompt(
        "stand_to_sit",
        label="座る遷移",
        has_last_frame=True,
        duration_sec=5,
        start_label="待機",
        end_label="座る",
    )
    assert fl_prompt.startswith("How the reference pictures align with the target video")
    assert "5.00-second mark" in fl_prompt
    assert "integrated_multimodal_description: [Shot 1]" in fl_prompt
    assert "overall_soundscape: N/A" in fl_prompt
    assert "non_diegetic_music: N/A" in fl_prompt

    i2v_prompt = build_minimax_h3_i2v_prompt("wave_motion", label="手を振る", has_last_frame=False)
    assert i2v_prompt.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1>")

    captured: dict[str, object] = {}
    fake_mp4 = b"\x00\x00\x00\x20ftypisom_fake_i2v_video"

    def fake_multipart(url: str, headers: dict, fields: dict, files: list, timeout: float):
        cnt = int(captured.get("upload_count", 0))
        captured["upload_count"] = cnt + 1
        return 200, {"name": f"ref_{cnt}.png", "subfolder": ""}

    def fake_post_json(url: str, headers: dict, payload: dict, timeout: float):
        if url.endswith("/free"):
            captured["free_called"] = True
            return 200, {}
        captured["prompt_graph"] = payload["prompt"]
        return 200, {"prompt_id": "prompt-i2v-001", "node_errors": {}}

    def fake_get_json(url: str, headers: dict, timeout: float):
        return 200, {
            "prompt-i2v-001": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"92": {"images": [{"filename": "MiniMax_H3_i2v.mp4", "subfolder": "video", "type": "output"}]}},
            }
        }

    client = ComfyUiClient(
        base_url="http://127.0.0.1:8188",
        json_transport=fake_post_json,
        multipart_transport=fake_multipart,
        get_json_transport=fake_get_json,
        get_bytes_transport=lambda url, h, t: (200, fake_mp4),
        sleep_fn=lambda _: None,
    )

    out_video = tmp_path / "ai_raw" / "motion" / "stand_to_sit_video.mp4"
    saved_path, meta = generate_motion_video_comfyui_i2v(
        _make_character_rgba(1024, 1280),
        action_id="stand_to_sit",
        label="座る遷移",
        out_video_path=out_video,
        first_frame_bgra=_make_character_rgba(1024, 1280),
        last_frame_bgra=_make_character_rgba(1024, 1280),
        start_label="待機",
        end_label="座る",
        duration_sec=5,
        seed=99,
        client=client,
    )
    assert saved_path.read_bytes() == fake_mp4
    assert meta["provider"] == "comfyui-i2v"
    assert meta["mode"] == "fl2v"
    assert captured["upload_count"] == 2
    assert captured["free_called"] is True

    # AI 相談 (comfyui-i2v / FL2VA) で公式ガイド形式がシステムプロンプトに入ることを確認
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-i2v-12345")
    sent_systems: list[str] = []

    def fake_assist_post(url: str, headers: dict, payload: dict, timeout: float):
        sent_systems.append(payload["systemInstruction"]["parts"][0]["text"])
        body = json.dumps({"prompt": fl_prompt, "notesJa": "立つ→座るの FL2VA 構成です。"}, ensure_ascii=False)
        return 200, {"candidates": [{"content": {"parts": [{"text": body}]}}]}

    assist_action_prompt(
        mode="motion",
        action_id="stand_to_sit",
        label="座る遷移",
        idea="立ち姿から自然にしゃがんで座る",
        target_engine="comfyui-i2v",
        start_label="待機",
        end_label="座る",
        llm_provider="gemini",
        transport=fake_assist_post,
    )
    assert "FL2VA" in sent_systems[0]
    assert "integrated_multimodal_description" in sent_systems[0]


def test_normalize_sequence_frames_ground_fixedが立ちから座りの頭身を統一スケールで維持し頭頂が下がる() -> None:
    """anchor_mode='ground_fixed' で立ちポーズと座りポーズを正規化すると、足元が揃いつつ座りフレームの頭頂位置が自然に下がる。"""
    from mascot_studio.motion_action import normalize_sequence_frames

    stand_frame = np.zeros((512, 320, 4), dtype=np.uint8)
    stand_frame[60:460, 110:210] = (90, 180, 120, 255)  # 高さ 400px

    sit_frame = np.zeros((512, 320, 4), dtype=np.uint8)
    sit_frame[200:460, 100:220] = (90, 180, 120, 255)  # 高さ 260px（座り）

    normalized = normalize_sequence_frames(
        [stand_frame, stand_frame, sit_frame],
        canvas_w=1024,
        canvas_h=1280,
        ground_anchor=(512, 1257),
        ref_height=1000,
        anchor_mode="ground_fixed",
    )

    stand_out = normalized[0]
    sit_out = normalized[2]
    assert abs(stand_out["footBottomY"] - 1259) <= 4
    assert abs(sit_out["footBottomY"] - 1259) <= 4
    # 座りフレームが立ち身長へ引き伸ばされず、頭頂が大きく下がる（Y が増える）こと
    assert sit_out["headTopY"] - stand_out["headTopY"] >= 250
    height_ratio = sit_out["canvasPos"]["h"] / float(stand_out["canvasPos"]["h"])
    assert 0.60 <= height_ratio <= 0.72


def test_slot_motion_pipeline_カスタムポーズ遷移は自動判定でoneshotとground_fixedになる(
    tmp_path: Path,
) -> None:
    """to_siting のようなポーズ遷移カスタムアクションは自動判定で loop='oneshot' として登録される。"""
    from mascot_studio.slot_motion_pipeline import generate_slot_motion_action

    rig_dir = tmp_path / "slot_rig"
    stand_png = tmp_path / "standing.png"
    save_png_atomic(stand_png, _make_character_rgba(1024, 1280))
    manifest = init_empty_slot_rig(rig_dir, base_image_path=stand_png, name="テストちゃん")
    manifest["actions"]["sitting"] = {"label": "座る", "baseRegion": "base"}
    manifest["actions"]["to_siting"] = {
        "label": "立つ→座る",
        "motionConfig": {"startActionId": "idle", "endActionId": "sitting"},
    }
    (rig_dir / "slot_rig.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=4), encoding="utf-8")

    def fake_remover(bgr: np.ndarray) -> np.ndarray:
        bgra = np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])
        bgra[np.all(bgr >= 245, axis=2)] = 0
        return bgra

    res = generate_slot_motion_action(
        rig_dir,
        action_id="to_siting",
        provider="local",
        remover=fake_remover,
    )
    assert res["manifest"]["actions"]["to_siting"]["sequence"]["loop"] == "oneshot"







def test_remove_frame_backgrounds_画素が一致するコマは順番を保って推論を再利用する() -> None:
    frames = [np.full((20, 20, 3), color, dtype=np.uint8) for color in (30, 80, 30)]
    calls = []
    progress = []

    def remove(bgr):
        calls.append(int(bgr[0, 0, 0]))
        return np.dstack((bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)))

    result = remove_frame_backgrounds(frames, remover=remove, progress_cb=lambda i, n: progress.append((i, n)))
    assert calls == [30, 80]
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert [int(frame[0, 0, 0]) for frame in result] == [30, 80, 30]
    assert not np.shares_memory(result[0], result[2])


def test_remove_video_backgrounds_同じコマは再利用しモデル変更と破損時は再推論する(tmp_path, monkeypatch):
    from mascot_studio import motion_action
    from mascot_studio.motion_background_cache import remove_video_backgrounds

    model = tmp_path / "toonout.onnx"
    model.write_bytes(b"model")
    monkeypatch.setenv("MASCOT_STUDIO_TOONOUT_MODEL", str(model))
    frames = [np.full((20, 20, 3), color, dtype=np.uint8) for color in (35, 75)]
    calls = []
    cache_hits = []

    def remove(bgr):
        calls.append(int(bgr[0, 0, 0]))
        return np.dstack((bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)))

    monkeypatch.setattr(motion_action, "load_toonout_remover", lambda: remove)
    cache = tmp_path / "backgrounds.npz"

    def run():
        return remove_video_backgrounds(
            frames, cache, progress_cb=lambda *_: None, on_cache_hit=lambda: cache_hits.append(True),
        )

    first = run()
    np.testing.assert_array_equal(first, run())
    assert calls == [35, 75]
    assert cache_hits == [True]

    frames.reverse()
    assert [int(frame[0, 0, 0]) for frame in run()] == [75, 35]
    assert calls == [35, 75]

    frames.append(np.full((20, 20, 3), 110, dtype=np.uint8))
    run()
    assert calls == [35, 75, 110]

    masks = set(cache.with_suffix("").glob("*.png"))
    model.write_bytes(b"new model")
    run()
    assert calls[-3:] == [75, 35, 110]
    assert len(calls) == 6

    next(iter(set(cache.with_suffix("").glob("*.png")) - masks)).write_bytes(b"broken")
    run()
    assert len(calls) == 7
    run()
    assert len(calls) == 7
