"""動的モーションアクション（パラパラアニメ型）の生成・動画切り出し・正規化・パッキングモジュール。"""

from __future__ import annotations

import base64
import hashlib
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .action_background import load_toonout_remover
from .body_rig import CANVAS_H, CANVAS_W, _trim_bgra
from .constants import DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC
from .errors import CloudApiError, InvalidInputError, StudioError
from .http_client import JsonTransportFn, post_json_with_logging, resolve_api_key
from .image_io import save_png_atomic
from .slot_atlas_rig import _rgba_to_white_bgr, pack_regions_to_atlas

DEFAULT_MOTION_IMAGE_MODEL = "gemini-3.1-flash-image"
FALLBACK_MOTION_IMAGE_MODELS: tuple[str, ...] = ("gemini-2.5-flash-image",)

# 既定の動的モーションアクションプリセット定義
MOTION_ACTION_PRESETS: dict[str, dict[str, Any]] = {
    "walk": {
        "label": "歩く（右向き）",
        "cols": 4,
        "rows": 2,
        "fps": 10,
        "loop": "cycle",
        "anchor_mode": "ground",
        "center_mode": "body",
        "locomotion": {"vx": 150, "facing": "right", "allowMirror": True},
        "prompt": (
            "Create a 4-column by 2-row (8 frames total) 2D anime sprite sheet of this exact character walking to the RIGHT.\n"
            "STRICT CHARACTER CONSISTENCY: Preserve the exact hairstyle, hair color, hat/headpiece, wings, outfit, chest badge, collar, shoes, proportions, and anime line art style.\n"
            "ANIMATION SEQUENCE (read left-to-right, top row 1-4 then bottom row 5-8): "
            "Every frame MUST face strictly RIGHT in side profile, walking in place.\n"
            "Frame 1: right leg forward contact, left leg back. "
            "Frame 2: down weight-shift, knee bent. "
            "Frame 3: passing pose, left leg swinging forward. "
            "Frame 4: high-point push-off. "
            "Frame 5: left leg forward contact, right leg back. "
            "Frame 6: down weight-shift, opposite knee bent. "
            "Frame 7: passing pose, right leg swinging forward. "
            "Frame 8: high-point push-off returning smoothly into Frame 1.\n"
            "LAYOUT RULES (CRITICAL): Arrange evenly in 4 columns x 2 rows on a 100% pure flat solid #FFFFFF white background. "
            "NO grid lines, NO borders, NO boxes, NO frame numbers, NO text, NO ground shadows, NO platforms, NO treadmills, NO floor lines, NO pedestals, NO extra objects. "
            "Show the full body from top of hat to bottom of shoes with zero cropping, same character height and consistent baseline across all 8 frames."
        ),
    },
    "spin": {
        "label": "回転する（8方向）",
        "cols": 4,
        "rows": 2,
        "fps": 8,
        "loop": "cycle",
        "anchor_mode": "ground",
        "center_mode": "head",
        "locomotion": {"vx": 0, "facing": "front", "allowMirror": False},
        "prompt": (
            "Create a 4-column by 2-row (8 frames total) 2D anime character turnaround sprite sheet showing this exact character rotating 360 degrees smoothly.\n"
            "STRICT CHARACTER CONSISTENCY: Preserve the exact hairstyle, hat/headpiece, back wings, green outfit, chest badge, shoes, head-to-body ratio, and anime line art style.\n"
            "ROTATION SEQUENCE (left-to-right, top row 1-4 then bottom row 5-8, smooth 45-degree step turnaround):\n"
            "Frame 1: pure front view facing straight toward the viewer (0 deg). "
            "Frame 2: front three-quarter view angled toward the RIGHT side of the image (45 deg). "
            "Frame 3: pure side profile facing strictly toward the RIGHT edge of the image, nose pointing right (90 deg). "
            "Frame 4: back three-quarter view facing away toward the RIGHT-BACK, back of hat and right cheek barely visible (135 deg). "
            "Frame 5: pure back view facing straight away from the viewer, no face visible (180 deg). "
            "Frame 6: back three-quarter view facing away toward the LEFT-BACK, back of hat and left cheek barely visible (225 deg). "
            "Frame 7: pure side profile facing strictly toward the LEFT edge of the image, nose pointing LEFT (270 deg). "
            "Frame 8: front three-quarter view angled toward the LEFT side of the image (315 deg).\n"
            "LAYOUT RULES (CRITICAL): Arrange evenly in 4 columns x 2 rows on a 100% pure flat solid #FFFFFF white background. "
            "NO grid lines, NO borders, NO boxes, NO frame numbers, NO labels, NO ground shadows, NO platforms, NO pedestals, NO floor lines. "
            "Keep the exact same standing height, vertical alignment, and head center in every frame with full body from hat to shoes uncropped."
        ),
    },
    "jump": {
        "label": "ジャンプする",
        "cols": 4,
        "rows": 2,
        "fps": 10,
        "loop": "oneshot",
        "anchor_mode": "jump",
        "center_mode": "body",
        "locomotion": {"vx": 0, "facing": "front", "allowMirror": False},
        "prompt": (
            "Create a 4-column by 2-row (8 frames total) 2D anime sprite sheet of this exact character performing a cheerful vertical jump.\n"
            "STRICT CHARACTER CONSISTENCY: Preserve the exact hairstyle, hat/headpiece, wings, green outfit, chest badge, shoes, head size, and anime line art style.\n"
            "JUMP SEQUENCE (left-to-right, top row 1-4 then bottom row 5-8, front three-quarter view):\n"
            "Frame 1: standing ready pose. "
            "Frame 2: crouch anticipation with knees bent and arms pulled back. "
            "Frame 3: upward takeoff push-off, body stretching upward. "
            "Frame 4: rising mid-air, arms lifting up, skirt and wings fluttering. "
            "Frame 5: apex high in the air with cheerful smile, both arms raised high and knees slightly tucked. "
            "Frame 6: descending mid-air, skirt and wings floating upward. "
            "Frame 7: landing crouch cushion absorbing impact. "
            "Frame 8: returning upright to standing ready pose.\n"
            "LAYOUT RULES (CRITICAL): Arrange evenly in 4 columns x 2 rows on a 100% pure flat solid #FFFFFF white background. "
            "NO grid lines, NO borders, NO boxes, NO frame numbers, NO text, NO ground shadows, NO platforms, NO pedestals, NO floor lines. "
            "Keep the EXACT SAME head size and body proportions in every frame (do NOT enlarge the crouching frames). Full body head-to-toe uncropped inside each cell."
        ),
    },
}


def _resolve_ffmpeg_executable(ffmpeg_bin: str = "ffmpeg") -> str:
    """ffmpeg 実行ファイルのパスを解決する。"""
    found = shutil.which(ffmpeg_bin)
    if found:
        return found
    if ffmpeg_bin == "ffmpeg":
        win_fallback = Path("C:/Free/ffmpeg/bin/ffmpeg.exe")
        if win_fallback.is_file():
            return str(win_fallback)
    raise StudioError(
        "FFMPEG_MISSING",
        f"ffmpeg 実行ファイルが見つかりません: {ffmpeg_bin}",
    )


def extract_frames_from_video(
    video_path: str | Path,
    *,
    max_fps: float = 16.0,
    max_frames: int = 120,
    start_sec: float | None = None,
    end_sec: float | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> list[np.ndarray]:
    """動画ファイルから ffmpeg を用いて連番画像フレームを抽出する。"""
    src = Path(video_path)
    if not src.is_file():
        raise InvalidInputError(f"入力動画ファイルが見つかりません: {src}")
    if max_fps <= 0 or max_frames <= 0:
        raise InvalidInputError("max_fps および max_frames は正の値を指定してください。")
    if start_sec is not None and start_sec < 0:
        raise InvalidInputError("start_sec は 0 以上を指定してください。")
    if end_sec is not None and start_sec is not None and end_sec <= start_sec:
        raise InvalidInputError("end_sec は start_sec より大きい値を指定してください。")

    exe = _resolve_ffmpeg_executable(ffmpeg_bin)
    with tempfile.TemporaryDirectory(prefix="mascot-video-frames-") as tmp_dir:
        out_pattern = str(Path(tmp_dir) / "frame_%04d.png")
        cmd = [
            exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if start_sec is not None:
            cmd.extend(["-ss", f"{start_sec:g}"])
        cmd.extend(["-i", str(src)])
        if end_sec is not None:
            duration = end_sec - (start_sec or 0.0)
            cmd.extend(["-t", f"{duration:g}"])
        cmd.extend(
            [
                "-vf",
                f"fps={max_fps:g}",
                "-frames:v",
                str(int(max_frames)),
                out_pattern,
            ]
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StudioError("FFMPEG_ERROR", f"ffmpeg での動画展開に失敗しました: {exc}") from exc

        if proc.returncode != 0:
            err_msg = (proc.stderr or "").strip()[:300]
            raise StudioError("FFMPEG_ERROR", f"ffmpeg がエラー終了しました: {err_msg}")

        frame_paths = sorted(Path(tmp_dir).glob("frame_*.png"))
        frames: list[np.ndarray] = []
        for fp in frame_paths:
            img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4 and int(np.min(img[:, :, 3])) >= 250:
                img = img[:, :, :3].copy()
            frames.append(img)

    if not frames:
        raise InvalidInputError(f"動画から有効なフレームを抽出できませんでした: {src}")
    return frames


def _build_frame_signature(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """ループ検出用に背景影響を抑えた 64x64 特徴ベクトルを作る。"""
    small = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        gray = small.astype(np.float32) / 255.0
        return gray.ravel()

    if small.shape[2] == 4 and float(np.mean(small[:, :, 3] < 20)) >= 0.05:
        alpha = small[:, :, 3:4].astype(np.float32) / 255.0
        gray = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # 透明領域を固定値 1.0 にして背景差分とシルエットを同時に捉える
        feat = gray * alpha[:, :, 0] + (1.0 - alpha[:, :, 0])
        return feat.ravel()

    bgr = small[:, :, :3].astype(np.float32)
    corners = np.concatenate(
        [bgr[:4, :4].reshape(-1, 3), bgr[:4, -4:].reshape(-1, 3), bgr[-4:, :4].reshape(-1, 3), bgr[-4:, -4:].reshape(-1, 3)],
        axis=0,
    )
    bg_color = np.median(corners, axis=0)
    fg_dist = np.linalg.norm(bgr - bg_color, axis=2)
    fg_weight = np.clip(fg_dist / 48.0, 0.0, 1.0)
    gray = cv2.cvtColor(small[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    feat = np.concatenate([(gray * fg_weight).ravel(), fg_weight.ravel()], axis=0)
    return feat


def detect_loop_cycle(
    frames: list[np.ndarray],
    *,
    min_period: int = 6,
    max_period: int = 16,
    target_frames: int = 8,
) -> dict[str, Any]:
    """自己類似度行列から 1 周期ループを検出する。"""
    return detect_loop_signatures(
        [_build_frame_signature(frame) for frame in frames],
        min_period=min_period, max_period=max_period, target_frames=target_frames,
    )


def detect_loop_signatures(
    signatures: list[np.ndarray], *, min_period: int, max_period: int, target_frames: int,
) -> dict[str, Any]:
    n = len(signatures)
    if n < 2:
        raise InvalidInputError("ループ検出には少なくとも 2 フレーム以上が必要です。")
    if target_frames < 2:
        raise InvalidInputError("target_frames は 2 以上を指定してください。")
    sigs = np.stack(signatures, axis=0)
    # 全ペア L1 平均誤差行列（N x N）
    # 特徴量の N×N×4096 一時配列を作らず、1 行ずつ同じ距離を求める。
    dist = np.empty((n, n), dtype=np.float32)
    for index, signature in enumerate(sigs):
        dist[index] = np.mean(np.abs(sigs - signature), axis=1)

    eff_min = min(max(2, min_period), n - 1)
    eff_max = min(max(eff_min, max_period), n - 1)

    step_diffs = np.array([float(dist[k, k + 1]) for k in range(n - 1)], dtype=np.float32)
    global_motion = float(np.mean(step_diffs)) if len(step_diffs) > 0 else 0.0

    best_score = float("inf")
    best_s = 0
    best_l = eff_min
    best_err = float(dist[0, eff_min])

    for period in range(eff_min, eff_max + 1):
        for s in range(0, n - period):
            endpoint_err = float(dist[s, s + period])
            seg_motion = float(np.mean(step_diffs[s : s + period])) if period > 0 else 0.0
            # 静止区間を誤って「完全一致」と誤認しないよう動き不足にペナルティを課す
            motion_penalty = 0.0
            if global_motion > 1e-4 and seg_motion < global_motion * 0.25:
                motion_penalty = (global_motion * 0.25 - seg_motion) * 4.0
            # 同等のループ誤差なら倍周期（2周分）より 1 周期を優先する
            score = endpoint_err + motion_penalty + 0.0002 * period
            if score < best_score:
                best_score = score
                best_s = s
                best_l = period
                best_err = endpoint_err

    if best_l >= target_frames:
        indices = [best_s + (k * best_l) // target_frames for k in range(target_frames)]
    else:
        indices = [
            min(best_s + best_l - 1, best_s + int(round(k * (best_l - 1) / max(1, target_frames - 1))))
            for k in range(target_frames)
        ]

    return {
        "start": int(best_s),
        "period": int(best_l),
        "indices": [int(i) for i in indices],
        "loopError": round(float(best_err), 6),
    }


def select_active_motion_frames(
    frames: list[np.ndarray],
    *,
    target_frames: int = 12,
) -> dict[str, Any]:
    """ワンショット動画の動作区間を検出する。"""
    return select_active_motion_signatures(
        [_build_frame_signature(frame) for frame in frames], target_frames=target_frames,
    )


def select_active_motion_signatures(signatures: list[np.ndarray], *, target_frames: int) -> dict[str, Any]:
    n = len(signatures)
    if n < 2:
        raise InvalidInputError("動作区間抽出には少なくとも 2 フレーム以上が必要です。")
    if target_frames < 2:
        raise InvalidInputError("target_frames は 2 以上を指定してください。")
    sigs = np.stack(signatures, axis=0)
    step_diffs = np.mean(np.abs(sigs[1:] - sigs[:-1]), axis=1)
    max_diff = float(np.max(step_diffs)) if len(step_diffs) > 0 else 0.0
    thresh = max(1e-4, max_diff * 0.15)
    active_steps = np.where(step_diffs >= thresh)[0]

    if len(active_steps) == 0:
        start, end = 0, n - 1
    else:
        # 予備動作と着地後の落ち着きを含めるため前後 1 フレーム余裕を持たせる
        start = max(0, int(active_steps[0]) - 1)
        end = min(n - 1, int(active_steps[-1]) + 2)

    min_span = min(n, target_frames)
    while (end - start + 1) < min_span:
        if start > 0:
            start -= 1
        if (end - start + 1) < min_span and end < n - 1:
            end += 1

    span = end - start + 1
    if span >= target_frames:
        indices = [start + (k * (span - 1)) // (target_frames - 1) for k in range(target_frames)]
    else:
        indices = [
            min(end, start + int(round(k * (span - 1) / max(1, target_frames - 1))))
            for k in range(target_frames)
        ]

    return {
        "start": int(start),
        "end": int(end),
        "indices": [int(i) for i in indices],
    }


def _read_capture_positions(
    capture: cv2.VideoCapture, positions, transform: Callable[[np.ndarray], np.ndarray],
) -> dict[int, np.ndarray]:
    decoded = {}
    current = -1
    for position in positions:
        if position in decoded:
            continue
        while current < position:
            if not capture.grab():
                return decoded
            current += 1
        ok, image = capture.retrieve()
        if not ok:
            return decoded
        decoded[position] = transform(image)
    return decoded


def _capture_motion_frames(
    path: Path,
    select: Callable[[list[np.ndarray]], dict[str, Any]],
    *,
    max_fps: float,
    max_frames: int,
    start_sec: float,
    end_sec: float | None,
) -> tuple[list[np.ndarray], dict[str, Any]] | None:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            return None

        first = math.ceil(start_sec * fps - 1e-6)
        end = math.ceil(end_sec * fps - 1e-6) if end_sec is not None else None
        count = max_frames if end_sec is None else min(max_frames, max(1, round((end_sec - start_sec) * max_fps)))
        positions = [first + int((i + 0.5) * fps / max_fps) for i in range(count)]
        if end is not None:
            positions = [pos for pos in positions if pos < end]
        signatures = _read_capture_positions(capture, positions, _build_frame_signature)
    finally:
        capture.release()

    positions = [pos for pos in positions if pos in signatures]
    if len(positions) < 2:
        return None
    info = select([signatures[pos] for pos in positions])
    selected_positions = [positions[index] for index in info["indices"]]

    capture = cv2.VideoCapture(str(path))
    try:
        selected = _read_capture_positions(capture, sorted(set(selected_positions)), lambda image: image)
    finally:
        capture.release()
    if len(selected) != len(set(selected_positions)):
        return None
    return [selected[pos] for pos in selected_positions], info


def extract_selected_frames_from_video(
    video_path: str | Path,
    select: Callable[[list[np.ndarray]], dict[str, Any]],
    *,
    max_fps: float = 24.0,
    max_frames: int = 240,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """動画を特徴量でスキャンし、必要なコマだけ元の解像度で取得する。"""
    path = Path(video_path)
    start = start_sec if start_sec is not None else 0.0
    if max_fps <= 0 or max_frames <= 0 or start < 0 or (end_sec is not None and end_sec <= start):
        raise InvalidInputError("動画の切り出し範囲またはフレーム設定が不正です。")
    # 透過動画で使われるコンテナはアルファを保持する ffmpeg 経路を使う。
    if path.suffix.lower() == ".mp4" and path.is_file():
        try:
            output = _capture_motion_frames(path, select, max_fps=max_fps, max_frames=max_frames, start_sec=start, end_sec=end_sec)
        except cv2.error:
            output = None
        if output is not None:
            return output
    frames = extract_frames_from_video(path, max_fps=max_fps, max_frames=max_frames, start_sec=start_sec, end_sec=end_sec)
    info = select([_build_frame_signature(frame) for frame in frames])
    return [frames[index] for index in info["indices"]], info


def _estimate_bg_color(img: np.ndarray) -> np.ndarray:
    """画像四隅のパッチ中央値から背景 BGR 色を推定する。"""
    h, w = img.shape[:2]
    bw = max(4, min(20, w // 24))
    bh = max(4, min(20, h // 24))
    patches = np.concatenate(
        [
            img[:bh, :bw, :3].reshape(-1, 3),
            img[:bh, w - bw :, :3].reshape(-1, 3),
            img[h - bh :, :bw, :3].reshape(-1, 3),
            img[h - bh :, w - bw :, :3].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(patches, axis=0).astype(np.float32)


def _compute_foreground_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """BGR/BGRA 画像から前景ブールマスク・背景色・透過有無を返す。"""
    has_alpha = img.ndim == 3 and img.shape[2] == 4 and float(np.mean(img[:, :, 3] <= 16)) >= 0.05
    bg_color = _estimate_bg_color(img)
    if has_alpha:
        return img[:, :, 3] > 16, bg_color, True

    bgr = img[:, :, :3].astype(np.float32)
    diff = np.linalg.norm(bgr - bg_color[None, None, :], axis=2)
    return diff > 22.0, bg_color, False


def _snap_grid_lines(proj: np.ndarray, total_len: int, parts: int) -> list[int]:
    """投影プロファイルの谷に沿って理想等分位置の ±14% 範囲で分割線座標を決める。"""
    splits = [0]
    margin = max(4, int(round(total_len * 0.14)))
    for idx in range(1, parts):
        ideal = int(round(total_len * idx / parts))
        lo = max(splits[-1] + 8, ideal - margin)
        hi = min(total_len - 8 * (parts - idx), ideal + margin)
        if hi <= lo:
            splits.append(max(splits[-1] + 1, min(total_len - 1, ideal)))
            continue
        window = proj[lo : hi + 1]
        min_val = int(window.min())
        cand_offsets = np.where(window == min_val)[0] + lo
        # 最小値（谷）が複数ある場合は理想分割線に最も近い座標を選ぶ
        best_x = int(cand_offsets[np.argmin(np.abs(cand_offsets - ideal))])
        splits.append(best_x)
    splits.append(total_len)
    return splits


def _clean_cell_border_bleed(
    cell: np.ndarray,
    bg_color: np.ndarray,
    has_alpha: bool,
) -> np.ndarray:
    """セル外周端（4px 以内）にのみ接する面積 2% 未満の隣接コマはみ出し片を除去する。"""
    ch, cw = cell.shape[:2]
    if has_alpha:
        fg = (cell[:, :, 3] > 16).astype(np.uint8)
    else:
        diff = np.linalg.norm(cell[:, :, :3].astype(np.float32) - bg_color[None, None, :], axis=2)
        fg = (diff > 22.0).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if count <= 2:
        return cell

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) > 0 else 0
    cell_area = max(1, ch * cw)
    edge_pad = 4

    out = cell.copy()
    for cid in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[cid])
        if area >= max_area * 0.25 or area >= cell_area * 0.02:
            continue
        touches_edge = x <= edge_pad or y <= edge_pad or (x + w) >= (cw - edge_pad) or (y + h) >= (ch - edge_pad)
        if not touches_edge:
            continue
        mask = labels == cid
        if has_alpha:
            out[mask] = 0
        else:
            out[mask, :3] = np.clip(bg_color, 0, 255).astype(np.uint8)
    return out


def split_sprite_grid(
    sheet_bgr_or_bgra: np.ndarray,
    *,
    cols: int = 4,
    rows: int = 2,
    trim_border_noise: bool = True,
) -> list[np.ndarray]:
    """1 枚の cols×rows スプライトシート画像を谷スナップで個別セルへ分割する。"""
    if sheet_bgr_or_bgra is None or sheet_bgr_or_bgra.ndim != 3:
        raise InvalidInputError("スプライトシート画像が不正です。")
    if cols < 1 or rows < 1:
        raise InvalidInputError("cols と rows は 1 以上を指定してください。")

    h, w = sheet_bgr_or_bgra.shape[:2]
    if w < cols * 16 or h < rows * 16:
        raise InvalidInputError("スプライトシートの解像度が小さすぎます。")

    fg_mask, bg_color, has_alpha = _compute_foreground_mask(sheet_bgr_or_bgra)
    col_proj = fg_mask.sum(axis=0).astype(np.int64)
    row_proj = fg_mask.sum(axis=1).astype(np.int64)

    x_splits = _snap_grid_lines(col_proj, w, cols)
    y_splits = _snap_grid_lines(row_proj, h, rows)

    cells: list[np.ndarray] = []
    for r in range(rows):
        y1, y2 = y_splits[r], y_splits[r + 1]
        for c in range(cols):
            x1, x2 = x_splits[c], x_splits[c + 1]
            cell = sheet_bgr_or_bgra[y1:y2, x1:x2].copy()
            if trim_border_noise:
                cell = _clean_cell_border_bleed(cell, bg_color, has_alpha)
            cells.append(cell)
    return cells


def _remove_tiny_floating_fragments(bgra: np.ndarray) -> np.ndarray:
    """主前景から離れた極小孤立ノイズ片（最大成分の 0.3% 未満）を透過除去する。"""
    fg = (bgra[:, :, 3] > 20).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if count <= 2:
        out = bgra.copy()
        out[out[:, :, 3] <= 6] = 0
        return out

    areas = stats[1:, cv2.CC_STAT_AREA]
    primary_id = int(np.argmax(areas)) + 1
    primary_area = int(stats[primary_id, cv2.CC_STAT_AREA])
    px, py, pw, ph = (int(stats[primary_id, k]) for k in range(4))

    out = bgra.copy()
    for cid in range(1, count):
        if cid == primary_id:
            continue
        x, y, w, h, area = (int(v) for v in stats[cid])
        if area >= primary_area * 0.003 and area >= 150:
            continue
        # 主領域のバウンディングボックスとの距離を計算し、20px 超離れた微小ゴミのみ除去
        dx = max(0, max(px - (x + w), x - (px + pw)))
        dy = max(0, max(py - (y + h), y - (py + ph)))
        if math.hypot(dx, dy) > 20.0 or area <= 16:
            out[labels == cid] = 0
    out[out[:, :, 3] <= 6] = 0
    return out


def is_transparent_motion_frame(frame: np.ndarray) -> bool:
    return frame.ndim == 3 and frame.shape[2] == 4 and float(np.mean(frame[:, :, 3] < 20)) >= 0.10


def motion_frame_digest(frame: np.ndarray) -> bytes:
    key = hashlib.sha256(repr((frame.shape, frame.dtype.str)).encode())
    key.update(np.ascontiguousarray(frame))
    return key.digest()


def remove_frame_backgrounds(
    frames: list[np.ndarray],
    *,
    remover: Any = None,
    batch_remover: Any = None,
    progress_cb: Any = None,
) -> list[np.ndarray]:
    """未透過のユニークなコマだけ推論し、元の順序で独立したコマを返す。"""
    if not frames:
        raise InvalidInputError("背景除去対象のフレームが空です。")

    unique = {}
    keys = []
    for frame in frames:
        key = motion_frame_digest(frame)
        keys.append(key)
        unique.setdefault(key, frame)

    processed = {}
    if remover is None and batch_remover is not None:
        unprocessed = {}
        for key, frame in unique.items():
            if is_transparent_motion_frame(frame):
                processed[key] = _remove_tiny_floating_fragments(frame.copy())
            else:
                unprocessed[key] = frame[:, :, :3]
        if unprocessed:
            results = batch_remover(list(unprocessed.values()), progress_cb)
            if len(results) != len(unprocessed):
                raise InvalidInputError("背景除去結果の枚数が入力と一致しません。")
            processed.update((key, _remove_tiny_floating_fragments(bgra)) for key, bgra in zip(unprocessed, results))
    else:
        for index, key in enumerate(keys, start=1):
            if progress_cb is not None:
                progress_cb(index, len(keys))
            if key in processed:
                continue
            frame = unique[key]
            if is_transparent_motion_frame(frame):
                bgra = frame.copy()
            else:
                if remover is None:
                    remover = load_toonout_remover()
                bgra = remover(frame[:, :, :3])
            processed[key] = _remove_tiny_floating_fragments(bgra)

    result = []
    seen = set()
    for key in keys:
        result.append(processed[key].copy() if key in seen else processed[key])
        seen.add(key)
    return result


def _alpha_center_x(bgra: np.ndarray, *, top_ratio: float = 1.0) -> float:
    """非透過画素のアルファ重み付き水平重心を返す。"""
    ys, xs = np.where(bgra[:, :, 3] > 20)
    if len(xs) == 0:
        return bgra.shape[1] / 2.0
    if top_ratio < 1.0:
        y_min = int(ys.min())
        y_max = int(ys.max())
        cutoff = y_min + max(1.0, (y_max - y_min + 1) * float(top_ratio))
        sel = ys <= cutoff
        if np.any(sel):
            xs = xs[sel]
            ys = ys[sel]
    weights = bgra[ys, xs, 3].astype(np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        return float(np.mean(xs))
    return float(np.sum(xs.astype(np.float64) * weights) / w_sum)


def _measure_fg_box(bgra: np.ndarray) -> tuple[int, int, int, int] | None:
    """アルファ > 20 の非透過外接矩形 (x, y, w, h) を返す。"""
    ys, xs = np.where(bgra[:, :, 3] > 20)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2 - x1 + 1, y2 - y1 + 1


def _paste_to_canvas(
    patch: np.ndarray,
    *,
    dst_x: int,
    dst_y: int,
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    """パッチを canvas_w x canvas_h の BGRA キャンバスへクリッピング付きで貼り付ける。"""
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    ph, pw = patch.shape[:2]
    x1 = max(0, dst_x)
    y1 = max(0, dst_y)
    x2 = min(canvas_w, dst_x + pw)
    y2 = min(canvas_h, dst_y + ph)
    if x2 <= x1 or y2 <= y1:
        return canvas
    sx1 = x1 - dst_x
    sy1 = y1 - dst_y
    canvas[y1:y2, x1:x2] = patch[sy1 : sy1 + (y2 - y1), sx1 : sx1 + (x2 - x1)]
    return canvas


def normalize_sequence_frames(
    frames_bgra: list[np.ndarray],
    *,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    ground_anchor: tuple[int, int] = (512, 1257),
    ref_height: int | None = None,
    anchor_mode: str = "ground",
    center_mode: str = "body",
) -> list[dict[str, Any]]:
    """連番透過フレームを基準身長・接地アンカーへ揃えて 1024x1280 トリム済みパッチへ正規化する。"""
    if not frames_bgra:
        raise InvalidInputError("正規化対象のフレームが空です。")
    if anchor_mode not in ("ground", "ground_fixed", "jump"):
        raise InvalidInputError(f"未対応の anchor_mode です: {anchor_mode}")
    if center_mode not in ("body", "head"):
        raise InvalidInputError(f"未対応の center_mode です: {center_mode}")

    target_h = int(ref_height) if ref_height and ref_height > 0 else int(round(canvas_h * 0.88))
    gx, gy = int(ground_anchor[0]), int(ground_anchor[1])
    max_draw_w = max(32, canvas_w - 32)
    max_draw_h = max(32, gy - 16)

    boxes = [_measure_fg_box(f) for f in frames_bgra]
    valid_boxes = [b for b in boxes if b is not None]
    if not valid_boxes:
        raise InvalidInputError("全フレームの前景が空です。")

    # ground_fixed / jump モードでは立ちポーズ相当（上位 2 枚の中央値）で全コマ統一スケールを決める
    common_scale = 1.0
    max_rel_bottom = 1.0
    if anchor_mode in ("ground_fixed", "jump"):
        sorted_heights = sorted((b[3] for b in valid_boxes), reverse=True)
        top_two = sorted_heights[: min(2, len(sorted_heights))]
        ref_frame_h = float(np.median(top_two))
        max_frame_w = max(b[2] for b in valid_boxes)
        common_scale = min(
            target_h / max(1.0, ref_frame_h),
            max_draw_w / max(1.0, float(max_frame_w)),
            max_draw_h / max(1.0, ref_frame_h),
        )
        if anchor_mode == "jump":
            rel_bottoms = [
                (b[1] + b[3]) / max(1, frames_bgra[i].shape[0])
                for i, b in enumerate(boxes)
                if b is not None
            ]
            max_rel_bottom = max(rel_bottoms) if rel_bottoms else 1.0

    normalized: list[dict[str, Any]] = []
    for idx, frame in enumerate(frames_bgra):
        box = boxes[idx]
        if box is None:
            empty = np.zeros((4, 4, 4), dtype=np.uint8)
            normalized.append(
                {
                    "patch": empty,
                    "canvasPos": {"x": gx, "y": gy - 4, "w": 4, "h": 4},
                    "headTopY": gy - 4,
                    "footBottomY": gy,
                }
            )
            continue

        bx, by, bw, bh = box
        fg_crop = frame[by : by + bh, bx : bx + bw]
        if anchor_mode == "ground":
            scale = min(
                target_h / max(1.0, float(bh)),
                max_draw_w / max(1.0, float(bw)),
                max_draw_h / max(1.0, float(bh)),
            )
        else:
            scale = common_scale

        nw = max(4, int(round(bw * scale)))
        nh = max(4, int(round(bh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(fg_crop, (nw, nh), interpolation=interp)

        top_ratio = 0.35 if center_mode == "head" else 1.0
        cx_local = _alpha_center_x(resized, top_ratio=top_ratio)
        dst_x = int(round(gx - cx_local))
        dst_x = max(8, min(canvas_w - nw - 8, dst_x))

        if anchor_mode in ("ground", "ground_fixed"):
            dst_y = gy - nh
        else:
            cell_h = max(1, frame.shape[0])
            rel_bottom = (by + bh) / cell_h
            lift_px = max(0.0, (max_rel_bottom - rel_bottom) * cell_h * scale)
            if lift_px <= target_h * 0.025:
                lift_px = 0.0
            max_lift = max(0.0, float(gy - nh - 16))
            lift_px = min(lift_px, max_lift)
            dst_y = int(round(gy - lift_px - nh))

        dst_y = max(8, min(canvas_h - nh - 4, dst_y))
        canvas = _paste_to_canvas(resized, dst_x=dst_x, dst_y=dst_y, canvas_w=canvas_w, canvas_h=canvas_h)
        trimmed, trimmed_box = _trim_bgra(canvas, pad=2)
        normalized.append(
            {
                "patch": trimmed,
                "canvasPos": trimmed_box,
                "headTopY": int(trimmed_box["y"]),
                "footBottomY": int(trimmed_box["y"] + trimmed_box["h"]),
            }
        )

    return normalized


def pack_motion_action_sequence(
    out_sheet_path: str | Path,
    action_id: str,
    label: str,
    normalized_frames: list[dict[str, Any]],
    *,
    fps: int = 10,
    loop: str = "cycle",
    locomotion: dict[str, Any] | None = None,
    max_sheet_size: int = 4096,
    sheet_image_ref: str | None = None,
) -> dict[str, Any]:
    """正規化済み連番フレームをアクション専用シートへパッキングし、sequence アクション定義を返す。"""
    if not normalized_frames:
        raise InvalidInputError("パッキング対象のフレームが空です。")
    sheet_path = Path(out_sheet_path)
    sheet_path.parent.mkdir(parents=True, exist_ok=True)

    raw_patches: dict[str, np.ndarray] = {
        f"{action_id}_{idx:02d}": item["patch"] for idx, item in enumerate(normalized_frames)
    }

    sheet_scale = 1.0
    atlas_bgra: np.ndarray | None = None
    placements: dict[str, dict[str, int]] | None = None

    for candidate_scale in (1.0, 0.90, 0.82, 0.72, 0.62):
        dimensions = {
            key: (arr.shape[1], arr.shape[0]) if candidate_scale == 1.0 else (
                max(4, round(arr.shape[1] * candidate_scale)), max(4, round(arr.shape[0] * candidate_scale)),
            )
            for key, arr in raw_patches.items()
        }
        # 総面積がシート面積を超える候補は縮小してもその候補のサイズには収まらない。
        if sum(w * h for w, h in dimensions.values()) > max_sheet_size ** 2:
            continue
        scaled_patches = raw_patches if candidate_scale == 1.0 else {
            key: cv2.resize(arr, dimensions[key], interpolation=cv2.INTER_AREA) for key, arr in raw_patches.items()
        }
        try:
            atlas_bgra, placements = pack_regions_to_atlas(
                scaled_patches, pad=2, max_size=max_sheet_size
            )
            sheet_scale = candidate_scale
            break
        except ValueError:
            continue

    if atlas_bgra is None or placements is None:
        raise StudioError(
            "ATLAS_PACK_OVERFLOW",
            f"アクション '{action_id}' のフレームが {max_sheet_size}x{max_sheet_size} シートに収まりませんでした。",
        )

    save_png_atomic(sheet_path, atlas_bgra)
    ah, aw = atlas_bgra.shape[:2]
    duration_ms = max(16, int(round(1000.0 / max(1, int(fps)))))

    frames_meta: list[dict[str, Any]] = []
    for idx, item in enumerate(normalized_frames):
        fid = f"{action_id}_{idx:02d}"
        frames_meta.append(
            {
                "id": fid,
                "sheet": placements[fid],
                "canvasPos": item["canvasPos"],
                "durationMs": duration_ms,
                "headTopY": int(item["headTopY"]),
                "footBottomY": int(item["footBottomY"]),
                "faceMode": "baked",
            }
        )

    resolved_locomotion = {
        "vx": 0,
        "facing": "front",
        "allowMirror": False,
        **(locomotion or {}),
    }

    return {
        "label": label,
        "kind": "sequence",
        "mouthSet": "auto",
        "motion": {"swayAmp": 0.0, "hopAmp": 0.0, "freq": 1.0, "breathAmp": 0.0},
        "sequence": {
            "sheetImage": sheet_image_ref or f"actions/{sheet_path.name}",
            "sheetSize": {"width": int(aw), "height": int(ah)},
            "sheetScale": round(float(sheet_scale), 3),
            "fps": int(fps),
            "loop": loop,
            "locomotion": resolved_locomotion,
            "frames": frames_meta,
        },
    }


def _extract_gemini_image_bytes(data: dict[str, Any]) -> bytes:
    """Gemini 応答 JSON から生成画像バイト列を取り出す。"""
    try:
        parts = data["candidates"][0]["content"]["parts"]
        for part in parts:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise CloudApiError("gemini", f"Gemini 応答から画像データを取得できませんでした: {exc}") from exc
    raise CloudApiError("gemini", "Gemini 応答に画像データが含まれていませんでした。")


def generate_motion_sheet_gemini(
    orig_1024: np.ndarray,
    *,
    action_id: str,
    prompt_override: str = "",
    model: str | None = None,
    env_file: str | Path | None = None,
    transport: JsonTransportFn | None = None,
) -> tuple[np.ndarray, str]:
    """Gemini 画像編集 API で 4×2 のマルチフレームスプライトシートを生成して返す。"""
    preset = MOTION_ACTION_PRESETS.get(action_id)
    base_prompt = preset["prompt"] if preset else (
        f"Create a 4-column by 2-row (8 frames) 2D anime sprite sheet performing action '{action_id}' "
        "on a 100% pure flat solid #FFFFFF white background, with no grid lines, no numbers, and no text."
    )
    prompt_text = base_prompt
    if prompt_override.strip():
        prompt_text = f"{base_prompt}\nAdditional guidance: {prompt_override.strip()}"

    white_bgr = _rgba_to_white_bgr(orig_1024)
    ok, enc = cv2.imencode(".png", white_bgr)
    if not ok:
        raise InvalidInputError("基準立ち絵の PNG エンコードに失敗しました。")
    img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    api_key = resolve_api_key(
        ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
        env_file=env_file,
        required=True,
        provider_label="Gemini",
    )

    candidate_models = [model] if model else [DEFAULT_MOTION_IMAGE_MODEL]
    for fb in FALLBACK_MOTION_IMAGE_MODELS:
        if fb not in candidate_models:
            candidate_models.append(fb)

    last_exc: Exception | None = None
    for candidate in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        for include_image_config in (True, False):
            gen_cfg: dict[str, Any] = {"responseModalities": ["IMAGE", "TEXT"]}
            if include_image_config:
                gen_cfg["imageConfig"] = {"aspectRatio": "16:9"}
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                        ],
                    }
                ],
                "generationConfig": gen_cfg,
            }
            try:
                data = post_json_with_logging(
                    provider="gemini",
                    label="Gemini",
                    model=candidate,
                    url=url,
                    headers=headers,
                    payload=payload,
                    api_key=api_key,
                    timeout_sec=max(DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC, 120.0),
                    transport=transport,
                )
                raw_bytes = _extract_gemini_image_bytes(data)
                decoded = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if decoded is None:
                    raise CloudApiError("gemini", "Gemini が返却したスプライトシート画像をデコードできませんでした。")
                return decoded, candidate
            except CloudApiError as exc:
                last_exc = exc
                status_code = exc.details.get("statusCode")
                # imageConfig 未対応の 400 なら imageConfig なしで即リトライ
                if include_image_config and status_code == 400:
                    continue
                # モデル未対応・利用不可 (404 / 400) の場合はフォールバックモデルへ進む
                if status_code in (400, 404):
                    break
                raise

    if last_exc is not None:
        raise last_exc
    raise CloudApiError("gemini", "Gemini によるスプライトシート生成に失敗しました。")


def generate_motion_sheet_local(orig_1024: np.ndarray, *, action_id: str) -> np.ndarray:
    """API 不要のローカル合成で 4×2 純白背景スプライトシートを生成する（テスト・オフライン確認用）。"""
    cols, rows = 4, 2
    cell_w, cell_h = 480, 540
    sheet = np.full((cell_h * rows, cell_w * cols, 3), 255, dtype=np.uint8)

    trimmed, _ = _trim_bgra(orig_1024, pad=2)
    sh, sw = trimmed.shape[:2]
    base_scale = min((cell_w * 0.72) / max(1, sw), (cell_h * 0.78) / max(1, sh))
    bw = max(8, int(round(sw * base_scale)))
    bh = max(8, int(round(sh * base_scale)))
    base_patch = cv2.resize(trimmed, (bw, bh), interpolation=cv2.INTER_AREA)

    for idx in range(cols * rows):
        r = idx // cols
        c = idx % cols
        phase = (idx / (cols * rows)) * 2.0 * math.pi
        work = base_patch.copy()

        dx = 0
        dy = 0
        if action_id == "walk":
            # 歩行リズム風の上下バウンス＋わずかな前傾シアー
            dy = -int(round(abs(math.sin(phase)) * 18))
            dx = int(round(math.sin(phase) * 8))
            shear = 0.05 * math.cos(phase)
            mat = np.float32([[1.0, shear, -shear * bh * 0.5], [0.0, 1.0, 0.0]])
            work = cv2.warpAffine(work, mat, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        elif action_id == "spin":
            # 回転風の横幅コサイン圧縮（背面相当フレームはわずかに明度調整）
            angle = phase
            width_factor = max(0.28, abs(math.cos(angle)))
            nw = max(8, int(round(bw * width_factor)))
            work = cv2.resize(work, (nw, bh), interpolation=cv2.INTER_AREA)
            if math.cos(angle) < 0:
                work[:, :, :3] = np.clip(work[:, :, :3].astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        elif action_id == "jump":
            # しゃがみ → 跳躍頂点 → 着地しゃがみ
            heights = [0, 18, -28, -64, -84, -56, 14, 0]
            scale_ys = [1.0, 0.86, 1.05, 1.02, 1.0, 1.02, 0.88, 1.0]
            dy = heights[idx]
            nh = max(8, int(round(bh * scale_ys[idx])))
            work = cv2.resize(work, (bw, nh), interpolation=cv2.INTER_AREA)

        wh, ww = work.shape[:2]
        cell = np.full((cell_h, cell_w, 3), 255, dtype=np.uint8)
        baseline_y = int(round(cell_h * 0.92))
        px = (cell_w - ww) // 2 + dx
        py = baseline_y - wh + dy

        x1, y1 = max(0, px), max(0, py)
        x2, y2 = min(cell_w, px + ww), min(cell_h, py + wh)
        if x2 > x1 and y2 > y1:
            sub = work[y1 - py : y2 - py, x1 - px : x2 - px]
            alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
            dst = cell[y1:y2, x1:x2].astype(np.float32)
            cell[y1:y2, x1:x2] = np.clip(sub[:, :, :3].astype(np.float32) * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)

        sheet[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = cell

    return sheet
