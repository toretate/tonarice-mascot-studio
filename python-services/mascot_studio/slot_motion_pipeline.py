"""スロットリグ向けの動的モーション（sequence）生成・外部動画取り込み・外部生成キット出力パイプライン。"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .action_background import load_batch_background_remover
from .body_rig import CANVAS_H, CANVAS_W
from .errors import InvalidInputError
from .image_io import load_validated_rgba, save_png_atomic
from .motion_action import (
    DEFAULT_MOTION_IMAGE_MODEL,
    MOTION_ACTION_PRESETS,
    detect_loop_signatures,
    extract_selected_frames_from_video,
    generate_motion_sheet_gemini,
    generate_motion_sheet_local,
    is_transparent_motion_frame,
    normalize_sequence_frames,
    pack_motion_action_sequence,
    remove_frame_backgrounds,
    select_active_motion_signatures,
    split_sprite_grid,
)
from .motion_background_cache import remove_video_backgrounds
from .motion_video_provider import (
    DEFAULT_MOTION_VIDEO_MODEL,
    MOTION_VIDEO_PRESETS,
    export_external_video_prompt_kit,
    generate_motion_video_comfyui,
    generate_motion_video_comfyui_i2v,
    generate_motion_video_gemini_omni,
)
from .slot_ai_pipeline import _restore_canvas_from_base_region
from .slot_rig_editor import (
    _load_raw_regions,
    _write_text_atomic,
    load_rig_manifest,
    validate_slot_id,
)

ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"})


def _emit_progress(message: str) -> None:
    """mascot-editor のジョブ進捗パーサ向けに stderr へ進捗メッセージを出力する。"""
    print(f"[progress] {message}", file=sys.stderr, flush=True)


def _alpha_blit(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """BGRA パッチをキャンバス座標 (x, y) へアルファ合成する。"""
    ch, cw = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(cw, int(x) + pw), min(ch, int(y) + ph)
    if x2 <= x1 or y2 <= y1:
        return
    src = patch[y1 - int(y) : y2 - int(y), x1 - int(x) : x2 - int(x)]
    dst = canvas[y1:y2, x1:x2]
    sa = src[:, :, 3:4].astype(np.float32) / 255.0
    da = dst[:, :, 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (src[:, :, :3].astype(np.float32) * sa + dst[:, :, :3].astype(np.float32) * da * (1.0 - sa)) / safe_a
    dst[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    dst[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)


def _render_action_pose_rgba(
    manifest: dict[str, Any],
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
    action_id: str,
    fallback_standing: np.ndarray,
) -> tuple[np.ndarray, str]:
    """指定静止ポーズ（例: idle, sit, wave）の顔合成済みフルボディ BGRA とラベルを返す。"""
    actions_map = manifest.get("actions") or {}
    act = actions_map.get(action_id) if isinstance(actions_map.get(action_id), dict) else None
    if not act:
        raise InvalidInputError(f"参照ポーズアクションが見つかりません: {action_id}")
    pose_label = str(act.get("label") or action_id)
    base_region = str(act.get("baseRegion") or "base")

    if action_id == "idle" or base_region == "base" or base_region not in raw_regions:
        return fallback_standing.copy(), pose_label

    cw = int(manifest.get("canvas", {}).get("width", CANVAS_W))
    ch = int(manifest.get("canvas", {}).get("height", CANVAS_H))
    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
    base_patch, base_box = raw_regions[base_region]
    _alpha_blit(canvas, base_patch, int(base_box.get("x", 0)), int(base_box.get("y", 0)))

    # 通常表情（または先頭感情）の目・口パーツを faceTransform 付きで合成して顔付きポーズを復元する
    emotions = manifest.get("emotions") or {}
    emo = emotions.get("normal") or emotions.get("neutral") or (next(iter(emotions.values()), None) if emotions else None)
    if isinstance(emo, dict):
        face_layer = np.zeros((ch, cw, 4), dtype=np.uint8)
        for slot_key in ("face_tint", "eye_open", "mouth_close", "mouth_open2"):
            reg_key = emo.get(slot_key)
            if isinstance(reg_key, str) and reg_key in raw_regions:
                p_img, p_box = raw_regions[reg_key]
                _alpha_blit(face_layer, p_img, int(p_box.get("x", 0)), int(p_box.get("y", 0)))
                if slot_key == "mouth_close":
                    break

        ft = act.get("faceTransform") if isinstance(act.get("faceTransform"), dict) else {}
        fr = manifest.get("faceRect") if isinstance(manifest.get("faceRect"), dict) else None
        ox = float(ft.get("x", 0.0) or 0.0)
        oy = float(ft.get("y", 0.0) or 0.0)
        sc = float(ft.get("scale", 1.0) or 1.0)
        rot = float(ft.get("rotation", 0.0) or 0.0)
        if fr and (ox != 0.0 or oy != 0.0 or abs(sc - 1.0) > 1e-4 or abs(rot) > 1e-4):
            cx = float(fr.get("x", 0)) + float(fr.get("width", fr.get("w", 0))) / 2.0
            cy = float(fr.get("y", 0)) + float(fr.get("height", fr.get("h", 0))) / 2.0
            rad = np.deg2rad(rot)
            cos_v = float(np.cos(rad))
            sin_v = float(np.sin(rad))
            a = sc * cos_v
            b = sc * sin_v
            c = -sc * sin_v
            d = sc * cos_v
            tx = ox + cx - (a * cx + c * cy)
            ty = oy + cy - (b * cx + d * cy)
            mat = np.array([[a, c, tx], [b, d, ty]], dtype=np.float32)
            face_layer = cv2.warpAffine(
                face_layer,
                mat,
                (cw, ch),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
        _alpha_blit(canvas, face_layer, 0, 0)

    return canvas, pose_label


def _load_standing_and_metrics(
    rig_dir: Path,
    manifest: dict[str, Any],
) -> tuple[np.ndarray, int, tuple[int, int], dict[str, tuple[np.ndarray, dict[str, int]]]]:
    """基準立ち絵 BGRA・目標身長・接地アンカー・生リージョン辞書を解決する。"""
    raw_regions = _load_raw_regions(rig_dir, manifest)
    orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)

    ys, _ = np.where(orig_1024[:, :, 3] > 20)
    ref_height = int(ys.max() - ys.min() + 1) if len(ys) > 0 else int(round(CANVAS_H * 0.88))

    ga = manifest.get("groundAnchor") or {}
    gx = int(ga.get("x", CANVAS_W // 2))
    gy = int(ga.get("y", CANVAS_H - 23))
    return orig_1024, ref_height, (gx, gy), raw_regions


def _extract_video_cells(
    action_id: str,
    video_path: Path,
    *,
    loop_mode: str,
    base_fps: int,
    target_frames: int,
    start_sec: float | None = None,
    end_sec: float | None = None,
    extract_mode: str = "auto",
) -> tuple[list[np.ndarray], int, dict[str, Any]]:
    """ローカル動画ファイルから ffmpeg 展開およびループ／動作区間抽出を実行する。"""
    _emit_progress(f"動画から連番フレームを抽出しています ({video_path.name})…")
    cnt = max(4, int(target_frames))
    eff_fps = base_fps
    if cnt > 8:
        eff_fps = max(eff_fps, int(round(eff_fps * cnt / 8.0)))

    video_preset = MOTION_VIDEO_PRESETS.get(action_id, {})
    resolved_mode = extract_mode
    if resolved_mode == "auto":
        resolved_mode = str(video_preset.get("extract_mode") or ("oneshot" if loop_mode == "oneshot" else "loop"))

    def select(signatures: list[np.ndarray]) -> dict[str, Any]:
        if resolved_mode == "oneshot":
            return {"mode": "oneshot", **select_active_motion_signatures(signatures, target_frames=cnt)}

        length = len(signatures)
        max_p = length - 1 if action_id == "spin" else min(length - 1, max(48, cnt * 4))
        min_p = min(max_p, max(cnt, length // 2) if action_id == "spin" else cnt)
        info = detect_loop_signatures(signatures, min_period=min_p, max_period=max_p, target_frames=cnt)
        return {"mode": "loop", **info}

    cells, info = extract_selected_frames_from_video(video_path, select, start_sec=start_sec, end_sec=end_sec)
    return cells, eff_fps, info


def _finalize_motion_sequence(
    rig_dir: Path,
    manifest: dict[str, Any],
    *,
    action_id: str,
    label: str,
    cells: list[np.ndarray],
    fps: int,
    loop_mode: str,
    anchor_mode: str,
    center_mode: str,
    locomotion: dict[str, Any],
    ref_height: int,
    ground_anchor: tuple[int, int],
    motion_prompt: str = "",
    motion_config: dict[str, Any] | None = None,
    background_cache: Path | None = None,
    bg_backend: str = "auto",
    bg_model: str = "toonout",
    comfy_url: str | None = None,
    env_file: str | Path | None = None,
    remover: Any = None,
) -> dict[str, Any]:
    """切り出し済みセル群へ背景除去・正規化・専用シートパックを行い、slot_rig.json を原子更新する。"""
    batch_remover = None
    signature = None
    if remover is None and any(not is_transparent_motion_frame(frame) for frame in cells):
        batch_remover, signature = load_batch_background_remover(
            backend=bg_backend, bg_model=bg_model, comfy_url=comfy_url, env_file=env_file,
        )
        backend_label = {
            "comfyui": "ComfyUI GPU / BiRefNet_toonout",
            "onnx-cuda": f"ONNX CUDA / {bg_model}",
            "onnx-cpu": f"ONNX CPU / {bg_model}",
        }.get(batch_remover.route, f"ONNX / {bg_model}")
        _emit_progress(f"'{action_id}' の {len(cells)} コマを背景除去しています ({backend_label})…")

    def report_background_progress(cur: int, total: int) -> None:
        _emit_progress(f"'{action_id}' の背景除去中 ({cur}/{total})…")

    if background_cache is not None and batch_remover is not None:
        clean_frames = remove_video_backgrounds(
            cells,
            background_cache if os.environ.get("MASCOT_STUDIO_MOTION_BG_CACHE") != "0" else None,
            batch_remover=batch_remover,
            model_signature=signature,
            progress_cb=report_background_progress,
            on_cache_hit=lambda: _emit_progress(f"'{action_id}' の背景除去済みコマを再利用しています…"),
            reuse_similar_masks=True,
            on_mask_reuse=lambda count: _emit_progress(f"'{action_id}' の {count} コマで輪郭が同じマスクを再利用しました…"),
        )
    else:
        clean_frames = remove_frame_backgrounds(
            cells, remover=remover, batch_remover=batch_remover, progress_cb=report_background_progress,
        )

    _emit_progress(f"'{action_id}' の身長・接地アンカーを正規化しています…")
    cw = int(manifest.get("canvas", {}).get("width", CANVAS_W))
    ch = int(manifest.get("canvas", {}).get("height", CANVAS_H))
    normalized = normalize_sequence_frames(
        clean_frames,
        canvas_w=cw,
        canvas_h=ch,
        ground_anchor=ground_anchor,
        ref_height=ref_height,
        anchor_mode=anchor_mode,
        center_mode=center_mode,
    )

    _emit_progress(f"'{action_id}' の専用スプライトシートをパッキングしています…")
    sheet_rel = f"actions/{action_id}_sheet.png"
    sheet_path = rig_dir / sheet_rel
    action_entry = pack_motion_action_sequence(
        sheet_path,
        action_id,
        label,
        normalized,
        fps=fps,
        loop=loop_mode,
        locomotion=locomotion,
        sheet_image_ref=sheet_rel,
    )
    action_entry["sequence"]["sheetId"] = action_id

    updated = dict(manifest)
    sheets = dict(updated.get("sheets") or {})
    if "main" not in sheets:
        main_size = updated.get("sheetSize") or {}
        sheets["main"] = {
            "image": str(updated.get("sheetImage") or "character_sheet.png"),
            "width": int(main_size.get("width", 0)),
            "height": int(main_size.get("height", 0)),
            "scale": float(updated.get("sheetScale", 1.0)),
            "role": "base_emotions",
        }
    seq_size = action_entry["sequence"]["sheetSize"]
    sheets[action_id] = {
        "image": sheet_rel,
        "width": int(seq_size["width"]),
        "height": int(seq_size["height"]),
        "scale": float(action_entry["sequence"].get("sheetScale", 1.0)),
        "role": "sequence",
    }
    updated["sheets"] = sheets

    actions_map = dict(updated.get("actions") or {})
    existing_act = actions_map.get(action_id) if isinstance(actions_map.get(action_id), dict) else {}
    existing_prompts = dict(existing_act.get("prompts")) if isinstance(existing_act.get("prompts"), dict) else {}
    if motion_prompt.strip():
        existing_prompts["motion"] = motion_prompt.strip()
    if existing_prompts:
        action_entry["prompts"] = existing_prompts
    existing_cfg = dict(existing_act.get("motionConfig")) if isinstance(existing_act.get("motionConfig"), dict) else {}
    if motion_config:
        existing_cfg.update({k: v for k, v in motion_config.items() if v is not None})
    if existing_cfg:
        action_entry["motionConfig"] = existing_cfg
    actions_map[action_id] = action_entry
    updated["actions"] = actions_map

    _write_text_atomic(rig_dir / "slot_rig.json", json.dumps(updated, ensure_ascii=False, indent=4))
    return updated


def _resolve_cached_motion_video(motion_cache_dir: Path, action_id: str) -> Path | None:
    """ai_raw/motion/ 配下のローカルキャッシュ動画を探す。"""
    primary = motion_cache_dir / f"{action_id}_video.mp4"
    if primary.is_file():
        return primary
    for ext in sorted(ALLOWED_VIDEO_EXTENSIONS):
        cand = motion_cache_dir / f"{action_id}_video{ext}"
        if cand.is_file():
            return cand
    return None


def generate_slot_motion_action(
    rig_dir: Path,
    *,
    action_id: str,
    label: str = "",
    prompt: str = "",
    provider: str = "gemini-omni",
    model: str | None = None,
    env_file: str | Path | None = None,
    comfy_url: str | None = None,
    comfy_workflow: str | Path | None = None,
    start_action_id: str | None = None,
    end_action_id: str | None = None,
    reuse_raw: bool = False,
    video_frames: int = 12,
    video_aspect_ratio: str = "9:16",
    video_resolution: str = "720p",
    video_duration: int | None = None,
    video_extract_mode: str = "auto",
    start_sec: float | None = None,
    end_sec: float | None = None,
    fps_override: int | None = None,
    loop_override: str | None = None,
    video_generator: Any = None,
    bg_backend: str = "auto",
    bg_model: str = "toonout",
    remover: Any = None,
) -> dict[str, Any]:
    """動的モーション（sequence）アクションを生成またはローカルキャッシュから再生成し、slot_rig.json へ登録する。"""
    clean_aid = validate_slot_id(action_id, "actionId")
    if provider not in ("gemini-omni", "comfyui", "comfyui-i2v", "gemini", "local"):
        raise InvalidInputError(f"未対応の生成プロバイダです: {provider}")

    manifest = load_rig_manifest(rig_dir)
    orig_1024, ref_height, ground_anchor, raw_regions = _load_standing_and_metrics(rig_dir, manifest)

    preset = MOTION_ACTION_PRESETS.get(clean_aid, {})
    existing_act = (manifest.get("actions") or {}).get(clean_aid)
    existing_act_dict = existing_act if isinstance(existing_act, dict) else {}
    existing_prompts = existing_act_dict.get("prompts") if isinstance(existing_act_dict.get("prompts"), dict) else {}
    existing_mcfg = existing_act_dict.get("motionConfig") if isinstance(existing_act_dict.get("motionConfig"), dict) else {}
    resolved_label = label.strip() or str(existing_act_dict.get("label") or preset.get("label") or clean_aid)
    resolved_prompt = prompt.strip() or str(existing_prompts.get("motion") or "").strip()
    resolved_start_aid = (
        start_action_id.strip()
        if isinstance(start_action_id, str) and start_action_id.strip()
        else str(existing_mcfg.get("startActionId") or "idle").strip()
    )
    resolved_end_aid = (
        end_action_id.strip()
        if isinstance(end_action_id, str)
        else str(existing_mcfg.get("endActionId") or "").strip()
    )
    base_fps = int(fps_override) if fps_override and fps_override > 0 else int(preset.get("fps", 10))
    is_pose_transition = bool(
        resolved_end_aid
        and resolved_end_aid != "same"
        and resolved_end_aid != resolved_start_aid
    )
    default_loop = "oneshot" if is_pose_transition else str(preset.get("loop", "oneshot"))
    loop_mode = str(loop_override or default_loop)
    if loop_mode not in ("cycle", "oneshot", "pingpong"):
        raise InvalidInputError(f"未対応の loop モードです: {loop_mode}")
    anchor_mode = "ground_fixed" if is_pose_transition else str(preset.get("anchor_mode", "ground_fixed"))
    center_mode = str(preset.get("center_mode", "body"))
    locomotion = dict(preset.get("locomotion") or {"vx": 0, "facing": "front", "allowMirror": False})

    motion_cache_dir = rig_dir / "ai_raw" / "motion"
    motion_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_source: Path | None = None
    extract_meta: dict[str, Any] = {}

    if provider in ("gemini-omni", "comfyui", "comfyui-i2v"):
        existing_video = _resolve_cached_motion_video(motion_cache_dir, clean_aid)
        if reuse_raw and existing_video is not None:
            video_path = existing_video
            _emit_progress(f"保存済みローカル動画 ({video_path.name}) から再生成します…")
        elif provider == "comfyui-i2v":
            video_path = motion_cache_dir / f"{clean_aid}_video.mp4"
            gen_fn = video_generator or generate_motion_video_comfyui_i2v
            first_bgra, start_lbl = _render_action_pose_rgba(manifest, raw_regions, resolved_start_aid, orig_1024)
            last_bgra: np.ndarray | None = None
            end_lbl = ""
            if resolved_end_aid == "same":
                last_bgra = first_bgra
                end_lbl = start_lbl
            elif resolved_end_aid:
                last_bgra, end_lbl = _render_action_pose_rgba(manifest, raw_regions, resolved_end_aid, orig_1024)
            mode_tag = f"FL2V ({start_lbl} → {end_lbl})" if last_bgra is not None else f"I2V ({start_lbl})"
            _emit_progress(
                f"ComfyUI MiniMax H3 {mode_tag} ({video_aspect_ratio} / {video_resolution}) で動画を生成しています…"
            )
            video_path, _vmeta = gen_fn(
                orig_1024,
                action_id=clean_aid,
                label=resolved_label,
                out_video_path=video_path,
                prompt_override=resolved_prompt,
                aspect_ratio=video_aspect_ratio,
                resolution=video_resolution,
                duration_sec=video_duration,
                first_frame_bgra=first_bgra,
                last_frame_bgra=last_bgra,
                ground_anchor=ground_anchor,
                start_label=start_lbl,
                end_label=end_lbl,
                workflow_path=comfy_workflow,
                comfy_url=comfy_url,
                env_file=env_file,
            )
        elif provider == "comfyui":
            video_path = motion_cache_dir / f"{clean_aid}_video.mp4"
            gen_fn = video_generator or generate_motion_video_comfyui
            _emit_progress(
                f"ComfyUI MiniMax H3 R2V ({video_aspect_ratio} / {video_resolution}) で動画を生成しています…"
            )
            video_path, _vmeta = gen_fn(
                orig_1024,
                action_id=clean_aid,
                label=resolved_label,
                out_video_path=video_path,
                prompt_override=resolved_prompt,
                aspect_ratio=video_aspect_ratio,
                resolution=video_resolution,
                duration_sec=video_duration,
                workflow_path=comfy_workflow,
                comfy_url=comfy_url,
                env_file=env_file,
            )
        else:
            video_path = motion_cache_dir / f"{clean_aid}_video.mp4"
            gen_fn = video_generator or generate_motion_video_gemini_omni
            used_model = model or DEFAULT_MOTION_VIDEO_MODEL
            _emit_progress(
                f"Gemini Omni ({used_model} / {video_aspect_ratio} / {video_resolution}) で動画を生成しています…"
            )
            video_path, _vmeta = gen_fn(
                orig_1024,
                action_id=clean_aid,
                label=resolved_label,
                out_video_path=video_path,
                prompt_override=resolved_prompt,
                model=used_model,
                aspect_ratio=video_aspect_ratio,
                resolution=video_resolution,
                duration_sec=video_duration,
                env_file=env_file,
            )
        cached_source = video_path
        cells, eff_fps, extract_meta = _extract_video_cells(
            clean_aid,
            video_path,
            loop_mode=loop_mode,
            base_fps=base_fps,
            target_frames=video_frames,
            start_sec=start_sec,
            end_sec=end_sec,
            extract_mode=video_extract_mode,
        )
    else:
        raw_grid_path = motion_cache_dir / f"{clean_aid}_grid_raw.png"
        if reuse_raw and raw_grid_path.is_file():
            _emit_progress(f"保存済みスプライトシート ({raw_grid_path.name}) から再生成します…")
            grid_img = load_validated_rgba(raw_grid_path).bgra
        elif provider == "gemini":
            _emit_progress(f"Gemini 画像生成で '{clean_aid}' の 4×2 シートを作成しています…")
            grid_img, _used = generate_motion_sheet_gemini(
                orig_1024,
                action_id=clean_aid,
                prompt_override=resolved_prompt,
                model=model or DEFAULT_MOTION_IMAGE_MODEL,
                env_file=env_file,
            )
            save_png_atomic(raw_grid_path, grid_img)
        else:
            _emit_progress(f"ローカル合成で '{clean_aid}' の 4×2 テストシートを作成しています…")
            grid_img = generate_motion_sheet_local(orig_1024, action_id=clean_aid)
            save_png_atomic(raw_grid_path, grid_img)
        cached_source = raw_grid_path
        cols = int(preset.get("cols", 4))
        rows = int(preset.get("rows", 2))
        cells = split_sprite_grid(grid_img, cols=cols, rows=rows, trim_border_noise=True)
        eff_fps = base_fps

    updated = _finalize_motion_sequence(
        rig_dir,
        manifest,
        action_id=clean_aid,
        label=resolved_label,
        cells=cells,
        fps=eff_fps,
        loop_mode=loop_mode,
        anchor_mode=anchor_mode,
        center_mode=center_mode,
        locomotion=locomotion,
        ref_height=ref_height,
        ground_anchor=ground_anchor,
        motion_prompt=resolved_prompt,
        motion_config=(
            {"startActionId": resolved_start_aid, "endActionId": resolved_end_aid}
            if provider == "comfyui-i2v"
            else None
        ),
        background_cache=(motion_cache_dir / f"{clean_aid}_backgrounds.npz") if extract_meta else None,
        bg_backend=bg_backend,
        bg_model=bg_model,
        comfy_url=comfy_url,
        env_file=env_file,
        remover=remover,
    )
    return {
        "success": True,
        "actionId": clean_aid,
        "provider": provider,
        "reusedCache": bool(reuse_raw),
        "cachedSource": str(cached_source) if cached_source else None,
        "extractMeta": extract_meta,
        "manifest": updated,
    }


def import_slot_motion_video(
    rig_dir: Path,
    *,
    action_id: str,
    video_path: Path,
    label: str = "",
    video_frames: int = 12,
    video_extract_mode: str = "auto",
    start_sec: float | None = None,
    end_sec: float | None = None,
    fps_override: int | None = None,
    loop_override: str | None = None,
    bg_backend: str = "auto",
    bg_model: str = "toonout",
    comfy_url: str | None = None,
    env_file: str | Path | None = None,
    remover: Any = None,
) -> dict[str, Any]:
    """外部ツール生成動画やユーザー自作動画をローカルキャッシュ保存し、sequence アクションとして登録する。"""
    clean_aid = validate_slot_id(action_id, "actionId")
    src = Path(video_path)
    if not src.is_file():
        raise InvalidInputError(f"入力動画ファイルが見つかりません: {src}")
    ext = src.suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise InvalidInputError(f"未対応の動画拡張子です: {ext}")

    manifest = load_rig_manifest(rig_dir)
    _orig_1024, ref_height, ground_anchor, _raw_regions = _load_standing_and_metrics(rig_dir, manifest)

    # ローカル再調整のため ai_raw/motion/ へコピー保存する
    motion_cache_dir = rig_dir / "ai_raw" / "motion"
    motion_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_video = motion_cache_dir / f"{clean_aid}_video{ext}"
    if src.resolve() != cached_video.resolve():
        shutil.copy2(src, cached_video)

    preset = MOTION_ACTION_PRESETS.get(clean_aid, {})
    existing_act = (manifest.get("actions") or {}).get(clean_aid)
    existing_act_dict = existing_act if isinstance(existing_act, dict) else {}
    existing_prompts = existing_act_dict.get("prompts") if isinstance(existing_act_dict.get("prompts"), dict) else {}
    resolved_label = label.strip() or str(existing_act_dict.get("label") or preset.get("label") or clean_aid)
    resolved_prompt = str(existing_prompts.get("motion") or "").strip()
    base_fps = int(fps_override) if fps_override and fps_override > 0 else int(preset.get("fps", 10))
    loop_mode = str(loop_override or preset.get("loop", "oneshot"))
    if loop_mode not in ("cycle", "oneshot", "pingpong"):
        raise InvalidInputError(f"未対応の loop モードです: {loop_mode}")
    anchor_mode = str(preset.get("anchor_mode", "ground_fixed"))
    center_mode = str(preset.get("center_mode", "body"))
    locomotion = dict(preset.get("locomotion") or {"vx": 0, "facing": "front", "allowMirror": False})

    cells, eff_fps, extract_meta = _extract_video_cells(
        clean_aid,
        cached_video,
        loop_mode=loop_mode,
        base_fps=base_fps,
        target_frames=video_frames,
        start_sec=start_sec,
        end_sec=end_sec,
        extract_mode=video_extract_mode,
    )
    updated = _finalize_motion_sequence(
        rig_dir,
        manifest,
        action_id=clean_aid,
        label=resolved_label,
        cells=cells,
        fps=eff_fps,
        loop_mode=loop_mode,
        anchor_mode=anchor_mode,
        center_mode=center_mode,
        locomotion=locomotion,
        ref_height=ref_height,
        ground_anchor=ground_anchor,
        motion_prompt=resolved_prompt,
        background_cache=motion_cache_dir / f"{clean_aid}_backgrounds.npz",
        bg_backend=bg_backend,
        bg_model=bg_model,
        comfy_url=comfy_url,
        env_file=env_file,
        remover=remover,
    )
    return {
        "success": True,
        "actionId": clean_aid,
        "cachedVideo": str(cached_video),
        "extractMeta": extract_meta,
        "manifest": updated,
    }


def export_slot_video_kit(
    rig_dir: Path,
    *,
    out_dir: Path,
    actions: list[str] | None = None,
    aspect_ratio: str = "9:16",
) -> dict[str, Any]:
    """有料 API 未契約ユーザー向けにリファレンス画像と Google Flow / Gemini Web 用プロンプト集を書き出す。"""
    manifest = load_rig_manifest(rig_dir)
    orig_1024, _ref_height, _ground_anchor, _raw_regions = _load_standing_and_metrics(rig_dir, manifest)
    action_list = [validate_slot_id(a, "actionId") for a in (actions or ["walk", "spin", "jump"])]
    kit = export_external_video_prompt_kit(
        orig_1024,
        out_dir=out_dir,
        actions=action_list,
        aspect_ratio=aspect_ratio,
    )
    return {
        "success": True,
        "kitDir": str(kit["kitDir"]),
        "guidePath": str(kit["guidePath"]),
        "frontRefPath": str(kit["frontRefPath"]),
        "actions": action_list,
        "aspectRatio": aspect_ratio,
    }
