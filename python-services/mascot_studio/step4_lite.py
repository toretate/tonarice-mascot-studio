"""Step 4 Lite モード（原画固定＋局所 4 枚差分・独立 2 トラック）オーケストレータ。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .diagnostics import render_lite_3x3_sheet, render_lite_timeline_strip
from .errors import InvalidInputError, QaFailedError
from .image_io import load_validated_rgba, save_png_atomic
from .lite_diff import (
    build_lite_diff_from_manual,
    build_lite_diff_from_triptych,
    verify_lite_3x3_independence,
)
from .lite_timeline import (
    BlinkTimingConfig,
    LipSyncConfig,
    build_lite_preview_html,
    build_mouth_timeline_from_wav,
    build_section8_verification_schedule,
    render_lite_preview_webp,
)
from .project_store import ProjectStore

LITE_PROVIDERS = ("triptych", "manual")


def run_build_lite_diff(
    store: ProjectStore,
    *,
    provider: str = "triptych",
    triptych_image: str | Path | None = None,
    eyes_half_image: str | Path | None = None,
    eyes_closed_image: str | Path | None = None,
    mouth_small_image: str | Path | None = None,
    mouth_wide_image: str | Path | None = None,
    eye_mask: str | Path | None = None,
    mouth_mask: str | Path | None = None,
    left_eye_rect: dict[str, int] | None = None,
    right_eye_rect: dict[str, int] | None = None,
    mouth_rect: dict[str, int] | None = None,
    wav_path: str | Path | None = None,
    build_preview: bool = True,
    strict_qa: bool = False,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Step 4 Lite 差分セット生成・3x3 独立性検品・2 トラックプレビュー出力を実行する。"""
    if provider not in LITE_PROVIDERS:
        raise InvalidInputError(f"未対応の Lite プロバイダです: {provider}（候補: {', '.join(LITE_PROVIDERS)}）")

    if provider == "triptych" and not triptych_image:
        raise InvalidInputError("provider=triptych では --triptych の指定が必須です。")
    if provider == "manual" and (not eyes_closed_image or not mouth_small_image):
        raise InvalidInputError("provider=manual では --eyes-closed と --mouth-small の指定が必須です。")

    with store.locked():
        data = store.load()
        store.assert_revision(data, expected_revision)

        step1 = data.get("step1_normalize", {})
        step2 = data.get("step2_structure", {})
        if not step1.get("output") or not step2.get("faceRect"):
            raise InvalidInputError("Step 1 および Step 2 が完了していないため Step 4 Lite 生成を実行できません。")

        src_loaded = load_validated_rgba(store.resolve_rel(step1["output"]))
        face_rect = step2["faceRect"]

        if provider == "triptych":
            lite_result = build_lite_diff_from_triptych(
                src_loaded.bgra,
                triptych_image,  # type: ignore[arg-type]
                face_rect,
                eye_mask_path=eye_mask,
                mouth_mask_path=mouth_mask,
                left_eye_rect=left_eye_rect,
                right_eye_rect=right_eye_rect,
                mouth_rect=mouth_rect,
            )
        else:
            lite_result = build_lite_diff_from_manual(
                src_loaded.bgra,
                face_rect,
                eyes_closed_image=eyes_closed_image,  # type: ignore[arg-type]
                mouth_small_image=mouth_small_image,  # type: ignore[arg-type]
                eyes_half_image=eyes_half_image,
                mouth_wide_image=mouth_wide_image,
                eye_mask_path=eye_mask,
                mouth_mask_path=mouth_mask,
                left_eye_rect=left_eye_rect,
                right_eye_rect=right_eye_rect,
                mouth_rect=mouth_rect,
            )

        qa, matrix_frames = verify_lite_3x3_independence(src_loaded.bgra, lite_result)
        schedule = build_section8_verification_schedule()
        wav_segments = build_mouth_timeline_from_wav(wav_path) if wav_path else None

        gen_num, _, rel_dir = store.allocate_generation(data)
        try:
            parts_dir_rel = f"{rel_dir}/lite_parts"
            parts_info: dict[str, dict[str, str]] = {}
            part_arrays = {
                "eyes_half": lite_result.eyes_half_bgra,
                "eyes_closed": lite_result.eyes_closed_bgra,
                "mouth_small": lite_result.mouth_small_bgra,
                "mouth_wide": lite_result.mouth_wide_bgra,
                "eye_mask": lite_result.eye_mask_u8,
                "mouth_mask": lite_result.mouth_mask_u8,
            }
            for pkey, parr in part_arrays.items():
                rel_p = f"{parts_dir_rel}/{pkey}.png"
                sha = save_png_atomic(store.resolve_rel(rel_p), parr)
                parts_info[pkey] = {"path": rel_p, "sha256": sha}

            matrix_rel = f"{rel_dir}/lite_3x3_matrix.png"
            strip_rel = f"{rel_dir}/lite_timeline_strip.png"
            render_lite_3x3_sheet(matrix_frames, face_rect, qa, store.resolve_rel(matrix_rel))
            render_lite_timeline_strip(
                src_loaded.bgra,
                lite_result,
                face_rect,
                schedule["keyframes"],
                store.resolve_rel(strip_rel),
            )

            preview_info: dict[str, Any] = {}
            if build_preview:
                webp_rel = f"{rel_dir}/lite_preview.webp"
                html_rel = f"{rel_dir}/lite_preview.html"
                webp_meta = render_lite_preview_webp(
                    src_loaded.bgra,
                    lite_result,
                    face_rect,
                    store.resolve_rel(webp_rel),
                    schedule=schedule,
                    wav_segments=wav_segments,
                )
                build_lite_preview_html(
                    src_loaded.bgra,
                    lite_result,
                    face_rect,
                    qa,
                    schedule,
                    store.resolve_rel(html_rel),
                )
                preview_info = {
                    "webp": webp_rel,
                    "html": html_rel,
                    **webp_meta,
                }

            blink_cfg = BlinkTimingConfig()
            lip_cfg = LipSyncConfig()
            manifest_payload = {
                "mode": "lite_local_diff",
                "provider": provider,
                "canvasSize": {"width": src_loaded.width, "height": src_loaded.height},
                "faceRect": face_rect,
                "trackBounds": lite_result.track_bounds,
                "alignMetrics": lite_result.align_metrics,
                "qa": qa,
                "timing": {
                    "blink": {
                        "halfCloseMs": blink_cfg.half_close_ms,
                        "closedMs": blink_cfg.closed_ms,
                        "halfOpenMs": blink_cfg.half_open_ms,
                        "totalMs": blink_cfg.total_ms,
                    },
                    "lipsync": {
                        "frameMs": lip_cfg.frame_ms,
                        "openSmallRms": lip_cfg.open_small_rms,
                        "closeSmallRms": lip_cfg.close_small_rms,
                        "openWideRms": lip_cfg.open_wide_rms,
                        "closeWideRms": lip_cfg.close_wide_rms,
                        "minHoldMs": lip_cfg.min_hold_ms,
                    },
                },
                "verificationSchedule": schedule,
                "wavTimeline": wav_segments,
                "parts": parts_info,
                "metadata": lite_result.metadata,
            }
            manifest_rel = f"{parts_dir_rel}/lite_manifest.json"
            manifest_path = store.resolve_rel(manifest_rel)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=4), encoding="utf-8")

            if strict_qa and not qa["passed"]:
                raise QaFailedError(
                    "Lite 3x3 独立性検品でマスク外差分または重複が検出されました。",
                    {"qa": qa},
                )

            step4_data = {
                "stale": False,
                "mode": "lite_local_diff",
                "generation": gen_num,
                "dependsOn": {
                    "step1": step1.get("generation"),
                    "step2": step2.get("generation"),
                },
                "provider": provider,
                "manifestPath": manifest_rel,
                "parts": parts_info,
                "trackBounds": lite_result.track_bounds,
                "alignMetrics": lite_result.align_metrics,
                "qa": qa,
                "diagnostics": {
                    "matrix3x3": matrix_rel,
                    "timelineStrip": strip_rel,
                },
                "preview": preview_info,
                "wavTimelineCount": len(wav_segments) if wav_segments is not None else 0,
            }
            data["step4_blinkLipsync"] = step4_data
            saved = store.save_atomic(data, bump_revision=True)
        except Exception:
            store.cleanup_failed_generation(gen_num)
            raise

    return {
        "success": True,
        "command": "build-lite-diff",
        "revision": saved["revision"],
        "generation": gen_num,
        "qa": qa,
        "step4_blinkLipsync": saved["step4_blinkLipsync"],
    }
