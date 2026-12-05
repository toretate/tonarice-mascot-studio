"""スロットアタッチメント式リグの編集・パーツ差し替え・再パッキングモジュール。"""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .body_rig import CANVAS_H, CANVAS_W, _trim_bgra
from .errors import InvalidInputError, SecurityPathError
from .image_io import load_validated_rgba, save_png_atomic
from .slot_atlas_rig import (
    pack_regions_to_atlas,
    synthesize_mouth_close,
    synthesize_mouth_open2,
)

# リージョン名・スロット ID の厳格バリデータ（パストラバーサル防止）
REGION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+){0,3}$")
SLOT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
EMOTION_SLOT_KINDS = frozenset({"eye_open", "eye_close", "mouth_close", "mouth_open2", "mouth_open"})
DEFAULT_SCALE_LADDER = (0.94, 0.88, 0.80, 0.72, 0.64, 0.56, 0.48)


def validate_region_name(region_name: str) -> str:
    """リージョン名の形式・長さ・トラバーサルを検証する。"""
    text = (region_name or "").strip()
    if not text or len(text) > 80 or ".." in text or not REGION_NAME_RE.match(text):
        raise InvalidInputError(f"リージョン名が不正です: {region_name!r}")
    return text


def validate_slot_id(value: str, label: str = "ID") -> str:
    """感情 ID / アクション ID 等の識別子を検証する。"""
    text = (value or "").strip()
    if not text or not SLOT_ID_RE.match(text):
        raise InvalidInputError(f"{label} が不正です: {value!r}")
    return text


def _write_text_atomic(target: Path, text: str) -> None:
    """一時ファイル＋os.replace によりテキストを原子的に保存する。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\r\n") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _parts_cache_path(rig_dir: Path, region_name: str) -> Path:
    """parts/ キャッシュ内の安全な保存先パスを解決する。"""
    clean_name = validate_region_name(region_name)
    parts_dir = (rig_dir / "parts").resolve()
    candidate = (parts_dir / (clean_name.replace("/", "__") + ".png")).resolve()
    try:
        candidate.relative_to(parts_dir)
    except ValueError as exc:
        raise SecurityPathError(f"キャッシュパスが許可範囲外です: {region_name}") from exc
    return candidate


def _clamp_box_to_canvas(box: dict[str, int], cw: int, ch: int) -> dict[str, int]:
    """矩形をキャンバス範囲内へ収める。"""
    w = max(4, min(int(box["w"]), cw))
    h = max(4, min(int(box["h"]), ch))
    x = max(0, min(int(box["x"]), max(0, cw - w)))
    y = max(0, min(int(box["y"]), max(0, ch - h)))
    return {"x": x, "y": y, "w": w, "h": h}


def load_rig_manifest(rig_dir: Path) -> dict[str, Any]:
    """slot_rig.json を読み込んで基本構造を検証する。"""
    manifest_path = rig_dir / "slot_rig.json"
    if not manifest_path.is_file():
        raise InvalidInputError(f"slot_rig.json が見つかりません: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InvalidInputError(f"slot_rig.json の読み込みに失敗しました: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("regions"), dict):
        raise InvalidInputError("slot_rig.json の構造が不正です。")
    return data


def _load_raw_regions(rig_dir: Path, manifest: dict[str, Any]) -> dict[str, tuple[np.ndarray, dict[str, int]]]:
    """parts/ キャッシュ（または既存アトラスからの復元）より全リージョン BGRA を読み込む。"""
    regions = manifest.get("regions", {})
    atlas_bgra: np.ndarray | None = None
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]] = {}

    for rname, meta in regions.items():
        clean_name = validate_region_name(str(rname))
        if not isinstance(meta, dict) or not isinstance(meta.get("canvasPos"), dict):
            continue
        cbox = {
            "x": int(meta["canvasPos"]["x"]),
            "y": int(meta["canvasPos"]["y"]),
            "w": max(4, int(meta["canvasPos"]["w"])),
            "h": max(4, int(meta["canvasPos"]["h"])),
        }
        cache_file = _parts_cache_path(rig_dir, clean_name)
        if cache_file.is_file():
            patch = load_validated_rgba(cache_file).bgra
            raw_regions[clean_name] = (patch, cbox)
            continue

        # キャッシュ未生成の既存リグ（demo 等）は character_sheet.png から切り出して復元する
        if atlas_bgra is None:
            sheet_name = Path(str(manifest.get("sheetImage") or manifest.get("atlasImage") or "character_sheet.png")).name
            sheet_path = rig_dir / sheet_name
            if not sheet_path.is_file():
                raise InvalidInputError(f"パーツシート画像が見つかりません: {sheet_path}")
            atlas_bgra = load_validated_rgba(sheet_path).bgra

        abox = meta.get("sheet") or meta.get("atlas") or {}
        ax, ay = int(abox.get("x", 0)), int(abox.get("y", 0))
        aw, ah = int(abox.get("w", 0)), int(abox.get("h", 0))
        if aw <= 0 or ah <= 0:
            continue
        crop = atlas_bgra[ay : ay + ah, ax : ax + aw].copy()
        if crop.shape[1] != cbox["w"] or crop.shape[0] != cbox["h"]:
            interp = cv2.INTER_LANCZOS4 if cbox["w"] > crop.shape[1] else cv2.INTER_AREA
            crop = cv2.resize(crop, (cbox["w"], cbox["h"]), interpolation=interp)
        raw_regions[clean_name] = (crop, cbox)

    return raw_regions


def repack_slot_rig(
    rig_dir: Path,
    manifest: dict[str, Any],
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
    *,
    auto_fit: bool = True,
    atlas_scale: float | None = None,
) -> dict[str, Any]:
    """全リージョンをパーツシートへ再パッキングし、画像と JSON を原子保存する。"""
    rig_dir.mkdir(parents=True, exist_ok=True)
    if atlas_scale is not None:
        trials = [(2048, float(atlas_scale))]
    elif auto_fit:
        trials = [(2048, 1.0), (4096, 1.0), *((4096, scale) for scale in DEFAULT_SCALE_LADDER)]
    else:
        trials = [(2048, 1.0)]

    atlas_bgra: np.ndarray | None = None
    atlas_placements: dict[str, dict[str, int]] | None = None
    chosen_scale = 1.0
    last_err: Exception | None = None

    for max_size, sc in trials:
        packed_inputs: dict[str, np.ndarray] = {}
        for rname, (arr, _cbox) in raw_regions.items():
            if abs(sc - 1.0) > 1e-4:
                nh_r = max(4, int(round(arr.shape[0] * sc)))
                nw_r = max(4, int(round(arr.shape[1] * sc)))
                packed_inputs[rname] = cv2.resize(arr, (nw_r, nh_r), interpolation=cv2.INTER_AREA)
            else:
                packed_inputs[rname] = arr
        try:
            atlas_bgra, atlas_placements = pack_regions_to_atlas(packed_inputs, pad=2, max_size=max_size)
            chosen_scale = float(sc)
            break
        except ValueError as exc:
            last_err = exc

    if atlas_bgra is None or atlas_placements is None:
        raise InvalidInputError(str(last_err or "パーツシートのパッキングに失敗しました。"))

    # 劣化防止のため、未保存キャッシュも含めて parts/ へ保持する
    for rname, (arr, _cbox) in raw_regions.items():
        cache_file = _parts_cache_path(rig_dir, rname)
        if not cache_file.is_file():
            save_png_atomic(cache_file, arr)

    ah, aw = atlas_bgra.shape[:2]
    sheet_image_name = "character_sheet.png"
    save_png_atomic(rig_dir / sheet_image_name, atlas_bgra)

    regions_meta: dict[str, Any] = {}
    for rname, (_arr, cbox) in raw_regions.items():
        ap = atlas_placements[rname]
        regions_meta[rname] = {
            "sheet": {"x": int(ap["x"]), "y": int(ap["y"]), "w": int(ap["w"]), "h": int(ap["h"])},
            "canvasPos": {
                "x": int(cbox["x"]),
                "y": int(cbox["y"]),
                "w": int(cbox["w"]),
                "h": int(cbox["h"]),
            },
        }

    updated = dict(manifest)
    updated.pop("atlasImage", None)
    updated.pop("atlasFile", None)
    updated.pop("atlasSize", None)
    updated.pop("atlasScale", None)
    updated["schemaVersion"] = int(manifest.get("schemaVersion", 1))
    updated["format"] = "tonarice_slot_rig_v1"
    updated["sheetImage"] = sheet_image_name
    updated["sheetSize"] = {"width": int(aw), "height": int(ah)}
    updated["sheetScale"] = float(chosen_scale)
    updated["regions"] = regions_meta
    if "lipSyncDefault" not in updated:
        updated["lipSyncDefault"] = {"includeClose": False, "frames": ["open2", "open"]}

    _write_text_atomic(rig_dir / "slot_rig.json", json.dumps(updated, ensure_ascii=False, indent=4))
    return updated


def estimate_humanoid_face_rect(canvas_bgra: np.ndarray, base_box: dict[str, int]) -> dict[str, int]:
    """立ち絵上部の肌色連結成分から人間キャラの顔矩形を推定し、未検出時は安全割合へフォールバックする。"""
    ch, cw = canvas_bgra.shape[:2]
    bx, by, bw, bh = int(base_box["x"]), int(base_box["y"]), int(base_box["w"]), int(base_box["h"])
    y1 = max(0, by)
    y2 = min(ch, by + max(16, int(round(bh * 0.40))))
    x1 = max(0, bx + int(round(bw * 0.15)))
    x2 = min(cw, bx + int(round(bw * 0.85)))

    if x2 > x1 + 16 and y2 > y1 + 16:
        roi = canvas_bgra[y1:y2, x1:x2]
        alpha = roi[:, :, 3] > 200
        ycrcb = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2HSV)
        skin = (
            alpha
            & (ycrcb[:, :, 0] > 155)
            & (ycrcb[:, :, 1] >= 130)
            & (ycrcb[:, :, 1] <= 175)
            & (ycrcb[:, :, 2] >= 90)
            & (ycrcb[:, :, 2] <= 135)
            & (hsv[:, :, 1] < 95)
        )
        num, _labels, stats, _ = cv2.connectedComponentsWithStats(skin.astype(np.uint8), connectivity=8)
        if num > 1:
            best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
            sx, sy, sw, sh, area = (int(v) for v in stats[best])
            if area >= 1200 and 40 <= sw <= bw * 0.65 and 40 <= sh <= bh * 0.30:
                pad_x = max(12, int(round(sw * 0.14)))
                pad_top = max(8, int(round(sh * 0.08)))
                pad_bot = max(4, int(round(sh * 0.05)))
                clamped = _clamp_box_to_canvas(
                    {
                        "x": x1 + sx - pad_x,
                        "y": y1 + sy - pad_top,
                        "w": sw + pad_x * 2,
                        "h": sh + pad_top + pad_bot,
                    },
                    cw,
                    ch,
                )
                return {
                    "x": int(clamped["x"]),
                    "y": int(clamped["y"]),
                    "width": int(clamped["w"]),
                    "height": int(clamped["h"]),
                }

    fw = max(96, int(round(bw * 0.36)))
    fh = max(96, int(round(bh * 0.17)))
    fx = bx + max(0, (bw - fw) // 2)
    fy = by + int(round(bh * 0.11))
    clamped = _clamp_box_to_canvas({"x": fx, "y": fy, "w": fw, "h": fh}, cw, ch)
    return {
        "x": int(clamped["x"]),
        "y": int(clamped["y"]),
        "width": int(clamped["w"]),
        "height": int(clamped["h"]),
    }


def init_empty_slot_rig(
    rig_dir: Path,
    *,
    base_image_path: Path,
    name: str = "",
    face_rect: dict[str, int] | None = None,
) -> dict[str, Any]:
    """立ち絵 PNG から最小スロットリグ（待機ポーズ＋通常枠）を生成する。"""
    loaded = load_validated_rgba(base_image_path)
    trimmed_src, _ = _trim_bgra(loaded.bgra, pad=2)
    sh, sw = trimmed_src.shape[:2]

    max_w = CANVAS_W - 64
    max_h = CANVAS_H - 48
    scale = min(max_w / max(1, sw), max_h / max(1, sh))
    nw = max(4, min(CANVAS_W, int(round(sw * scale))))
    nh = max(4, min(CANVAS_H, int(round(sh * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    fitted = cv2.resize(trimmed_src, (nw, nh), interpolation=interp)

    canvas = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    dx = max(0, (CANVAS_W - nw) // 2)
    dy = max(0, CANVAS_H - 24 - nh)
    canvas[dy : dy + nh, dx : dx + nw] = fitted

    base_patch, base_box = _trim_bgra(canvas, pad=2)
    if face_rect is not None:
        normalized_in = {
            "x": int(face_rect["x"]),
            "y": int(face_rect["y"]),
            "w": int(face_rect.get("width", face_rect.get("w", 96))),
            "h": int(face_rect.get("height", face_rect.get("h", 96))),
        }
        clamped = _clamp_box_to_canvas(normalized_in, CANVAS_W, CANVAS_H)
        resolved_face = {
            "x": int(clamped["x"]),
            "y": int(clamped["y"]),
            "width": int(clamped["w"]),
            "height": int(clamped["h"]),
        }
    else:
        resolved_face = estimate_humanoid_face_rect(canvas, base_box)

    manifest: dict[str, Any] = {
        "schemaVersion": 1,
        "format": "tonarice_slot_rig_v1",
        "name": name.strip() or "Mascot Slot Rig",
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "faceRect": resolved_face,
        "groundAnchor": {
            "x": int(base_box["x"] + base_box["w"] // 2),
            "y": int(base_box["y"] + base_box["h"]),
        },
        "neckPivot": {
            "x": int(resolved_face["x"] + resolved_face["width"] // 2),
            "y": int(resolved_face["y"] + resolved_face["height"]),
        },
        "lipSyncDefault": {"includeClose": False, "frames": ["open2", "open"]},
        "emotions": {
            "normal": {
                "label": "通常",
                "eye_open": None,
                "eye_close": None,
                "mouth_close": None,
                "mouth_open2": None,
                "mouth_open": None,
            }
        },
        "actions": {
            "idle": {
                "label": "待機 (元ポーズ)",
                "baseRegion": "base",
                "mouthSet": "auto",
                "motion": {"swayAmp": 0.65, "hopAmp": 0.0, "freq": 1.0, "breathAmp": 1.0},
                "alignMetrics": {"ecc": 1.0, "inliers": 0},
            }
        },
        "regions": {},
    }

    cache_file = _parts_cache_path(rig_dir, "base")
    save_png_atomic(cache_file, base_patch)
    save_png_atomic(rig_dir / "orig_standing.png", canvas)
    return repack_slot_rig(rig_dir, manifest, {"base": (base_patch, base_box)})


def _resolve_patch_and_box(
    img_bgra: np.ndarray,
    *,
    region_name: str,
    manifest: dict[str, Any],
    canvas_pos: dict[str, int] | None,
) -> tuple[np.ndarray, dict[str, int]]:
    """アップロード画像からトリム済みパッチと論理キャンバス配置矩形を決定する。"""
    cw = int(manifest.get("canvas", {}).get("width", CANVAS_W))
    ch = int(manifest.get("canvas", {}).get("height", CANVAS_H))
    ih, iw = img_bgra.shape[:2]

    # 1. 論理キャンバスと同寸のフルキャンバス透過画像ならそのまま座標を採用
    if iw == cw and ih == ch:
        return _trim_bgra(img_bgra, pad=2)

    trimmed, _ = _trim_bgra(img_bgra, pad=2)
    tw, th = trimmed.shape[1], trimmed.shape[0]

    # 2. 明示座標指定がある場合はその位置・寸法へ合わせる
    if canvas_pos is not None:
        target = _clamp_box_to_canvas(canvas_pos, cw, ch)
        if tw != target["w"] or th != target["h"]:
            interp = cv2.INTER_AREA if (target["w"] < tw or target["h"] < th) else cv2.INTER_LANCZOS4
            trimmed = cv2.resize(trimmed, (target["w"], target["h"]), interpolation=interp)
        return trimmed, target

    # 3. 既存リージョンがある場合は既存中心位置へ合わせる
    existing = manifest.get("regions", {}).get(region_name, {}).get("canvasPos")
    if isinstance(existing, dict):
        cx = int(existing.get("x", cw // 2)) + int(existing.get("w", tw)) // 2
        cy = int(existing.get("y", ch // 2)) + int(existing.get("h", th)) // 2
        return trimmed, _clamp_box_to_canvas({"x": cx - tw // 2, "y": cy - th // 2, "w": tw, "h": th}, cw, ch)

    # 4. 新規リージョンは全身(base/actions)か顔パーツかで既定配置を決める
    if region_name == "base" or region_name.startswith("actions/"):
        dx = max(0, (cw - tw) // 2)
        dy = max(0, ch - 24 - th)
        return trimmed, _clamp_box_to_canvas({"x": dx, "y": dy, "w": tw, "h": th}, cw, ch)

    face = manifest.get("faceRect") or {"x": cw // 3, "y": ch // 6, "width": cw // 3, "height": ch // 4}
    face_w = int(face.get("width", face.get("w", cw // 3)))
    face_h = int(face.get("height", face.get("h", ch // 4)))
    fx = int(face.get("x", cw // 3)) + face_w // 2
    fy = int(face.get("y", ch // 6)) + face_h // 2
    return trimmed, _clamp_box_to_canvas({"x": fx - tw // 2, "y": fy - th // 2, "w": tw, "h": th}, cw, ch)


def _infer_emotion_from_mouth_region(region_name: str, manifest: dict[str, Any]) -> str | None:
    """リージョン名や感情テーブルから対象の感情 ID を特定する。"""
    for emo_id, emo_data in manifest.get("emotions", {}).items():
        if isinstance(emo_data, dict) and emo_data.get("mouth_open") == region_name:
            return str(emo_id)
    if "/" in region_name:
        head, tail = region_name.split("/", 1)
        if tail == "mouthOpen" and SLOT_ID_RE.match(head):
            return head
    return None


def update_slot_rig_part(
    rig_dir: Path,
    *,
    region_name: str,
    image_path: Path,
    canvas_pos: dict[str, int] | None = None,
    emotion_id: str | None = None,
    slot_kind: str | None = None,
    action_id: str | None = None,
    action_label: str | None = None,
    resynthesize_mouth: bool = False,
) -> dict[str, Any]:
    """単一スロットパーツを差し替え、必要に応じて口パク派生パーツを再合成してリパックする。"""
    clean_region = validate_region_name(region_name)
    if emotion_id is not None:
        emotion_id = validate_slot_id(emotion_id, "emotionId")
    if slot_kind is not None and slot_kind not in EMOTION_SLOT_KINDS:
        raise InvalidInputError(f"slotKind が不正です: {slot_kind!r}")
    if action_id is not None:
        action_id = validate_slot_id(action_id, "actionId")

    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    img_bgra = load_validated_rgba(image_path).bgra

    patch, box = _resolve_patch_and_box(
        img_bgra,
        region_name=clean_region,
        manifest=manifest,
        canvas_pos=canvas_pos,
    )
    raw_regions[clean_region] = (patch, box)
    save_png_atomic(_parts_cache_path(rig_dir, clean_region), patch)
    updated_regions = [clean_region]

    # 感情スロットとの紐づけ更新
    if emotion_id:
        emotions = manifest.setdefault("emotions", {})
        emo_entry = emotions.setdefault(
            emotion_id,
            {
                "label": emotion_id,
                "eye_open": None,
                "eye_close": None,
                "mouth_close": None,
                "mouth_open2": None,
                "mouth_open": None,
            },
        )
        if slot_kind:
            emo_entry[slot_kind] = clean_region

    # アクションベースとの紐づけ更新
    if action_id:
        actions = manifest.setdefault("actions", {})
        existing_act = actions.get(action_id) if isinstance(actions.get(action_id), dict) else {}
        actions[action_id] = {
            **existing_act,
            "label": (action_label or existing_act.get("label") or action_id).strip(),
            "baseRegion": clean_region,
            "mouthSet": str(existing_act.get("mouthSet", "auto")),
            "motion": existing_act.get(
                "motion",
                {"swayAmp": 1.15 if action_id != "idle" else 0.65, "hopAmp": 3.5 if action_id != "idle" else 0.0, "freq": 1.25, "breathAmp": 1.0},
            ),
            "alignMetrics": existing_act.get("alignMetrics", {"ecc": 1.0, "inliers": 0}),
        }

    # 大開口差分の差し替え時に口パク中間・閉口を自動再合成
    if resynthesize_mouth and (slot_kind == "mouth_open" or clean_region.endswith("/mouthOpen")):
        target_emo = emotion_id or _infer_emotion_from_mouth_region(clean_region, manifest)
        if target_emo:
            synthesized = _apply_mouth_synthesis(rig_dir, manifest, raw_regions, target_emo, patch, box, include_close=True)
            updated_regions.extend(synthesized)

    updated_manifest = repack_slot_rig(rig_dir, manifest, raw_regions)
    return {
        "success": True,
        "manifest": updated_manifest,
        "updatedRegions": updated_regions,
    }


def _apply_mouth_synthesis(
    rig_dir: Path,
    manifest: dict[str, Any],
    raw_regions: dict[str, tuple[np.ndarray, dict[str, int]]],
    emotion_id: str,
    mouth_open_bgra: np.ndarray,
    mouth_open_box: dict[str, int],
    *,
    include_close: bool,
) -> list[str]:
    """mouthOpen パッチから mouthOpen2 と（必要に応じ）専用 mouthClose を再生成して反映する。"""
    emotions = manifest.setdefault("emotions", {})
    emo_entry = emotions.get(emotion_id)
    if not isinstance(emo_entry, dict):
        raise InvalidInputError(f"感情スロットが見つかりません: {emotion_id}")

    updated: list[str] = []
    mo2_arr, mo2_box = synthesize_mouth_open2(mouth_open_bgra, mouth_open_box)
    r_open2 = f"{emotion_id}/mouthOpen2"
    raw_regions[r_open2] = (mo2_arr, mo2_box)
    save_png_atomic(_parts_cache_path(rig_dir, r_open2), mo2_arr)
    emo_entry["mouth_open2"] = r_open2
    updated.append(r_open2)

    current_mc = emo_entry.get("mouth_close")
    should_build_dedicated_close = include_close and (
        emotion_id not in ("normal", "joy")
        or (isinstance(current_mc, str) and current_mc != "common/mouthClose")
    )
    if should_build_dedicated_close:
        mc_arr, mc_box = synthesize_mouth_close(mouth_open_bgra, mouth_open_box)
        r_close = f"{emotion_id}/mouthClose"
        raw_regions[r_close] = (mc_arr, mc_box)
        save_png_atomic(_parts_cache_path(rig_dir, r_close), mc_arr)
        emo_entry["mouth_close"] = r_close
        updated.append(r_close)

    return updated


def resynthesize_emotion_mouths(
    rig_dir: Path,
    *,
    emotion_id: str,
    include_close: bool = True,
) -> dict[str, Any]:
    """指定感情の mouth_open から mouthOpen2 / mouthClose を再合成しリパックする。"""
    clean_emo = validate_slot_id(emotion_id, "emotionId")
    manifest = load_rig_manifest(rig_dir)
    emotions = manifest.get("emotions", {})
    emo_entry = emotions.get(clean_emo)
    if not isinstance(emo_entry, dict):
        raise InvalidInputError(f"感情スロットが存在しません: {clean_emo}")

    open_region = emo_entry.get("mouth_open")
    if not isinstance(open_region, str) or not open_region:
        raise InvalidInputError(f"感情 {clean_emo} に mouth_open が設定されていません。")

    raw_regions = _load_raw_regions(rig_dir, manifest)
    if open_region not in raw_regions:
        raise InvalidInputError(f"リージョン画像が見つかりません: {open_region}")

    mo_arr, mo_box = raw_regions[open_region]
    updated_regions = _apply_mouth_synthesis(
        rig_dir,
        manifest,
        raw_regions,
        clean_emo,
        mo_arr,
        mo_box,
        include_close=include_close,
    )
    updated_manifest = repack_slot_rig(rig_dir, manifest, raw_regions)
    return {
        "success": True,
        "manifest": updated_manifest,
        "updatedRegions": updated_regions,
    }
