"""保存した入力と応答だけを読み、レイヤーの検品をやり直す。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .errors import InvalidInputError, StudioError
from .image_io import load_validated_rgba
from .layer_checkpoints import ASSETS, TOKEN, _write_record, latest_attempt, read_images, read_record
from .slot_gemini_layers import PASSES, PHASE_NAMES, _validate_pass_images, _validate_positions


def _recheck_gemini(folder, source, face):
    size = (source.shape[1], source.shape[0])
    checks = {}
    layers = {}
    for name, phase in zip(PHASE_NAMES, PASSES, strict=True):
        attempt = latest_attempt(folder, name)
        if not attempt:
            checks[name] = {"passed": False, "message": "保存済みの試行がありません。"}
            continue
        try:
            phase_layers = _validate_pass_images(phase, read_images(*attempt), size)
            _validate_positions(phase_layers, source, face, require_coverage=False)
            layers.update(phase_layers)
            checks[name] = {"passed": True}
        except (StudioError, OSError, ValueError) as exc:
            checks[name] = {"passed": False, "message": str(exc)}
    if not all(check["passed"] for check in checks.values()):
        return checks, None
    try:
        coverage = _validate_positions(layers, source, face)
        checks["composite"] = {"passed": True}
        return checks, coverage
    except StudioError as exc:
        checks["composite"] = {"passed": False, "message": str(exc)}
        return checks, None


def _recheck_seethrough(folder, source):
    attempt = latest_attempt(folder, "seethrough")
    if not attempt:
        return {"seethrough": {"passed": False, "message": "保存済みの試行がありません。"}}, None
    path, record = attempt
    source_mask = source[:, :, 3] >= 128
    covered = np.zeros(source_mask.shape, dtype=bool)
    try:
        rows = record.get("layers") or record.get("images") or []
        if not rows or not source_mask.any():
            raise InvalidInputError("検品に必要な保存画像がありません。")
        for row in rows:
            if not ASSETS.fullmatch(row.get("file", "")):
                raise InvalidInputError("保存画像名が不正です。")
            image = load_validated_rgba(path / row["file"]).bgra
            if image.shape != source.shape or not np.any(image[:, :, 3] > 8):
                raise InvalidInputError("保存画像が空、または入力と寸法が異なります。")
            covered |= image[:, :, 3] >= 128
    except (OSError, StudioError) as exc:
        return {"seethrough": {"passed": False, "message": str(exc)}}, None
    coverage = float((source_mask & covered).sum() / source_mask.sum())
    return {"seethrough": {"passed": True}}, coverage


def recheck_layer_attempt(rig_dir: Path, attempt_id: str) -> dict:
    if not TOKEN.fullmatch(attempt_id):
        raise InvalidInputError("保存履歴 ID が無効です。")
    root = (rig_dir / "layer_attempts").resolve()
    folder = (root / attempt_id).resolve()
    if folder.parent != root:
        raise InvalidInputError("保存履歴パスが不正です。")
    metadata = read_record(folder / "session.json")
    source_path = folder / "source.png"
    if not metadata.get("face") or not source_path.is_file() or source_path.resolve().parent != folder:
        raise InvalidInputError("この履歴には再検品に必要な入力画像がありません。")
    source = load_validated_rgba(source_path).bgra
    if metadata.get("family") == "seethrough":
        checks, coverage = _recheck_seethrough(folder, source)
    else:
        checks, coverage = _recheck_gemini(folder, source, metadata["face"])
    report = {"checks": checks, "sourceSilhouetteCoverage": coverage}
    _write_record(folder / "review.json", report)
    return {"success": True, "review": report}
