"""SeeThrough の出力を、公開用マニフェストを作る前に保存する。"""

from __future__ import annotations

import base64
import hashlib
import json

import cv2

from .errors import InvalidInputError, StudioError
from .image_io import load_validated_rgba
from .layer_checkpoints import ASSETS, LayerAttempt, latest_attempt, open_checkpoints
from .noface_providers import generate_noface_local_array


def checkpoint_seethrough(rig_dir, source, face, neck_split_y, *, create_separator, **settings):
    """単一の ComfyUI 工程が返した画像を保持し、保存処理をやり直せるようにする。"""
    identity = hashlib.sha256(source.tobytes() + json.dumps(
        [list(source.shape), face, neck_split_y, {k: v for k, v in settings.items() if k != "env_file"}],
        sort_keys=True,
    ).encode("utf-8")).hexdigest()
    ok, source_png = cv2.imencode(".png", source)
    if not ok:
        raise InvalidInputError("SeeThrough の入力画像を保存できません。")
    session, _ = open_checkpoints(
        rig_dir, identity, "SeeThrough", source_png=source_png.tobytes(), face=face, family="seethrough",
    )
    previous = latest_attempt(session, "seethrough")
    if previous and previous[1].get("status") == "passed":
        folder, record = previous
        try:
            rows = record["layers"]
            if rows and all(ASSETS.fullmatch(row["file"]) for row in rows):
                layers = [(row["z"], row["name"], row["role"], load_validated_rgba(folder / row["file"]).bgra) for row in rows]
                return record["model"], layers, session.name
        except (KeyError, TypeError, OSError, StudioError):
            # キャッシュが無効な場合は、その工程を再実行する。
            pass
    attempt = LayerAttempt(session, "seethrough")
    try:
        separator = create_separator(provider="comfyui-seethrough", **settings)
        separated = separator.separate(source, generate_noface_local_array(source, face), face, neck_split_y)
        layers = list(separated.all_layers or [])
        if not layers:
            raise InvalidInputError("SeeThrough に保存可能なレイヤーがありません。")
        rows = []
        for z, name, role, image in layers:
            ok, raw = cv2.imencode(".png", image)
            if not ok:
                raise InvalidInputError("SeeThrough の出力を PNG に保存できません。")
            before = len(attempt.record["images"])
            attempt.store_images([(name, base64.b64encode(raw).decode("ascii"))])
            if len(attempt.record["images"]) != before + 1:
                raise InvalidInputError("SeeThrough の PNG は保存上限を超えています。")
            rows.append({"z": z, "name": name, "role": role, "file": attempt.record["images"][-1]["file"]})
    except (StudioError, OSError):
        attempt.finish("failed", "ComfyUI 応答の取得または画像の保存に失敗しました。")
        raise
    attempt.finish("passed", model=separated.model, layers=rows)
    return separated.model, layers, session.name
