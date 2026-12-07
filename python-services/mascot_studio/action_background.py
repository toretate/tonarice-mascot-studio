"""ToonOut を使う全身アクションの背景除去。"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .errors import ModelMissingError, StudioError

if TYPE_CHECKING:
    import onnxruntime as ort


_MODEL_NAME = "birefnet-toonout-fp16.onnx"
_SIZE = (1024, 1024)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@lru_cache(maxsize=1)
def _load_session(model_path: Path) -> ort.InferenceSession:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.log_severity_level = 3
    # 動画生成直後など空き RAM が少ない環境での OOM を防ぐため、CPU メモリアリーナ事前確保を無効化する
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    try:
        return ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:180] if str(exc).strip() else type(exc).__name__
        print(f"[toonout] モデル読込失敗: {detail}", file=sys.stderr, flush=True)
        raise StudioError("TOONOUT_LOAD_ERROR", f"ToonOut モデルの読み込みに失敗しました: {detail}") from exc


def load_toonout_remover() -> Callable[[np.ndarray], np.ndarray]:
    """生画像を受け取る背景除去器を準備し、同一プロセスではセッションを再利用する。"""
    configured_path = os.environ.get("MASCOT_STUDIO_TOONOUT_MODEL")
    model_path = Path(configured_path).expanduser() if configured_path else Path.home() / ".u2net" / _MODEL_NAME
    if not model_path.is_file():
        raise ModelMissingError("ToonOut ONNX", str(model_path))
    return partial(_apply_toonout, session=_load_session(model_path.resolve()))


def _apply_toonout(bgr: np.ndarray, *, session: ort.InferenceSession) -> np.ndarray:
    """元の BGR 色を保持し、推論したマスクをアルファとして追加する。"""
    rgb = Image.fromarray(bgr[:, :, ::-1])
    resized = rgb.resize(_SIZE, Image.Resampling.BICUBIC)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.ascontiguousarray(((pixels - _MEAN) / _STD).transpose(2, 0, 1)[None])
    try:
        mask = session.run(["mask"], {"image": tensor})[0]
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:180] if str(exc).strip() else type(exc).__name__
        print(f"[toonout] 推論失敗: {detail}", file=sys.stderr, flush=True)
        raise StudioError("TOONOUT_INFERENCE_ERROR", f"ToonOut の背景除去に失敗しました: {detail}") from exc
    if mask.shape != (1, 1, *_SIZE) or not np.isfinite(mask).all():
        raise StudioError("TOONOUT_INFERENCE_ERROR", "ToonOut の透過マスクが不正です。")
    mask_image = Image.fromarray((np.clip(mask[0, 0], 0.0, 1.0) * 255).astype(np.uint8))
    alpha = np.asarray(mask_image.resize(rgb.size, Image.Resampling.BICUBIC))
    if not np.any(alpha > 20):
        raise StudioError("TOONOUT_INFERENCE_ERROR", "ToonOut が前景を検出できませんでした。")
    bgra = np.dstack((bgr, alpha))
    # 後段の補間ワープで白背景 RGB が滲まないよう完全透過画素をゼロクリアする
    bgra[alpha == 0] = 0
    return bgra
