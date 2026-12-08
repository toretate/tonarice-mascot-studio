"""ToonOut を使う全身アクションの背景除去。"""

from __future__ import annotations

import hashlib
import os
import uuid
import sys
from collections.abc import Callable
from contextlib import suppress
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from .comfyui_client import ComfyUiClient
from .errors import CloudApiError, InvalidInputError, ModelMissingError, StudioError
from .motion_video_provider import resolve_comfyui_base_url

if TYPE_CHECKING:
    import onnxruntime as ort


_MODEL_NAME = "birefnet-toonout-fp16.onnx"
_SIZE = (1024, 1024)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


_COMFY_MODEL = "BiRefNet_toonout"
Progress = Callable[[int, int], None]
_CUDA = "CUDAExecutionProvider"
_CPU = "CPUExecutionProvider"


def _resolve_onnx_providers() -> list[str]:
    import onnxruntime as ort

    configured = os.environ.get("MASCOT_STUDIO_ONNX_PROVIDERS", "")
    if configured.strip():
        return [name.strip() for name in configured.split(",") if name.strip()]
    available = set(ort.get_available_providers())
    return [name for name in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if name in available]


def _resolve_onnx_threads() -> int:
    try:
        threads = int(os.environ.get("MASCOT_STUDIO_ONNX_THREADS", "0"))
    except ValueError:
        threads = 0
    return threads if threads > 0 else min(8, max(4, (os.cpu_count() or 4) // 2))


def _session_options():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = _resolve_onnx_threads()
    options.log_severity_level = 3
    low_mem = os.environ.get("MASCOT_STUDIO_ONNX_LOW_MEM", "").strip() == "1"
    options.enable_cpu_mem_arena = not low_mem
    options.enable_mem_pattern = not low_mem
    return options


@lru_cache(maxsize=2)
def _load_session(model_path: Path, requested: tuple[str, ...] = ()) -> ort.InferenceSession:
    import onnxruntime as ort

    providers = list(requested) if requested else _resolve_onnx_providers()
    options = _session_options()
    try:
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            # Python 環境内の NVIDIA ランタイムをシステム設定より先に探す。
            ort.preload_dlls(directory="")
        if providers == ["CPUExecutionProvider"] and os.environ.get("MASCOT_STUDIO_ONNX_OPT_CACHE") != "0":
            stat = model_path.stat()
            tag = hashlib.sha256(repr((stat.st_size, stat.st_mtime_ns, ort.__version__)).encode()).hexdigest()[:16]
            cached = model_path.with_name(f"{model_path.stem}.{tag}.ort")
            temporary = cached.with_name(f".{cached.stem}.{uuid.uuid4().hex}.ort")
            try:
                if cached.is_file():
                    return ort.InferenceSession(str(cached), sess_options=options, providers=providers)
                options.optimized_model_filepath = str(temporary)
                session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
                with suppress(OSError):
                    os.replace(temporary, cached)
                return session
            except Exception:
                # 書き込めない保存先や破損キャッシュでは元の ONNX を開く。
                options = _session_options()
            finally:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

        if "DmlExecutionProvider" in providers:
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        if requested == (_CUDA,):
            # CUDA 初期化失敗を CPU だけのセッションで隠さない。
            if _CUDA not in session.get_providers():
                raise RuntimeError("CUDA プロバイダーを初期化できませんでした。")
            session.disable_fallback()
        return session
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:180] if str(exc).strip() else type(exc).__name__
        print(f"[toonout] モデル読込失敗: {detail}", file=sys.stderr, flush=True)
        raise StudioError("TOONOUT_LOAD_ERROR", f"背景除去モデルの読み込みに失敗しました: {detail}") from exc


def resolve_background_model_path(bg_model: str = "toonout") -> Path:
    """モデル種別に応じたローカル ONNX のパスを返す。"""
    if bg_model == "toonout":
        variable, filename = "MASCOT_STUDIO_TOONOUT_MODEL", _MODEL_NAME
    elif bg_model == "isnet-anime":
        variable, filename = "MASCOT_STUDIO_ISNET_ANIME_MODEL", "isnet-anime.onnx"
    else:
        raise InvalidInputError("未対応の背景除去モデルです。")
    configured = os.environ.get(variable)
    return Path(configured).expanduser() if configured else Path.home() / ".u2net" / filename


def resolve_toonout_model_path() -> Path:
    return resolve_background_model_path()


def get_background_cache_signature(bg_model: str = "toonout", bg_backend: str = "auto") -> str:
    if bg_backend == "comfyui":
        return f"comfyui:{_COMFY_MODEL}"
    path = resolve_background_model_path(bg_model).resolve()
    try:
        stat = path.stat()
    except OSError:
        return f"{bg_backend}:{bg_model}:missing"
    return repr(("onnx-cuda" if bg_backend == "onnx-cuda" else "onnx", bg_model, str(path), stat.st_size, stat.st_mtime_ns))


def _load_local_remover(bg_model: str, requested: tuple[str, ...] = ()):
    path = resolve_background_model_path(bg_model)
    if not path.is_file():
        raise ModelMissingError(f"{bg_model} ONNX", str(path))
    return partial(_apply_toonout, session=_load_session(path.resolve(), requested), bg_model=bg_model)


def load_toonout_remover() -> Callable[[np.ndarray], np.ndarray]:
    return _load_local_remover("toonout")


def _with_alpha(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    bgra = np.dstack((bgr, alpha))
    bgra[alpha == 0] = 0
    return bgra


def _apply_toonout(bgr: np.ndarray, *, session: ort.InferenceSession, bg_model: str = "toonout") -> np.ndarray:
    """元の BGR 色を保持し、推論したマスクをアルファとして追加する。"""
    rgb = Image.fromarray(bgr[:, :, ::-1])
    pixels = np.asarray(rgb.resize(_SIZE, Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    anime = bg_model == "isnet-anime"
    normalized = pixels - 0.5 if anime else (pixels - _MEAN) / _STD
    tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    try:
        mask = session.run(None, {session.get_inputs()[0].name: tensor})[0] if anime else session.run(["mask"], {"image": tensor})[0]
    except Exception as exc:
        detail = str(exc).strip().splitlines()[0][:180] if str(exc).strip() else type(exc).__name__
        print(f"[toonout] 推論失敗: {detail}", file=sys.stderr, flush=True)
        raise StudioError("TOONOUT_INFERENCE_ERROR", f"背景除去に失敗しました: {detail}") from exc
    if mask.shape != (1, 1, *_SIZE) or not np.isfinite(mask).all():
        raise StudioError("TOONOUT_INFERENCE_ERROR", "背景除去の透過マスクが不正です。")
    mask_image = Image.fromarray((np.clip(mask[0, 0], 0.0, 1.0) * 255).astype(np.uint8))
    alpha = np.asarray(mask_image.resize(rgb.size, Image.Resampling.BICUBIC))
    if not np.any(alpha > 20):
        raise StudioError("TOONOUT_INFERENCE_ERROR", "背景除去モデルが前景を検出できませんでした。")
    return _with_alpha(bgr, alpha)


class _BatchBackgroundRemover:
    def __init__(self, model: str, backend: str, resolve_comfy: Callable[[], ComfyUiClient], chunk_size: int):
        self.model = model
        self.backend = backend
        self.resolve_comfy = resolve_comfy
        self.chunk_size = chunk_size
        self.client = None
        self.route = "onnx"
        if backend == "auto" and _CUDA in _resolve_onnx_providers():
            self.route = "onnx-cuda"
        elif backend in ("auto", "comfyui"):
            self._choose_comfy()
        self.signature = get_background_cache_signature(model, self.route)

    def _choose_comfy(self) -> None:
        if self.model == "toonout":
            candidate = self.resolve_comfy()
            if candidate.has_birefnet_rmbg_model():
                self.client = candidate
                self.route = "comfyui"
                return
        if self.backend == "comfyui":
            raise CloudApiError("comfyui", "ComfyUI で BiRefNet_toonout を利用できません。")
        self.route = "onnx-cpu"
        if self.model == "toonout":
            print("[bg] ComfyUI の背景除去を利用できないため ONNX CPU を使用します", file=sys.stderr, flush=True)

    def _gpu(self, frames: list[np.ndarray], progress_cb: Progress | None) -> list[np.ndarray]:
        assert self.client is not None
        pngs = []
        for frame in frames:
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise CloudApiError("comfyui", "背景除去用 PNG の作成に失敗しました。")
            pngs.append(png.tobytes())
        output = self.client.run_rmbg_batch_workflow(pngs, chunk_size=self.chunk_size, progress_cb=progress_cb)
        if len(output) != len(frames):
            raise CloudApiError("comfyui", "背景除去の出力枚数が入力と一致しません。")
        results = []
        for frame, data in zip(frames, output):
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None or decoded.shape != (*frame.shape[:2], 4) or decoded.dtype != np.uint8:
                raise CloudApiError("comfyui", "背景除去の透過画像が不正です。")
            alpha = decoded[:, :, 3]
            if not np.any(alpha > 20):
                raise CloudApiError("comfyui", "背景除去で前景を検出できませんでした。")
            results.append(_with_alpha(frame, alpha))
        return results

    def _local(self, frames: list[np.ndarray], progress_cb: Progress | None) -> list[np.ndarray]:
        if self.route == "onnx-cuda":
            remove = _load_local_remover(self.model, (_CUDA,))
        elif self.route == "onnx-cpu":
            remove = _load_local_remover(self.model, (_CPU,))
        else:
            remove = load_toonout_remover() if self.model == "toonout" else _load_local_remover(self.model)
        results = []
        for index, frame in enumerate(frames, 1):
            results.append(remove(frame))
            if progress_cb is not None:
                progress_cb(index, len(frames))
        return results

    def __call__(self, frames: list[np.ndarray], progress_cb: Progress | None = None) -> list[np.ndarray]:
        if not frames:
            return []
        if self.route == "onnx-cuda":
            try:
                return self._local(frames, progress_cb)
            except StudioError:
                _load_session.cache_clear()
                print("[bg] ONNX CUDA の背景除去を利用できないため代替経路に切り替えます", file=sys.stderr, flush=True)
                self._choose_comfy()
                self.signature = get_background_cache_signature(self.model, self.route)
        if self.route == "comfyui":
            try:
                return self._gpu(frames, progress_cb)
            except (CloudApiError, cv2.error):
                if self.backend == "comfyui":
                    raise
                print("[bg] ComfyUI の背景除去に失敗したため ONNX CPU を使用します", file=sys.stderr, flush=True)
                self.client = None
                self.route = "onnx-cpu"
                self.signature = get_background_cache_signature(self.model, self.route)

        return self._local(frames, progress_cb)


def load_batch_background_remover(
    *,
    backend: str = "auto",
    bg_model: str = "toonout",
    comfy_url: str | None = None,
    env_file: str | Path | None = None,
    comfy_client: ComfyUiClient | None = None,
    chunk_size: int = 4,
) -> tuple[_BatchBackgroundRemover, str]:
    """背景除去バックエンドを解決し、モデルは最初の推論まで読み込まない。"""
    backend = (os.environ.get("MASCOT_STUDIO_BG_BACKEND", "").strip() or "auto") if backend == "auto" else backend
    if backend not in ("auto", "comfyui", "onnx") or bg_model not in ("toonout", "isnet-anime"):
        raise InvalidInputError("背景除去のバックエンドまたはモデルが不正です。")
    if backend == "comfyui" and bg_model != "toonout":
        raise InvalidInputError("ComfyUI 背景除去では ToonOut を指定してください。")

    def resolve_comfy() -> ComfyUiClient:
        return comfy_client or ComfyUiClient(resolve_comfyui_base_url(comfy_url, env_file))

    remover = _BatchBackgroundRemover(bg_model, backend, resolve_comfy, chunk_size)
    return remover, remover.signature
