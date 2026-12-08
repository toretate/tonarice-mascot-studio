"""動的モーションの高速背景除去を外部サービスなしで検証する。"""

import cv2
import numpy as np
import pytest

from mascot_studio import action_background, motion_action
from mascot_studio.comfyui_client import ComfyUiClient, build_birefnet_rmbg_batch_workflow
from mascot_studio.errors import CloudApiError


def _rgba_png(value: int) -> bytes:
    bgra = np.full((12, 10, 4), value, np.uint8)
    bgra[:, :, 3] = 255
    bgra[0, :, 3] = 0
    return cv2.imencode(".png", bgra)[1].tobytes()


def test_build_birefnet_rmbg_batch_workflow_入力順に結合し単体では結合しない():
    one, output = build_birefnet_rmbg_batch_workflow(["a.png"])
    assert [node["class_type"] for node in one.values()] == ["LoadImage", "BiRefNetRMBG", "SaveImage"]
    assert one[output]["inputs"]["images"] == ["2", 0]
    many, _ = build_birefnet_rmbg_batch_workflow(["a.png", "b.png", "c.png"])
    assert many["4"]["inputs"] == {"image1": ["1", 0], "image2": ["2", 0]}
    assert many["5"]["inputs"] == {"image1": ["4", 0], "image2": ["3", 0]}


@pytest.mark.parametrize("batch_available,expected_chunks", [(True, [2, 2, 1]), (False, [1] * 5)])
def test_run_rmbg_batch_workflow_チャンク順とコマ順を維持する(batch_available, expected_chunks):
    uploaded = []
    chunks = []
    histories = {}
    progress = []

    def upload(_url, _headers, _fields, files, _timeout):
        png = files[0][3]
        uploaded.append(png)
        return 200, {"name": f"{len(uploaded)}.png"}

    def submit(_url, _headers, payload, _timeout):
        graph = payload["prompt"]
        images = [node["inputs"]["image"] for node in graph.values() if node["class_type"] == "LoadImage"]
        output = next(key for key, node in graph.items() if node["class_type"] == "SaveImage")
        chunks.append(len(images))
        job = str(len(chunks))
        histories[job] = {"outputs": {output: {"images": [{"filename": image} for image in images]}}}
        return 200, {"prompt_id": job}

    def get(url, _headers, _timeout):
        if url.endswith("/object_info/ImageBatch"):
            return 200, {"ImageBatch": {}} if batch_available else {}
        job = url.rsplit("/", 1)[-1]
        return 200, {job: histories[job]}

    def download(url, _headers, _timeout):
        from urllib.parse import parse_qs, urlsplit
        filename = parse_qs(urlsplit(url).query)["filename"][0]
        return 200, uploaded[int(filename.split(".")[0]) - 1]

    client = ComfyUiClient(multipart_transport=upload, json_transport=submit, get_json_transport=get, get_bytes_transport=download)
    inputs = [_rgba_png(value) for value in range(1, 6)]
    assert client.run_rmbg_batch_workflow(inputs, chunk_size=2, progress_cb=lambda i, n: progress.append((i, n))) == inputs
    assert chunks == expected_chunks
    assert progress == [(i, 5) for i in range(1, 6)]


def test_load_batch_background_remover_自動でGPUを選び不通または実行失敗時にONNXへ退避する(monkeypatch):
    monkeypatch.delenv("MASCOT_STUDIO_BG_BACKEND", raising=False)
    frame = np.full((12, 10, 3), 121, np.uint8)
    calls = []

    def local(bgr):
        calls.append("onnx")
        return action_background._with_alpha(bgr, np.full(bgr.shape[:2], 255, np.uint8))

    class Client:
        def __init__(self, available=True, fail=False):
            self.available = available
            self.fail = fail

        def has_birefnet_rmbg_model(self):
            return self.available

        def run_rmbg_batch_workflow(self, pngs, **_kwargs):
            calls.append("comfyui")
            if self.fail:
                raise CloudApiError("comfyui", "実行失敗")
            return [_rgba_png(1)] * len(pngs)

    monkeypatch.setattr(action_background, "_resolve_onnx_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(action_background, "_load_local_remover", lambda _model, _requested: local)
    gpu, signature = action_background.load_batch_background_remover(comfy_client=Client())
    assert signature == "comfyui:BiRefNet_toonout"
    result = gpu([frame])[0]
    assert np.all(result[0] == 0)
    np.testing.assert_array_equal(result[1:, :, :3], frame[1:])

    fallback, signature = action_background.load_batch_background_remover(comfy_client=Client(False))
    assert "onnx" in signature
    fallback([frame])
    fallback, _ = action_background.load_batch_background_remover(comfy_client=Client(fail=True))
    fallback([frame])
    assert "onnx" in fallback.signature
    assert calls == ["comfyui", "onnx", "comfyui", "onnx"]
    with pytest.raises(CloudApiError):
        action_background.load_batch_background_remover(backend="comfyui", comfy_client=Client(False))


def test_onnx設定_利用可能なGPUを優先し環境変数で上書きできる(monkeypatch):
    import onnxruntime as ort
    monkeypatch.delenv("MASCOT_STUDIO_ONNX_PROVIDERS", raising=False)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"])
    assert action_background._resolve_onnx_providers() == ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setenv("MASCOT_STUDIO_ONNX_PROVIDERS", "CPUExecutionProvider")
    monkeypatch.setenv("MASCOT_STUDIO_ONNX_THREADS", "6")
    monkeypatch.setenv("MASCOT_STUDIO_ONNX_LOW_MEM", "1")
    assert action_background._resolve_onnx_providers() == ["CPUExecutionProvider"]
    options = action_background._session_options()
    assert options.intra_op_num_threads == 6
    assert not options.enable_cpu_mem_arena and not options.enable_mem_pattern


def test_extract_selected_frames_from_video_OpenCVで開けない動画はffmpegへ戻す(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.touch()
    frames = [np.full((8, 8, 3), color, np.uint8) for color in (10, 20)]

    class ClosedCapture:
        def get(self, _key):
            return 0

        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: ClosedCapture())
    monkeypatch.setattr(motion_action, "extract_frames_from_video", lambda _path, **_kwargs: frames)
    selected, _ = motion_action.extract_selected_frames_from_video(video, lambda _features: {"indices": [1, 0, 1]})
    assert [int(frame[0, 0, 0]) for frame in selected] == [20, 10, 20]


def test_load_session_CPUの最適化済みグラフを次回読み込む(tmp_path, monkeypatch):
    import onnxruntime as ort

    model = tmp_path / "source.onnx"
    model.write_bytes(b"test")
    opened = []

    def open_session(filename, *, sess_options, providers):
        source = type(model)(filename)
        opened.append(source.suffix)
        assert providers == ["CPUExecutionProvider"]
        if source.suffix == ".onnx":
            type(model)(sess_options.optimized_model_filepath).write_bytes(b"optimized")
        return object()

    monkeypatch.setenv("MASCOT_STUDIO_ONNX_PROVIDERS", "CPUExecutionProvider")
    monkeypatch.delenv("MASCOT_STUDIO_ONNX_OPT_CACHE", raising=False)
    monkeypatch.setattr(ort, "InferenceSession", open_session)
    try:
        action_background._load_session(model)
        action_background._load_session.cache_clear()
        action_background._load_session(model)
    finally:
        action_background._load_session.cache_clear()
    assert opened == [".onnx", ".ort"]


def test_apply_toonout_isnetは専用正規化とモデル入出力名を使用する():
    from types import SimpleNamespace

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="arbitrary_input")]

        def run(self, outputs, inputs):
            assert outputs is None
            tensor = inputs["arbitrary_input"]
            assert tensor.shape == (1, 3, 1024, 1024)
            np.testing.assert_allclose(tensor, 0.5)
            return [np.ones((1, 1, 1024, 1024), np.float32)]

    frame = np.full((12, 10, 3), 255, np.uint8)
    output = action_background._apply_toonout(frame, session=Session(), bg_model="isnet-anime")
    assert output.shape == (12, 10, 4)
    assert np.all(output == 255)


@pytest.mark.parametrize("failure", [None, "init", "run"])
def test_load_batch_background_remover_CUDAを優先して初期化や推論に失敗したときだけComfyUIへ進む(monkeypatch, failure):
    from mascot_studio.errors import StudioError

    monkeypatch.delenv("MASCOT_STUDIO_BG_BACKEND", raising=False)
    monkeypatch.setattr(action_background, "_resolve_onnx_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    calls = []

    def load(_model, requested):
        assert requested == ("CUDAExecutionProvider",)
        calls.append("cuda-init")
        if failure == "init":
            raise StudioError("TOONOUT_LOAD_ERROR", "CUDA failure")

        def run(frame):
            calls.append("cuda-run")
            if failure == "run":
                raise StudioError("TOONOUT_INFERENCE_ERROR", "CUDA failure")
            return action_background._with_alpha(frame, np.full(frame.shape[:2], 255, np.uint8))

        return run

    class Client:
        def has_birefnet_rmbg_model(self):
            calls.append("comfyui-check")
            return True

        def run_rmbg_batch_workflow(self, pngs, **_kwargs):
            calls.append("comfyui-run")
            return [_rgba_png(1)] * len(pngs)

    monkeypatch.setattr(action_background, "_load_local_remover", load)
    remove, signature = action_background.load_batch_background_remover(comfy_client=Client())
    assert "onnx-cuda" in signature
    assert calls == []
    remove([np.full((12, 10, 3), 121, np.uint8)])
    if failure is None:
        assert calls == ["cuda-init", "cuda-run"]
        assert remove.signature == signature
    else:
        expected = ["cuda-init"] if failure == "init" else ["cuda-init", "cuda-run"]
        assert calls == expected + ["comfyui-check", "comfyui-run"]
        assert remove.signature == "comfyui:BiRefNet_toonout"


def test_load_session_CUDA指定時はCPUだけのセッションを拒否する(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import onnxruntime as ort
    from mascot_studio.errors import StudioError

    monkeypatch.setattr(ort, "preload_dlls", lambda **_kwargs: None, raising=False)
    monkeypatch.setattr(ort, "InferenceSession", lambda *_args, **_kwargs: SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
    ))
    with pytest.raises(StudioError, match="CUDA"):
        action_background._load_session(tmp_path / "source.onnx", ("CUDAExecutionProvider",))


def _make_mask_reuse_frames():
    first = np.full((72, 72, 3), 255, np.uint8)
    first[12:60, 15:57] = (80, 100, 130)
    interior = first.copy()
    interior[30:34, 31:37] = (85, 95, 145)
    moved_edge = first.copy()
    moved_edge[32:36, 57:59] = (80, 100, 130)
    return first, interior, moved_edge


def _record_mask_inference(calls):
    def infer(frames, progress_cb):
        calls.append(frames)
        output = []
        for i, frame in enumerate(frames, start=1):
            alpha = (np.any(frame != 255, axis=2) * 255).astype(np.uint8)
            output.append(action_background._with_alpha(frame, alpha))
            progress_cb(i, len(frames))
        return output

    return infer


def test_remove_motion_backgrounds_with_reuse_前景内部だけの変化は再利用し輪郭が動けば再推論する():
    from mascot_studio.motion_mask_reuse import remove_motion_backgrounds_with_reuse

    first, interior, moved_edge = _make_mask_reuse_frames()
    after_limit = first.copy()
    after_limit[34, 38] = (90, 105, 130)
    calls = []
    output, reused = remove_motion_backgrounds_with_reuse(
        [first, interior, moved_edge, after_limit],
        batch_remover=_record_mask_inference(calls), progress_cb=lambda *_: None, positions=list(range(4)),
    )

    assert [len(batch) for batch in calls] == [2, 1]
    np.testing.assert_array_equal(calls[0][0], first)
    np.testing.assert_array_equal(calls[0][1], after_limit)
    np.testing.assert_array_equal(calls[1][0], moved_edge)
    assert reused == {1}
    np.testing.assert_array_equal(output[1][:, :, 3], output[0][:, :, 3])
    np.testing.assert_array_equal(output[1][30:34, 31:37, :3], interior[30:34, 31:37])
    assert np.all(output[2][32:36, 57:59, 3] == 255)


def test_remove_video_backgrounds_近似マスクはディスクに保存しない(tmp_path):
    from mascot_studio.motion_background_cache import remove_video_backgrounds

    first, interior, _ = _make_mask_reuse_frames()
    calls = []
    reused = []
    kwargs = dict(
        batch_remover=_record_mask_inference(calls), model_signature="test",
        progress_cb=lambda *_: None, on_cache_hit=lambda: None,
        reuse_similar_masks=True, on_mask_reuse=reused.append,
    )
    path = tmp_path / "backgrounds.npz"
    remove_video_backgrounds([first, interior], path, **kwargs)
    assert reused == [1]
    assert len(list(path.with_suffix("").glob("*.png"))) == 1
    remove_video_backgrounds([interior], path, **kwargs)
    assert [len(batch) for batch in calls] == [1, 1]
    assert len(list(path.with_suffix("").glob("*.png"))) == 2

    remove_video_backgrounds([first, interior], None, **kwargs)
    assert reused == [1, 1]
    assert [len(batch) for batch in calls] == [1, 1, 1]
