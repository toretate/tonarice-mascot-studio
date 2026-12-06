"""本家 hysts/anime-face-detector (YOLOv3 + HRNetV2) を ONNX 化する開発用スクリプト。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from anime_face_detector.detector import get_checkpoint_path
from anime_face_detector._face import load_face_detector
from anime_face_detector._landmark import load_landmark_model
from torch import nn


class _YoloV3OnnxWrapper(nn.Module):
    """YOLOv3 顔検出のバックボーン〜予測ヘッドまでを単一 forward にまとめるラッパー。"""

    def __init__(self, detector: nn.Module) -> None:
        super().__init__()
        self.backbone = detector.backbone
        self.neck = detector.neck
        self.bbox_head = detector.bbox_head

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.neck(self.backbone(image))
        pred_maps = self.bbox_head(feats)[0]
        return pred_maps[0], pred_maps[1], pred_maps[2]


class _HrnetV2OnnxWrapper(nn.Module):
    """HRNetV2 ランドマークモデルの推論 forward ラッパー。"""

    def __init__(self, landmark_model: nn.Module) -> None:
        super().__init__()
        self.backbone = landmark_model.backbone
        self.keypoint_head = landmark_model.keypoint_head

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.keypoint_head(self.backbone(image))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _export_yolov3(output_path: Path, opset_version: int) -> None:
    ckpt = get_checkpoint_path("yolov3")
    detector = load_face_detector("yolov3", str(ckpt), device="cpu")
    wrapper = _YoloV3OnnxWrapper(detector).eval()

    dummy = torch.zeros(1, 3, 608, 608, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["pred_p32", "pred_p16", "pred_p8"],
        dynamic_axes={
            "image": {2: "height", 3: "width"},
            "pred_p32": {2: "h32", 3: "w32"},
            "pred_p16": {2: "h16", 3: "w16"},
            "pred_p8": {2: "h8", 3: "w8"},
        },
        dynamo=False,
    )

    # PyTorch 出力と ONNX Runtime 出力の一致を動的サイズ含めて検証
    rng = np.random.default_rng(42)
    test_in = rng.random((1, 3, 448, 608), dtype=np.float32)
    with torch.inference_mode():
        pt_outs = [t.cpu().numpy() for t in wrapper(torch.from_numpy(test_in))]
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_outs = session.run(["pred_p32", "pred_p16", "pred_p8"], {"image": test_in})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs, strict=True))
    if max_diff >= 1e-3:
        raise RuntimeError(f"YOLOv3 ONNX 検証誤差が閾値を超過しました: max_diff={max_diff}")
    print(f"[yolov3] saved={output_path} size={output_path.stat().st_size} max_diff={max_diff:.6e} sha256={_sha256(output_path)}")


def _export_hrnetv2(output_path: Path, opset_version: int) -> None:
    ckpt = get_checkpoint_path("hrnetv2")
    landmark_model = load_landmark_model(str(ckpt), device="cpu")
    wrapper = _HrnetV2OnnxWrapper(landmark_model).eval()

    dummy = torch.zeros(2, 3, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["heatmaps"],
        dynamic_axes={
            "image": {0: "batch"},
            "heatmaps": {0: "batch"},
        },
        dynamo=False,
    )

    # PyTorch 出力と ONNX Runtime 出力の一致を検証（バッチ 2 と バッチ 1）
    rng = np.random.default_rng(123)
    for batch_size in (2, 1):
        test_in = rng.normal(size=(batch_size, 3, 256, 256)).astype(np.float32)
        with torch.inference_mode():
            pt_out = wrapper(torch.from_numpy(test_in)).cpu().numpy()
        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        ort_out = session.run(["heatmaps"], {"image": test_in})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        if max_diff >= 1e-3:
            raise RuntimeError(f"HRNetV2 ONNX 検証誤差が閾値を超過しました (batch={batch_size}): max_diff={max_diff}")
    print(f"[hrnetv2] saved={output_path} size={output_path.stat().st_size} max_diff={max_diff:.6e} sha256={_sha256(output_path)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="hysts/anime-face-detector ONNX エクスポートツール")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".u2net",
        help="ONNX 出力先ディレクトリ（既定: ~/.u2net）",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset バージョン（既定: 17）",
    )
    args = parser.parse_args(argv)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    _export_yolov3(output_dir / "anime-face-detector-yolov3.onnx", args.opset)
    _export_hrnetv2(output_dir / "anime-face-detector-hrnetv2.onnx", args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
