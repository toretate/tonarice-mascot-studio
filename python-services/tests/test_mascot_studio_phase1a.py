"""mascot_studio Phase 1A (Step 1〜3 Headless CLI) のユニット・統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mascot_studio import step2_structure
from mascot_studio.cli import main as cli_main
from mascot_studio.constants import (
    EXIT_INVALID_INPUT,
    EXIT_MODEL_MISSING,
    EXIT_OK,
    EXIT_REVISION_CONFLICT,
)
from mascot_studio.image_io import load_validated_rgba, save_png_atomic


def _create_sample_character_png(path: Path, width: int = 800, height: int = 1000) -> Path:
    """テスト用の透過立ち絵 PNG（体・頭・目・口あり）を生成する。"""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    # 体（薄紫）
    cv2.rectangle(img, (280, 460), (520, 880), (250, 180, 196, 255), -1)
    # 頭（薄い肌・ラベンダー系）
    cv2.ellipse(img, (400, 300), (140, 140), 0, 0, 360, (245, 225, 232, 255), -1)
    # 両目・口（暗い特徴）
    cv2.circle(img, (345, 285), 16, (40, 30, 30, 255), -1)
    cv2.circle(img, (455, 285), 16, (40, 30, 30, 255), -1)
    cv2.rectangle(img, (375, 345), (425, 358), (60, 45, 50, 255), -1)
    save_png_atomic(path, img)
    return path


def _run_cli(capsys, args: list[str]) -> tuple[int, dict]:
    """CLI を実行し、終了コードと標準出力 JSON を返す。"""
    code = cli_main(args)
    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip())
    return code, payload


def test_init_固定透過PNGから原画保持と正規化と診断グリッドPNGを生成できる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    code, res = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src), "--name", "ロボ"],
    )

    assert code == EXIT_OK
    assert res["success"] is True
    assert res["revision"] == 1
    assert res["step1"]["normalizedSize"] == {"width": 1024, "height": 1280}
    assert Path(res["diagnostic"]).is_file()
    norm = load_validated_rgba(ws / "usr_1" / "proj_1" / res["step1"]["output"])
    assert (norm.width, norm.height) == (1024, 1280)
    assert (ws / "usr_1" / "proj_1" / "originals" / "front.png").is_file()


def test_set_crop_切り抜き更新でリビジョン増加と下流stale化と新世代出力が行われる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "detect-structure"])

    code, res = _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "set-crop", "--crop", "100,50,600,850", "--expected-revision", "2",
        ],
    )

    assert code == EXIT_OK
    assert res["revision"] == 3
    assert res["generation"] == 3
    _, insp = _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "inspect"])
    assert insp["project"]["step2_structure"]["stale"] is True
    assert insp["project"]["step3_noface"]["stale"] is True


def test_set_crop_古いexpected_revision指定時は競合エラーコード3で拒否され前世代が維持される(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    code, err = _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "set-crop", "--crop", "50,50,500,700", "--expected-revision", "0",
        ],
    )

    assert code == EXIT_REVISION_CONFLICT
    assert err["errorCode"] == "REVISION_CONFLICT"
    _, insp = _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "inspect"])
    assert insp["project"]["revision"] == 1
    assert insp["project"]["step1_normalize"]["generation"] == 1


def test_detect_structure_モデル未配置時でも外部通信せずフォールバック推定で継続できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")
    monkeypatch.setattr(step2_structure, "_CASCADE_PATH", tmp_path / "missing_cascade.xml")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    code, res = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "detect-structure"],
    )

    assert code == EXIT_OK
    assert res["step2"]["detectionSource"] == "silhouette_heuristic"
    assert res["step2"]["faceRect"]["width"] > 0
    assert Path(res["diagnostic"]).is_file()


def test_detect_structure_require_model指定かつモデル未配置時は終了コード4で失敗する(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")
    monkeypatch.setattr(step2_structure, "_CASCADE_PATH", tmp_path / "missing_cascade.xml")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    code, err = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "detect-structure", "--require-model"],
    )

    assert code == EXIT_MODEL_MISSING
    assert err["errorCode"] == "MODEL_MISSING"


def test_set_structure_顔枠と首ピボットと漫符アンカーを数値更新し診断PNGを出力できる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    code, res = _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "set-structure",
            "--face", "360,180,300,290",
            "--neck-pivot", "512,485",
            "--neck-split-y", "485",
            "--head-split-mode", "simple_split",
            "--anchor-top", "512,95",
            "--anchor-right", "690,220",
            "--anchor-left", "330,220",
        ],
    )

    assert code == EXIT_OK
    assert res["step2"]["faceRect"] == {"x": 360, "y": 180, "width": 300, "height": 290}
    assert res["step2"]["neckPivot"] == {"x": 512, "y": 485}
    assert res["step2"]["effectAnchors"]["rightTemple"] == {"x": 690, "y": 220}
    assert Path(res["diagnostic"]).is_file()


def test_generate_noface_顔枠外ピクセル差分ゼロでのっぺらぼうと3面比較診断PNGを生成できる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "set-structure", "--face", "330,190,364,340", "--neck-pivot", "512,560", "--neck-split-y", "560",
        ],
    )
    code, res = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "generate-noface"],
    )

    assert code == EXIT_OK
    assert res["scores"]["outerDiffRgba"] == 0.0
    assert res["step3"]["headImage"] is not None
    assert res["step3"]["bodyImage"] is not None
    assert (ws / "usr_1" / "proj_1" / res["step3"]["headImage"]).is_file()
    assert (ws / "usr_1" / "proj_1" / res["step3"]["bodyImage"]).is_file()
    assert Path(res["diagnostic"]).is_file()


def test_retouch_noface_座標ストローク指定で修復ブラシを適用し新世代に保存できる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "set-structure", "--face", "330,190,364,340", "--neck-pivot", "512,560",
        ],
    )
    _, gen_res = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "generate-noface"],
    )
    prev_gen = gen_res["generation"]

    code, ret_res = _run_cli(
        capsys,
        [
            "--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1",
            "retouch-noface", "--tool", "brush", "--strokes", "460,340,18;560,340,18",
            "--expected-revision", str(gen_res["revision"]),
        ],
    )

    assert code == EXIT_OK
    assert ret_res["generation"] == prev_gen + 1
    assert len(ret_res["step3"]["retouchStrokes"]) == 1
    assert Path(ret_res["diagnostic"]).is_file()


def test_paths_不正IDやパストラバーサル指定時は終了コード2で拒否される(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    code, err = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "../evil", "--project", "proj_1", "inspect"],
    )

    assert code == EXIT_INVALID_INPUT
    assert err["errorCode"] == "INVALID_PATH"


def test_inspect_最新状態とリビジョンと診断画像パスをJSONで取得できる(tmp_path: Path, capsys) -> None:
    ws = tmp_path / "work"
    src = _create_sample_character_png(tmp_path / "input.png")

    _run_cli(capsys, ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "init", "--image", str(src)])
    code, insp = _run_cli(
        capsys,
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_1", "inspect"],
    )

    assert code == EXIT_OK
    assert insp["project"]["projectId"] == "proj_1"
    assert insp["project"]["revision"] == 1
    assert insp["project"]["step1_normalize"]["diagnostic"].endswith("step1_crop_grid.png")
