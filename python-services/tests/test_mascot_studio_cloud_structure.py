"""クラウド構造座標推定 (Gemini / OpenAI) のオフラインユニットテスト。"""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from pathlib import Path

import cv2
import numpy as np
import pytest

from mascot_studio.cli import main as cli_main
from mascot_studio.constants import EXIT_CLOUD_API_ERROR, EXIT_INVALID_INPUT, EXIT_OK
from mascot_studio.image_io import save_png_atomic
from mascot_studio.project_store import ProjectStore
from mascot_studio.step2_structure import run_detect_structure


def _create_sample_png(path: Path, width: int = 800, height: int = 1000) -> Path:
    """テスト用の透過立ち絵 PNG を生成する。"""
    img = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.rectangle(img, (280, 460), (520, 880), (250, 180, 196, 255), -1)
    cv2.ellipse(img, (400, 300), (140, 140), 0, 0, 360, (245, 225, 232, 255), -1)
    save_png_atomic(path, img)
    return path


def _init_project(tmp_path: Path) -> ProjectStore:
    ws = tmp_path / "work"
    src = _create_sample_png(tmp_path / "input.png")
    code = cli_main(
        ["--workspace", str(ws), "--owner", "usr_1", "--project", "proj_cloud", "init", "--image", str(src)]
    )
    assert code == EXIT_OK
    return ProjectStore(ws, "usr_1", "proj_cloud")


def test_detect_structure_gemini_正規化座標0から1000を1024x1280へ正確に変換して保存できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key-for-test")
    captured: dict = {}

    def fake_transport(url: str, headers: dict, payload: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "face_box_2d": [200, 400, 350, 600],
                                        "neck_pivot_yx": [375, 500],
                                        "anchor_top_yx": [80, 500],
                                        "anchor_right_temple_yx": [220, 650],
                                        "anchor_left_temple_yx": [220, 350],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

    res = run_detect_structure(store, provider="gemini", transport=fake_transport)

    assert res["success"] is True
    assert "x-goog-api-key" in captured["headers"]
    assert "dummy-gemini-key-for-test" not in captured["url"]
    assert res["step2"]["provider"] == "gemini"
    assert res["step2"]["faceRect"] == {"x": 410, "y": 256, "width": 204, "height": 192}
    assert res["step2"]["neckPivot"] == {"x": 512, "y": 480}
    assert res["step2"]["effectAnchors"]["rightTemple"] == {"x": 666, "y": 282}
    assert Path(res["diagnostic"]).is_file()


def test_detect_structure_openai_グリッド画像ベースのピクセル座標JSONを反映して保存できる(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _init_project(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key-for-test")
    captured: dict = {}

    def fake_transport(url: str, headers: dict, payload: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "faceRect": {"x": 430, "y": 240, "width": 170, "height": 140},
                                "neckPivot": {"x": 515, "y": 395},
                                "effectAnchors": {
                                    "top": {"x": 515, "y": 80},
                                    "rightTemple": {"x": 650, "y": 210},
                                    "leftTemple": {"x": 380, "y": 210},
                                },
                            }
                        )
                    }
                }
            ]
        }

    res = run_detect_structure(store, provider="openai", transport=fake_transport)

    assert res["success"] is True
    assert captured["headers"]["Authorization"] == "Bearer dummy-openai-key-for-test"
    assert captured["payload"]["response_format"]["json_schema"]["strict"] is True
    assert res["step2"]["provider"] == "openai"
    assert res["step2"]["faceRect"] == {"x": 430, "y": 240, "width": 170, "height": 140}
    assert res["step2"]["neckPivot"] == {"x": 515, "y": 395}
    assert Path(res["diagnostic"]).is_file()


def test_detect_structure_APIキー未設定時は終了コード2で拒否される(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    store = _init_project(tmp_path)
    for key in ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    capsys.readouterr()

    code = cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "detect-structure", "--provider", "gemini",
        ]
    )
    out = json.loads(capsys.readouterr().out.strip())

    assert code == EXIT_INVALID_INPUT
    assert out["errorCode"] == "INVALID_INPUT"


def test_detect_structure_接続エラーとタイムアウトを区別してAPIキーを露出せず終了コード6を返す(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    store = _init_project(tmp_path)
    secret = "sk-secret-value-never-leak"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    def timeout_transport(url: str, headers: dict, payload: dict, timeout: float):
        raise socket.timeout("timed out")

    def url_error_transport(url: str, headers: dict, payload: dict, timeout: float):
        raise urllib.error.URLError("connection refused")

    def http_error_transport(url: str, headers: dict, payload: dict, timeout: float):
        raise urllib.error.HTTPError(
            url, 401, "Unauthorized", {}, io.BytesIO(f"invalid key: {secret}".encode("utf-8"))
        )

    from mascot_studio.errors import CloudApiError

    with pytest.raises(CloudApiError) as e_to:
        run_detect_structure(store, provider="openai", transport=timeout_transport)
    assert e_to.value.exit_code == EXIT_CLOUD_API_ERROR
    assert e_to.value.code == "CLOUD_API_TIMEOUT"
    assert "接続タイムアウト" in e_to.value.message

    with pytest.raises(CloudApiError) as e_conn:
        run_detect_structure(store, provider="gemini", transport=url_error_transport)
    assert e_conn.value.exit_code == EXIT_CLOUD_API_ERROR
    assert e_conn.value.code == "CLOUD_API_ERROR"
    assert "接続エラー" in e_conn.value.message

    with pytest.raises(CloudApiError) as e_http:
        run_detect_structure(store, provider="openai", transport=http_error_transport)
    assert secret not in e_http.value.message
    assert secret not in json.dumps(e_http.value.to_dict())
    stderr_text = capsys.readouterr().err
    assert secret not in stderr_text


def test_detect_structure_env_file経由でAPIキーを読み込みエラーログにキーを出力しない(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    store = _init_project(tmp_path)
    for key in ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    secret = "AIzaTestEnvSecret123456"
    env_path = tmp_path / ".env.local"
    env_path.write_text(f'GEMINI_API_KEY="{secret}"\n', encoding="utf-8")

    def fake_transport(url: str, headers: dict, payload: dict, timeout: float):
        assert headers["x-goog-api-key"] == secret
        return 200, {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "face_box_2d": [200, 400, 350, 600],
                                        "neck_pivot_yx": [375, 500],
                                        "anchor_top_yx": [80, 500],
                                        "anchor_right_temple_yx": [220, 650],
                                        "anchor_left_temple_yx": [220, 350],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

    capsys.readouterr()
    res = run_detect_structure(store, provider="gemini", env_file=env_path, transport=fake_transport)
    err = capsys.readouterr().err

    assert res["success"] is True
    assert secret not in err
    assert secret not in json.dumps(res)
