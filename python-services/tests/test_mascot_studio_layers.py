"""Step 3 最小 2 層分離（head_noface + front_hair ＋ 眉レイヤー）および PSD リーダーのテスト。"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np

from mascot_studio.cli import main as cli_main
from mascot_studio.comfyui_client import build_default_seethrough_workflow
from mascot_studio.constants import EXIT_OK
from mascot_studio.image_io import load_validated_rgba, save_png_atomic
from mascot_studio.layer_providers import _decode_png_bytes_to_bgra, _resolve_nanobanana3_model
from mascot_studio.slot_layers_pipeline import _fit_layer_to_canvas, _initial_group
from mascot_studio.project_store import ProjectStore
from mascot_studio.psd_reader import read_psd_layers
from mascot_studio.step3_layers import run_separate_layers


def _packbits_encode_row(row: bytes) -> bytes:
    """テスト用の単純 PackBits エンコーダ（128 バイト単位のリテラルラン）。"""
    out = bytearray()
    for i in range(0, len(row), 128):
        chunk = row[i : i + 128]
        out.append(len(chunk) - 1)
        out.extend(chunk)
    return bytes(out)


def _build_test_psd_bytes(
    canvas_w: int,
    canvas_h: int,
    layers_spec: list[tuple[str, int, int, np.ndarray, int]],
) -> bytes:
    """(name, left, top, bgra, compression) 群から有効な 8bit RGB PSD バイナリを組み立てる。"""
    buf = bytearray()
    # File Header: signature(4), version(2), reserved(6), channels(2), h(4), w(4), depth(2), mode(2)
    buf.extend(b"8BPS")
    buf.extend(struct.pack(">H6sHIIHH", 1, b"\x00" * 6, 4, canvas_h, canvas_w, 8, 3))
    # Color Mode Data len=0, Image Resources len=0
    buf.extend(struct.pack(">II", 0, 0))

    records_bytes = bytearray()
    channels_data = bytearray()
    records_bytes.extend(struct.pack(">h", len(layers_spec)))

    for name, left, top, bgra, compression in layers_spec:
        lh, lw = bgra.shape[:2]
        bottom = top + lh
        right = left + lw
        channel_order = [(-1, bgra[:, :, 3]), (0, bgra[:, :, 2]), (1, bgra[:, :, 1]), (2, bgra[:, :, 0])]

        records_bytes.extend(struct.pack(">iiiiH", top, left, bottom, right, len(channel_order)))
        encoded_planes: list[tuple[int, bytes]] = []
        for ch_id, plane in channel_order:
            chunk = bytearray(struct.pack(">H", compression))
            if compression == 0:
                chunk.extend(plane.tobytes())
            elif compression == 1:
                rows_comp = [_packbits_encode_row(plane[r].tobytes()) for r in range(lh)]
                for rc in rows_comp:
                    chunk.extend(struct.pack(">H", len(rc)))
                for rc in rows_comp:
                    chunk.extend(rc)
            else:
                raise ValueError(f"Unsupported test compression: {compression}")
            blob = bytes(chunk)
            encoded_planes.append((ch_id, blob))
            records_bytes.extend(struct.pack(">hI", ch_id, len(blob)))
            channels_data.extend(blob)

        # Blend mode + opacity(255) + clipping(0) + flags(0=visible) + filler(0)
        records_bytes.extend(b"8BIMnorm")
        records_bytes.extend(struct.pack(">BBBB", 255, 0, 0, 0))

        name_raw = name.encode("ascii", errors="replace")[:255]
        pad_len = (4 - ((1 + len(name_raw)) % 4)) % 4
        extra = bytearray()
        extra.extend(struct.pack(">II", 0, 0))  # mask len, blending ranges len
        extra.append(len(name_raw))
        extra.extend(name_raw)
        extra.extend(b"\x00" * pad_len)
        records_bytes.extend(struct.pack(">I", len(extra)))
        records_bytes.extend(extra)

    layer_info = bytes(records_bytes) + bytes(channels_data)
    if len(layer_info) % 2 == 1:
        layer_info += b"\x00"
    layer_mask_section = struct.pack(">I", len(layer_info)) + layer_info + struct.pack(">I", 0)
    buf.extend(struct.pack(">I", len(layer_mask_section)))
    buf.extend(layer_mask_section)
    # Merged image placeholder (compression=0, 最小 0 埋め)
    buf.extend(struct.pack(">H", 0))
    buf.extend(b"\x00" * (canvas_w * canvas_h * 4))
    return bytes(buf)


def _create_sample_character_with_bangs(path: Path) -> Path:
    """テスト用の前髪＋肌＋目＋体を持つ 800x1000 透過立ち絵 PNG を生成する（背景 alpha=0 に hidden RGB 付き）。"""
    img = np.empty((1000, 800, 4), dtype=np.uint8)
    img[:, :] = (237, 237, 237, 0)
    # 体
    cv2.rectangle(img, (280, 480), (520, 900), (240, 175, 190, 255), -1)
    # 頭肌
    cv2.ellipse(img, (400, 300), (140, 145), 0, 0, 360, (226, 232, 248, 255), -1)
    # 目
    cv2.circle(img, (345, 310), 16, (45, 35, 35, 255), -1)
    cv2.circle(img, (455, 310), 16, (45, 35, 35, 255), -1)
    # 緑系の前髪（上端クラウン〜眉上へ垂れる房）
    cv2.ellipse(img, (400, 200), (150, 75), 0, 180, 360, (140, 195, 155, 255), -1)
    cv2.fillPoly(
        img,
        [np.array([[280, 195], [340, 195], [325, 295], [295, 285]], dtype=np.int32)],
        (140, 195, 155, 255),
    )
    cv2.fillPoly(
        img,
        [np.array([[370, 195], [430, 195], [405, 300], [385, 295]], dtype=np.int32)],
        (140, 195, 155, 255),
    )
    cv2.fillPoly(
        img,
        [np.array([[460, 195], [520, 195], [505, 285], [475, 295]], dtype=np.int32)],
        (140, 195, 155, 255),
    )
    save_png_atomic(path, img)
    return path


def _init_structured_project(tmp_path: Path, project_id: str) -> ProjectStore:
    ws = tmp_path / "work"
    src = _create_sample_character_with_bangs(tmp_path / f"{project_id}.png")
    assert (
        cli_main(["--workspace", str(ws), "--owner", "usr_1", "--project", project_id, "init", "--image", str(src)])
        == EXIT_OK
    )
    assert (
        cli_main(
            [
                "--workspace", str(ws),
                "--owner", "usr_1",
                "--project", project_id,
                "set-structure",
                "--face", "360,240,300,260",
                "--neck-pivot", "512,560",
                "--neck-split-y", "560",
            ]
        )
        == EXIT_OK
    )
    return ProjectStore(ws, "usr_1", project_id)


def test_psd_reader_RAWとRLE圧縮の複数レイヤーPSDを読み込み名前とRGBAを復元できる() -> None:
    face_bgra = np.zeros((40, 50, 4), dtype=np.uint8)
    face_bgra[:, :] = (210, 225, 245, 255)

    hair_bgra = np.zeros((30, 60, 4), dtype=np.uint8)
    hair_bgra[:, :] = (120, 190, 145, 220)

    psd_bytes = _build_test_psd_bytes(
        100,
        120,
        [
            ("face_base", 20, 30, face_bgra, 0),
            ("front_hair", 15, 10, hair_bgra, 1),
        ],
    )

    cw, ch, layers = read_psd_layers(psd_bytes)
    assert (cw, ch) == (100, 120)
    assert [ly.name for ly in layers] == ["face_base", "front_hair"]

    canvas_face = layers[0].to_canvas_bgra(cw, ch)
    canvas_hair = layers[1].to_canvas_bgra(cw, ch)
    assert tuple(canvas_face[40, 30]) == (210, 225, 245, 255)
    assert tuple(canvas_hair[20, 25]) == (120, 190, 145, 220)
    assert canvas_hair[0, 0, 3] == 0


def test_separate_layers_local_前髪とベース顔を2層分離しサンドイッチ診断PNGとZ順レイヤー契約を保存できる(
    tmp_path: Path, capsys
) -> None:
    store = _init_structured_project(tmp_path, "proj_layers_local")
    capsys.readouterr()

    code = cli_main(
        [
            "--workspace", str(store.workspace_root),
            "--owner", store.owner_id,
            "--project", store.project_id,
            "separate-layers",
            "--provider", "local",
            "--eyebrow-mode", "sandwich_translucent",
            "--eyebrow-opacity", "0.6",
        ]
    )
    assert code == EXIT_OK
    res = json.loads(capsys.readouterr().out)
    assert res["success"] is True
    assert res["command"] == "separate-layers"

    step3 = res["step3"]
    assert step3["layeringMode"] == "front_hair_sandwich"
    assert [ly["id"] for ly in step3["layers"]] == ["body", "head_noface", "front_hair"]
    assert [ly["zIndex"] for ly in step3["layers"]] == [10, 20, 40]
    assert step3["partSlots"] == {"eyes": 30, "mouth": 30, "eyebrows": 50}
    assert step3["eyebrowConfig"] == {"mode": "sandwich_translucent", "zIndex": 50, "opacity": 0.6}
    assert res["scores"]["frontHairCoverage"] > 0.05
    assert res["scores"]["outerDiffRgba"] < 0.01
    assert Path(res["diagnostic"]).name == "step3_layers_preview.png"
    assert Path(res["diagnostic"]).is_file()
    assert store.resolve_rel(step3["frontHairImage"]).is_file()
    assert store.resolve_rel(step3["headImage"]).is_file()


def test_separate_layers_manual_外部マスクと前髪PNGから2層分離できbehind_front_hairモードを設定できる(
    tmp_path: Path,
) -> None:
    store = _init_structured_project(tmp_path, "proj_layers_manual")

    mask = np.zeros((1280, 1024, 4), dtype=np.uint8)
    mask[200:340, 360:660] = (255, 255, 255, 255)
    mask_path = tmp_path / "manual_hair_mask.png"
    save_png_atomic(mask_path, mask)

    res = run_separate_layers(
        store,
        provider="manual",
        hair_mask=mask_path,
        eyebrow_mode="behind_front_hair",
        eyebrow_opacity=1.0,
    )

    assert res["success"] is True
    step3 = res["step3"]
    assert step3["layerSeparation"]["provider"] == "manual"
    assert step3["eyebrowConfig"] == {"mode": "behind_front_hair", "zIndex": 35, "opacity": 1.0}
    assert step3["partSlots"] == {"eyes": 30, "mouth": 30, "eyebrows": 35}

    hair_loaded = load_validated_rgba(store.resolve_rel(step3["frontHairImage"])).bgra
    assert np.any(hair_loaded[220:320, 380:640, 3] > 200)
    assert np.all(hair_loaded[700:900, 400:600, 3] == 0)


def test_separate_layers_comfyui_seethrough_モックPSD出力から前髪と顔ベースとパーツ群を抽出できる(
    tmp_path: Path,
) -> None:
    store = _init_structured_project(tmp_path, "proj_layers_seethrough")

    psd_w, psd_h = 512, 640
    face_bgra = np.zeros((220, 200, 4), dtype=np.uint8)
    face_bgra[:, :] = (224, 232, 248, 255)
    eye_bgra = np.zeros((30, 40, 4), dtype=np.uint8)
    eye_bgra[:, :] = (60, 140, 80, 255)
    brow_bgra = np.zeros((16, 44, 4), dtype=np.uint8)
    brow_bgra[:, :] = (40, 50, 70, 255)
    hair_bgra = np.zeros((130, 220, 4), dtype=np.uint8)
    hair_bgra[:, :] = (130, 195, 150, 240)

    mock_psd_bytes = _build_test_psd_bytes(
        psd_w,
        psd_h,
        [
            ("face_skin", 156, 110, face_bgra, 0),
            ("eye_l", 185, 200, eye_bgra, 1),
            ("eyebrow_l", 180, 170, brow_bgra, 1),
            ("front_hair", 146, 85, hair_bgra, 1),
        ],
    )

    captured: dict = {}

    def fake_upload(url: str, headers: dict, fields: dict, files: list, timeout: float):
        captured["upload_url"] = url
        return 200, {"name": "st_input.png", "subfolder": "", "type": "input"}

    def fake_prompt(url: str, headers: dict, payload: dict, timeout: float):
        captured["prompt_payload"] = payload
        return 200, {"prompt_id": "st-pid-1", "node_errors": {}}

    def fake_history(url: str, headers: dict, timeout: float):
        return 200, {
            "st-pid-1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {
                    "50": {
                        "psd": [{"filename": "mascot_studio_seethrough_00001_.psd", "subfolder": "", "type": "output"}]
                    }
                },
            }
        }

    def fake_view(url: str, headers: dict, timeout: float):
        captured["view_url"] = url
        return 200, mock_psd_bytes

    res = run_separate_layers(
        store,
        provider="comfyui-seethrough",
        seed=42,
        eyebrow_mode="sandwich_translucent",
        multipart_transport=fake_upload,
        transport=fake_prompt,
        get_json_transport=fake_history,
        get_bytes_transport=fake_view,
        sleep_fn=lambda _: None,
    )

    assert res["success"] is True
    sep = res["step3"]["layerSeparation"]
    assert sep["provider"] == "comfyui-seethrough"
    assert sep["metadata"]["frontHairLayers"] == ["front_hair"]
    assert sep["metadata"]["faceBaseLayers"] == ["face_skin"]
    assert set(sep["metadata"]["extractedPartNames"]) == {"eye_l", "eyebrow_l"}
    assert sep["extractedPartsCount"] == 2
    assert captured["prompt_payload"]["prompt"]["50"]["class_type"] == "SeeThrough_SavePSD"
    assert captured["prompt_payload"]["prompt"]["20"]["inputs"]["group_offload"] is True
    assert captured["prompt_payload"]["prompt"]["21"]["inputs"]["group_offload"] is True
    assert "mascot_studio_seethrough_00001_.psd" in captured["view_url"]

    parts_dir = store.resolve_rel(sep["extractedPartsDir"])
    assert (parts_dir / "parts_manifest.json").is_file()
    assert (parts_dir / "eye_l.png").is_file()
    assert (parts_dir / "eyebrow_l.png").is_file()

    assert sep["allLayersCount"] == 4
    all_layers_dir = store.resolve_rel(sep["allLayersDir"])
    manifest = json.loads((all_layers_dir / "layers_manifest.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in manifest["layers"]] == ["face_skin", "eye_l", "eyebrow_l", "front_hair"]
    assert all(store.resolve_rel(entry["path"]).is_file() for entry in manifest["layers"])


def test_separate_layers_comfyui_seethrough_outputs空時のlayersJSON経由取得と正方形contain逆変換とheadwear除外が機能する(
    tmp_path: Path,
) -> None:
    store = _init_structured_project(tmp_path, "proj_layers_seethrough_json")

    def _encode_png(arr: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    # 1024x1024 の正方形 contain パディング（中央 819x1024 が 1024x1280 に対応）上でパーツを作成
    headwear_png = _encode_png(np.full((40, 60, 4), (40, 180, 70, 255), dtype=np.uint8))
    face_png = _encode_png(np.full((220, 200, 4), (224, 232, 248, 255), dtype=np.uint8))
    irides_png = _encode_png(np.full((28, 28, 4), (65, 175, 95, 255), dtype=np.uint8))
    front_hair_png = _encode_png(np.full((140, 220, 4), (135, 195, 155, 240), dtype=np.uint8))

    manifest_json = json.dumps(
        {
            "width": 1024,
            "height": 1024,
            "layers": [
                {"name": "headwear", "filename": "st_headwear.png", "left": 450, "top": 90, "right": 510, "bottom": 130},
                {"name": "face", "filename": "st_face.png", "left": 412, "top": 180, "right": 612, "bottom": 400},
                {"name": "irides-l", "filename": "st_irides_l.png", "left": 535, "top": 270, "right": 563, "bottom": 298},
                {"name": "front hair", "filename": "st_front_hair.png", "left": 402, "top": 150, "right": 622, "bottom": 290},
            ],
        }
    ).encode("utf-8")

    file_map = {
        "seethrough_psd_info.log": b"st_run_layers.json\n",
        "st_run_layers.json": manifest_json,
        "st_headwear.png": headwear_png,
        "st_face.png": face_png,
        "st_irides_l.png": irides_png,
        "st_front_hair.png": front_hair_png,
    }

    def fake_upload(url: str, headers: dict, fields: dict, files: list, timeout: float):
        return 200, {"name": "st_input.png", "subfolder": "", "type": "input"}

    def fake_prompt(url: str, headers: dict, payload: dict, timeout: float):
        return 200, {"prompt_id": "st-pid-json", "node_errors": {}}

    def fake_history(url: str, headers: dict, timeout: float):
        return 200, {
            "st-pid-json": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {},
            }
        }

    def fake_view(url: str, headers: dict, timeout: float):
        for name, data in file_map.items():
            if f"filename={name}" in url:
                return 200, data
        raise AssertionError(f"Unexpected view url: {url}")

    res = run_separate_layers(
        store,
        provider="comfyui-seethrough",
        seed=42,
        eyebrow_mode="sandwich_translucent",
        multipart_transport=fake_upload,
        transport=fake_prompt,
        get_json_transport=fake_history,
        get_bytes_transport=fake_view,
        sleep_fn=lambda _: None,
    )

    assert res["success"] is True
    sep = res["step3"]["layerSeparation"]
    assert sep["metadata"]["layersJson"] == "st_run_layers.json"
    assert sep["metadata"]["frontHairLayers"] == ["front hair"]
    assert sep["metadata"]["faceBaseLayers"] == ["face"]
    assert sep["metadata"]["extractedPartNames"] == ["irides-l"]

    # contain 逆変換: x=(402-102)/0.8=375..650 付近に前髪が配置され、左上端(0,0)にはみ出さない
    hair_loaded = load_validated_rgba(store.resolve_rel(res["step3"]["frontHairImage"])).bgra
    assert np.any(hair_loaded[220:320, 400:600, 3] > 200)
    assert hair_loaded[0, 0, 3] == 0

    assert sep["allLayersCount"] == 4
    all_layers_dir = store.resolve_rel(sep["allLayersDir"])
    manifest = json.loads((all_layers_dir / "layers_manifest.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in manifest["layers"]] == ["headwear", "face", "irides-l", "front hair"]
    assert [entry["role"] for entry in manifest["layers"]] == ["other", "face_base", "facial_part", "front_hair"]
    assert all(store.resolve_rel(entry["path"]).is_file() for entry in manifest["layers"])


def test_separate_layers_gemini_nanobanana3_モック応答から複数レイヤーを分解できる(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import cv2

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    store = _init_structured_project(tmp_path, "proj_layers_nb3")

    def _encode_solid_bgra(color: tuple[int, int, int, int]) -> str:
        img = np.zeros((1280, 1024, 4), dtype=np.uint8)
        img[200:360, 360:660] = color
        ok, buf = cv2.imencode(".png", img)
        assert ok
        return base64.b64encode(buf.tobytes()).decode("ascii")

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
                            {"text": "LAYER_ID: front_hair"},
                            {"inline_data": {"mime_type": "image/png", "data": _encode_solid_bgra((120, 180, 140, 240))}},
                            {"text": "LAYER_ID: left_arm"},
                            {"inline_data": {"mime_type": "image/png", "data": _encode_solid_bgra((210, 225, 245, 255))}},
                            {"text": "LAYER_ID: shoes"},
                            {"inline_data": {"mime_type": "image/png", "data": _encode_solid_bgra((90, 110, 150, 255))}},
                        ]
                    }
                }
            ]
        }

    res = run_separate_layers(
        store,
        provider="nanobanana3",
        transport=fake_transport,
    )

    assert res["success"] is True
    assert "gemini-nano-banana-3:generateContent" in captured["url"]
    step3 = res["step3"]
    assert step3["layerSeparation"]["provider"] == "gemini-nanobanana3"
    assert step3["layerSeparation"]["allLayersCount"] == 3
    assert step3["layerSeparation"]["metadata"]["layerIds"] == ["front_hair", "left_arm", "shoes"]
    assert (store.project_dir / step3["frontHairImage"]).exists()
    assert (store.project_dir / step3["bodyImage"]).exists()
    assert captured["payload"]["generationConfig"]["imageConfig"]["aspectRatio"] == "4:5"
    assert "left_arm" in captured["payload"]["contents"][0]["parts"][0]["text"]


def test_resolve_nanobanana3_model_旧エイリアスを正式なAPIモデルIDへ変換する() -> None:
    assert _resolve_nanobanana3_model(None) == "gemini-nano-banana-3"
    assert _resolve_nanobanana3_model("gemini-nano-banana-3") == "gemini-nano-banana-3"


def test_decode_png_bytes_to_bgra_正方形画像の縦横比を保って中央配置する() -> None:
    source = np.full((64, 64, 4), (20, 80, 140, 255), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", source)
    assert ok

    fitted = _decode_png_bytes_to_bgra(encoded.tobytes(), (128, 256))

    assert fitted.shape == (256, 128, 4)
    ys, xs = np.where(fitted[:, :, 3] > 0)
    assert (int(xs.min()), int(xs.max()) + 1) == (0, 128)
    assert (int(ys.min()), int(ys.max()) + 1) == (64, 192)


def test_initial_group_レイヤー役割と日本語名から初期グループを分類する() -> None:
    assert _initial_group("front_hair", "bangs") == "hair_head"
    assert _initial_group("facial_part", "左目") == "face_parts"
    assert _initial_group("other", "衣装") == "body_outfit"
    assert _initial_group("other", "小物") == "other"


def test_initial_group_SeeThroughの部位名と左右サフィックスを分類する() -> None:
    names = {
        "body_outfit": ["topwear", "bottomwear", "handwear-r", "legwear", "footwear", "neck"],
        "hair_head": ["ears-l", "earwear-1", "headwear", "face base"],
        "face_parts": ["irides-r", "eyewhite-l", "eyelash-l", "eyewear"],
        "other": ["wings", "tail", "objects"],
    }

    for group, labels in names.items():
        for label in labels:
            assert _initial_group("other", label) == group, label


def test_fit_layer_to_canvas_アスペクト比を保ってリグ寸法へ中央配置する() -> None:
    source = np.full((64, 64, 4), (20, 80, 140, 255), dtype=np.uint8)

    fitted = _fit_layer_to_canvas(source, 128, 256)

    assert fitted.shape == (256, 128, 4)
    ys, xs = np.where(fitted[:, :, 3] > 0)
    assert (int(xs.min()), int(xs.max()) + 1) == (0, 128)
    assert (int(ys.min()), int(ys.max()) + 1) == (64, 192)


def test_build_default_seethrough_workflow_NF4をLayerDiffだけに適用する() -> None:
    graph = build_default_seethrough_workflow("image.png", 42, quant_mode="nf4")
    layer = graph["20"]["inputs"]
    depth = graph["21"]["inputs"]
    generation = graph["30"]["inputs"]

    assert (layer["quant_mode"], layer["cache_tag_embeds"], layer["group_offload"]) == ("nf4", True, False)
    assert (depth["quant_mode"], depth["cache_tag_embeds"], depth["group_offload"]) == ("none", False, True)
    assert (generation["resolution"], generation["num_inference_steps"]) == (768, 24)


def test_build_default_seethrough_workflow_BF16の既定値と解像度の明示指定を維持する() -> None:
    normal = build_default_seethrough_workflow("image.png", 42)
    assert (normal["30"]["inputs"]["resolution"], normal["30"]["inputs"]["num_inference_steps"]) == (1024, 30)
    assert normal["20"]["inputs"]["group_offload"] is True
    assert normal["21"]["inputs"]["cache_tag_embeds"] is True

    custom = build_default_seethrough_workflow("image.png", 42, quant_mode="nf4", resolution=1024, steps=20, group_offload=False)
    assert (custom["30"]["inputs"]["resolution"], custom["30"]["inputs"]["num_inference_steps"]) == (1024, 20)
    assert custom["21"]["inputs"]["group_offload"] is False
