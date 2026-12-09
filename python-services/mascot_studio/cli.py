"""mascot-studio Headless CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_CLOUD_IMAGE_TIMEOUT_SEC,
    DEFAULT_CLOUD_TIMEOUT_SEC,
    DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC,
    EXIT_ERROR,
    EXIT_OK,
    EYEBROW_MODES,
)
from .errors import InvalidInputError, StudioError
from .project_store import ProjectStore
from .step1_normalize import run_init, run_set_crop
from .step2_structure import run_detect_structure, run_set_structure
from .step3_layers import run_separate_layers
from .step3_noface import parse_strokes, run_generate_noface, run_retouch_noface
from .step4_lite import LITE_PROVIDERS, run_build_lite_diff


def _parse_rect(raw: str) -> dict[str, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise InvalidInputError(f"矩形は 'x,y,width,height' 形式で指定してください: {raw}")
    try:
        x, y, w, h = [int(p) for p in parts]
    except ValueError as exc:
        raise InvalidInputError(f"矩形座標は整数で指定してください: {raw}") from exc
    return {"x": x, "y": y, "width": w, "height": h}


def _parse_point(raw: str) -> dict[str, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise InvalidInputError(f"座標は 'x,y' 形式で指定してください: {raw}")
    try:
        x, y = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise InvalidInputError(f"座標は整数で指定してください: {raw}") from exc
    return {"x": x, "y": y}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mascot_studio", description="tonarice 次期マスコット制作 CLI")
    parser.add_argument("--workspace", required=True, help="作業ルートディレクトリ (work/)")
    parser.add_argument("--owner", required=True, help="所有者 ID")
    parser.add_argument("--project", required=True, help="プロジェクト ID")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="プロジェクトの現在状態を取得する")

    p_init = sub.add_parser("init", help="新規プロジェクト作成と Step 1 正規化")
    p_init.add_argument("--image", required=True, help="入力立ち絵画像パス")
    p_init.add_argument("--back", default=None, help="任意の後ろ姿画像パス")
    p_init.add_argument("--name", default="", help="マスコット表示名")
    p_init.add_argument("--crop", default=None, help="切り抜き矩形 x,y,width,height")
    p_init.add_argument("--remove-bg", action="store_true", help="非透過画像時に背景除去モデルを要求")

    p_crop = sub.add_parser("set-crop", help="Step 1 切り抜き範囲を数値更新")
    p_crop.add_argument("--crop", required=True, help="切り抜き矩形 x,y,width,height")
    p_crop.add_argument("--expected-revision", type=int, default=None, help="楽観ロック用リビジョン")

    p_det = sub.add_parser("detect-structure", help="Step 2 顔領域・首ピボット・漫符アンカーを初期推定")
    p_det.add_argument("--require-model", action="store_true", help="ローカル顔検出モデル未配置時に終了コード 4")
    p_det.add_argument("--head-split-mode", default="simple_split", choices=["none", "simple_split"])
    p_det.add_argument(
        "--provider",
        default="local",
        choices=["local", "gemini", "openai", "openrouter", "lmstudio", "ollama", "openai-compatible"],
        help="構造推定プロバイダ",
    )
    p_det.add_argument("--model", default=None, help="外部・ローカル VLM/GLM 使用時のモデル名")
    p_det.add_argument("--base-url", default=None, help="OpenAI 互換ルータ / ローカル LLM のベース URL")
    p_det.add_argument("--api-key-env", default=None, help="API キーを参照する任意の環境変数名")
    p_det.add_argument("--coord-space", default="auto", choices=["auto", "normalized_1000", "pixel"], help="出力座標系")
    p_det.add_argument("--env-file", default=None, help="API キー参照用の .env ファイルパス")
    p_det.add_argument("--timeout", type=float, default=DEFAULT_CLOUD_TIMEOUT_SEC, help="API タイムアウト秒数")
    p_det.add_argument("--expected-revision", type=int, default=None)

    p_set = sub.add_parser("set-structure", help="Step 2 構造座標を数値更新")
    p_set.add_argument("--face", default=None, help="顔矩形 x,y,width,height")
    p_set.add_argument("--neck-pivot", default=None, help="首ピボット x,y")
    p_set.add_argument("--neck-split-y", type=int, default=None, help="頭体分割 Y 座標")
    p_set.add_argument("--head-split-mode", default=None, choices=["none", "simple_split"])
    p_set.add_argument("--anchor-top", default=None, help="頭上漫符アンカー x,y")
    p_set.add_argument("--anchor-right", default=None, help="右こめかみアンカー x,y")
    p_set.add_argument("--anchor-left", default=None, help="左こめかみアンカー x,y")
    p_set.add_argument("--expected-revision", type=int, default=None)

    p_nof = sub.add_parser("generate-noface", help="Step 3 ベース顔（のっぺらぼう）を生成")
    p_nof.add_argument(
        "--provider",
        default="local",
        choices=["local", "gemini", "openai", "comfyui"],
        help="のっぺらぼう生成プロバイダ",
    )
    p_nof.add_argument("--engine", default=None, help="互換用（--provider と同義）")
    p_nof.add_argument("--model", default=None, help="クラウド画像編集モデル名 / ComfyUI diffusion model 名")
    p_nof.add_argument("--base-url", default=None, help="画像編集エンドポイント / ComfyUI ベース URL")
    p_nof.add_argument("--api-key-env", default=None, help="API キーを参照する任意の環境変数名")
    p_nof.add_argument("--env-file", default=None, help="API キー参照用の .env ファイルパス")
    p_nof.add_argument("--timeout", type=float, default=None, help="API / ワークフロー タイムアウト秒数")
    p_nof.add_argument("--workflow", default=None, help="ComfyUI API 形式ワークフロー JSON パス")
    p_nof.add_argument("--comfy-image-node", default=None, help="ComfyUI LoadImage ノード ID（':' 区切り対応）")
    p_nof.add_argument("--comfy-prompt-node", default=None, help="ComfyUI プロンプトノード ID（':' 区切り対応）")
    p_nof.add_argument("--comfy-seed-node", default=None, help="ComfyUI シードノード ID（':' 区切り対応）")
    p_nof.add_argument("--seed", type=int, default=None, help="ComfyUI シード値")
    p_nof.add_argument("--expected-revision", type=int, default=None)

    p_ret = sub.add_parser("retouch-noface", help="Step 3 座標指定ストロークで手動補正")
    p_ret.add_argument("--tool", default="brush", choices=["brush", "eraser"])
    p_ret.add_argument("--strokes", required=True, help="x,y,r;x2,y2,r2 形式")
    p_ret.add_argument("--expected-revision", type=int, default=None)

    p_sep = sub.add_parser("separate-layers", help="Step 3 前髪＋ベース顔の最小 2 層分離と眉レイヤー方針を設定")
    p_sep.add_argument(
        "--provider",
        default="local",
        choices=["local", "manual", "comfyui-seethrough", "gemini-nanobanana3", "nanobanana3", "gemini"],
        help="前髪分離・パーツ分けプロバイダ",
    )
    p_sep.add_argument(
        "--eyebrow-mode",
        default="sandwich_translucent",
        choices=list(EYEBROW_MODES),
        help="眉毛レイヤーの配置方針",
    )
    p_sep.add_argument("--eyebrow-opacity", type=float, default=0.65, help="透け眉モード時の不透明度 (0.0-1.0)")
    p_sep.add_argument("--front-hair-image", default=None, help="manual 用: 前髪透過 PNG パス")
    p_sep.add_argument("--hair-mask", default=None, help="manual 用: 前髪マスク PNG パス（白=前髪）")
    p_sep.add_argument("--head-noface-image", default=None, help="manual 用: 額補完済み顔ベース PNG パス")
    p_sep.add_argument("--psd", default=None, help="comfyui-seethrough 用: 既存の多層 PSD パス")
    p_sep.add_argument("--workflow", default=None, help="comfyui-seethrough 用: ComfyUI API 形式ワークフロー JSON パス")
    p_sep.add_argument("--base-url", default=None, help="ComfyUI ベース URL")
    p_sep.add_argument("--comfy-image-node", default=None, help="ComfyUI LoadImage ノード ID（':' 区切り対応）")
    p_sep.add_argument("--comfy-seed-node", default=None, help="ComfyUI シードノード ID（':' 区切り対応）")
    p_sep.add_argument("--seed", type=int, default=None, help="SeeThrough 実行時のシード値")
    p_sep.add_argument(
        "--seethrough-quant",
        default="none",
        choices=["none", "nf4"],
        help="SeeThrough 量子化モード",
    )
    p_sep.add_argument(
        "--no-seethrough-offload",
        action="store_false",
        dest="seethrough_offload",
        default=True,
        help="SeeThrough の group_offload を無効化する",
    )
    p_sep.add_argument("--timeout", type=float, default=DEFAULT_COMFYUI_SEETHROUGH_TIMEOUT_SEC, help="SeeThrough / クラウド API タイムアウト秒数")
    p_sep.add_argument("--model", default=None, help="gemini-nanobanana3 用: 使用するモデル名")
    p_sep.add_argument("--api-key-env", default=None, help="gemini-nanobanana3 用: API キー環境変数名")
    p_sep.add_argument("--env-file", default=None, help="gemini-nanobanana3 用: .env ファイルパス")
    p_sep.add_argument("--expected-revision", type=int, default=None)

    p_lite = sub.add_parser("build-lite-diff", help="Step 4 Lite 原画固定＋局所 4 枚透過差分セット生成")
    p_lite.add_argument(
        "--provider",
        default="triptych",
        choices=list(LITE_PROVIDERS),
        help="Lite 差分生成プロバイダ",
    )
    p_lite.add_argument("--triptych", default=None, help="triptych 用: 横並び 3 コマ画像パス")
    p_lite.add_argument("--eyes-half", default=None, help="manual 用: 半目差分画像パス")
    p_lite.add_argument("--eyes-closed", default=None, help="manual 用: 閉じ目差分画像パス")
    p_lite.add_argument("--mouth-small", default=None, help="manual 用: 小開口差分画像パス")
    p_lite.add_argument("--mouth-wide", default=None, help="manual 用: 大開口差分画像パス")
    p_lite.add_argument("--eye-mask", default=None, help="任意の目編集マスク PNG パス")
    p_lite.add_argument("--mouth-mask", default=None, help="任意の口編集マスク PNG パス")
    p_lite.add_argument("--left-eye-rect", default=None, help="画面左目矩形 x,y,width,height")
    p_lite.add_argument("--right-eye-rect", default=None, help="画面右目矩形 x,y,width,height")
    p_lite.add_argument("--mouth-rect", default=None, help="口矩形 x,y,width,height")
    p_lite.add_argument("--wav", default=None, help="任意の PCM WAV ファイルパス（口パクタイムライン生成）")
    p_lite.add_argument(
        "--no-preview",
        action="store_false",
        dest="build_preview",
        default=True,
        help="WebP / HTML プレビュー生成をスキップする",
    )
    p_lite.add_argument("--strict-qa", action="store_true", help="3x3 独立性検品不合格時に終了コード 5 で失敗させる")
    p_lite.add_argument("--expected-revision", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI を実行し、stdout へ結果 JSON、stderr へ診断ログを出力する。"""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else 2

    try:
        store = ProjectStore(Path(args.workspace), args.owner, args.project)
        cmd = args.command
        result: dict[str, Any]

        if cmd == "inspect":
            data = store.load()
            result = {
                "success": True,
                "command": "inspect",
                "project": data,
                "projectDir": str(store.project_dir),
            }
        elif cmd == "init":
            crop = _parse_rect(args.crop) if args.crop else None
            result = run_init(
                store,
                image_path=args.image,
                name=args.name or args.project,
                crop=crop,
                back_image_path=args.back,
                remove_bg=bool(args.remove_bg),
            )
        elif cmd == "set-crop":
            result = run_set_crop(
                store,
                crop=_parse_rect(args.crop),
                expected_revision=args.expected_revision,
            )
        elif cmd == "detect-structure":
            result = run_detect_structure(
                store,
                require_model=bool(args.require_model),
                head_split_mode=args.head_split_mode,
                expected_revision=args.expected_revision,
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                env_file=args.env_file,
                timeout_sec=float(args.timeout),
                coord_space=args.coord_space,
            )
        elif cmd == "set-structure":
            anchors: dict[str, dict[str, int]] = {}
            if args.anchor_top:
                anchors["top"] = _parse_point(args.anchor_top)
            if args.anchor_right:
                anchors["rightTemple"] = _parse_point(args.anchor_right)
            if args.anchor_left:
                anchors["leftTemple"] = _parse_point(args.anchor_left)
            result = run_set_structure(
                store,
                face_rect=_parse_rect(args.face) if args.face else None,
                neck_pivot=_parse_point(args.neck_pivot) if args.neck_pivot else None,
                neck_split_y=args.neck_split_y,
                head_split_mode=args.head_split_mode,
                effect_anchors=anchors or None,
                expected_revision=args.expected_revision,
            )
        elif cmd == "generate-noface":
            result = run_generate_noface(
                store,
                engine=args.engine,
                expected_revision=args.expected_revision,
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                env_file=args.env_file,
                timeout_sec=float(args.timeout) if args.timeout is not None else None,
                workflow_path=args.workflow,
                comfy_image_node=args.comfy_image_node,
                comfy_prompt_node=args.comfy_prompt_node,
                comfy_seed_node=args.comfy_seed_node,
                seed=args.seed,
            )
        elif cmd == "retouch-noface":
            result = run_retouch_noface(
                store,
                tool=args.tool,
                strokes=parse_strokes(args.strokes),
                expected_revision=args.expected_revision,
            )
        elif cmd == "separate-layers":
            result = run_separate_layers(
                store,
                provider=args.provider,
                eyebrow_mode=args.eyebrow_mode,
                eyebrow_opacity=float(args.eyebrow_opacity),
                expected_revision=args.expected_revision,
                front_hair_image=args.front_hair_image,
                hair_mask=args.hair_mask,
                head_noface_image=args.head_noface_image,
                psd_path=args.psd,
                workflow_path=args.workflow,
                base_url=args.base_url,
                comfy_image_node=args.comfy_image_node,
                comfy_seed_node=args.comfy_seed_node,
                seed=args.seed,
                timeout_sec=float(args.timeout) if args.timeout is not None else None,
                seethrough_quant=args.seethrough_quant,
                seethrough_offload=bool(args.seethrough_offload),
                model=args.model,
                api_key_env=args.api_key_env,
                env_file=args.env_file,
            )
        elif cmd == "build-lite-diff":
            result = run_build_lite_diff(
                store,
                provider=args.provider,
                triptych_image=args.triptych,
                eyes_half_image=args.eyes_half,
                eyes_closed_image=args.eyes_closed,
                mouth_small_image=args.mouth_small,
                mouth_wide_image=args.mouth_wide,
                eye_mask=args.eye_mask,
                mouth_mask=args.mouth_mask,
                left_eye_rect=_parse_rect(args.left_eye_rect) if args.left_eye_rect else None,
                right_eye_rect=_parse_rect(args.right_eye_rect) if args.right_eye_rect else None,
                mouth_rect=_parse_rect(args.mouth_rect) if args.mouth_rect else None,
                wav_path=args.wav,
                build_preview=bool(args.build_preview),
                strict_qa=bool(args.strict_qa),
                expected_revision=args.expected_revision,
            )
        else:
            raise InvalidInputError(f"未定義のコマンドです: {cmd}")

        print(json.dumps(result, ensure_ascii=False))
        return EXIT_OK
    except StudioError as exc:
        print(f"[mascot_studio] {exc.code}: {exc.message}", file=sys.stderr)
        print(json.dumps(exc.to_dict(), ensure_ascii=False))
        return exc.exit_code
    except Exception as exc:
        err = StudioError("INTERNAL_ERROR", str(exc), EXIT_ERROR)
        print(f"[mascot_studio] INTERNAL_ERROR: {exc}", file=sys.stderr)
        print(json.dumps(err.to_dict(), ensure_ascii=False))
        return EXIT_ERROR
