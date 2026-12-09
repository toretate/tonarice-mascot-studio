"""スロットアタッチメント式リグ編集用の Headless CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .constants import EXIT_ERROR, EXIT_OK
from .errors import InvalidInputError, StudioError
from .prompt_assistant import (
    SUPPORTED_PROMPT_LLM_PROVIDERS,
    SUPPORTED_PROMPT_MODES,
    assist_action_prompt,
)
from .slot_ai_pipeline import (
    build_slot_pose_prompt,
    enhance_slot_pose_prompt,
    generate_slot_action,
    generate_slot_emotion,
    generate_slot_noface_base,
    reextract_slot_actions,
    reextract_slot_emotions,
)
from .slot_motion_pipeline import (
    export_slot_video_kit,
    generate_slot_motion_action,
    import_slot_motion_video,
)
from .slot_rig_editor import (
    _load_raw_regions,
    init_empty_slot_rig,
    load_rig_manifest,
    repack_slot_rig,
    resynthesize_emotion_mouths,
    update_slot_rig_part,
)


def _parse_rect(raw: str) -> dict[str, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise InvalidInputError(f"矩形は 'x,y,w,h' 形式で指定してください: {raw}")
    try:
        x, y, w, h = [int(p) for p in parts]
    except ValueError as exc:
        raise InvalidInputError(f"矩形座標は整数で指定してください: {raw}") from exc
    return {"x": x, "y": y, "w": w, "h": h}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mascot_studio.slot_cli", description="スロットリグ編集 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="立ち絵 PNG から最小スロットリグを生成する")
    p_init.add_argument("--rig-dir", required=True, help="出力先 slot_rig ディレクトリ")
    p_init.add_argument("--base-image", required=True, help="立ち絵 PNG パス")
    p_init.add_argument("--name", default="", help="リグ名")
    p_init.add_argument("--face-rect", default=None, help="顔矩形 x,y,w,h")

    p_upd = sub.add_parser("update-part", help="単一リージョンを差し替え・追加して再パッキングする")
    p_upd.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_upd.add_argument("--region", required=True, help="対象リージョン名（例: joy/eyeOpen）")
    p_upd.add_argument("--image", required=True, help="入力 PNG パス")
    p_upd.add_argument("--canvas-pos", default=None, help="配置矩形 x,y,w,h")
    p_upd.add_argument("--emotion", default=None, help="紐づける感情 ID")
    p_upd.add_argument("--slot-kind", default=None, help="紐づける感情スロット種別")
    p_upd.add_argument("--action", default=None, help="紐づけるアクション ID")
    p_upd.add_argument("--action-label", default=None, help="アクション表示ラベル")
    p_upd.add_argument("--resynthesize-mouth", action="store_true", help="mouthOpen2 / mouthClose を再合成する")

    p_resyn = sub.add_parser("resynthesize-mouth", help="指定感情の口パク差分を再合成する")
    p_resyn.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_resyn.add_argument("--emotion", required=True, help="対象感情 ID")
    p_resyn.add_argument("--no-include-close", action="store_false", dest="include_close", default=True, help="閉口再合成を省略")

    p_repack = sub.add_parser("repack", help="現在の全リージョンを再パッキングする")
    p_repack.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")

    p_layers = sub.add_parser("separate-layers", help="立ち絵を透過 PNG レイヤーへ分解する")
    p_layers.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_layers.add_argument("--base-image", required=True, help="分解する立ち絵 PNG")
    p_layers.add_argument("--provider", default="local", choices=["local", "gemini-nanobanana3", "comfyui-seethrough"], help="レイヤー分離プロバイダ")
    p_layers.add_argument("--model", default=None, help="Gemini モデル名")
    p_layers.add_argument("--base-url", default=None, help="ComfyUI ベース URL")
    p_layers.add_argument("--seed", type=int, default=None, help="乱数シード")
    p_layers.add_argument("--seethrough-quant", default="none", choices=["none", "nf4"], help="SeeThrough 量子化設定")
    p_layers.add_argument("--no-seethrough-offload", action="store_false", dest="seethrough_offload", default=True, help="SeeThrough の offload を無効化")
    p_layers.add_argument("--timeout", type=float, default=None, help="プロバイダのタイムアウト秒数")
    p_layers.add_argument("--env-file", default=None, help="API キー参照用 .env パス")
    p_layers.add_argument("--retry-layer-phase", choices=["head_outfit", "arms", "legs", "torso"], help="未完了の Nano Banana 3 で再生成する工程")

    p_review = sub.add_parser("recheck-layer-attempt", help="保存済みの立ち絵と生成画像を再検品する")
    p_review.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_review.add_argument("--attempt-id", required=True, help="保存履歴 ID")

    p_gb = sub.add_parser("generate-base", help="立ち絵からのっぺらぼうベースと通常スロットを自動生成する")
    p_gb.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_gb.add_argument("--base-image", default=None, help="未初期化時の立ち絵 PNG パス")
    p_gb.add_argument("--style", default="auto", choices=["auto", "humanoid", "nonhuman_crt"], help="キャラクター種別")
    p_gb.add_argument("--provider", default="local", choices=["local", "gemini"], help="生成プロバイダ")
    p_gb.add_argument("--model", default=None, help="画像編集モデル名")
    p_gb.add_argument("--env-file", default=None, help="API キー参照用 .env パス")

    p_ge = sub.add_parser("generate-emotion", help="指定感情の 5 パーツを AI 生成＋抽出＋口パク再合成する")
    p_ge.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_ge.add_argument("--emotion", required=True, help="対象感情 ID")
    p_ge.add_argument("--label", default="", help="感情表示ラベル")
    p_ge.add_argument("--prompt", default="", help="追加指示プロンプト")
    p_ge.add_argument("--provider", default="gemini", choices=["local", "gemini"], help="生成プロバイダ")
    p_ge.add_argument("--model", default=None, help="画像編集モデル名")
    p_ge.add_argument("--env-file", default=None, help="API キー参照用 .env パス")

    p_reextract = sub.add_parser("reextract-emotions", help="保存済み AI 画像から表情パーツを再抽出する")
    p_reextract.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_reextract.add_argument("--emotion", action="append", help="対象感情 ID（複数指定可。省略時はすべて）")

    p_ga = sub.add_parser("generate-action", help="指定アクションベースを AI 生成・頭部整列・顔ロックする")
    p_ga.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_ga.add_argument("--action", required=True, help="対象アクション ID")
    p_ga.add_argument("--label", default="", help="アクション表示ラベル")
    p_ga.add_argument("--prompt", default="", help="ポーズ指示プロンプト")
    p_ga.add_argument("--mouth-set", default="auto", help="動作時口セット (auto または感情 ID)")
    p_ga.add_argument("--provider", default="gemini", choices=["local", "gemini", "qwen-image-21"], help="生成プロバイダ")
    p_ga.add_argument("--model", default=None, help="画像編集モデル名")
    p_ga.add_argument("--env-file", default=None, help="API キー参照用 .env パス")

    p_reextract_act = sub.add_parser("reextract-actions", help="保存済みアクション生画像からポーズを再整列・再登録する")
    p_reextract_act.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_reextract_act.add_argument("--action", action="append", help="対象アクション ID（複数指定可。省略時は idle 以外のすべて）")

    p_gma = sub.add_parser("generate-motion-action", help="動的モーション (sequence) を生成またはローカルキャッシュから再生成する")
    p_gma.add_argument("--bg-backend", choices=["auto", "comfyui", "onnx"], default="auto", help="背景除去バックエンド")
    p_gma.add_argument("--bg-model", choices=["toonout", "isnet-anime"], default="toonout", help="背景除去モデル")
    p_gma.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_gma.add_argument("--action", required=True, help="対象アクション ID（例: walk, spin, jump）")
    p_gma.add_argument("--label", default="", help="アクション表示ラベル")
    p_gma.add_argument("--prompt", default="", help="追加指示プロンプト")
    p_gma.add_argument("--provider", default="gemini-omni", choices=["gemini-omni", "comfyui", "comfyui-i2v", "gemini", "local"], help="生成プロバイダ")
    p_gma.add_argument("--model", default=None, help="モデル名")
    p_gma.add_argument("--env-file", default=None, help="API キー・接続先参照用 .env パス")
    p_gma.add_argument("--comfy-url", default=None, help="ComfyUI ベース URL（省略時は COMFYUI_BASE_URL または http://127.0.0.1:8188）")
    p_gma.add_argument("--comfy-workflow", default=None, help="ComfyUI 動画 API ワークフロー JSON パス")
    p_gma.add_argument("--start-action", default=None, help="I2V/FL2V の始点ポーズアクション ID（既定: idle）")
    p_gma.add_argument("--end-action", default=None, help="FL2V の終点ポーズアクション ID（空=I2V / same=始点と同じ / 任意ポーズ ID）")
    p_gma.add_argument("--reuse-raw", action="store_true", help="保存済みローカル動画・生シートから API 再課金なしで再生成する")
    p_gma.add_argument("--video-frames", type=int, default=12, help="動画から抽出するコマ数（既定: 12）")
    p_gma.add_argument("--video-aspect-ratio", default="9:16", choices=["9:16", "16:9"], help="動画アスペクト比")
    p_gma.add_argument("--video-resolution", default="720p", choices=["360p", "720p", "1080p", "4k"], help="動画解像度")
    p_gma.add_argument("--video-duration", type=int, default=None, help="動画秒数（3〜10 秒）")
    p_gma.add_argument("--video-extract-mode", default="auto", choices=["auto", "loop", "oneshot"], help="抽出方式")
    p_gma.add_argument("--start-sec", type=float, default=None, help="動画切り出し開始秒")
    p_gma.add_argument("--end-sec", type=float, default=None, help="動画切り出し終了秒")
    p_gma.add_argument("--fps", type=int, default=None, help="再生 FPS 上書き")
    p_gma.add_argument("--loop", default=None, choices=["cycle", "oneshot", "pingpong"], help="ループモード上書き")

    p_imv = sub.add_parser("import-motion-video", help="外部ツール生成動画やユーザー自作動画を sequence アクションへ取り込む")
    p_imv.add_argument("--bg-backend", choices=["auto", "comfyui", "onnx"], default="auto", help="背景除去バックエンド")
    p_imv.add_argument("--bg-model", choices=["toonout", "isnet-anime"], default="toonout", help="背景除去モデル")
    p_imv.add_argument("--comfy-url", default=None, help="背景除去用 ComfyUI ベース URL")
    p_imv.add_argument("--env-file", default=None, help="接続先参照用 .env パス")
    p_imv.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_imv.add_argument("--action", required=True, help="対象アクション ID")
    p_imv.add_argument("--video", required=True, help="入力動画ファイルパス")
    p_imv.add_argument("--label", default="", help="アクション表示ラベル")
    p_imv.add_argument("--video-frames", type=int, default=12, help="抽出するコマ数（既定: 12）")
    p_imv.add_argument("--video-extract-mode", default="auto", choices=["auto", "loop", "oneshot"], help="抽出方式")
    p_imv.add_argument("--start-sec", type=float, default=None, help="切り出し開始秒")
    p_imv.add_argument("--end-sec", type=float, default=None, help="切り出し終了秒")
    p_imv.add_argument("--fps", type=int, default=None, help="再生 FPS 上書き")
    p_imv.add_argument("--loop", default=None, choices=["cycle", "oneshot", "pingpong"], help="ループモード上書き")

    p_kit = sub.add_parser("export-video-kit", help="Google Flow / Gemini Web 手動生成用のリファレンス画像とプロンプト集を書き出す")
    p_kit.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_kit.add_argument("--out-dir", required=True, help="出力先ディレクトリ")
    p_kit.add_argument("--actions", default="walk,spin,jump", help="対象アクション ID（カンマ区切り）")
    p_kit.add_argument("--aspect-ratio", default="9:16", choices=["9:16", "16:9"], help="リファレンス画像のアスペクト比")

    p_preview = sub.add_parser("preview-pose-prompt", help="ポーズ生成に使う既定の最終プロンプトを取得する")
    p_preview.add_argument("--action", required=True, help="対象アクション ID")
    p_preview.add_argument("--prompt", default="", help="ポーズ指示プロンプト")

    p_assist = sub.add_parser("assist-prompt", help="Cloud AI またはローカル LLM に相談してアクション／モーション用プロンプトを作成・改善する")
    p_assist.add_argument("--rig-dir", help="Qwen Enhancer 用の基準立ち絵を含む slot_rig ディレクトリ")
    p_assist.add_argument("--mode", default="motion", choices=list(SUPPORTED_PROMPT_MODES), help="プロンプト種別 (motion / pose)")
    p_assist.add_argument("--action", required=True, help="対象アクション ID")
    p_assist.add_argument("--label", default="", help="アクション表示名（日本語）")
    p_assist.add_argument("--idea", default="", help="動きイメージ・改善要望")
    p_assist.add_argument("--current-prompt", default="", help="現在のプロンプト（改善ベース）")
    p_assist.add_argument("--target-engine", default="comfyui", help="生成エンジン (comfyui / gemini-omni / gemini / local)")
    p_assist.add_argument("--duration", type=int, default=None, help="動画秒数")
    p_assist.add_argument("--character-name", default="", help="マスコット名")
    p_assist.add_argument("--start-label", default="", help="I2V/FL2V 始点ポーズ名（任意）")
    p_assist.add_argument("--end-label", default="", help="FL2V 終点ポーズ名（指定時は FL2VA 形式で出力）")
    p_assist.add_argument("--llm-provider", default="gemini", choices=[*SUPPORTED_PROMPT_LLM_PROVIDERS, "qwen-image-21-enhancer"], help="相談先 LLM プロバイダ")
    p_assist.add_argument("--llm-model", default=None, help="相談先モデル名（任意）")
    p_assist.add_argument("--llm-base-url", default=None, help="ローカル LLM ベース URL（任意）")
    p_assist.add_argument("--env-file", default=None, help="API キー・接続先参照用 .env パス")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI を実行し、JSON 結果を stdout へ出力する。"""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else 2

    try:
        cmd = args.command
        rig_dir = Path(args.rig_dir) if hasattr(args, "rig_dir") and args.rig_dir else Path(".")
        result: dict[str, Any]

        if cmd == "init":
            manifest = init_empty_slot_rig(
                rig_dir,
                base_image_path=Path(args.base_image),
                name=args.name,
                face_rect=_parse_rect(args.face_rect) if args.face_rect else None,
            )
            result = {"success": True, "command": "init", "manifest": manifest}
        elif cmd == "update-part":
            res = update_slot_rig_part(
                rig_dir,
                region_name=args.region,
                image_path=Path(args.image),
                canvas_pos=_parse_rect(args.canvas_pos) if args.canvas_pos else None,
                emotion_id=args.emotion,
                slot_kind=args.slot_kind,
                action_id=args.action,
                action_label=args.action_label,
                resynthesize_mouth=bool(args.resynthesize_mouth),
            )
            result = {**res, "command": "update-part"}
        elif cmd == "resynthesize-mouth":
            res = resynthesize_emotion_mouths(
                rig_dir,
                emotion_id=args.emotion,
                include_close=bool(args.include_close),
            )
            result = {**res, "command": "resynthesize-mouth"}
        elif cmd == "repack":
            manifest = load_rig_manifest(rig_dir)
            raw_regions = _load_raw_regions(rig_dir, manifest)
            updated = repack_slot_rig(rig_dir, manifest, raw_regions)
            result = {"success": True, "command": "repack", "manifest": updated}
        elif cmd == "separate-layers":
            from .slot_layers_pipeline import separate_slot_layers

            result = separate_slot_layers(
                rig_dir,
                base_image_path=Path(args.base_image),
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
                seed=args.seed,
                seethrough_quant=args.seethrough_quant,
                seethrough_offload=bool(args.seethrough_offload),
                timeout_sec=args.timeout,
                env_file=args.env_file,
                retry_layer_phase=args.retry_layer_phase,
            )
        elif cmd == "recheck-layer-attempt":
            from .slot_layer_review import recheck_layer_attempt

            result = recheck_layer_attempt(rig_dir, args.attempt_id)
        elif cmd == "generate-base":
            res = generate_slot_noface_base(
                rig_dir,
                base_image_path=Path(args.base_image) if args.base_image else None,
                style=args.style,
                provider=args.provider,
                model=args.model,
                env_file=args.env_file,
            )
            result = {**res, "command": "generate-base"}
        elif cmd == "generate-emotion":
            res = generate_slot_emotion(
                rig_dir,
                emotion_id=args.emotion,
                label=args.label,
                prompt=args.prompt,
                provider=args.provider,
                model=args.model,
                env_file=args.env_file,
            )
            result = {**res, "command": "generate-emotion"}
        elif cmd == "reextract-emotions":
            res = reextract_slot_emotions(rig_dir, emotion_ids=args.emotion)
            result = {**res, "command": cmd}
        elif cmd == "reextract-actions":
            res = reextract_slot_actions(rig_dir, action_ids=args.action)
            result = {**res, "command": cmd}
        elif cmd == "generate-action":
            res = generate_slot_action(
                rig_dir,
                action_id=args.action,
                label=args.label,
                prompt=args.prompt,
                mouth_set=args.mouth_set,
                provider=args.provider,
                model=args.model,
                env_file=args.env_file,
            )
            result = {**res, "command": "generate-action"}
        elif cmd == "generate-motion-action":
            res = generate_slot_motion_action(
                rig_dir,
                action_id=args.action,
                label=args.label,
                prompt=args.prompt,
                provider=args.provider,
                model=args.model,
                env_file=args.env_file,
                comfy_url=args.comfy_url,
                comfy_workflow=args.comfy_workflow,
                start_action_id=args.start_action,
                end_action_id=args.end_action,
                reuse_raw=bool(args.reuse_raw),
                video_frames=int(args.video_frames),
                video_aspect_ratio=args.video_aspect_ratio,
                video_resolution=args.video_resolution,
                video_duration=args.video_duration,
                video_extract_mode=args.video_extract_mode,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                fps_override=args.fps,
                loop_override=args.loop,
                bg_backend=args.bg_backend,
                bg_model=args.bg_model,
            )
            result = {**res, "command": "generate-motion-action"}
        elif cmd == "import-motion-video":
            res = import_slot_motion_video(
                rig_dir,
                action_id=args.action,
                video_path=Path(args.video),
                label=args.label,
                video_frames=int(args.video_frames),
                video_extract_mode=args.video_extract_mode,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                fps_override=args.fps,
                loop_override=args.loop,
                bg_backend=args.bg_backend,
                bg_model=args.bg_model,
                comfy_url=args.comfy_url,
                env_file=args.env_file,
            )
            result = {**res, "command": "import-motion-video"}
        elif cmd == "export-video-kit":
            action_list = [a.strip() for a in str(args.actions).split(",") if a.strip()]
            res = export_slot_video_kit(
                rig_dir,
                out_dir=Path(args.out_dir),
                actions=action_list,
                aspect_ratio=args.aspect_ratio,
            )
            result = {**res, "command": "export-video-kit"}
        elif cmd == "preview-pose-prompt":
            result = {"success": True, "prompt": build_slot_pose_prompt(args.action, args.prompt)}
        elif cmd == "assist-prompt":
            if args.llm_provider == "qwen-image-21-enhancer":
                if args.mode != "pose" or not args.rig_dir:
                    raise InvalidInputError("Qwen Enhancer にはポーズ種別と基準立ち絵が必要です。")
                res = enhance_slot_pose_prompt(
                    rig_dir, action_id=args.action, label=args.label, idea=args.idea,
                    current_prompt=args.current_prompt, env_file=args.env_file,
                )
            else:
                res = assist_action_prompt(
                    mode=args.mode,
                    action_id=args.action,
                    label=args.label,
                    idea=args.idea,
                    current_prompt=args.current_prompt,
                    target_engine=args.target_engine,
                    duration_sec=args.duration,
                    character_name=args.character_name,
                    start_label=args.start_label,
                    end_label=args.end_label,
                    llm_provider=args.llm_provider,
                    llm_model=args.llm_model,
                    llm_base_url=args.llm_base_url,
                    env_file=args.env_file,
                )
            result = {**res, "command": "assist-prompt"}
        else:
            raise InvalidInputError(f"未定義のコマンドです: {cmd}")

        print(json.dumps(result, ensure_ascii=False))
        return EXIT_OK
    except StudioError as exc:
        print(f"[mascot_studio.slot_cli] {exc.code}: {exc.message}", file=sys.stderr)
        print(json.dumps(exc.to_dict(), ensure_ascii=False))
        return exc.exit_code
    except Exception as exc:
        err = StudioError("INTERNAL_ERROR", str(exc), EXIT_ERROR)
        print(f"[mascot_studio.slot_cli] INTERNAL_ERROR: {exc}", file=sys.stderr)
        print(json.dumps(err.to_dict(), ensure_ascii=False))
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
