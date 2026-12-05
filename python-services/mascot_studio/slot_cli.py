"""スロットアタッチメント式リグ編集用の Headless CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .constants import EXIT_ERROR, EXIT_OK
from .errors import InvalidInputError, StudioError
from .slot_ai_pipeline import (
    generate_slot_action,
    generate_slot_emotion,
    generate_slot_noface_base,
    reextract_slot_actions,
    reextract_slot_emotions,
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
    p_ga.add_argument("--provider", default="gemini", choices=["local", "gemini"], help="生成プロバイダ")
    p_ga.add_argument("--model", default=None, help="画像編集モデル名")
    p_ga.add_argument("--env-file", default=None, help="API キー参照用 .env パス")

    p_reextract_act = sub.add_parser("reextract-actions", help="保存済みアクション生画像からポーズを再整列・再登録する")
    p_reextract_act.add_argument("--rig-dir", required=True, help="slot_rig ディレクトリ")
    p_reextract_act.add_argument("--action", action="append", help="対象アクション ID（複数指定可。省略時は idle 以外のすべて）")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI を実行し、JSON 結果を stdout へ出力する。"""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else 2

    try:
        rig_dir = Path(args.rig_dir)
        cmd = args.command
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
