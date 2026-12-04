"""スロットアタッチメント式リグ編集用の Headless CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .constants import EXIT_ERROR, EXIT_OK
from .errors import InvalidInputError, StudioError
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
