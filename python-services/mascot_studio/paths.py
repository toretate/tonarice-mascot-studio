"""識別子検証およびパストラバーサル防止用パス解決ユーティリティ。"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .constants import IDENTIFIER_PATTERN
from .errors import SecurityPathError

_ID_RE = re.compile(IDENTIFIER_PATTERN)


def validate_identifier(value: str, label: str = "identifier") -> str:
    """識別子が許可文字種・長さ制約を満たすか検証する。"""
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise SecurityPathError(
            f"{label} の形式が不正です（半角英数字・_・- のみ 1〜64 文字）。",
            {"field": label, "value": str(value)},
        )
    return value


def resolve_within_root(root_dir: Path | str, *relative_parts: str) -> Path:
    """相対パス要素が許可ルート配下に収まることを realpath で検証して返す。"""
    root_real = Path(os.path.realpath(str(root_dir)))
    cleaned_parts: list[str] = []

    for part in relative_parts:
        if not isinstance(part, str) or not part:
            raise SecurityPathError("空のパス要素は指定できません。")
        if part.startswith(("/", "\\")) or ":" in part or "\x00" in part:
            raise SecurityPathError("絶対パス・ドライブ指定・UNC パスは許可されていません。", {"part": part})
        normalized = part.replace("\\", "/")
        segments = normalized.split("/")
        for seg in segments:
            if not seg or seg in (".", ".."):
                raise SecurityPathError("不正な相対パス要素が含まれています。", {"part": part})
            cleaned_parts.append(seg)

    candidate = root_real.joinpath(*cleaned_parts)
    candidate_real = Path(os.path.realpath(str(candidate)))

    root_norm = os.path.normcase(str(root_real))
    cand_norm = os.path.normcase(str(candidate_real))
    try:
        common = os.path.commonpath([root_norm, cand_norm])
    except ValueError as exc:
        raise SecurityPathError("異なるドライブやルートのパスは許可されていません。") from exc

    if common != root_norm:
        raise SecurityPathError(
            "許可ルート配下以外のパスへのアクセスが拒否されました。",
            {"root": str(root_real), "resolved": str(candidate_real)},
        )
    return candidate_real


def get_project_dir(workspace_root: Path | str, owner_id: str, project_id: str) -> Path:
    """所有者とプロジェクト ID から安全な作業ディレクトリを解決する。"""
    safe_owner = validate_identifier(owner_id, "ownerId")
    safe_project = validate_identifier(project_id, "projectId")
    return resolve_within_root(workspace_root, safe_owner, safe_project)
