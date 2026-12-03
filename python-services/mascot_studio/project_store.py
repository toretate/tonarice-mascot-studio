"""project.json の読み書き・排他・世代管理・下流無効化を担うストア。"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .constants import NORMALIZED_HEIGHT, NORMALIZED_WIDTH, SCHEMA_VERSION, VIEWER_STAGE_HEIGHT, VIEWER_STAGE_WIDTH
from .errors import InvalidInputError, RevisionConflictError
from .locking import project_lock
from .paths import get_project_dir, resolve_within_root


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_initial_project_data(owner_id: str, project_id: str, name: str) -> dict[str, Any]:
    """新規 project.json の初期構造を生成する。"""
    return {
        "schemaVersion": SCHEMA_VERSION,
        "projectId": project_id,
        "ownerId": owner_id,
        "revision": 0,
        "lastGeneration": 0,
        "name": name,
        "targetMascotId": None,
        "targetOutfitId": None,
        "coordinateSystem": {
            "normalizedSize": {"width": NORMALIZED_WIDTH, "height": NORMALIZED_HEIGHT},
            "viewerStageSize": {"width": VIEWER_STAGE_WIDTH, "height": VIEWER_STAGE_HEIGHT},
            "fitMode": "contain",
            "rounding": "round",
            "cropToNormalized": None,
        },
        "originals": {"front": None, "back": None},
        "step1_normalize": {"stale": True},
        "step2_structure": {"stale": True},
        "step3_noface": {"stale": True},
        "step4_blinkLipsync": {"stale": True},
        "step5_recipes": {},
        "step6_actions": {},
        "updatedAt": _utc_now_iso(),
    }


class ProjectStore:
    """1 プロジェクトの work/<owner>/<project>/ 配下を安全に管理する。"""

    def __init__(self, workspace_root: Path | str, owner_id: str, project_id: str) -> None:
        self.workspace_root = Path(os.path.realpath(str(workspace_root)))
        self.owner_id = owner_id
        self.project_id = project_id
        self.project_dir = get_project_dir(self.workspace_root, owner_id, project_id)
        self.project_json_path = self.project_dir / "project.json"
        self.lock_path = self.project_dir / ".lock"

    @contextmanager
    def locked(self) -> Iterator[None]:
        """プロジェクト単位の排他ロック区間を提供する。"""
        with project_lock(self.lock_path):
            yield

    def exists(self) -> bool:
        """project.json が存在するか返す。"""
        return self.project_json_path.is_file()

    def load(self) -> dict[str, Any]:
        """project.json を読み込む。未作成時は InvalidInputError を送出する。"""
        if not self.project_json_path.is_file():
            raise InvalidInputError(
                f"プロジェクトが見つかりません: {self.owner_id}/{self.project_id}"
            )
        raw = self.project_json_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if data.get("schemaVersion") != SCHEMA_VERSION:
            raise InvalidInputError(
                f"未対応の schemaVersion です: {data.get('schemaVersion')}"
            )
        return data

    def assert_revision(self, data: dict[str, Any], expected_revision: int | None) -> None:
        """expected_revision 指定時、現在リビジョンと一致するか検証する。"""
        if expected_revision is None:
            return
        actual = int(data.get("revision", 0))
        if actual != expected_revision:
            raise RevisionConflictError(expected_revision, actual)

    def allocate_generation(self, data: dict[str, Any]) -> tuple[int, Path, str]:
        """新しい世代番号・物理ディレクトリ・相対パスを払い出す。"""
        gen_num = int(data.get("lastGeneration", 0)) + 1
        data["lastGeneration"] = gen_num
        rel_dir = f"generations/gen_{gen_num}"
        gen_dir = resolve_within_root(self.project_dir, "generations", f"gen_{gen_num}")
        gen_dir.mkdir(parents=True, exist_ok=True)
        return gen_num, gen_dir, rel_dir

    def cleanup_failed_generation(self, gen_num: int) -> None:
        """失敗した世代ディレクトリを破棄し、前世代の状態を汚さないようにする。"""
        gen_dir = resolve_within_root(self.project_dir, "generations", f"gen_{gen_num}")
        if gen_dir.exists():
            shutil.rmtree(gen_dir, ignore_errors=True)

    def mark_downstream_stale(self, data: dict[str, Any], from_step: int) -> None:
        """上流ステップ変更時に下流ステップの成果物を stale マークする。"""
        if from_step <= 1:
            data.setdefault("step2_structure", {})["stale"] = True
        if from_step <= 2:
            data.setdefault("step3_noface", {})["stale"] = True
        if from_step <= 3:
            data.setdefault("step4_blinkLipsync", {})["stale"] = True

    def save_atomic(self, data: dict[str, Any], bump_revision: bool = True) -> dict[str, Any]:
        """revision を進め、一時ファイル経由で project.json を原子保存する。"""
        self.project_dir.mkdir(parents=True, exist_ok=True)
        if bump_revision:
            data["revision"] = int(data.get("revision", 0)) + 1
        data["updatedAt"] = _utc_now_iso()

        encoded = (json.dumps(data, ensure_ascii=False, indent=4) + "\n").encode("utf-8")
        tmp_path = self.project_dir / f".project.json.{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp_path, "wb") as fp:
                fp.write(encoded)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(str(tmp_path), str(self.project_json_path))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return data

    def resolve_rel(self, rel_path: str) -> Path:
        """プロジェクト内相対パスを安全な絶対パスへ解決する。"""
        return resolve_within_root(self.project_dir, rel_path)
