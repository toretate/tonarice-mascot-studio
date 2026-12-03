"""プロセス間の簡易排他ロック制御。"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .errors import StudioError
from .constants import EXIT_REVISION_CONFLICT


@contextmanager
def project_lock(lock_path: Path, timeout_sec: float = 10.0) -> Iterator[None]:
    """O_EXCL を用いた排他ロックを取得し、終了時に必ず解放する。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    fd: int | None = None

    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise StudioError(
                    "LOCK_TIMEOUT",
                    f"作業ロックの取得がタイムアウトしました: {lock_path.name}",
                    EXIT_REVISION_CONFLICT,
                )
            time.sleep(0.05)

    try:
        yield
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
