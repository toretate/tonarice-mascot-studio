"""構造化エラーおよび終了コード定義。"""

from __future__ import annotations

from typing import Any

from .constants import (
    EXIT_CLOUD_API_ERROR,
    EXIT_ERROR,
    EXIT_INVALID_INPUT,
    EXIT_MODEL_MISSING,
    EXIT_QA_FAILED,
    EXIT_REVISION_CONFLICT,
)


class StudioError(Exception):
    """CLI が標準出力へ構造化 JSON として返す基底例外。"""

    def __init__(
        self,
        code: str,
        message: str,
        exit_code: int = EXIT_ERROR,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """エラー情報を JSON シリアライズ可能な辞書へ変換する。"""
        payload: dict[str, Any] = {
            "success": False,
            "errorCode": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class InvalidInputError(StudioError):
    """引数不正・入力画像違反・既存重複などの入力エラー。"""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("INVALID_INPUT", message, EXIT_INVALID_INPUT, details)


class SecurityPathError(StudioError):
    """許可ルート外アクセスや不正な識別子に対するセキュリティエラー。"""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("INVALID_PATH", message, EXIT_INVALID_INPUT, details)


class RevisionConflictError(StudioError):
    """expected_revision 不一致による楽観ロック競合エラー。"""

    def __init__(self, expected: int, actual: int) -> None:
        super().__init__(
            "REVISION_CONFLICT",
            f"編集リビジョンが競合しました (expected={expected}, actual={actual})。",
            EXIT_REVISION_CONFLICT,
            {"expectedRevision": expected, "actualRevision": actual},
        )


class ModelMissingError(StudioError):
    """ローカルモデル未配置時に --require-model 指定で発生するエラー。"""

    def __init__(self, model_name: str, model_path: str) -> None:
        super().__init__(
            "MODEL_MISSING",
            f"ローカルモデルが見つかりません: {model_name} ({model_path})",
            EXIT_MODEL_MISSING,
            {"modelName": model_name, "expectedPath": model_path},
        )


class QaFailedError(StudioError):
    """自動検品スコアが閾値に達しなかった場合のエラー。"""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("QA_FAILED", message, EXIT_QA_FAILED, details)


class CloudApiError(StudioError):
    """クラウド AI API との通信エラーまたはタイムアウト。"""

    def __init__(
        self,
        provider: str,
        message: str,
        is_timeout: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        code = "CLOUD_API_TIMEOUT" if is_timeout else "CLOUD_API_ERROR"
        merged_details = {"provider": provider, **(details or {})}
        super().__init__(code, message, EXIT_CLOUD_API_ERROR, merged_details)
