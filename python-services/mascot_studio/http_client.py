"""外部 AI API・ローカル LLM ルータ向けの共通 HTTP 通信・認証キー解決モジュール。"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

from .errors import CloudApiError, InvalidInputError

JsonTransportFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any]]]
MultipartTransportFn = Callable[
    [str, dict[str, str], dict[str, str], list[tuple[str, str, str, bytes]], float],
    tuple[int, dict[str, Any]],
]
GetJsonTransportFn = Callable[[str, dict[str, str], float], tuple[int, dict[str, Any]]]
GetBytesTransportFn = Callable[[str, dict[str, str], float], tuple[int, bytes]]


def sanitize_secret(text: str, secret: str | None) -> str:
    """ログやエラー文字列から API キーおよび代表的なキー形式を取り除く。"""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(r"sk-[A-Za-z0-9_-]{10,}", "[REDACTED]", cleaned)
    cleaned = re.sub(r"AIza[A-Za-z0-9_-]{10,}", "[REDACTED]", cleaned)
    return cleaned


def _read_env_file_map(env_path: Path) -> dict[str, str]:
    """簡易 .env ファイルから KEY=VALUE を読み取る（コメント・クォート対応）。"""
    if not env_path.is_file():
        raise InvalidInputError(f"env-file が見つかりません: {env_path}")
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_api_key(
    env_keys: Sequence[str],
    env_file: str | Path | None = None,
    required: bool = True,
    provider_label: str = "",
) -> str:
    """環境変数または env_file から API キーを解決する（不要な場合は空文字を返す）。"""
    for env_name in env_keys:
        if not env_name:
            continue
        val = os.environ.get(env_name, "").strip()
        if val:
            return val

    if env_file is not None and env_keys:
        env_map = _read_env_file_map(Path(env_file))
        for env_name in env_keys:
            if not env_name:
                continue
            val = env_map.get(env_name, "").strip()
            if val:
                return val

    if not required:
        return ""

    keys_str = ", ".join(k for k in env_keys if k) or "(なし)"
    label = provider_label or "外部プロバイダ"
    raise InvalidInputError(
        f"{label} の API キーが設定されていません（環境変数 {keys_str} または --env-file を指定してください）。"
    )


def default_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: float,
) -> tuple[int, dict[str, Any]]:
    """標準ライブラリ urllib を用いて JSON POST を実行する。"""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 200))
        raw = resp.read().decode("utf-8")
        return status, (json.loads(raw) if raw.strip() else {})


def _encode_multipart_body(
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    """純 Python で multipart/form-data ボディと boundary を組み立てる。"""
    boundary = f"----MascotStudioBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")

    for field_name, filename, content_type, data in files:
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("ascii"))
        chunks.append(data)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def default_post_multipart(
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
    timeout_sec: float,
) -> tuple[int, dict[str, Any]]:
    """標準ライブラリ urllib を用いて multipart/form-data POST を実行する。"""
    body, content_type = _encode_multipart_body(fields, files)
    req_headers = {**headers, "Content-Type": content_type}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 200))
        raw = resp.read().decode("utf-8")
        return status, (json.loads(raw) if raw.strip() else {})


def default_get_json(
    url: str,
    headers: dict[str, str],
    timeout_sec: float,
) -> tuple[int, dict[str, Any]]:
    """標準ライブラリ urllib を用いて JSON GET を実行する。"""
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 200))
        raw = resp.read().decode("utf-8")
        return status, (json.loads(raw) if raw.strip() else {})


def default_get_bytes(
    url: str,
    headers: dict[str, str],
    timeout_sec: float,
) -> tuple[int, bytes]:
    """標準ライブラリ urllib を用いてバイナリ GET を実行する。"""
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 200))
        return status, resp.read()


def _execute_logged_request(
    provider: str,
    label: str,
    model: str,
    url: str,
    api_key: str,
    call_fn: Callable[[], tuple[int, Any]],
    quiet: bool = False,
) -> Any:
    """外部通信の前後ログを記録し、タイムアウト・接続エラー・HTTP エラーを分離捕捉する。"""
    safe_url = sanitize_secret(url, api_key)
    if not quiet:
        print(f"[cloud_http] request provider={provider} model={model} url={safe_url}", file=sys.stderr)
    t0 = time.monotonic()

    try:
        status, data = call_fn()
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        if not quiet:
            print(f"[cloud_http] response provider={provider} status={status} elapsedMs={elapsed_ms}", file=sys.stderr)
        return data
    except (TimeoutError, socket.timeout) as exc:
        print(f"[cloud_http] {label}との接続タイムアウト", file=sys.stderr)
        raise CloudApiError(provider, f"{label}との接続タイムアウト", is_timeout=True) from exc
    except urllib.error.HTTPError as exc:
        elapsed_ms = int(round((time.monotonic() - t0) * 1000))
        err_body = ""
        try:
            err_body = sanitize_secret(exc.read().decode("utf-8", errors="replace"), api_key)[:260]
        except Exception:
            err_body = ""
        print(
            f"[cloud_http] {label} API エラー status={exc.code} elapsedMs={elapsed_ms} body={err_body}",
            file=sys.stderr,
        )
        raise CloudApiError(
            provider,
            f"{label} API がエラー応答を返しました (HTTP {exc.code})。",
            details={"statusCode": exc.code, "bodySummary": err_body},
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            print(f"[cloud_http] {label}との接続タイムアウト", file=sys.stderr)
            raise CloudApiError(provider, f"{label}との接続タイムアウト", is_timeout=True) from exc
        print(f"[cloud_http] {label}との接続エラー", file=sys.stderr)
        raise CloudApiError(provider, f"{label}との接続エラー") from exc
    except ConnectionError as exc:
        print(f"[cloud_http] {label}との接続が切断されました。", file=sys.stderr)
        raise CloudApiError(provider, f"{label}との接続が切断されました。") from exc
    except json.JSONDecodeError as exc:
        print(f"[cloud_http] {label} API の JSON 解析に失敗しました", file=sys.stderr)
        raise CloudApiError(provider, f"{label} API の応答 JSON を解析できませんでした。") from exc


def post_json_with_logging(
    provider: str,
    label: str,
    model: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    api_key: str,
    timeout_sec: float,
    transport: JsonTransportFn | None = None,
) -> dict[str, Any]:
    """ログ・エラー分離付きで JSON POST を実行する。"""
    sender = transport or default_post_json
    return _execute_logged_request(
        provider=provider,
        label=label,
        model=model,
        url=url,
        api_key=api_key,
        call_fn=lambda: sender(url, headers, payload, timeout_sec),
    )


def post_multipart_with_logging(
    provider: str,
    label: str,
    model: str,
    url: str,
    headers: dict[str, str],
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
    api_key: str,
    timeout_sec: float,
    multipart_transport: MultipartTransportFn | None = None,
) -> dict[str, Any]:
    """ログ・エラー分離付きで multipart/form-data POST を実行する。"""
    sender = multipart_transport or default_post_multipart
    return _execute_logged_request(
        provider=provider,
        label=label,
        model=model,
        url=url,
        api_key=api_key,
        call_fn=lambda: sender(url, headers, fields, files, timeout_sec),
    )


def get_json_with_logging(
    provider: str,
    label: str,
    model: str,
    url: str,
    headers: dict[str, str],
    api_key: str,
    timeout_sec: float,
    transport: GetJsonTransportFn | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """ログ・エラー分離付きで JSON GET を実行する。"""
    sender = transport or default_get_json
    return _execute_logged_request(
        provider=provider,
        label=label,
        model=model,
        url=url,
        api_key=api_key,
        call_fn=lambda: sender(url, headers, timeout_sec),
        quiet=quiet,
    )


def get_bytes_with_logging(
    provider: str,
    label: str,
    model: str,
    url: str,
    headers: dict[str, str],
    api_key: str,
    timeout_sec: float,
    transport: GetBytesTransportFn | None = None,
) -> bytes:
    """ログ・エラー分離付きでバイナリ GET を実行する。"""
    sender = transport or default_get_bytes
    return _execute_logged_request(
        provider=provider,
        label=label,
        model=model,
        url=url,
        api_key=api_key,
        call_fn=lambda: sender(url, headers, timeout_sec),
    )
