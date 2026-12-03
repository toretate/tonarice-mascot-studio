"""クラウド構造座標推定の後方互換ファサード（実体は structure_providers.py）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .constants import DEFAULT_CLOUD_TIMEOUT_SEC, DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL
from .http_client import JsonTransportFn as TransportFn
from .http_client import resolve_api_key as _resolve_keys
from .http_client import sanitize_secret
from .structure_providers import (
    GeminiStructureEstimator,
    OpenAiCompatibleStructureEstimator,
    create_structure_estimator,
)

__all__ = [
    "TransportFn",
    "estimate_structure_with_cloud",
    "estimate_structure_with_gemini",
    "estimate_structure_with_openai",
    "resolve_api_key",
    "sanitize_secret",
]


def resolve_api_key(provider: str, env_file: str | Path | None = None) -> str:
    """後方互換用: 指定プロバイダの必須 API キーを解決する。"""
    if provider == "gemini":
        return _resolve_keys(
            ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
            env_file=env_file,
            required=True,
            provider_label="Gemini",
        )
    if provider == "openai":
        return _resolve_keys(("OPENAI_API_KEY",), env_file=env_file, required=True, provider_label="OpenAI")
    return _resolve_keys((f"{provider.upper()}_API_KEY",), env_file=env_file, required=True, provider_label=provider)


def estimate_structure_with_gemini(
    norm_bgra: np.ndarray,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
    head_split_mode: str = "simple_split",
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """Gemini による構造座標推定（互換関数）。"""
    return GeminiStructureEstimator(
        api_key=api_key,
        model=model,
        timeout_sec=timeout_sec,
        transport=transport,
    ).estimate(norm_bgra, head_split_mode=head_split_mode)


def estimate_structure_with_openai(
    norm_bgra: np.ndarray,
    api_key: str,
    model: str = DEFAULT_OPENAI_MODEL,
    timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
    head_split_mode: str = "simple_split",
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """OpenAI による構造座標推定（互換関数）。"""
    return OpenAiCompatibleStructureEstimator(
        provider_id="openai",
        label="OpenAI",
        endpoint_url="https://api.openai.com/v1/chat/completions",
        model=model,
        api_key=api_key,
        strict_schema=True,
        coord_space="pixel",
        timeout_sec=timeout_sec,
        transport=transport,
    ).estimate(norm_bgra, head_split_mode=head_split_mode)


def estimate_structure_with_cloud(
    norm_bgra: np.ndarray,
    provider: str,
    model: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float = DEFAULT_CLOUD_TIMEOUT_SEC,
    head_split_mode: str = "simple_split",
    transport: TransportFn | None = None,
) -> dict[str, Any]:
    """指定プロバイダで構造座標推定を実行する（互換関数）。"""
    estimator = create_structure_estimator(
        provider=provider,
        model=model,
        env_file=env_file,
        timeout_sec=timeout_sec,
        transport=transport,
    )
    return estimator.estimate(norm_bgra, head_split_mode=head_split_mode)
