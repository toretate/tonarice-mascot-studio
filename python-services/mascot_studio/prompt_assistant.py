"""アクション／動的モーション用の生成プロンプトを Cloud AI / ローカル LLM へ相談して作成・改善するモジュール。"""

from __future__ import annotations

import json
import os
import urllib.parse
from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LMSTUDIO_BASE_URL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
)
from .errors import CloudApiError, InvalidInputError
from .http_client import (
    GetJsonTransportFn,
    JsonTransportFn,
    get_json_with_logging,
    post_json_with_logging,
    resolve_api_key,
)
from .motion_video_provider import MOTION_VIDEO_PRESETS, build_minimax_h3_i2v_prompt, build_minimax_h3_prompt
from .structure_providers import _normalize_chat_completions_url, extract_json_object

SUPPORTED_PROMPT_LLM_PROVIDERS: tuple[str, ...] = (
    "gemini",
    "openai",
    "openrouter",
    "lmstudio",
    "ollama",
)
SUPPORTED_PROMPT_MODES: tuple[str, ...] = ("motion", "pose")
DEFAULT_PROMPT_ASSIST_TIMEOUT_SEC = 90.0


def _validate_local_base_url(raw_url: str, *, allow_non_loopback: bool = False) -> str:
    """ローカル LLM の接続先 URL を検証する（ユーザー入力経由ではループバックのみ許可）。"""
    cleaned = raw_url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise InvalidInputError(f"LLM 接続先 URL が不正です: {raw_url}")
    if not allow_non_loopback:
        host = parsed.hostname.lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise InvalidInputError("ローカル LLM の接続先には 127.0.0.1 または localhost を指定してください。")
    return cleaned.rstrip("/")


def _derive_models_url(chat_url: str) -> str:
    """/v1/chat/completions URL から /v1/models URL を導出する。"""
    normalized = _normalize_chat_completions_url(chat_url)
    if normalized.endswith("/chat/completions"):
        return normalized[: -len("/chat/completions")] + "/models"
    return normalized.rstrip("/") + "/models"


def _discover_local_model(
    provider: str,
    label: str,
    chat_url: str,
    *,
    timeout_sec: float = 10.0,
    get_transport: GetJsonTransportFn | None = None,
) -> str:
    """LM Studio / Ollama の /v1/models から利用可能な最初のモデル ID を自動取得する。"""
    models_url = _derive_models_url(chat_url)
    try:
        data = get_json_with_logging(
            provider=provider,
            label=label,
            model="models",
            url=models_url,
            headers={},
            api_key="",
            timeout_sec=min(10.0, timeout_sec),
            transport=get_transport,
        )
    except CloudApiError as exc:
        raise CloudApiError(
            provider,
            f"{label} からモデル一覧を取得できませんでした。{label} が起動しているか確認するか、モデル名を直接入力してください。",
        ) from exc

    items = data.get("data") if isinstance(data, dict) else None
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and str(item.get("id", "")).strip():
                return str(item["id"]).strip()
    models = data.get("models") if isinstance(data, dict) else None
    if isinstance(models, list):
        for item in models:
            if isinstance(item, dict) and str(item.get("name", "")).strip():
                return str(item["name"]).strip()
    raise InvalidInputError(
        f"{label} にロード済みのモデルが見つかりません。モデルをロードするかモデル名を明示してください。"
    )


def get_default_action_preset_prompt(
    action_id: str,
    *,
    mode: str = "motion",
    target_engine: str = "comfyui",
) -> str:
    """既知プリセット（walk / spin / jump 等）の既定プロンプトを返す（該当なしは空文字）。"""
    if mode != "motion":
        return ""
    if action_id not in MOTION_VIDEO_PRESETS:
        return ""
    if target_engine == "comfyui":
        return build_minimax_h3_prompt(action_id)
    if target_engine == "comfyui-i2v":
        return build_minimax_h3_i2v_prompt(action_id, has_last_frame=True)
    return str(MOTION_VIDEO_PRESETS[action_id].get("prompt_en", ""))


def _build_prompt_assist_messages(
    *,
    mode: str,
    action_id: str,
    label: str,
    idea: str,
    current_prompt: str,
    target_engine: str,
    duration_sec: int | None,
    character_name: str,
    start_label: str = "",
    end_label: str = "",
) -> tuple[str, str]:
    """プロンプト設計・改善用の system / user メッセージを構築する。"""
    if mode == "motion":
        eff_dur = duration_sec or (5 if target_engine in ("comfyui", "comfyui-i2v") else 4)
        if target_engine == "comfyui-i2v":
            has_last = bool(end_label.strip())
            if has_last:
                align_rule = (
                    "- Task mode: FL2VA (First-and-Last-Frame to Video, connecting Picture 1 at 0.00s to Picture 2 at "
                    f"{eff_dur:.2f}s).\n"
                    "- Line 1 of the final prompt MUST be EXACTLY:\n"
                    f"  `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {eff_dur:.2f}-second mark of the target video.`\n"
                    "- Follow the official FL2VA structure: first-frame state (Picture 1) -> observable intermediate body/limb/weight-shift transitions -> progressively narrowing differences -> clean landing on Picture 2.\n"
                    "- Do NOT repeat static descriptions of the two frames; focus on the continuous physical motion path between them in a SINGLE shot `[Shot 1]`.\n"
                )
            else:
                align_rule = (
                    "- Task mode: I2VA (Image-to-Video developing forward from Picture 1 at 0.00s).\n"
                    "- Line 1 of the final prompt MUST be EXACTLY:\n"
                    "  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`\n"
                    "- Follow the official I2VA structure: first-frame anchor (<Picture 1>) -> action onset -> continuous development -> result or settle in a SINGLE shot `[Shot 1]`.\n"
                )
            system_prompt = (
                "You are an official MiniMax-H3 I2VA / FL2VA Video Prompt Writer specialized in 2D anime desktop mascot animations.\n"
                "Follow the official MiniMax-H3 Video Prompt Writing Guide (T2VA / I2VA / FL2VA / L2VA) strictly.\n"
                f"{align_rule}"
                "- After Line 1, leave ONE blank line, then output the THREE official core fields separated by blank lines:\n"
                "  1. `integrated_multimodal_description: [Shot 1] 2D-animated, ...` (no timestamp on `[Shot 1]`, no camera cuts).\n"
                "  2. `overall_soundscape: N/A` (silent video for desktop mascot sprite extraction).\n"
                "  3. `non_diegetic_music: N/A` (no background music).\n"
                "- Use official MiniMax-H3 camera vocabulary in natural English: `The camera holds a static shot` (zero zoom, zero pan, zero tilt, zero camera shake).\n"
                "- Preserve the exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, proportions, and pure flat solid #FFFFFF white background (no floor, no shadows, no reflections, no text, no watermarks).\n"
                "- Keep the full body from head to shoes completely inside the frame at all times.\n"
                "- Do NOT assign speaker IDs `(S1)` or dialogue `<d>` unless explicitly requested.\n\n"
                "OUTPUT FORMAT: Return ONLY a single valid JSON object with these keys:\n"
                "{\n"
                '  "prompt": "the complete official MiniMax-H3 I2VA or FL2VA English prompt string",\n'
                '  "notesJa": "日本語で2〜4文の構成解説・I2V/FL2V向けに工夫したポイント",\n'
                '  "recommendedDurationSec": 3..10 integer (default 5 for MiniMax H3),\n'
                '  "recommendedExtractMode": "loop" or "oneshot",\n'
                '  "recommendedLoop": "cycle" or "oneshot" or "pingpong"\n'
                "}\n"
            )
        elif target_engine == "comfyui":
            system_prompt = (
                "You are an official MiniMax-H3 Full-Reference Mode Video Prompt Writer specialized in 2D anime desktop mascot animations.\n"
                "Follow the official MiniMax-H3 Full-Reference Mode Output Format Guide strictly.\n"
                "The final English prompt MUST consist of these EXACT six sections in this exact order (separated by blank lines):\n"
                "1. subject_definitions:\n"
                "   - Define <Subject 1> as the 2D anime character from <Picture 1> (preserving exact face, hairstyle, outfit, accessories, proportions, and crisp 2D anime line art).\n"
                "   - Define <Picture 1> as the opening and ending reference frame anchor of [Shot 1], showing <Subject 1> centered on a pure flat #FFFFFF white background.\n"
                "2. summary:\n"
                "   - One short English paragraph starting with `[keyframe completion + reference generation]` summarizing <Subject 1>'s motion and how <Picture 1> anchors the opening and closing pose.\n"
                "3. retention_analysis:\n"
                "   - One line for `<Subject 1> (appears in [Shot 1]): fully_preserved - ...`\n"
                "   - One line for `<Picture 1> ([Shot 1] first and final frame anchor): fully_preserved - ...`\n"
                "   - Use ONLY fixed official relationship markers (`fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`).\n"
                "4. detailed_description:\n"
                "   - Establish the visual style in 1-2 English sentences BEFORE `[Shot 1]`: crisp 2D-animated anime illustration style, pure flat solid #FFFFFF white background, completely even flat lighting, zero floor, zero shadows, zero reflections, zero text, zero watermarks.\n"
                "   - Then write a SINGLE continuous shot `[Shot 1]` (no timestamp on `[Shot 1]`, no camera cuts unless explicitly requested).\n"
                "   - Use official MiniMax-H3 camera vocabulary in natural English: `The camera holds a static shot` (zero zoom, zero pan, zero tilt, zero camera shake).\n"
                "   - Anchor the start with `the shot begins from <Picture 1>` and describe the full body motion explicitly step-by-step across the "
                f"{eff_dur}.00-second clip (anticipation -> main action -> follow-through/settle), ending cleanly on `<Picture 1>` (`settles cleanly back into the standing pose, scale, and composition established by <Picture 1>`).\n"
                "   - Keep the full body from head to shoes completely inside the frame at all times.\n"
                "   - For 360-degree spins/turns, explicitly enforce ONE continuous rotational direction passing through BOTH a clear right-facing profile and a clear left-facing profile, forbidding halfway reversal.\n"
                "   - For magical/visual effects or props, keep them compact and clean near <Subject 1> without darkening or filling the pure flat #FFFFFF white background so alpha matting stays clean.\n"
                "   - Do NOT assign speaker IDs `(S1)` or dialogue `<d>` unless the user explicitly asks for speech.\n"
                "5. overall_soundscape:\n"
                "   - Write `N/A` (silent video for desktop mascot sprite extraction).\n"
                "6. non_diegetic_music:\n"
                "   - Write `N/A` (no background music).\n\n"
                "OUTPUT FORMAT: Return ONLY a single valid JSON object with these keys:\n"
                "{\n"
                '  "prompt": "the complete 6-section MiniMax-H3 Full-Reference English prompt string",\n'
                '  "notesJa": "日本語で2〜4文の構成解説・MiniMax H3向けに工夫したポイント",\n'
                '  "recommendedDurationSec": 3..10 integer (default 5 for MiniMax H3),\n'
                '  "recommendedExtractMode": "loop" or "oneshot",\n'
                '  "recommendedLoop": "cycle" or "oneshot" or "pingpong"\n'
                "}\n"
            )
        else:
            engine_rules = (
                "- Target video model: Gemini Omni 1.2 Flash (First & Last Frame Interpolation).\n"
                "- Mention that the first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background, and return cleanly to the exact final pose.\n"
                f"- Structure a clear beat-by-beat timeline spanning 0.0s to {eff_dur}.0s.\n"
                if target_engine == "gemini-omni"
                else "- Target generator: 4x2 sprite-sheet / multi-frame 2D anime motion generator.\n"
                "- Describe clear progressive poses across 8 sequential frames that form a smooth motion.\n"
            )
            system_prompt = (
                "You are an expert prompt engineer for 2D anime desktop mascot animation.\n"
                "Your job is to craft or refine ONE production-ready English prompt for generating a clean character motion clip.\n"
                "STRICT TECHNICAL REQUIREMENTS for the generated English prompt:\n"
                f"{engine_rules}"
                "- Preserve the exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, and proportions of the reference character.\n"
                "- Camera MUST be 100% locked and static (zero zoom, zero pan, zero tilt).\n"
                "- Background MUST remain pure flat solid #FFFFFF white with NO floor, NO shadows, NO reflections, NO stage, NO text, and NO watermarks.\n"
                "- Keep the full body from head to shoes completely inside the frame at all times.\n"
                "- Silent video with no audio or music.\n"
                "- If the action involves spinning or turning 360 degrees, explicitly specify a single continuous direction (both clear right-facing and left-facing profiles) and forbid reversing halfway.\n"
                "- If the action involves magical effects or props, keep effects clean and compact around the character without flooding or darkening the white background so alpha matting (ToonOut) stays clean.\n"
                "OUTPUT FORMAT: Return ONLY a single valid JSON object with these keys:\n"
                "{\n"
                '  "prompt": "final English prompt string ready to send directly to the video generator",\n'
                '  "notesJa": "日本語で2〜4文の構成解説・工夫したポイント",\n'
                '  "recommendedDurationSec": 3..10 integer,\n'
                '  "recommendedExtractMode": "loop" or "oneshot",\n'
                '  "recommendedLoop": "cycle" or "oneshot" or "pingpong"\n'
                "}\n"
            )
    else:
        system_prompt = (
            "You are an expert prompt engineer for 2D anime desktop mascot static pose editing (Gemini image editing).\n"
            "Your job is to craft or refine ONE concise, vivid English pose prompt for generating an alternate upper/full-body pose while preserving the character's head/face orientation and art style.\n"
            "STRICT REQUIREMENTS for the generated English prompt:\n"
            "- Describe clear arm, hand, shoulder, torso, and posture changes suitable for a desktop mascot conversation reaction.\n"
            "- Keep the character facing the same direction as the base standing illustration, keeping the face clearly visible and unobstructed by hands or props.\n"
            "- Preserve exact 2D anime line art, outfit, colors, and proportions.\n"
            "- Pure flat white/transparent-friendly clean background with no text or extra characters.\n"
            "OUTPUT FORMAT: Return ONLY a single valid JSON object with these keys:\n"
            '{\n'
            '  "prompt": "final English pose prompt string",\n'
            '  "notesJa": "日本語で2〜3文のポーズ設計ポイント"\n'
            "}\n"
        )

    user_lines = [
        f"Mode: {'Dynamic motion video' if mode == 'motion' else 'Static conversation pose'}",
        f"Action ID: {action_id}",
        f"Action Label (Japanese): {label or action_id}",
    ]
    if character_name.strip():
        user_lines.append(f"Character Name: {character_name.strip()}")
    if mode == "motion":
        user_lines.append(f"Target Engine: {target_engine}")
        if start_label.strip():
            user_lines.append(f"Opening Pose (Picture 1): {start_label.strip()}")
        if end_label.strip():
            user_lines.append(f"Ending Pose (Picture 2): {end_label.strip()}")
        if duration_sec:
            user_lines.append(f"Desired Duration: {duration_sec}s")
    if idea.strip():
        user_lines.append(f"User's Idea / Feedback (Japanese or English):\n{idea.strip()}")
    if current_prompt.strip():
        user_lines.append(f"Current Prompt to Refine/Improve:\n{current_prompt.strip()}")
    else:
        user_lines.append("Current Prompt: (empty - create a fresh prompt from scratch)")
    user_lines.append("Return ONLY the JSON object.")
    return system_prompt, "\n\n".join(user_lines)


def _parse_assist_response(raw_text: str, *, mode: str, duration_sec: int | None) -> dict[str, Any]:
    """LLM の応答テキストからプロンプトと日本語解説・推奨パラメータを安全に抽出する。"""
    cleaned = raw_text.strip()
    if not cleaned:
        raise CloudApiError("llm", "AI から空の応答が返却されました。")

    parsed: dict[str, Any] | None = None
    try:
        parsed = extract_json_object(cleaned)
    except json.JSONDecodeError:
        parsed = None

    if parsed and str(parsed.get("prompt", "")).strip():
        prompt = str(parsed["prompt"]).strip()
        notes_ja = str(parsed.get("notesJa") or parsed.get("notes") or "").strip()
        rec_dur_raw = parsed.get("recommendedDurationSec")
        rec_dur = (
            max(2, min(15, int(round(float(rec_dur_raw)))))
            if isinstance(rec_dur_raw, (int, float))
            else (duration_sec if mode == "motion" else None)
        )
        rec_extract = str(parsed.get("recommendedExtractMode") or "").strip().lower()
        if rec_extract not in ("loop", "oneshot"):
            rec_extract = None
        rec_loop = str(parsed.get("recommendedLoop") or "").strip().lower()
        if rec_loop not in ("cycle", "oneshot", "pingpong"):
            rec_loop = None
        return {
            "prompt": prompt,
            "notesJa": notes_ja or "AI がプロンプトを作成しました。必要に応じて文言を微調整してください。",
            "recommendedDurationSec": rec_dur,
            "recommendedExtractMode": rec_extract,
            "recommendedLoop": rec_loop,
        }

    # JSON 形式でなかった場合は返答本文をそのままプロンプトとして救済する
    return {
        "prompt": cleaned,
        "notesJa": "AI の提案テキストをそのままプロンプト欄へ反映しました。必要に応じて微調整してください。",
        "recommendedDurationSec": duration_sec if mode == "motion" else None,
        "recommendedExtractMode": None,
        "recommendedLoop": None,
    }


def _call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    api_key: str,
    timeout_sec: float,
    transport: JsonTransportFn | None,
) -> str:
    """Gemini REST API (generateContent) へテキスト相談を送信する。"""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
        },
    }
    data = post_json_with_logging(
        provider="gemini",
        label="Gemini",
        model=model,
        url=url,
        headers=headers,
        payload=payload,
        api_key=api_key,
        timeout_sec=timeout_sec,
        transport=transport,
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
    except (KeyError, IndexError, TypeError) as exc:
        raise CloudApiError("gemini", "Gemini の応答からテキストを取得できませんでした。") from exc
    if not text.strip():
        raise CloudApiError("gemini", "Gemini から空の応答が返却されました。")
    return text


def _call_openai_compat_text(
    provider: str,
    label: str,
    endpoint_url: str,
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    api_key: str,
    timeout_sec: float,
    extra_headers: dict[str, str] | None = None,
    transport: JsonTransportFn | None = None,
) -> str:
    """OpenAI / OpenRouter / LM Studio / Ollama 互換の chat/completions へ送信する。"""
    url = _normalize_chat_completions_url(endpoint_url)
    headers: dict[str, str] = {"Content-Type": "application/json", **(extra_headers or {})}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    data = post_json_with_logging(
        provider=provider,
        label=label,
        model=model,
        url=url,
        headers=headers,
        payload=payload,
        api_key=api_key,
        timeout_sec=timeout_sec,
        transport=transport,
    )
    try:
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            text = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
        else:
            text = str(content or "")
    except (KeyError, IndexError, TypeError) as exc:
        raise CloudApiError(provider, f"{label} の応答からテキストを取得できませんでした。") from exc
    if not text.strip():
        raise CloudApiError(provider, f"{label} から空の応答が返却されました。")
    return text


def assist_action_prompt(
    *,
    mode: str = "motion",
    action_id: str,
    label: str = "",
    idea: str = "",
    current_prompt: str = "",
    target_engine: str = "comfyui",
    duration_sec: int | None = None,
    character_name: str = "",
    start_label: str = "",
    end_label: str = "",
    llm_provider: str = "gemini",
    llm_model: str | None = None,
    llm_base_url: str | None = None,
    env_file: str | Path | None = None,
    timeout_sec: float = DEFAULT_PROMPT_ASSIST_TIMEOUT_SEC,
    transport: JsonTransportFn | None = None,
    get_transport: GetJsonTransportFn | None = None,
) -> dict[str, Any]:
    """Cloud AI またはローカル LLM に相談して、アクション／動的モーション用の生成プロンプトを作成・改善する。"""
    if mode not in SUPPORTED_PROMPT_MODES:
        raise InvalidInputError(f"未対応のモードです: {mode}")
    provider = llm_provider.strip().lower()
    if provider not in SUPPORTED_PROMPT_LLM_PROVIDERS:
        raise InvalidInputError(f"未対応の相談先 LLM プロバイダです: {llm_provider}")

    system_prompt, user_prompt = _build_prompt_assist_messages(
        mode=mode,
        action_id=action_id,
        label=label,
        idea=idea,
        current_prompt=current_prompt,
        target_engine=target_engine,
        duration_sec=duration_sec,
        character_name=character_name,
        start_label=start_label,
        end_label=end_label,
    )

    resolved_model = (llm_model or "").strip()

    if provider == "gemini":
        used_model = resolved_model or DEFAULT_GEMINI_MODEL
        api_key = resolve_api_key(
            ("GEMINI_API_KEY", "GOOGLE_GENERATIVE_AI_API_KEY", "GOOGLE_API_KEY"),
            env_file=env_file,
            required=True,
            provider_label="Gemini",
        )
        raw_text = _call_gemini_text(
            system_prompt,
            user_prompt,
            model=used_model,
            api_key=api_key,
            timeout_sec=timeout_sec,
            transport=transport,
        )
    elif provider == "openai":
        used_model = resolved_model or DEFAULT_OPENAI_MODEL
        api_key = resolve_api_key(
            ("OPENAI_API_KEY",),
            env_file=env_file,
            required=True,
            provider_label="OpenAI",
        )
        raw_text = _call_openai_compat_text(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1/chat/completions",
            system_prompt,
            user_prompt,
            model=used_model,
            api_key=api_key,
            timeout_sec=timeout_sec,
            transport=transport,
        )
    elif provider == "openrouter":
        used_model = resolved_model or DEFAULT_OPENROUTER_MODEL
        api_key = resolve_api_key(
            ("OPENROUTER_API_KEY",),
            env_file=env_file,
            required=True,
            provider_label="OpenRouter",
        )
        raw_text = _call_openai_compat_text(
            "openrouter",
            "OpenRouter",
            DEFAULT_OPENROUTER_BASE_URL,
            system_prompt,
            user_prompt,
            model=used_model,
            api_key=api_key,
            timeout_sec=timeout_sec,
            extra_headers={"HTTP-Referer": "https://tonarice.local", "X-Title": "tonarice-mascot-studio"},
            transport=transport,
        )
    elif provider == "lmstudio":
        env_url = resolve_api_key(
            ("LMSTUDIO_BASE_URL", "LM_STUDIO_BASE_URL"),
            env_file=env_file,
            required=False,
            provider_label="LM Studio",
        )
        if llm_base_url and llm_base_url.strip():
            endpoint_url = _validate_local_base_url(llm_base_url, allow_non_loopback=False)
        elif env_url:
            endpoint_url = _validate_local_base_url(env_url, allow_non_loopback=True)
        else:
            endpoint_url = DEFAULT_LMSTUDIO_BASE_URL

        env_model = resolve_api_key(
            ("LMSTUDIO_MODEL", "LM_STUDIO_MODEL"),
            env_file=env_file,
            required=False,
            provider_label="LM Studio",
        )
        used_model = resolved_model or env_model or _discover_local_model(
            "lmstudio",
            "LM Studio",
            endpoint_url,
            timeout_sec=timeout_sec,
            get_transport=get_transport,
        )
        api_key = resolve_api_key(
            ("LMSTUDIO_API_KEY",),
            env_file=env_file,
            required=False,
            provider_label="LM Studio",
        )
        raw_text = _call_openai_compat_text(
            "lmstudio",
            "LM Studio",
            endpoint_url,
            system_prompt,
            user_prompt,
            model=used_model,
            api_key=api_key,
            timeout_sec=timeout_sec,
            transport=transport,
        )
    else:
        env_url = resolve_api_key(
            ("OLLAMA_BASE_URL",),
            env_file=env_file,
            required=False,
            provider_label="Ollama",
        )
        if llm_base_url and llm_base_url.strip():
            endpoint_url = _validate_local_base_url(llm_base_url, allow_non_loopback=False)
        elif env_url:
            endpoint_url = _validate_local_base_url(env_url, allow_non_loopback=True)
        else:
            endpoint_url = DEFAULT_OLLAMA_BASE_URL

        env_model = resolve_api_key(
            ("OLLAMA_MODEL",),
            env_file=env_file,
            required=False,
            provider_label="Ollama",
        )
        used_model = resolved_model or env_model or _discover_local_model(
            "ollama",
            "Ollama",
            endpoint_url,
            timeout_sec=timeout_sec,
            get_transport=get_transport,
        )
        raw_text = _call_openai_compat_text(
            "ollama",
            "Ollama",
            endpoint_url,
            system_prompt,
            user_prompt,
            model=used_model,
            api_key="",
            timeout_sec=timeout_sec,
            transport=transport,
        )

    parsed = _parse_assist_response(raw_text, mode=mode, duration_sec=duration_sec)
    return {
        "success": True,
        "mode": mode,
        "actionId": action_id,
        "provider": provider,
        "model": used_model,
        **parsed,
    }
