/**
 * スタンドアロン mascot-editor の設定管理（Cloud AI プラグイン / Local LLM / ComfyUI）。
 * 設定値は workspace 配下の JSON ファイルに保存し、API キー等の秘密情報はマスクして返却する。
 */
import fs from 'node:fs';
import path from 'node:path';
import { HttpError } from './config.mjs';

const SETTINGS_FILENAME = '.studio-settings.json';
const CONNECTION_TIMEOUT_MS = 8000;

/**
 * Cloud AI プラグイン定義レジストリ。
 * 新しい Cloud AI プロバイダを追加する場合はここにプラグイン定義を追加する。
 */
export const CLOUD_AI_PLUGINS = [
    {
        id: 'gemini',
        name: 'Google Gemini',
        description: '立ち絵・表情・アクション生成およびプロンプト相談に利用します。',
        defaultBaseUrl: 'https://generativelanguage.googleapis.com',
        defaultModel: 'gemini-2.5-flash',
        defaultImageModel: 'gemini-2.5-flash-image',
        envKey: 'GEMINI_API_KEY',
        fields: [
            { key: 'apiKey', label: 'API キー', type: 'password', placeholder: 'AIza...', secret: true },
            { key: 'model', label: 'テキストモデル', type: 'text', placeholder: 'gemini-2.5-flash' },
            { key: 'imageModel', label: '画像生成モデル', type: 'text', placeholder: 'gemini-2.5-flash-image' },
        ],
    },
    {
        id: 'openai',
        name: 'OpenAI',
        description: 'プロンプト相談や外部画像生成に利用します。',
        defaultBaseUrl: 'https://api.openai.com/v1',
        defaultModel: 'gpt-4o-mini',
        defaultImageModel: 'gpt-image-2',
        envKey: 'OPENAI_API_KEY',
        fields: [
            { key: 'apiKey', label: 'API キー', type: 'password', placeholder: 'sk-...', secret: true },
            { key: 'baseUrl', label: '接続先 URL', type: 'url', placeholder: 'https://api.openai.com/v1' },
            { key: 'model', label: 'テキストモデル', type: 'text', placeholder: 'gpt-4o-mini' },
            { key: 'imageModel', label: '画像生成モデル', type: 'text', placeholder: 'gpt-image-2' },
        ],
    },
    {
        id: 'openrouter',
        name: 'OpenRouter',
        description: 'OpenRouter 経由で各種モデルを利用します。',
        defaultBaseUrl: 'https://openrouter.ai/api/v1',
        defaultModel: 'google/gemini-2.5-flash',
        envKey: 'OPENROUTER_API_KEY',
        fields: [
            { key: 'apiKey', label: 'API キー', type: 'password', placeholder: 'sk-or-...', secret: true },
            { key: 'baseUrl', label: '接続先 URL', type: 'url', placeholder: 'https://openrouter.ai/api/v1' },
            { key: 'model', label: 'モデル', type: 'text', placeholder: 'google/gemini-2.5-flash' },
        ],
    },
];

/** Local LLM プリセット定義。 */
export const LLM_PRESETS = [
    { id: 'ollama', name: 'Ollama', defaultBaseUrl: 'http://127.0.0.1:11434/v1', defaultModel: '' },
    { id: 'lmstudio', name: 'LM Studio', defaultBaseUrl: 'http://127.0.0.1:1234/v1', defaultModel: '' },
    { id: 'strata', name: 'Strata', defaultBaseUrl: 'http://127.0.0.1:8080/v1', defaultModel: '' },
    { id: 'custom', name: 'カスタム', defaultBaseUrl: '', defaultModel: '' },
];

/** 既定の設定オブジェクトを生成する。 */
export function createDefaultSettings() {
    const cloudAi = {};
    for (const plugin of CLOUD_AI_PLUGINS) {
        cloudAi[plugin.id] = {
            enabled: plugin.id === 'gemini',
            apiKey: '',
            baseUrl: plugin.defaultBaseUrl ?? '',
            model: plugin.defaultModel ?? '',
            imageModel: plugin.defaultImageModel ?? '',
        };
    }
    return {
        cloudAi,
        llm: {
            preset: 'ollama',
            baseUrl: 'http://127.0.0.1:11434/v1',
            apiKey: '',
            model: '',
        },
        comfyui: {
            baseUrl: 'http://127.0.0.1:8188',
            qwen21: {
                unet: 'qwen_image_2.1_int8_convrot.safetensors',
                clip: 'qwen3vl_8b_int8_convrot.safetensors',
                vae: 'qwen_image_2.1_vae_bf16.safetensors',
                lora: 'qwen_21\\p_qwen_image_2.1_8step_v0.1.safetensors',
            },
            minimax: {
                unet: 'minimax\\h3ErosMax_beta5_fp8.safetensors',
                clip: 'minimax\\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
                vae: 'minimax_h3_video_vae_int8_convrot.safetensors',
                lora: 'minimax\\minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors',
            },
        },
    };
}

/** 設定ファイルのパスを解決する。 */
export function resolveSettingsPath(workspaceDir) {
    return path.join(workspaceDir, SETTINGS_FILENAME);
}

/** 秘密情報をマスク表示用文字列に変換する。 */
function maskSecret(value) {
    const text = typeof value === 'string' ? value.trim() : '';
    if (!text) return '';
    if (text.length <= 8) return '****';
    return `${text.slice(0, 4)}...${text.slice(-4)}`;
}

/** URL 文字列を検証して末尾スラッシュを除去する。 */
function normalizeHttpUrl(rawUrl, allowEmpty = true) {
    const trimmed = typeof rawUrl === 'string' ? rawUrl.trim() : '';
    if (!trimmed) {
        if (allowEmpty) return '';
        throw new HttpError(400, '接続先 URL を入力してください。');
    }
    let parsed;
    try {
        parsed = new URL(trimmed);
    } catch {
        throw new HttpError(400, `不正な URL 形式です: ${trimmed}`);
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new HttpError(400, 'URL は http:// または https:// で始まる必要があります。');
    }
    return trimmed.replace(/\/+$/, '');
}

/** 保存済み設定を読み込む（存在しない場合は既定値を返す）。 */
export function loadSettings(workspaceDir) {
    const defaults = createDefaultSettings();
    const filePath = resolveSettingsPath(workspaceDir);
    if (!fs.existsSync(filePath)) {
        return defaults;
    }
    try {
        const raw = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
        if (!raw || typeof raw !== 'object') return defaults;

        for (const plugin of CLOUD_AI_PLUGINS) {
            const src = raw.cloudAi?.[plugin.id];
            if (src && typeof src === 'object') {
                defaults.cloudAi[plugin.id] = {
                    ...defaults.cloudAi[plugin.id],
                    enabled: Boolean(src.enabled ?? defaults.cloudAi[plugin.id].enabled),
                    apiKey: typeof src.apiKey === 'string' ? src.apiKey : '',
                    baseUrl: typeof src.baseUrl === 'string' ? src.baseUrl : defaults.cloudAi[plugin.id].baseUrl,
                    model: typeof src.model === 'string' ? src.model : defaults.cloudAi[plugin.id].model,
                    imageModel: typeof src.imageModel === 'string' ? src.imageModel : defaults.cloudAi[plugin.id].imageModel,
                };
            }
        }
        if (raw.llm && typeof raw.llm === 'object') {
            defaults.llm = {
                ...defaults.llm,
                preset: typeof raw.llm.preset === 'string' ? raw.llm.preset : defaults.llm.preset,
                baseUrl: typeof raw.llm.baseUrl === 'string' ? raw.llm.baseUrl : defaults.llm.baseUrl,
                apiKey: typeof raw.llm.apiKey === 'string' ? raw.llm.apiKey : '',
                model: typeof raw.llm.model === 'string' ? raw.llm.model : '',
            };
        }
        if (raw.comfyui && typeof raw.comfyui === 'object') {
            defaults.comfyui.baseUrl = typeof raw.comfyui.baseUrl === 'string'
                ? raw.comfyui.baseUrl
                : defaults.comfyui.baseUrl;
            for (const wfKey of ['qwen21', 'minimax']) {
                const wf = raw.comfyui[wfKey];
                if (wf && typeof wf === 'object') {
                    defaults.comfyui[wfKey] = {
                        unet: typeof wf.unet === 'string' ? wf.unet : defaults.comfyui[wfKey].unet,
                        clip: typeof wf.clip === 'string' ? wf.clip : defaults.comfyui[wfKey].clip,
                        vae: typeof wf.vae === 'string' ? wf.vae : defaults.comfyui[wfKey].vae,
                        lora: typeof wf.lora === 'string' ? wf.lora : defaults.comfyui[wfKey].lora,
                    };
                }
            }
        }
        return defaults;
    } catch {
        return defaults;
    }
}

/** クライアント返却用に秘密情報をマスクした設定ビューを返す。 */
export function sanitizeSettingsForClient(settings) {
    const cloudAi = {};
    for (const plugin of CLOUD_AI_PLUGINS) {
        const entry = settings.cloudAi?.[plugin.id] ?? {};
        cloudAi[plugin.id] = {
            enabled: Boolean(entry.enabled),
            apiKeySet: Boolean(entry.apiKey),
            apiKeyMasked: maskSecret(entry.apiKey),
            baseUrl: entry.baseUrl ?? plugin.defaultBaseUrl ?? '',
            model: entry.model ?? plugin.defaultModel ?? '',
            imageModel: entry.imageModel ?? plugin.defaultImageModel ?? '',
        };
    }
    return {
        plugins: CLOUD_AI_PLUGINS,
        llmPresets: LLM_PRESETS,
        cloudAi,
        llm: {
            preset: settings.llm?.preset ?? 'ollama',
            baseUrl: settings.llm?.baseUrl ?? '',
            apiKeySet: Boolean(settings.llm?.apiKey),
            apiKeyMasked: maskSecret(settings.llm?.apiKey),
            model: settings.llm?.model ?? '',
        },
        comfyui: settings.comfyui,
    };
}

/** 設定を更新して保存する。秘密情報は空文字なら既存値を維持し、clearApiKey=true で削除する。 */
export function saveSettings(workspaceDir, payload) {
    if (!payload || typeof payload !== 'object') {
        throw new HttpError(400, '設定データが不正です。');
    }
    const current = loadSettings(workspaceDir);
    const next = structuredClone(current);

    if (payload.cloudAi && typeof payload.cloudAi === 'object') {
        for (const plugin of CLOUD_AI_PLUGINS) {
            const incoming = payload.cloudAi[plugin.id];
            if (!incoming || typeof incoming !== 'object') continue;
            const target = next.cloudAi[plugin.id];
            if (typeof incoming.enabled === 'boolean') target.enabled = incoming.enabled;
            if (incoming.clearApiKey === true) {
                target.apiKey = '';
            } else if (typeof incoming.apiKey === 'string' && incoming.apiKey.trim()) {
                target.apiKey = incoming.apiKey.trim();
            }
            if (typeof incoming.baseUrl === 'string') {
                target.baseUrl = normalizeHttpUrl(incoming.baseUrl, true) || plugin.defaultBaseUrl || '';
            }
            if (typeof incoming.model === 'string') target.model = incoming.model.trim();
            if (typeof incoming.imageModel === 'string') target.imageModel = incoming.imageModel.trim();
        }
    }

    if (payload.llm && typeof payload.llm === 'object') {
        const incoming = payload.llm;
        if (typeof incoming.preset === 'string') {
            const validPreset = LLM_PRESETS.some((p) => p.id === incoming.preset);
            if (!validPreset) throw new HttpError(400, `未対応の LLM プリセットです: ${incoming.preset}`);
            next.llm.preset = incoming.preset;
        }
        if (typeof incoming.baseUrl === 'string') {
            next.llm.baseUrl = normalizeHttpUrl(incoming.baseUrl, true);
        }
        if (incoming.clearApiKey === true) {
            next.llm.apiKey = '';
        } else if (typeof incoming.apiKey === 'string' && incoming.apiKey.trim()) {
            next.llm.apiKey = incoming.apiKey.trim();
        }
        if (typeof incoming.model === 'string') {
            next.llm.model = incoming.model.trim();
        }
    }

    if (payload.comfyui && typeof payload.comfyui === 'object') {
        const incoming = payload.comfyui;
        if (typeof incoming.baseUrl === 'string') {
            next.comfyui.baseUrl = normalizeHttpUrl(incoming.baseUrl, false);
        }
        for (const wfKey of ['qwen21', 'minimax']) {
            const wf = incoming[wfKey];
            if (!wf || typeof wf !== 'object') continue;
            for (const field of ['unet', 'clip', 'vae', 'lora']) {
                if (typeof wf[field] === 'string') {
                    next.comfyui[wfKey][field] = wf[field].trim();
                }
            }
        }
    }

    fs.mkdirSync(workspaceDir, { recursive: true });
    fs.writeFileSync(resolveSettingsPath(workspaceDir), JSON.stringify(next, null, 2), 'utf-8');
    return next;
}

/** タイムアウト付き fetch ヘルパー。 */
async function fetchWithTimeout(url, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), CONNECTION_TIMEOUT_MS);
    try {
        return await fetch(url, { ...options, signal: controller.signal });
    } finally {
        clearTimeout(timer);
    }
}

/** 接続チェックを実行する（cloudAi / llm / comfyui）。 */
export async function testSettingsConnection(workspaceDir, payload) {
    const current = loadSettings(workspaceDir);
    const category = payload?.category;

    if (category === 'cloudAi') {
        const pluginId = payload?.pluginId;
        const plugin = CLOUD_AI_PLUGINS.find((p) => p.id === pluginId);
        if (!plugin) throw new HttpError(400, `未対応の Cloud AI プラグインです: ${pluginId}`);
        const saved = current.cloudAi[pluginId] ?? {};
        const apiKey = (typeof payload?.apiKey === 'string' && payload.apiKey.trim())
            ? payload.apiKey.trim()
            : saved.apiKey;
        if (!apiKey) {
            return { ok: false, message: `${plugin.name} の API キーが設定されていません。` };
        }
        const baseUrl = normalizeHttpUrl(payload?.baseUrl ?? saved.baseUrl ?? plugin.defaultBaseUrl, false);
        try {
            if (pluginId === 'gemini') {
                const res = await fetchWithTimeout(`${baseUrl}/v1beta/models?key=${encodeURIComponent(apiKey)}`);
                if (!res.ok) return { ok: false, message: `Gemini 接続エラー (HTTP ${res.status})` };
                return { ok: true, message: 'Gemini API に接続できました。' };
            }
            const res = await fetchWithTimeout(`${baseUrl}/models`, {
                headers: { Authorization: `Bearer ${apiKey}` },
            });
            if (!res.ok) return { ok: false, message: `${plugin.name} 接続エラー (HTTP ${res.status})` };
            return { ok: true, message: `${plugin.name} に接続できました。` };
        } catch (err) {
            return { ok: false, message: `${plugin.name} との接続エラー: ${err.message}` };
        }
    }

    if (category === 'llm') {
        const baseUrl = normalizeHttpUrl(payload?.baseUrl ?? current.llm.baseUrl, false);
        const apiKey = (typeof payload?.apiKey === 'string' && payload.apiKey.trim())
            ? payload.apiKey.trim()
            : current.llm.apiKey;
        const headers = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
        try {
            const res = await fetchWithTimeout(`${baseUrl}/models`, { headers });
            if (!res.ok) return { ok: false, message: `LLM 接続エラー (HTTP ${res.status})` };
            const data = await res.json().catch(() => ({}));
            const count = Array.isArray(data?.data) ? data.data.length : null;
            const suffix = count !== null ? `（モデル ${count} 件検出）` : '';
            return { ok: true, message: `LLM サーバーに接続できました${suffix}。` };
        } catch (err) {
            return { ok: false, message: `LLM サーバーとの接続エラー: ${err.message}` };
        }
    }

    if (category === 'comfyui') {
        const baseUrl = normalizeHttpUrl(payload?.baseUrl ?? current.comfyui.baseUrl, false);
        try {
            const res = await fetchWithTimeout(`${baseUrl}/system_stats`);
            if (!res.ok) return { ok: false, message: `ComfyUI 接続エラー (HTTP ${res.status})` };
            return { ok: true, message: 'ComfyUI に接続できました。' };
        } catch (err) {
            return { ok: false, message: `ComfyUI との接続エラー: ${err.message}` };
        }
    }

    throw new HttpError(400, '未対応の接続チェックカテゴリです。');
}

/** ComfyUI の /object_info から unet / clip / vae / lora の利用可能ファイル一覧を取得する。 */
export async function fetchComfyUiModels(workspaceDir, customBaseUrl = '') {
    const current = loadSettings(workspaceDir);
    const baseUrl = normalizeHttpUrl(customBaseUrl || current.comfyui.baseUrl, false);

    const extractChoices = (nodeInfo, fieldName) => {
        const raw = nodeInfo?.input?.required?.[fieldName]?.[0];
        return Array.isArray(raw) ? raw.filter((v) => typeof v === 'string') : [];
    };

    try {
        const [unetRes, clipRes, vaeRes, loraRes] = await Promise.all([
            fetchWithTimeout(`${baseUrl}/object_info/UNETLoader`),
            fetchWithTimeout(`${baseUrl}/object_info/CLIPLoader`),
            fetchWithTimeout(`${baseUrl}/object_info/VAELoader`),
            fetchWithTimeout(`${baseUrl}/object_info/LoraLoader`),
        ]);
        const [unetJson, clipJson, vaeJson, loraJson] = await Promise.all([
            unetRes.ok ? unetRes.json() : {},
            clipRes.ok ? clipRes.json() : {},
            vaeRes.ok ? vaeRes.json() : {},
            loraRes.ok ? loraRes.json() : {},
        ]);
        return {
            ok: true,
            unet: extractChoices(unetJson?.UNETLoader, 'unet_name'),
            clip: extractChoices(clipJson?.CLIPLoader, 'clip_name'),
            vae: extractChoices(vaeJson?.VAELoader, 'vae_name'),
            lora: extractChoices(loraJson?.LoraLoader, 'lora_name'),
        };
    } catch (err) {
        return {
            ok: false,
            message: `ComfyUI モデル一覧の取得に失敗しました: ${err.message}`,
            unet: [],
            clip: [],
            vae: [],
            lora: [],
        };
    }
}
