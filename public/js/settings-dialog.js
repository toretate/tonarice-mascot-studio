/**
 * スタジオ設定ダイアログ UI（Cloud AI プラグイン / Local LLM / ComfyUI）。
 */
import {
    fetchComfyUiModels,
    fetchSettings,
    saveSettings,
    testSettingsConnection,
} from './api.js';

/** 文字列を HTML エスケープする。 */
function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

/** 設定ダイアログコントローラを作成する。 */
export function createSettingsDialogController() {
    const dialog = document.getElementById('settings-dialog');
    const openBtn = document.getElementById('settings-btn');
    const cancelBtn = document.getElementById('settings-cancel-btn');
    const saveBtn = document.getElementById('settings-save-btn');
    const statusText = document.getElementById('settings-status-text');
    const tabButtons = Array.from(document.querySelectorAll('[data-settings-tab]'));
    const panels = {
        cloud: document.getElementById('settings-panel-cloud'),
        llm: document.getElementById('settings-panel-llm'),
        comfyui: document.getElementById('settings-panel-comfyui'),
    };

    let currentSettings = null;
    let comfyModels = { unet: [], clip: [], vae: [], lora: [] };

    /** タブを切り替える。 */
    function switchTab(tabKey) {
        for (const btn of tabButtons) {
            const active = btn.dataset.settingsTab === tabKey;
            btn.setAttribute('aria-selected', active ? 'true' : 'false');
            btn.tabIndex = active ? 0 : -1;
        }
        for (const [key, panel] of Object.entries(panels)) {
            if (!panel) continue;
            panel.hidden = key !== tabKey;
        }
    }

    /** Cloud AI プラグインタブを描画する。 */
    function renderCloudPanel(settings) {
        const panel = panels.cloud;
        if (!panel) return;
        const plugins = settings.plugins || [];
        panel.innerHTML = plugins.map((plugin) => {
            const val = settings.cloudAi?.[plugin.id] || {};
            const fieldsHtml = (plugin.fields || []).map((field) => {
                const inputId = `cloud-${plugin.id}-${field.key}`;
                if (field.secret) {
                    const placeholder = val.apiKeySet
                        ? `設定済み (${val.apiKeyMasked}) - 変更する場合のみ入力`
                        : (field.placeholder || '');
                    return `
                        <label class="field-label" for="${inputId}">${escapeHtml(field.label)}</label>
                        <div class="row-inline">
                            <input id="${inputId}" type="password" class="text-input" data-cloud-plugin="${plugin.id}" data-cloud-field="${field.key}" placeholder="${escapeHtml(placeholder)}" autocomplete="off">
                            ${val.apiKeySet ? `<button type="button" class="btn-quiet btn-xs" data-clear-cloud-key="${plugin.id}">削除</button>` : ''}
                        </div>
                    `;
                }
                const currentVal = val[field.key] ?? '';
                return `
                    <label class="field-label" for="${inputId}">${escapeHtml(field.label)}</label>
                    <input id="${inputId}" type="${escapeHtml(field.type || 'text')}" class="text-input" data-cloud-plugin="${plugin.id}" data-cloud-field="${field.key}" value="${escapeHtml(currentVal)}" placeholder="${escapeHtml(field.placeholder || '')}">
                `;
            }).join('');

            return `
                <article class="settings-card" data-plugin-card="${plugin.id}">
                    <header class="settings-card-header">
                        <div>
                            <h2 class="pane-heading">${escapeHtml(plugin.name)}</h2>
                            <p class="sub-note">${escapeHtml(plugin.description || '')}</p>
                        </div>
                        <label class="row-inline">
                            <input type="checkbox" data-cloud-plugin="${plugin.id}" data-cloud-field="enabled" ${val.enabled ? 'checked' : ''}>
                            <span>有効</span>
                        </label>
                    </header>
                    <div class="settings-card-fields">${fieldsHtml}</div>
                    <footer class="settings-card-footer">
                        <button type="button" class="btn-quiet btn-xs" data-test-cloud="${plugin.id}">接続チェック</button>
                        <span class="sub-note settings-conn-result" data-conn-result="cloud-${plugin.id}" role="status"></span>
                    </footer>
                </article>
            `;
        }).join('');
    }

    /** Local LLM タブを描画する。 */
    function renderLlmPanel(settings) {
        const panel = panels.llm;
        if (!panel) return;
        const llm = settings.llm || {};
        const presets = settings.llmPresets || [];
        const optionsHtml = presets.map((p) => (
            `<option value="${escapeHtml(p.id)}" ${llm.preset === p.id ? 'selected' : ''}>${escapeHtml(p.name)}</option>`
        )).join('');
        const keyPlaceholder = llm.apiKeySet
            ? `設定済み (${llm.apiKeyMasked}) - 変更する場合のみ入力`
            : '必要な場合のみ入力 (例: sk-...)';

        panel.innerHTML = `
            <article class="settings-card">
                <header class="settings-card-header">
                    <div>
                        <h2 class="pane-heading">Local LLM / OpenAI 互換エンドポイント</h2>
                        <p class="sub-note">Ollama、LM Studio、Strata などのプリセットまたはカスタム URL を指定します。</p>
                    </div>
                </header>
                <div class="settings-card-fields">
                    <label class="field-label" for="llm-preset-select">プリセット</label>
                    <select id="llm-preset-select" class="text-input">${optionsHtml}</select>

                    <label class="field-label" for="llm-base-url">接続先 URL</label>
                    <input id="llm-base-url" type="url" class="text-input" value="${escapeHtml(llm.baseUrl || '')}" placeholder="http://127.0.0.1:11434/v1">

                    <label class="field-label" for="llm-api-key">API キー（任意）</label>
                    <div class="row-inline">
                        <input id="llm-api-key" type="password" class="text-input" placeholder="${escapeHtml(keyPlaceholder)}" autocomplete="off">
                        ${llm.apiKeySet ? '<button type="button" id="llm-clear-key-btn" class="btn-quiet btn-xs">削除</button>' : ''}
                    </div>

                    <label class="field-label" for="llm-model-input">モデル名</label>
                    <input id="llm-model-input" type="text" class="text-input" value="${escapeHtml(llm.model || '')}" placeholder="例: qwen2.5:14b / local-model">
                </div>
                <footer class="settings-card-footer">
                    <button type="button" id="test-llm-btn" class="btn-quiet btn-xs">接続チェック</button>
                    <span class="sub-note settings-conn-result" data-conn-result="llm" role="status"></span>
                </footer>
            </article>
        `;
    }

    /** ComfyUI タブを描画する。 */
    function renderComfyPanel(settings) {
        const panel = panels.comfyui;
        if (!panel) return;
        const comfy = settings.comfyui || {};
        const renderWorkflowFields = (wfKey, title) => {
            const wf = comfy[wfKey] || {};
            const fields = [
                { key: 'unet', label: 'UNet / Diffusion Model', listId: 'comfy-list-unet' },
                { key: 'clip', label: 'CLIP / Text Encoder', listId: 'comfy-list-clip' },
                { key: 'vae', label: 'VAE', listId: 'comfy-list-vae' },
                { key: 'lora', label: 'LoRA', listId: 'comfy-list-lora' },
            ];
            return `
                <article class="settings-card">
                    <header class="settings-card-header">
                        <h2 class="pane-heading">${escapeHtml(title)}</h2>
                    </header>
                    <div class="settings-card-fields">
                        ${fields.map((f) => `
                            <label class="field-label" for="comfy-${wfKey}-${f.key}">${f.label}</label>
                            <input id="comfy-${wfKey}-${f.key}" type="text" class="text-input" list="${f.listId}" data-comfy-wf="${wfKey}" data-comfy-field="${f.key}" value="${escapeHtml(wf[f.key] || '')}">
                        `).join('')}
                    </div>
                </article>
            `;
        };

        const renderDatalist = (id, items) => (
            `<datalist id="${id}">${(items || []).map((item) => `<option value="${escapeHtml(item)}"></option>`).join('')}</datalist>`
        );

        panel.innerHTML = `
            <article class="settings-card">
                <header class="settings-card-header">
                    <div>
                        <h2 class="pane-heading">ComfyUI サーバー接続</h2>
                        <p class="sub-note">接続チェックと ComfyUI 側のモデル一覧（unet / clip / vae / lora）取得を行います。</p>
                    </div>
                </header>
                <div class="settings-card-fields">
                    <label class="field-label" for="comfy-base-url">接続先 URL</label>
                    <input id="comfy-base-url" type="url" class="text-input" value="${escapeHtml(comfy.baseUrl || 'http://127.0.0.1:8188')}" placeholder="http://127.0.0.1:8188">
                </div>
                <footer class="settings-card-footer">
                    <div class="row-inline">
                        <button type="button" id="test-comfy-btn" class="btn-quiet btn-xs">接続チェック</button>
                        <button type="button" id="fetch-comfy-models-btn" class="btn-quiet btn-xs">ComfyUI からモデル一覧取得</button>
                    </div>
                    <span class="sub-note settings-conn-result" data-conn-result="comfyui" role="status"></span>
                </footer>
            </article>
            ${renderWorkflowFields('qwen21', 'Qwen Image 2.1 モデル設定')}
            ${renderWorkflowFields('minimax', 'MiniMax H3 モデル設定')}
            ${renderDatalist('comfy-list-unet', comfyModels.unet)}
            ${renderDatalist('comfy-list-clip', comfyModels.clip)}
            ${renderDatalist('comfy-list-vae', comfyModels.vae)}
            ${renderDatalist('comfy-list-lora', comfyModels.lora)}
        `;
    }

    /** ダイアログ全体を再描画する。 */
    function renderAll(settings) {
        currentSettings = settings;
        renderCloudPanel(settings);
        renderLlmPanel(settings);
        renderComfyPanel(settings);
    }

    /** 接続結果メッセージを表示する。 */
    function setConnResult(key, ok, message) {
        const el = dialog?.querySelector(`[data-conn-result="${key}"]`);
        if (!el) return;
        el.textContent = message;
        el.classList.toggle('is-ok', Boolean(ok));
        el.classList.toggle('is-error', !ok);
    }

    /** フォームから保存用ペイロードを収集する。 */
    function collectPayload() {
        const cloudAi = {};
        for (const plugin of (currentSettings?.plugins || [])) {
            const entry = {};
            const enabledEl = panels.cloud?.querySelector(`[data-cloud-plugin="${plugin.id}"][data-cloud-field="enabled"]`);
            if (enabledEl) entry.enabled = enabledEl.checked;
            for (const field of (plugin.fields || [])) {
                const inputEl = panels.cloud?.querySelector(`[data-cloud-plugin="${plugin.id}"][data-cloud-field="${field.key}"]`);
                if (!inputEl) continue;
                if (field.secret) {
                    if (inputEl.value.trim()) entry.apiKey = inputEl.value.trim();
                } else {
                    entry[field.key] = inputEl.value.trim();
                }
            }
            cloudAi[plugin.id] = entry;
        }

        const llm = {
            preset: document.getElementById('llm-preset-select')?.value || 'ollama',
            baseUrl: document.getElementById('llm-base-url')?.value.trim() || '',
            model: document.getElementById('llm-model-input')?.value.trim() || '',
        };
        const llmKey = document.getElementById('llm-api-key')?.value.trim();
        if (llmKey) llm.apiKey = llmKey;

        const comfyui = {
            baseUrl: document.getElementById('comfy-base-url')?.value.trim() || 'http://127.0.0.1:8188',
            qwen21: {},
            minimax: {},
        };
        for (const wfKey of ['qwen21', 'minimax']) {
            for (const field of ['unet', 'clip', 'vae', 'lora']) {
                const el = panels.comfyui?.querySelector(`[data-comfy-wf="${wfKey}"][data-comfy-field="${field}"]`);
                if (el) comfyui[wfKey][field] = el.value.trim();
            }
        }
        return { cloudAi, llm, comfyui };
    }

    /** ダイアログを開く。 */
    async function open() {
        if (!dialog) return;
        statusText.textContent = '読み込み中...';
        dialog.showModal();
        try {
            const settings = await fetchSettings();
            renderAll(settings);
            statusText.textContent = '';
        } catch (err) {
            statusText.textContent = err.message;
        }
    }

    if (openBtn) openBtn.addEventListener('click', open);
    if (cancelBtn) cancelBtn.addEventListener('click', () => dialog?.close());

    for (const btn of tabButtons) {
        btn.addEventListener('click', () => switchTab(btn.dataset.settingsTab));
    }

    // Cloud AI パネル内のイベント委譲
    panels.cloud?.addEventListener('click', async (event) => {
        const testBtn = event.target.closest('[data-test-cloud]');
        if (testBtn) {
            const pluginId = testBtn.dataset.testCloud;
            const apiKeyEl = panels.cloud.querySelector(`[data-cloud-plugin="${pluginId}"][data-cloud-field="apiKey"]`);
            const baseUrlEl = panels.cloud.querySelector(`[data-cloud-plugin="${pluginId}"][data-cloud-field="baseUrl"]`);
            setConnResult(`cloud-${pluginId}`, true, '確認中...');
            try {
                const res = await testSettingsConnection({
                    category: 'cloudAi',
                    pluginId,
                    apiKey: apiKeyEl?.value.trim() || '',
                    baseUrl: baseUrlEl?.value.trim() || '',
                });
                setConnResult(`cloud-${pluginId}`, res.ok, res.message);
            } catch (err) {
                setConnResult(`cloud-${pluginId}`, false, err.message);
            }
            return;
        }
        const clearBtn = event.target.closest('[data-clear-cloud-key]');
        if (clearBtn) {
            const pluginId = clearBtn.dataset.clearCloudKey;
            const saved = await saveSettings({ cloudAi: { [pluginId]: { clearApiKey: true } } });
            renderCloudPanel(saved);
            currentSettings = saved;
            statusText.textContent = `${pluginId} の API キーを削除しました。`;
        }
    });

    // LLM パネル内のイベント委譲
    panels.llm?.addEventListener('change', (event) => {
        if (event.target.id === 'llm-preset-select') {
            const presetId = event.target.value;
            const preset = (currentSettings?.llmPresets || []).find((p) => p.id === presetId);
            const urlInput = document.getElementById('llm-base-url');
            if (preset && urlInput && preset.id !== 'custom') {
                urlInput.value = preset.defaultBaseUrl || '';
            }
        }
    });

    panels.llm?.addEventListener('click', async (event) => {
        if (event.target.id === 'test-llm-btn') {
            const baseUrl = document.getElementById('llm-base-url')?.value.trim() || '';
            const apiKey = document.getElementById('llm-api-key')?.value.trim() || '';
            setConnResult('llm', true, '確認中...');
            try {
                const res = await testSettingsConnection({ category: 'llm', baseUrl, apiKey });
                setConnResult('llm', res.ok, res.message);
            } catch (err) {
                setConnResult('llm', false, err.message);
            }
        } else if (event.target.id === 'llm-clear-key-btn') {
            const saved = await saveSettings({ llm: { clearApiKey: true } });
            renderLlmPanel(saved);
            currentSettings = saved;
            statusText.textContent = 'LLM の API キーを削除しました。';
        }
    });

    // ComfyUI パネル内のイベント委譲
    panels.comfyui?.addEventListener('click', async (event) => {
        if (event.target.id === 'test-comfy-btn') {
            const baseUrl = document.getElementById('comfy-base-url')?.value.trim() || '';
            setConnResult('comfyui', true, '確認中...');
            try {
                const res = await testSettingsConnection({ category: 'comfyui', baseUrl });
                setConnResult('comfyui', res.ok, res.message);
            } catch (err) {
                setConnResult('comfyui', false, err.message);
            }
        } else if (event.target.id === 'fetch-comfy-models-btn') {
            const baseUrl = document.getElementById('comfy-base-url')?.value.trim() || '';
            setConnResult('comfyui', true, 'モデル一覧を取得中...');
            try {
                const res = await fetchComfyUiModels(baseUrl);
                if (res.ok) {
                    comfyModels = res;
                    const draft = collectPayload();
                    renderComfyPanel({ ...currentSettings, comfyui: draft.comfyui });
                    setConnResult(
                        'comfyui',
                        true,
                        `取得完了 (UNet:${res.unet.length}, CLIP:${res.clip.length}, VAE:${res.vae.length}, LoRA:${res.lora.length})`,
                    );
                } else {
                    setConnResult('comfyui', false, res.message || '取得に失敗しました。');
                }
            } catch (err) {
                setConnResult('comfyui', false, err.message);
            }
        }
    });

    // 保存ボタン
    saveBtn?.addEventListener('click', async () => {
        statusText.textContent = '保存中...';
        try {
            const payload = collectPayload();
            const saved = await saveSettings(payload);
            renderAll(saved);
            statusText.textContent = '設定を保存しました。';
        } catch (err) {
            statusText.textContent = err.message;
        }
    });

    return { open };
}
