/** ネイティブ <dialog> を用いたアクション／動的モーションのプロンプト詳細編集＆Cloud/ローカル LLM 相談ダイアログ。 */
import { getPresetMotionPrompt } from './action-presets.js';
import {
    getActionMotionConfig,
    getActionSavedIdea,
    getActionSavedPrompt,
    setActionSavedIdea,
    setActionSavedPrompt,
} from './state.js';

export function setupPromptDialog(stateManager, actions) {
    const dialog = document.getElementById('prompt-dialog');
    const titleEl = document.getElementById('prompt-dialog-title');
    const metaEl = document.getElementById('prompt-dialog-meta');
    const providerSelect = document.getElementById('prompt-llm-provider');
    const enhancerOption = providerSelect.querySelector('[value="qwen-image-21-enhancer"]');
    const modelWrap = document.getElementById('prompt-llm-model-wrap');
    const modelInput = document.getElementById('prompt-llm-model');
    const urlWrap = document.getElementById('prompt-llm-url-wrap');
    const urlInput = document.getElementById('prompt-llm-url');
    const ideaInput = document.getElementById('prompt-idea-input');
    const runBtn = document.getElementById('prompt-assist-run-btn');
    const loadPresetBtn = document.getElementById('prompt-load-preset-btn');
    const statusEl = document.getElementById('prompt-assist-status');
    const adviceBox = document.getElementById('prompt-assist-advice');
    const notesEl = document.getElementById('prompt-assist-notes');
    const recRow = document.getElementById('prompt-assist-rec-row');
    const recMetaEl = document.getElementById('prompt-assist-rec-meta');
    const applyRecBtn = document.getElementById('prompt-apply-rec-btn');
    const bodyInput = document.getElementById('prompt-body-input');
    const charCountEl = document.getElementById('prompt-char-count');
    const clearBtn = document.getElementById('prompt-clear-btn');
    const cancelBtn = document.getElementById('prompt-cancel-btn');
    const applyBtn = document.getElementById('prompt-apply-btn');
    const applySaveBtn = document.getElementById('prompt-apply-save-btn');

    let currentCtx = null; // { mode: 'motion' | 'pose', actionId: string }
    let latestRec = null;
    let consulting = false;

    // closedby="any" 非対応ブラウザ向けの外側クリックフォールバック
    if (dialog && !('closedBy' in HTMLDialogElement.prototype)) {
        const isOutside = (e) => {
            const r = dialog.getBoundingClientRect();
            return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        let downOutside = false;
        dialog.addEventListener('pointerdown', (e) => { downOutside = isOutside(e); });
        dialog.addEventListener('pointerup', (e) => {
            if (downOutside && isOutside(e) && !consulting) dialog.close();
        });
    }

    function updateProviderFields() {
        const isLocal = providerSelect.value === 'lmstudio' || providerSelect.value === 'ollama';
        urlWrap.hidden = !isLocal;
        modelWrap.hidden = providerSelect.value === enhancerOption.value;
        if (isLocal) {
            urlInput.placeholder = providerSelect.value === 'ollama'
                ? 'http://127.0.0.1:11434'
                : 'http://127.0.0.1:1234';
        }
    }

    function updateCharCount() {
        charCountEl.textContent = `${(bodyInput.value || '').length} / 8000 文字`;
    }

    function syncLlmInputsToState() {
        const { state } = stateManager;
        state.promptLlmProvider = providerSelect.value;
        state.promptLlmModel = modelInput.value.trim();
        state.promptLlmBaseUrl = urlInput.value.trim();
    }

    function applyDraftToManifest() {
        if (!currentCtx) return false;
        const { state } = stateManager;
        const { mode, actionId } = currentCtx;
        if (!state.manifest?.actions || !Object.hasOwn(state.manifest.actions, actionId)) return false;

        const nextPrompt = bodyInput.value;
        const nextIdea = ideaInput.value;
        setActionSavedPrompt(state.manifest, actionId, mode, nextPrompt);
        setActionSavedIdea(state.manifest, actionId, mode, nextIdea);
        if (mode === 'pose') {
            state.actionPromptDrafts.set(actionId, nextPrompt);
        }
        state.dirty = true;
        stateManager.notify('prompt-dialog-applied');
        return true;
    }

    providerSelect?.addEventListener('change', () => {
        updateProviderFields();
        syncLlmInputsToState();
    });
    modelInput?.addEventListener('input', syncLlmInputsToState);
    urlInput?.addEventListener('input', syncLlmInputsToState);
    bodyInput?.addEventListener('input', updateCharCount);

    function resolveI2vPoseLabels(actionId) {
        const { state } = stateManager;
        const m = state.manifest;
        const acts = m?.actions || {};
        const cfg = getActionMotionConfig(m, actionId);
        const startAct = acts[cfg.startActionId];
        const startLabel = startAct?.label || cfg.startActionId || '待機';
        let endLabel = '';
        if (cfg.endActionId === 'same') {
            endLabel = startLabel;
        } else if (cfg.endActionId && acts[cfg.endActionId]) {
            endLabel = acts[cfg.endActionId].label || cfg.endActionId;
        }
        return { startLabel, endLabel, hasLastFrame: Boolean(endLabel) };
    }

    loadPresetBtn?.addEventListener('click', () => {
        if (!currentCtx) return;
        const { state } = stateManager;
        const engine = state.motionProvider || 'comfyui';
        const { hasLastFrame } = resolveI2vPoseLabels(currentCtx.actionId);
        const presetText = getPresetMotionPrompt(currentCtx.actionId, engine, {
            hasLastFrame,
            durationSec: Number(state.motionVideoDuration || 5),
        });
        if (!presetText) return;
        bodyInput.value = presetText;
        updateCharCount();
        statusEl.textContent = 'プリセットの既定プロンプトを読み込みました。ここから編集または AI 相談で微調整できます。';
    });

    runBtn?.addEventListener('click', async () => {
        if (!currentCtx || consulting) return;
        const { state } = stateManager;
        syncLlmInputsToState();

        const act = state.manifest?.actions?.[currentCtx.actionId] || {};
        const targetEngine = currentCtx.mode === 'motion'
            ? (state.motionProvider || 'comfyui')
            : (state.poseProvider || state.aiProvider || 'gemini');

        consulting = true;
        runBtn.disabled = true;
        applyBtn.disabled = true;
        applySaveBtn.disabled = true;
        statusEl.textContent = `${providerSelect.selectedOptions[0]?.textContent || providerSelect.value} へ相談しています…`;
        adviceBox.hidden = true;
        recRow.hidden = true;
        latestRec = null;

        try {
            const poseMeta = currentCtx.mode === 'motion' && targetEngine === 'comfyui-i2v'
                ? resolveI2vPoseLabels(currentCtx.actionId)
                : { startLabel: '', endLabel: '' };
            const result = await actions.assistPrompt({
                mode: currentCtx.mode,
                actionId: currentCtx.actionId,
                label: act.label || currentCtx.actionId,
                idea: ideaInput.value.trim(),
                currentPrompt: bodyInput.value.trim(),
                targetEngine,
                durationSec: currentCtx.mode === 'motion' ? (state.motionVideoDuration || undefined) : undefined,
                characterName: state.mascotName || state.manifest?.name || '',
                ...(poseMeta.startLabel ? { startLabel: poseMeta.startLabel } : {}),
                ...(poseMeta.endLabel ? { endLabel: poseMeta.endLabel } : {}),
                llmProvider: providerSelect.value,
                llmModel: providerSelect.value === enhancerOption.value ? undefined : (modelInput.value.trim() || undefined),
                ...(providerSelect.value === enhancerOption.value ? { mascotId: state.selectedMascotId } : {}),
                llmBaseUrl: (providerSelect.value === 'lmstudio' || providerSelect.value === 'ollama')
                    ? (urlInput.value.trim() || undefined)
                    : undefined,
            });
            if (result?.prompt) {
                bodyInput.value = result.prompt;
                updateCharCount();
            }
            statusEl.textContent = `完了（${result.provider} / ${result.model}）`;
            notesEl.textContent = result.notesJa || 'プロンプトを生成しました。';
            adviceBox.hidden = false;

            if (currentCtx.mode === 'motion' && (result.recommendedDurationSec || result.recommendedExtractMode || result.recommendedLoop)) {
                latestRec = {
                    durationSec: result.recommendedDurationSec || null,
                    extractMode: result.recommendedExtractMode || null,
                    loop: result.recommendedLoop || null,
                };
                const parts = [];
                if (latestRec.durationSec) parts.push(`秒数: ${latestRec.durationSec}秒`);
                if (latestRec.extractMode) parts.push(`抽出: ${latestRec.extractMode}`);
                if (latestRec.loop) parts.push(`ループ: ${latestRec.loop}`);
                recMetaEl.textContent = `AI 推奨設定 — ${parts.join(' / ')}`;
                recRow.hidden = false;
            }
        } catch (err) {
            statusEl.textContent = `AI 相談エラー: ${err.message}`;
        } finally {
            consulting = false;
            runBtn.disabled = false;
            applyBtn.disabled = false;
            applySaveBtn.disabled = !state.selectedMascotId || state.busy;
        }
    });

    applyRecBtn?.addEventListener('click', () => {
        if (!latestRec || !currentCtx) return;
        const { state } = stateManager;
        if (latestRec.durationSec) state.motionVideoDuration = String(latestRec.durationSec);
        if (latestRec.extractMode) state.motionVideoExtractMode = latestRec.extractMode;
        const act = state.manifest?.actions?.[currentCtx.actionId];
        if (latestRec.loop && act?.sequence) {
            act.sequence.loop = latestRec.loop;
            state.dirty = true;
        }
        stateManager.notify('prompt-rec-applied');
        statusEl.textContent = 'AI の推奨設定（秒数・抽出方式等）を反映しました。';
    });

    clearBtn?.addEventListener('click', () => {
        bodyInput.value = '';
        updateCharCount();
    });

    cancelBtn?.addEventListener('click', () => {
        if (!consulting) dialog?.close();
    });

    applyBtn?.addEventListener('click', () => {
        if (consulting) return;
        if (applyDraftToManifest()) {
            actions.announce('プロンプトをアクションへ反映しました（「リグ保存」または生成開始時に永続保存されます）。');
        }
        dialog?.close();
    });

    applySaveBtn?.addEventListener('click', async () => {
        if (consulting) return;
        if (!applyDraftToManifest()) {
            dialog?.close();
            return;
        }
        dialog?.close();
        if (stateManager.state.selectedMascotId) {
            await actions.publishRig();
        }
    });

    return {
        open({ mode = 'motion', actionId }) {
            if (!dialog) return;
            const { state } = stateManager;
            const targetId = actionId || state.selectedAction;
            const act = state.manifest?.actions?.[targetId];
            if (!act) return;

            currentCtx = { mode: mode === 'pose' ? 'pose' : 'motion', actionId: targetId };
            latestRec = null;

            const modeLabel = currentCtx.mode === 'pose' ? '会話ポーズ' : '動的モーション';
            const engineLabel = currentCtx.mode === 'pose'
                ? (state.poseProvider || state.aiProvider || 'gemini')
                : (state.motionProvider || 'comfyui');
            const i2vSuffix = currentCtx.mode === 'motion' && engineLabel === 'comfyui-i2v'
                ? (() => {
                    const p = resolveI2vPoseLabels(targetId);
                    return p.endLabel ? ` / FL2VA (${p.startLabel} → ${p.endLabel})` : ` / I2VA (${p.startLabel})`;
                })()
                : '';
            titleEl.textContent = `${targetId} : ${modeLabel}プロンプト詳細設定`;
            metaEl.textContent = `表示名: ${act.label || targetId} / 生成方式: ${engineLabel}${i2vSuffix}`;

            const canEnhance = currentCtx.mode === 'pose' && state.rigSource === 'server' && Boolean(state.selectedMascotId);
            enhancerOption.hidden = !canEnhance;
            enhancerOption.disabled = !canEnhance;
            const previousProvider = state.promptLlmProvider || 'gemini';
            if (canEnhance && engineLabel === 'qwen-image-21') {
                providerSelect.value = enhancerOption.value;
            } else {
                providerSelect.value = previousProvider === enhancerOption.value ? 'gemini' : previousProvider;
            }
            modelInput.value = state.promptLlmModel || '';
            urlInput.value = state.promptLlmBaseUrl || '';
            updateProviderFields();

            const savedPrompt = getActionSavedPrompt(state.manifest, targetId, currentCtx.mode)
                || (currentCtx.mode === 'pose' ? (state.actionPromptDrafts.get(targetId) || '') : '');
            const savedIdea = getActionSavedIdea(state.manifest, targetId, currentCtx.mode);

            bodyInput.value = savedPrompt;
            ideaInput.value = savedIdea;
            updateCharCount();

            const hasPreset = currentCtx.mode === 'motion' && Boolean(getPresetMotionPrompt(targetId, state.motionProvider || 'comfyui'));
            loadPresetBtn.hidden = !hasPreset;

            statusEl.textContent = '';
            adviceBox.hidden = true;
            recRow.hidden = true;
            applySaveBtn.disabled = !state.selectedMascotId || state.busy;

            if (!dialog.open) dialog.showModal();
            ideaInput.focus();
        },
    };
}
