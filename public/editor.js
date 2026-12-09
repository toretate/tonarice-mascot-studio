import {
    adoptSlotLayerResult,
    assistActionPrompt,
    cancelStudioJob,
    decodeImageFromUrl,
    fetchMascots,
    fetchSlotRig,
    fetchSlotLayers,
    fetchStudioJob,
    importMotionVideo,
    importSlotRigBundle,
    importSlotRigZip,
    initSlotRigFromMascot,
    previewPosePrompt,
    readLocalBundleFiles,
    resynthesizeMouth,
    saveBrowserOutfit,
    saveSlotRig,
    saveSlotLayers,
    startStudioJob,
    uploadSlotPart,
} from './js/api.js';
import {
    runActionGenerationBatch,
    runEmotionGenerationBatch,
    runMotionActionGenerationBatch,
} from './js/generation-batch.js';
import { createEmotionGalleryView } from './js/emotion-gallery.js';
import { setupFinalPosePromptDialog } from './js/final-pose-prompt-dialog.js';
import { setupPromptDialog } from './js/prompt-dialog.js';
import { createSettingsDialogController } from './js/settings-dialog.js';
import { setupSheetDialog } from './js/sheet-dialog.js';
import { renderStudioPanels } from './js/panels.js';
import { setupInspectorResize } from './js/inspector-resize.js';
import { StageRenderer } from './js/stage-renderer.js';
import { createEditorState } from './js/state.js';

const stateManager = createEditorState();
const { state } = stateManager;

const mascotSelect = document.getElementById('mascot-select');
const reloadBtn = document.getElementById('reload-btn');
const newMascotBtn = document.getElementById('new-mascot-btn');
const loginLink = document.getElementById('login-link');
const importBundleBtn = document.getElementById('import-bundle-btn');
const bundleInput = document.getElementById('bundle-input');
const dirtyBadge = document.getElementById('dirty-badge');
const saveRigBtn = document.getElementById('save-rig-btn');
const stageViewport = document.getElementById('stage-viewport');
const stageCanvas = document.getElementById('stage-canvas');
const stageSingle = document.getElementById('stage-single');
const layers3dPreview = document.getElementById('layers-3d-preview');
const layersPreviewControls = document.getElementById('layers-preview-controls');
const emotionGallery = document.getElementById('emotion-gallery');
const stageViewTabs = Array.from(document.querySelectorAll('[data-stage-view]'));
const leftPane = document.getElementById('left-pane');
const rightPane = document.getElementById('right-pane');
const stageEmpty = document.getElementById('stage-empty');
const jobBanner = document.getElementById('job-banner');
const jobBannerText = document.getElementById('job-banner-text');
const retryPollBtn = document.getElementById('retry-poll-btn');
const cancelJobBtn = document.getElementById('cancel-job-btn');
const closeJobBtn = document.getElementById('close-job-btn');
const statusEl = document.getElementById('status');
const telemetryEl = document.getElementById('stage-telemetry');

const sheetDialog = setupSheetDialog();
createSettingsDialogController();
setupInspectorResize(document.querySelector('.studio-workspace'), document.getElementById('inspector-resize'), rightPane);

function announce(message, isError = false) {
    state.statusMessage = message;
    state.statusError = isError;
    statusEl.textContent = message;
    statusEl.classList.toggle('error', isError);
}

function handleAuthRequired() {
    state.authRequired = true;
    loginLink.hidden = false;
}

const stageRenderer = new StageRenderer(stageCanvas, stateManager, (isDirty) => {
    state.dirty = isDirty;
    dirtyBadge.hidden = !state.dirty;
});
stageRenderer.start();

function activeOutfit(mascot) {
    const outfits = mascot?.assets?.outfits ?? [];
    return outfits.find((o) => o.id === mascot?.currentOutfitId) ?? outfits[0];
}

function selectedMascot() {
    return state.mascots.find((m) => m.id === state.selectedMascotId);
}

function syncToolbarAndShell() {
    mascotSelect.disabled = !state.mascotsLoaded || state.busy;
    reloadBtn.disabled = state.busy;
    newMascotBtn.disabled = state.busy;
    dirtyBadge.hidden = !state.dirty;
    saveRigBtn.disabled = state.busy || !state.rigLoaded || !state.selectedMascotId;

    const standingSaveBtn = document.getElementById('save');
    if (standingSaveBtn) {
        standingSaveBtn.disabled = state.busy || !state.mascotsLoaded || !state.sourceImage || (!state.selectedMascotId && !state.mascotName.trim());
    }

    const showEmpty = !(state.stageMode === 'crop' && state.sourceImage) && !(state.rigLoaded && state.manifest && state.sheetImage);
    const showGallery = state.stageView === 'gallery';
    const showLayerControls = state.step === 2 && Boolean(state.layersManifest);
    const show3dLayers = showLayerControls && !showGallery && state.layerPreviewMode === '3d';
    stageSingle.hidden = showGallery;
    stageCanvas.hidden = showGallery || show3dLayers;
    layers3dPreview.hidden = !show3dLayers;
    layersPreviewControls.hidden = !showLayerControls;
    for (const button of document.querySelectorAll('[data-layer-preview]')) {
        const selected = button.dataset.layerPreview === state.layerPreviewMode;
        button.classList.toggle('active', selected);
        button.setAttribute('aria-pressed', String(selected));
    }
    const depthSlider = document.getElementById('layer-depth-slider');
    if (depthSlider && document.activeElement !== depthSlider) depthSlider.value = String(state.layer3D.spacing);
    emotionGallery.hidden = !showGallery;
    stageEmpty.hidden = !showEmpty;
    if (showGallery) stageRenderer.stop();
    else stageRenderer.start();
    for (const tab of stageViewTabs) {
        const selected = tab.dataset.stageView === state.stageView;
        tab.setAttribute('aria-selected', String(selected));
        tab.tabIndex = selected ? 0 : -1;
    }
    leftPane.inert = rightPane.inert = state.busy;
    importBundleBtn.disabled = state.busy;

    stageViewport.classList.remove('bg-checker', 'bg-dark', 'bg-light');
    stageViewport.classList.add(`bg-${state.stageBg}`);

    for (const btn of document.querySelectorAll('[data-zoom]')) {
        btn.classList.toggle('active', Math.abs(Number(btn.dataset.zoom) - state.zoomPreset) < 0.01);
    }
    for (const btn of document.querySelectorAll('[data-stage-bg]')) {
        btn.classList.toggle('active', btn.dataset.stageBg === state.stageBg);
    }
    document.getElementById('toggle-blink-btn').setAttribute('aria-pressed', String(state.autoBlink));
    document.getElementById('toggle-talk-btn').setAttribute('aria-pressed', String(state.autoTalk));
    document.getElementById('toggle-breath-btn').setAttribute('aria-pressed', String(state.enableBreath));
    document.getElementById('toggle-cycle-btn').setAttribute('aria-pressed', String(state.autoCycle));
    document.getElementById('toggle-guides-btn').setAttribute('aria-pressed', String(state.showGuides));
    document.getElementById('toggle-onion-btn').setAttribute('aria-pressed', String(state.onionSkin));

    if (state.manifest) {
        telemetryEl.textContent = `${state.selectedEmotion} / ${state.selectedAction} · ${Math.round(state.zoomPreset * 100)}%`;
    } else if (state.crop) {
        telemetryEl.textContent = `切り抜き: ${state.crop.width}×${state.crop.height}`;
    } else {
        telemetryEl.textContent = '';
    }

    const job = state.activeJob;
    const queue = state.batchQueue;
    if (queue) {
        jobBanner.hidden = false;
        jobBanner.classList.remove('is-error');
        const id = queue.currentId;
        const index = queue.completed + queue.failedIds.length + 1;
        const detail = job?.progressText ? ` — ${job.progressText}` : '';
        jobBannerText.textContent = queue.cancelled
            ? '一括生成をキャンセルしています…'
            : id ? `一括生成 (${index}/${queue.total}): ${queue.currentLabel} (${id}) を生成中…${detail}`
                : `一括生成 (${index - 1}/${queue.total}): 次の項目を準備しています…`;
        retryPollBtn.hidden = closeJobBtn.hidden = true;
        cancelJobBtn.hidden = false;
        cancelJobBtn.disabled = queue.cancelled;
        return;
    }
    cancelJobBtn.disabled = false;
    if (!job) {
        jobBanner.hidden = true;
        retryPollBtn.hidden = true;
    } else {
        jobBanner.hidden = false;
        const isRunning = job.status === 'queued' || job.status === 'running';
        const isError = job.status === 'failed';
        jobBanner.classList.toggle('is-error', isError);
        jobBannerText.textContent = isError
            ? `AI 生成エラー: ${job.error || '失敗しました'}`
            : (job.progressText || 'AI 生成処理中…');
        retryPollBtn.hidden = !state.retryPollJobId || isRunning;
        cancelJobBtn.hidden = !isRunning;
        closeJobBtn.hidden = isRunning;
    }
}

async function applyServerRigPayload(payload) {
    if (!payload?.exists || !payload.manifest || !payload.sheetImageUrl) {
        state.rigLoaded = false;
        state.rigSource = null;
        state.manifest = null;
        state.sheetImage = null;
        state.sheetImageUrl = '';
        state.sheetImages = new Map();
        state.sheetUrls = {};
        state.cachedMotionSources = {};
        state.sheetBlob = null;
        return false;
    }
    const sheetUrls = payload.sheetUrls && typeof payload.sheetUrls === 'object'
        ? { main: payload.sheetImageUrl, ...payload.sheetUrls }
        : { main: payload.sheetImageUrl };
    const decodedEntries = await Promise.all(
        Object.entries(sheetUrls).map(async ([sid, url]) => {
            try {
                const img = await decodeImageFromUrl(url);
                return [sid, img];
            } catch {
                return [sid, null];
            }
        }),
    );
    const sheetMap = new Map();
    for (const [sid, img] of decodedEntries) {
        if (img) sheetMap.set(sid, img);
    }
    const sheetImg = sheetMap.get('main') || await decodeImageFromUrl(payload.sheetImageUrl);
    sheetMap.set('main', sheetImg);

    state.rigLoaded = true;
    state.rigSource = 'server';
    state.manifest = payload.manifest;
    state.sheetImage = sheetImg;
    state.sheetImageUrl = payload.sheetImageUrl;
    state.sheetImages = sheetMap;
    state.sheetUrls = sheetUrls;
    state.cachedMotionSources = payload.cachedMotionSources && typeof payload.cachedMotionSources === 'object'
        ? payload.cachedMotionSources
        : {};
    state.sheetBlob = null;
    state.dirty = false;
    const emotions = payload.manifest.emotions || {};
    for (const id of state.checkedEmotionIds) {
        if (!Object.hasOwn(emotions, id)) state.checkedEmotionIds.delete(id);
    }
    const emoKeys = Object.keys(emotions);
    if (emoKeys.length > 0 && !payload.manifest.emotions[state.selectedEmotion]) {
        state.selectedEmotion = emoKeys[0];
    }
    const actionEntries = payload.manifest.actions || {};
    for (const id of state.checkedActionIds) {
        if (!Object.hasOwn(actionEntries, id)) state.checkedActionIds.delete(id);
    }
    const actKeys = Object.keys(actionEntries);
    if (actKeys.length > 0 && !payload.manifest.actions[state.selectedAction]) {
        state.selectedAction = actKeys[0];
    }
    return true;
}

const actions = {
    announce,

    async loadStandingUrl(url, heading) {
        const img = await decodeImageFromUrl(url);
        state.sourceImage = img;
        state.sourceImageUrl = url;
        state.crop = { x: 0, y: 0, width: img.naturalWidth, height: img.naturalHeight };
        state.operationId = undefined;
        if (state.step === 1 && !state.rigLoaded) {
            state.stageMode = 'crop';
        }
        announce(heading);
        stateManager.notify('standing-loaded');
    },

    async openStandingFile(file) {
        if (state.busy) return;
        if (!['image/png', 'image/webp', 'image/jpeg'].includes(file.type)) {
            announce('PNG・WebP・JPEG のいずれかを選択してください。', true);
            return;
        }
        const url = URL.createObjectURL(file);
        try {
            await actions.loadStandingUrl(url, `${file.name} を立ち絵として開きました。`);
            state.stageMode = 'crop';
            state.stageView = 'single';
            stateManager.notify('open-standing-file');
        } catch {
            announce('立ち絵画像を開けませんでした。', true);
        }
    },

    updateCropField(axis, val) {
        if (!state.sourceImage || !state.crop || !Number.isFinite(val)) return;
        const maxW = state.sourceImage.naturalWidth;
        const maxH = state.sourceImage.naturalHeight;
        const next = { ...state.crop };
        if (axis === 'x') next.x = Math.max(0, Math.min(maxW - 1, Math.round(val)));
        if (axis === 'y') next.y = Math.max(0, Math.min(maxH - 1, Math.round(val)));
        next.width = Math.max(1, Math.min(maxW - next.x, Math.round(axis === 'width' ? val : next.width)));
        next.height = Math.max(1, Math.min(maxH - next.y, Math.round(axis === 'height' ? val : next.height)));
        state.crop = next;
        state.operationId = undefined;
        stateManager.notify('crop-input');
    },

    resetCrop() {
        if (!state.sourceImage) return;
        state.crop = { x: 0, y: 0, width: state.sourceImage.naturalWidth, height: state.sourceImage.naturalHeight };
        state.operationId = undefined;
        stateManager.notify('crop-reset');
    },

    async saveStandingOutfit() {
        if (state.busy || !state.sourceImage || !state.crop) return;
        state.busy = true;
        stateManager.notify('busy');
        announce('共有フォルダへ立ち絵を保存しています…');
        try {
            const current = activeOutfit(selectedMascot());
            state.operationId ??= crypto.randomUUID();
            const body = new FormData();
            body.set('operationId', state.operationId);
            body.set('mascotId', state.selectedMascotId);
            body.set('name', state.mascotName);
            body.set('expectedOutfitId', current?.id ?? '');
            body.set('expectedOutfitPath', current?.path ?? '');
            body.set('image', await stageRenderer.exportCroppedPngBlob(), 'outfit.png');
            const res = await saveBrowserOutfit(body, handleAuthRequired);
            await loadMascots(res.mascotId, { keepCropMode: true });
            announce('立ち絵を保存しました。次は右パネルの「のっぺらぼうベースを自動生成」を押してください。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('idle');
        }
    },

    async initRigFromMascot() {
        if (!state.selectedMascotId || state.busy) return;
        state.busy = true;
        stateManager.notify('busy');
        announce('立ち絵から最小スロットリグを生成しています…');
        try {
            const payload = await initSlotRigFromMascot(state.selectedMascotId, '', handleAuthRequired);
            await applyServerRigPayload(payload);
            state.stageMode = 'rig';
            announce('スロットリグを初期化しました。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('rig-init');
        }
    },

    async runSeparateLayers({ provider = 'local', model = '', seed = '', seethroughQuant = 'none', retryLayerPhase = '' } = {}) {
        if (!state.selectedMascotId || !state.rigLoaded || state.busy) return;
        await actions.startAiJob({ kind: 'separate-layers', provider, model, seed, seethroughQuant, retryLayerPhase, sourceImagePath: activeOutfit(selectedMascot())?.path || '' });
    },

    async refreshSlotLayers({ provider = '', showStage = false } = {}) {
        const mascotId = state.selectedMascotId;
        if (!mascotId) return;
        const result = await fetchSlotLayers(mascotId, handleAuthRequired, provider);
        if (state.selectedMascotId !== mascotId) return;
        state.layersManifest = result.manifest;
        state.layerImages = result.images;
        state.layerResults = result.results;
        state.layerPreviewProvider = result.previewProvider || '';
        if (!result.manifest?.layers?.some((layer) => layer.id === state.selectedLayerId)) {
            state.selectedLayerId = result.manifest?.layers?.[0]?.id || '';
        }
        state.soloLayerId = '';
        state.soloLayerGroupId = '';
        if (showStage) {
            state.stageMode = 'layers';
            state.stageView = 'single';
        }
        stateManager.notify('layers-loaded');
    },

    async previewLayerResult(provider = '') {
        if (!state.selectedMascotId || state.busy || state.layerAdopting) return;
        state.layerAdopting = true;
        stateManager.notify('layer-adopting');
        try {
            await actions.refreshSlotLayers({ provider, showStage: true });
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.layerAdopting = false;
            stateManager.notify('layer-adopting');
        }
    },

    async adoptLayerResult(provider) {
        const mascotId = state.selectedMascotId;
        if (!mascotId || state.busy || state.layerAdopting) return;
        state.layerAdopting = true;
        stateManager.notify('layer-adopting');
        try {
            await adoptSlotLayerResult(mascotId, provider, handleAuthRequired);
            if (state.selectedMascotId !== mascotId) return;
            await actions.refreshSlotLayers();
            announce('採用するレイヤーセットを切り替えました。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.layerAdopting = false;
            stateManager.notify('layer-adopting');
        }
    },

    setLayerVisible(layerId, visible) {
        const layer = state.layersManifest?.layers?.find((item) => item.id === layerId);
        if (!layer) return;
        layer.visible = Boolean(visible);
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    setLayerOpacity(layerId, opacity) {
        const layer = state.layersManifest?.layers?.find((item) => item.id === layerId);
        if (!layer) return;
        layer.opacity = Math.max(0, Math.min(1, Number(opacity)));
        stateManager.notify('layer-opacity');
    },

    setSoloLayer(layerId) {
        state.soloLayerId = state.soloLayerId === layerId ? '' : layerId;
        state.soloLayerGroupId = '';
        stateManager.notify('layer-display');
    },

    showAllLayers(visible) {
        for (const layer of state.layersManifest?.layers || []) layer.visible = visible;
        for (const group of state.layersManifest?.groups || []) group.visible = visible;
        state.soloLayerId = '';
        state.soloLayerGroupId = '';
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    async persistSlotLayers() {
        if (!state.selectedMascotId || !state.layersManifest || state.layerPreviewProvider || state.layerAdopting) return;
        const mascotId = state.selectedMascotId;
        const pendingProvider = state.layersManifest.provider;
        const pendingAttempt = state.layersManifest.quality?.attemptId;
        try {
            const saved = await saveSlotLayers(mascotId, state.layersManifest, handleAuthRequired);
            if (state.selectedMascotId === mascotId && saved.manifest
                && !state.layerPreviewProvider
                && state.layersManifest?.provider === pendingProvider
                && state.layersManifest?.quality?.attemptId === pendingAttempt) {
                state.layersManifest = saved.manifest;
                stateManager.notify('layers-saved');
            }
        } catch (err) {
            announce(err.message, true);
        }
    },

    addLayerGroup() {
        const groups = state.layersManifest?.groups;
        if (!groups) return;
        const id = `group_${crypto.randomUUID().replaceAll('-', '').slice(0, 12)}`;
        groups.push({ id, name: '新しいグループ', visible: true, opacity: 1, collapsed: false });
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    renameLayerGroup(groupId, name) {
        const group = state.layersManifest?.groups?.find((item) => item.id === groupId);
        if (!group || !name.trim()) return;
        group.name = name.trim().slice(0, 80);
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    setLayerGroupCollapsed(groupId, collapsed) {
        const group = state.layersManifest?.groups?.find((item) => item.id === groupId);
        if (!group) return;
        group.collapsed = collapsed;
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    setLayerGroupVisible(groupId, visible) {
        const group = state.layersManifest?.groups?.find((item) => item.id === groupId);
        if (!group) return;
        group.visible = visible;
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    setLayerGroupOpacity(groupId, opacity) {
        const group = state.layersManifest?.groups?.find((item) => item.id === groupId);
        if (!group) return;
        group.opacity = Math.max(0, Math.min(1, Number(opacity)));
        stateManager.notify('layer-opacity');
    },

    setSoloLayerGroup(groupId) {
        state.soloLayerGroupId = state.soloLayerGroupId === groupId ? '' : groupId;
        state.soloLayerId = '';
        stateManager.notify('layer-display');
    },

    setLayerGroup(layerId, groupId) {
        const layer = state.layersManifest?.layers?.find((item) => item.id === layerId);
        if (!layer || !state.layersManifest.groups.some((group) => group.id === groupId)) return;
        layer.groupId = groupId;
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    moveLayerGroup(groupId, direction) {
        const groups = state.layersManifest?.groups;
        const index = groups?.findIndex((group) => group.id === groupId) ?? -1;
        const target = index + direction;
        if (!groups || target < 0 || target >= groups.length) return;
        [groups[index], groups[target]] = [groups[target], groups[index]];
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    moveLayer(layerId, direction) {
        const layers = state.layersManifest?.layers;
        const index = layers?.findIndex((layer) => layer.id === layerId) ?? -1;
        const target = index + direction;
        if (!layers || target < 0 || target >= layers.length) return;
        [layers[index], layers[target]] = [layers[target], layers[index]];
        layers.forEach((layer, order) => { layer.index = order; });
        stateManager.notify('layer-display');
        actions.persistSlotLayers();
    },

    async uploadPartPng(file, { regionName, emotionId, slotKind, actionId, actionLabel, resynthesizeMouth }) {
        if (state.rigSource !== 'server' || !state.selectedMascotId) {
            announce('サーバー側のマスコットを読み込み・初期化してからパーツ差し替えを実行してください。', true);
            return;
        }
        state.busy = true;
        stateManager.notify('busy');
        announce(`パーツ (${regionName}) を更新して再パッキングしています…`);
        try {
            if (actionId && state.dirty) {
                await saveSlotRig(state.selectedMascotId, state.manifest, handleAuthRequired);
                state.dirty = false;
            }
            const fd = new FormData();
            fd.set('mascotId', state.selectedMascotId);
            fd.set('regionName', regionName);
            if (emotionId) fd.set('emotionId', emotionId);
            if (slotKind) fd.set('slotKind', slotKind);
            if (actionId) fd.set('actionId', actionId);
            if (actionLabel) fd.set('actionLabel', actionLabel);
            if (resynthesizeMouth) fd.set('resynthesizeMouth', 'true');
            fd.set('image', file, file.name);
            const payload = await uploadSlotPart(fd, handleAuthRequired);
            await applyServerRigPayload(payload);
            state.stageMode = 'rig';
            announce(`パーツを更新しました: ${(payload.updatedRegions || [regionName]).join(', ')}`);
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('part-updated');
        }
    },

    async resynthesizeEmotionMouth(emotionId) {
        if (state.rigSource !== 'server' || !state.selectedMascotId) return;
        state.busy = true;
        stateManager.notify('busy');
        announce(`${emotionId} の口パク差分を再合成しています…`);
        try {
            const payload = await resynthesizeMouth(state.selectedMascotId, emotionId, true, handleAuthRequired);
            await applyServerRigPayload(payload);
            announce('口パク差分を再合成しました。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('mouth-resynth');
        }
    },

    async publishRig() {
        if (!state.rigLoaded || !state.manifest || !state.selectedMascotId || state.busy) return;
        state.busy = true;
        stateManager.notify('busy');
        announce('マスコットストレージへ Publish しています…');
        try {
            if (state.rigSource === 'local' && state.sheetBlob) {
                const payload = await importSlotRigBundle(
                    state.selectedMascotId,
                    { manifest: state.manifest, sheetBlob: state.sheetBlob },
                    handleAuthRequired,
                );
                await applyServerRigPayload(payload);
            } else {
                await saveSlotRig(state.selectedMascotId, state.manifest, handleAuthRequired);
                state.dirty = false;
            }
            announce('Publish が完了しました。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('published');
        }
    },

    async loadLocalBundle(fileList) {
        if (state.busy) return;
        const files = Array.from(fileList || []);
        const zipFile = files.find((f) => f.name.toLowerCase().endsWith('.zip') || f.type === 'application/zip');
        if (zipFile) {
            if (!state.selectedMascotId) {
                announce('ZIP パッケージを取り込む対象マスコットを上部のセレクトボックスで選択してください。', true);
                return;
            }
            state.busy = true;
            stateManager.notify('busy');
            announce(`ZIP パッケージ (${zipFile.name}) を検証・展開しています…`);
            try {
                const payload = await importSlotRigZip(state.selectedMascotId, zipFile, handleAuthRequired);
                await applyServerRigPayload(payload);
                await actions.refreshSlotLayers();
                state.stageMode = 'rig';
                announce(`ZIP パッケージ (${zipFile.name}) を取り込みました。`);
            } catch (err) {
                announce(err.message, true);
            } finally {
                state.busy = false;
                stateManager.notify('bundle-loaded');
            }
            return;
        }

        state.busy = true;
        stateManager.notify('busy');
        try {
            const bundle = await readLocalBundleFiles(fileList);
            state.rigLoaded = true;
            state.rigSource = 'local';
            state.manifest = bundle.manifest;
            state.actionPromptDrafts.clear();
            stageRenderer.resetPan();
            state.checkedEmotionIds.clear();
            state.checkedActionIds.clear();
            state.sheetImage = bundle.sheetImage;
            state.sheetImages = new Map([['main', bundle.sheetImage]]);
            state.sheetUrls = {};
            state.cachedMotionSources = {};
            state.sheetBlob = bundle.sheetBlob;
            state.sheetImageUrl = '';
            state.stageMode = 'rig';
            state.dirty = true;
            const emoKeys = Object.keys(bundle.manifest.emotions || {});
            const actKeys = Object.keys(bundle.manifest.actions || {});
            if (emoKeys.length > 0) state.selectedEmotion = emoKeys[0];
            if (actKeys.length > 0) state.selectedAction = actKeys[0];
            announce('ローカルバンドルを読み込みました（確認後、Publish でサーバーへ保存できます）。');
        } catch (err) {
            announce(err.message, true);
        } finally {
            state.busy = false;
            stateManager.notify('bundle-loaded');
        }
    },

    async importMotionVideoFile(file, { actionId, label, videoFrames, videoExtractMode, startSec, endSec }) {
        if (!state.selectedMascotId || state.rigSource !== 'server' || state.busy) return;
        state.busy = true;
        state.retryPollJobId = null;
        stateManager.notify('busy');
        try {
            if (state.dirty) {
                await saveSlotRig(state.selectedMascotId, state.manifest, handleAuthRequired);
                state.dirty = false;
            }
            const fd = new FormData();
            fd.set('mascotId', state.selectedMascotId);
            fd.set('actionId', actionId);
            if (label) fd.set('label', label);
            if (videoFrames) fd.set('videoFrames', String(videoFrames));
            if (videoExtractMode) fd.set('videoExtractMode', String(videoExtractMode));
            if (startSec) fd.set('startSec', String(startSec));
            if (endSec) fd.set('endSec', String(endSec));
            fd.set('video', file, file.name);
            const started = await importMotionVideo(fd, handleAuthRequired);
            state.activeJob = started.job;
        } catch (err) {
            state.busy = false;
            announce(err.message, true);
            stateManager.notify('job-finished');
            return;
        }
        try {
            await actions.pollActiveJob(state.activeJob.id, 'import-motion-video');
        } catch (err) {
            announce(err.message, true);
        }
    },

    async pollActiveJob(jobId, jobKind) {
        state.retryPollJobId = null;
        state.busy = true;
        stateManager.notify('job-started');
        const inBatch = Boolean(state.batchQueue);
        let consecutiveErrors = 0;
        const maxRetries = 5;

        try {
            while (state.activeJob && (state.activeJob.status === 'queued' || state.activeJob.status === 'running')) {
                const delayMs = consecutiveErrors > 0 ? Math.min(8000, Math.round(1200 * (1.5 ** (consecutiveErrors - 1)))) : 900;
                await new Promise((r) => setTimeout(r, delayMs));
                if (state.activeJob?.id !== jobId || state.activeJob.status === 'cancelled') break;
                try {
                    const polled = await fetchStudioJob(jobId, handleAuthRequired);
                    if (state.activeJob?.id !== jobId || state.activeJob.status === 'cancelled') break;
                    consecutiveErrors = 0;
                    state.activeJob = polled.job;
                    stateManager.notify('job-progress');
                } catch (pollErr) {
                    if (state.activeJob?.id !== jobId || state.activeJob.status === 'cancelled') break;
                    const status = Number(pollErr?.status || 0);
                    if (status === 401 || status === 404) {
                        state.activeJob = { ...(state.activeJob || { id: jobId }), status: 'failed', error: pollErr.message };
                        state.retryPollJobId = null;
                        if (inBatch && status === 401) throw pollErr;
                        if (!inBatch) announce(pollErr.message, true);
                        break;
                    }
                    consecutiveErrors += 1;
                    if (consecutiveErrors <= maxRetries) {
                        if (!inBatch) announce(`ジョブ状態を再確認しています (${consecutiveErrors}/${maxRetries})…`);
                        continue;
                    }
                    state.activeJob = { ...(state.activeJob || { id: jobId }), status: 'failed', error: pollErr.message };
                    state.retryPollJobId = jobId;
                    if (!inBatch) announce(pollErr.message, true);
                    break;
                }
            }

            const jobStatus = state.activeJob?.status;
            if (jobStatus === 'succeeded') {
                const resolvedKind = jobKind || state.activeJob.kind;
                if (resolvedKind === 'separate-layers') {
                    const generated = state.activeJob.result?.generatedProvider;
                    const provider = ['gemini-nanobanana3', 'comfyui-seethrough'].includes(generated) ? generated : '';
                    await actions.refreshSlotLayers({ provider, showStage: true });
                } else if (state.activeJob.result) {
                    const applied = await applyServerRigPayload(state.activeJob.result);
                    if (inBatch && !applied) throw new Error('生成結果のリグを読み込めませんでした。');
                    state.stageMode = 'rig';
                } else if (inBatch) {
                    throw new Error('生成結果のリグがありません。');
                }
                state.retryPollJobId = null;
                state.activeJob = null;
                if (!inBatch && resolvedKind === 'generate-base' && state.manifest?.characterStyle === 'humanoid') {
                    state.autoTalk = false;
                    announce('のっぺらぼうベースを生成しました。青枠（顔範囲）を確認したら「2. レイヤー化」または「3. 表情スロット」タブへ進んでください。');
                } else if (resolvedKind === 'reextract-emotions') {
                    announce('保存済み AI 画像からパーツを再抽出しました。');
                } else if (resolvedKind === 'reextract-actions') {
                    announce('保存済みアクション画像からアクションを再登録しました。');
                } else if (!inBatch && resolvedKind === 'generate-emotion') {
                    state.autoTalk = true;
                    announce('表情 5 パーツの AI 生成が完了しました。口パク・瞬きを確認してください。');
                } else if (resolvedKind === 'separate-layers') {
                    const count = state.layersManifest?.layers?.length || 0;
                    announce(state.layerPreviewProvider
                        ? `新しい生成結果をプレビューしています（${count} レイヤー）。使う場合は右パネルから採用できます。`
                        : `パーツ分けが完了しました（${count} レイヤー）。`);
                } else if (!inBatch) {
                    announce('AI 生成が完了し、パーツシートを更新しました。');
                }
            } else if (state.activeJob?.status === 'cancelled') {
                state.retryPollJobId = null;
                if (!inBatch) announce('AI 生成ジョブをキャンセルしました。');
            } else if (!inBatch && jobStatus === 'failed' && !state.retryPollJobId) {
                announce(state.activeJob.error || 'AI 生成に失敗しました。', true);
            }
            return jobStatus;
        } finally {
            if (!inBatch) state.busy = false;
            stateManager.notify('job-finished');
        }
    },

    startEmotionsBatch(options) {
        return actions.startGenerationBatch(runEmotionGenerationBatch, options);
    },

    startActionsBatch(options) {
        return actions.startGenerationBatch(runActionGenerationBatch, options);
    },

    startMotionActionsBatch(options) {
        return actions.startGenerationBatch(runMotionActionGenerationBatch, options);
    },

    openPromptDialog(options) {
        promptDialog.open(options);
    },

    openFinalPosePromptDialog(actionId) {
        return finalPosePromptDialog.open(actionId);
    },

    assistPrompt(payload) {
        return assistActionPrompt(payload, handleAuthRequired);
    },

    startGenerationBatch(runBatch, options) {
        return runBatch(stateManager, options, {
            announce,
            saveRig: () => saveSlotRig(state.selectedMascotId, state.manifest, handleAuthRequired),
            startJob: async (request) => {
                const started = await startStudioJob({ mascotId: state.selectedMascotId, ...request }, handleAuthRequired);
                state.activeJob = started.job;
            },
            pollJob: () => actions.pollActiveJob(state.activeJob.id, state.batchQueue.kind),
            cancelJob: () => actions.cancelActiveJob(),
        });
    },

    editGalleryEmotion(id) {
        state.selectedEmotion = id;
        state.stageView = 'single';
        switchStep(3);
        document.getElementById('stage-view-single-btn').focus();
    },

    drawGalleryEmotion(ctx, id, now) {
        stageRenderer.renderEmotionPreview(ctx, id, now);
    },

    async startAiJob(jobRequest) {
        if (!state.selectedMascotId) {
            announce('先に上のセレクトボックスからサーバー側のマスコットを選択してください。', true);
            return;
        }
        if (state.rigSource === 'local' && jobRequest.kind !== 'generate-base') {
            announce('ローカル読込状態では、まず右上の「リグ保存」でサーバーへ Publish してください。', true);
            return;
        }
        if (state.busy) return;

        state.busy = true;
        state.retryPollJobId = null;
        stateManager.notify('busy');
        try {
            if (['generate-emotion', 'reextract-emotions', 'generate-action', 'generate-motion-action', 'reextract-actions', 'separate-layers'].includes(jobRequest.kind) && state.dirty && state.rigSource === 'server') {
                await saveSlotRig(state.selectedMascotId, state.manifest, handleAuthRequired);
                state.dirty = false;
            }
            const started = await startStudioJob(
                { mascotId: state.selectedMascotId, ...jobRequest },
                handleAuthRequired,
            );
            state.activeJob = started.job;
        } catch (err) {
            state.busy = false;
            announce(err.message, true);
            stateManager.notify('job-finished');
            return;
        }
        try {
            await actions.pollActiveJob(state.activeJob.id, jobRequest.kind);
        } catch (err) {
            announce(err.message, true);
        }
    },

    async resumePollingJob(jobId) {
        if (!jobId || state.busy) return;
        state.activeJob = {
            ...(state.activeJob || {}),
            id: jobId,
            status: 'running',
            progressText: 'ジョブ状態を再取得しています…',
        };
        await actions.pollActiveJob(jobId, state.activeJob.kind);
    },

    async cancelActiveJob() {
        if (state.batchQueue) {
            state.batchQueue.cancelled = true;
            stateManager.notify('batch-progress');
        }
        const jobId = state.activeJob?.id;
        if (!jobId || !['queued', 'running'].includes(state.activeJob.status)) return;
        try {
            const res = await cancelStudioJob(jobId, handleAuthRequired);
            if (state.activeJob?.id !== jobId || !['queued', 'running'].includes(state.activeJob.status)) return;
            state.activeJob = res.job;
            stateManager.notify('job-cancelled');
        } catch (err) {
            announce(err.message, true);
        }
    },
};

const promptDialog = setupPromptDialog(stateManager, actions);
const finalPosePromptDialog = setupFinalPosePromptDialog(stateManager, (payload) => previewPosePrompt(payload, handleAuthRequired));

async function onSelectMascot({ keepCropMode = false } = {}) {
    if (state.selectedMascotId !== mascotSelect.value) {
        state.actionPromptDrafts.clear();
        state.checkedEmotionIds.clear();
        state.checkedActionIds.clear();
        state.layersManifest = null;
        state.layerResults = [];
        state.layerPreviewProvider = '';
        state.layerImages = new Map();
        state.selectedLayerId = '';
        state.soloLayerId = '';
        state.soloLayerGroupId = '';
        stageRenderer.resetPan();
    }
    state.selectedMascotId = mascotSelect.value;
    state.sourceImage = null;
    state.crop = null;
    state.operationId = undefined;

    const mascot = selectedMascot();
    const storedPath = activeOutfit(mascot)?.path || mascot?.avatar;
    const imagePath = typeof storedPath === 'string' && storedPath.startsWith('mascots/') ? `/${storedPath}` : storedPath;

    if (state.selectedMascotId) {
        try {
            const rigPayload = await fetchSlotRig(state.selectedMascotId, handleAuthRequired);
            if (await applyServerRigPayload(rigPayload)) {
                state.stageMode = keepCropMode ? 'crop' : 'rig';
                announce(keepCropMode ? '立ち絵を保存しました。次は右パネルの「のっぺらぼうベースを自動生成」を押してください。' : 'スロットリグを読み込みました。');
                stateManager.notify('rig-loaded');
                try { await actions.refreshSlotLayers(); } catch { state.layersManifest = null; state.layerImages = new Map(); }
            } else {
                state.stageMode = 'crop';
            }
        } catch {
            // 立ち絵表示を優先して継続
        }
    } else {
        await applyServerRigPayload({ exists: false });
        state.stageMode = 'crop';
    }

    if (typeof imagePath === 'string' && (imagePath.startsWith('/mascots/') || imagePath.startsWith('data:image/'))) {
        try {
            await actions.loadStandingUrl(
                imagePath,
                keepCropMode
                    ? '立ち絵を保存しました。次は右パネルの「のっぺらぼうベースを自動生成」を押してください。'
                    : (state.rigLoaded ? '立ち絵とスロットリグを読み込みました。' : '現在の立ち絵を開きました。'),
            );
        } catch {
            announce('立ち絵画像の読み込みに失敗しました。', true);
        }
    } else if (!state.rigLoaded) {
        announce('画像を開くか、ステージへドラッグ＆ドロップしてください。');
    }
    stateManager.notify('mascot-selected');
}

async function loadMascots(preferredId = mascotSelect.value, { keepCropMode = false } = {}) {
    state.mascotsLoaded = false;
    stateManager.notify('loading-mascots');
    try {
        const result = await fetchMascots(handleAuthRequired);
        state.mascots = result.mascots || [];
        const options = [
            new Option('新規作成', ''),
            ...state.mascots.map((m) => new Option(m.name || m.id, m.id)),
        ];
        mascotSelect.replaceChildren(...options);
        mascotSelect.value = state.mascots.some((m) => m.id === preferredId) ? preferredId : (state.mascots[0]?.id || '');
        state.mascotsLoaded = true;
        state.authRequired = false;
        loginLink.hidden = true;
        await onSelectMascot({ keepCropMode });
    } catch (err) {
        state.mascotsLoaded = false;
        announce(err.message, true);
        stateManager.notify('load-mascots-failed');
    }
}

function switchStep(nextStep) {
    const stepNum = Math.max(1, Math.min(5, Number(nextStep) || 1));
    state.step = stepNum;
    if (stepNum === 1 && state.rigLoaded) {
        state.stageMode = 'rig';
        if (state.zoomPreset > 1.8) state.zoomPreset = 1.0;
    } else if (stepNum === 2 && state.layersManifest) {
        state.stageMode = 'layers';
        if (state.zoomPreset > 1.8) state.zoomPreset = 1.0;
    } else if (stepNum === 3 && state.rigLoaded) {
        state.stageMode = 'rig';
        if (state.zoomPreset < 1.8) state.zoomPreset = 2.2;
    } else if ([2, 4, 5].includes(stepNum) && state.rigLoaded) {
        state.stageMode = 'rig';
        if (state.zoomPreset > 1.8) state.zoomPreset = 1.0;
    }
    stateManager.notify('step-change');
}

// 購読者: UI 更新
stateManager.subscribe((_st, reason) => {
    syncToolbarAndShell();
    // 入力中・ドラッグ中・ジョブ進捗更新ではペイン DOM を再構築せずフォーカスと IME 変換を維持する
    if (reason === 'crop' || reason === 'motion-param' || reason === 'onion-opacity' || reason === 'name-input' || reason === 'prompt-input' || reason === 'job-progress' || reason === 'batch-progress' || reason === 'stage-view' || reason === 'zoom' || reason === 'preview-emotion' || reason === 'action-face-transform' || reason === 'layer-opacity' || reason === 'layers3d') {
        return;
    }
    renderStudioPanels(stateManager, actions, stageRenderer, sheetDialog);
});

createEmotionGalleryView(emotionGallery, stateManager, actions);

function switchStageView(view) {
    state.stageView = view;
    stateManager.notify('stage-view');
}

for (const button of document.querySelectorAll('[data-layer-preview]')) {
    button.addEventListener('click', () => {
        state.layerPreviewMode = button.dataset.layerPreview === '3d' ? '3d' : 'flat';
        stateManager.notify('layers3d');
    });
}

for (const button of document.querySelectorAll('[data-layer-view]')) {
    button.addEventListener('click', () => {
        const presets = {
            front: { rotateX: 0, rotateY: 0, zoom: 1 },
            right: { rotateX: -18, rotateY: 38, zoom: 1 },
            left: { rotateX: -18, rotateY: -38, zoom: 1 },
            reset: { rotateX: -18, rotateY: 25, zoom: 1, spacing: 16 },
        };
        Object.assign(state.layer3D, presets[button.dataset.layerView] || presets.reset);
        stateManager.notify('layers3d');
    });
}

document.getElementById('layer-depth-slider').addEventListener('input', (event) => {
    state.layer3D.spacing = Number(event.target.value);
    stateManager.notify('layers3d');
});

for (const [index, tab] of stageViewTabs.entries()) {
    tab.addEventListener('click', () => switchStageView(tab.dataset.stageView));
    tab.addEventListener('keydown', (event) => {
        const last = stageViewTabs.length - 1;
        const next = {
            ArrowLeft: (index + last) % stageViewTabs.length,
            ArrowRight: (index + 1) % stageViewTabs.length,
            Home: 0,
            End: last,
        }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        switchStageView(stageViewTabs[next].dataset.stageView);
        stageViewTabs[next].focus();
    });
}

// イベント登録
mascotSelect.addEventListener('change', () => onSelectMascot());
reloadBtn.addEventListener('click', () => loadMascots(mascotSelect.value));
newMascotBtn.addEventListener('click', () => {
    mascotSelect.value = '';
    onSelectMascot();
    switchStep(1);
});
saveRigBtn.addEventListener('click', () => actions.publishRig());
retryPollBtn.addEventListener('click', () => {
    if (state.retryPollJobId) actions.resumePollingJob(state.retryPollJobId);
});
cancelJobBtn.addEventListener('click', () => actions.cancelActiveJob());
closeJobBtn.addEventListener('click', () => {
    state.activeJob = null;
    state.retryPollJobId = null;
    stateManager.notify('job-dismissed');
});
importBundleBtn.addEventListener('click', () => bundleInput.click());
bundleInput.addEventListener('change', () => {
    const files = bundleInput.files;
    bundleInput.value = '';
    if (files?.length) actions.loadLocalBundle(files);
});

const stepTabs = Array.from(document.querySelectorAll('.step-tab'));
for (const tab of stepTabs) {
    tab.addEventListener('click', () => switchStep(tab.dataset.step));
    tab.addEventListener('keydown', (e) => {
        const idx = stepTabs.indexOf(tab);
        let next = -1;
        if (e.key === 'ArrowRight') next = (idx + 1) % stepTabs.length;
        else if (e.key === 'ArrowLeft') next = (idx - 1 + stepTabs.length) % stepTabs.length;
        else if (e.key === 'Home') next = 0;
        else if (e.key === 'End') next = stepTabs.length - 1;
        if (next >= 0) {
            e.preventDefault();
            stepTabs[next].focus();
            switchStep(stepTabs[next].dataset.step);
        }
    });
}

for (const btn of document.querySelectorAll('[data-zoom]')) {
    btn.addEventListener('click', () => {
        state.zoomPreset = Number(btn.dataset.zoom);
        stageRenderer.resetPan();
        stateManager.notify('zoom');
    });
}
for (const btn of document.querySelectorAll('[data-stage-bg]')) {
    btn.addEventListener('click', () => {
        state.stageBg = btn.dataset.stageBg;
        stateManager.notify('stage-bg');
    });
}

document.getElementById('toggle-blink-btn').addEventListener('click', () => {
    state.autoBlink = !state.autoBlink;
    stateManager.notify('toggle-blink');
});
document.getElementById('toggle-talk-btn').addEventListener('click', () => {
    state.autoTalk = !state.autoTalk;
    stateManager.notify('toggle-talk');
});
document.getElementById('toggle-breath-btn').addEventListener('click', () => {
    state.enableBreath = !state.enableBreath;
    stateManager.notify('toggle-breath');
});
document.getElementById('toggle-cycle-btn').addEventListener('click', () => {
    state.autoCycle = !state.autoCycle;
    stateManager.notify('toggle-cycle');
});
document.getElementById('toggle-guides-btn').addEventListener('click', () => {
    state.showGuides = !state.showGuides;
    stateManager.notify('toggle-guides');
});
document.getElementById('toggle-onion-btn').addEventListener('click', () => {
    state.onionSkin = !state.onionSkin;
    stateManager.notify('toggle-onion');
});

stageViewport.addEventListener('dragover', (e) => {
    e.preventDefault();
    stageViewport.classList.add('dragging');
});
stageViewport.addEventListener('dragleave', () => stageViewport.classList.remove('dragging'));
stageViewport.addEventListener('drop', (e) => {
    e.preventDefault();
    stageViewport.classList.remove('dragging');
    const files = Array.from(e.dataTransfer.files || []);
    if (state.busy || files.length === 0) return;
    if (files.some((f) => f.name.toLowerCase().endsWith('.zip') || f.name.toLowerCase().endsWith('.json'))) {
        actions.loadLocalBundle(files);
    } else {
        actions.openStandingFile(files[0]);
    }
});

// 初期描画＆クエリ適用
const urlParams = new URLSearchParams(window.location.search);
const queryStep = Number(urlParams.get('step') || '1');
if (queryStep >= 1 && queryStep <= 5) {
    state.step = queryStep;
}
stateManager.notify('init');
loadMascots(urlParams.get('mascotId') || '').then(() => {
    if (queryStep >= 1 && queryStep <= 5) {
        switchStep(queryStep);
    }
});
