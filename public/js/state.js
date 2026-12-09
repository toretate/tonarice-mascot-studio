/** ブラウザ版 Mascot Studio エディタの中央状態管理とリグ解決ヘルパー。 */

export const DEFAULT_EMOTION_SLOTS = [
    { key: 'eye_open', label: '目 (開)' },
    { key: 'eye_close', label: '目 (閉)' },
    { key: 'mouth_close', label: '口 (閉)' },
    { key: 'mouth_open2', label: '口 (中)' },
    { key: 'mouth_open', label: '口 (大)' },
];

export function computeIdleGroundAnchor(manifest) {
    const regions = manifest?.regions;
    const idleRegion = manifest?.actions?.idle?.baseRegion;
    const pos = regions?.base?.canvasPos ?? regions?.[idleRegion]?.canvasPos;
    if (!pos || ![pos.x, pos.y, pos.w, pos.h].every(Number.isFinite)) return null;
    return { x: Math.round(pos.x + pos.w / 2), y: Math.round(pos.y + pos.h) };
}

export function applyGroundAlignToAction(manifest, actionId) {
    const act = manifest?.actions?.[actionId];
    const box = manifest?.regions?.[act?.baseRegion]?.canvasPos;
    if (actionId === 'idle' || !act || act.kind === 'sequence' || act.baseRegion === 'base' || !box) {
        return { changed: false, shiftDeltaY: 0 };
    }

    const canvasH = Number(manifest.canvas?.height) || 1280;
    const anchorY = Number(manifest.groundAnchor?.y);
    const groundY = Number.isFinite(anchorY)
        ? Math.round(anchorY)
        : (computeIdleGroundAnchor(manifest)?.y ?? (canvasH - 23));
    const alignMode = act.groundAlign === 'head' ? 'head' : 'ground';
    const offset = Number(act.groundOffsetY);
    const offsetY = Number.isFinite(offset) ? Math.round(offset) : 0;
    const savedShift = Number(act.alignMetrics?.groundShiftY);
    const prevShiftY = Number.isFinite(savedShift) ? savedShift : 0;
    const prevAlign = act.alignMetrics?.groundAlign;
    const targetY = groundY + offsetY;
    const desiredY = alignMode === 'head' ? box.y - prevShiftY : targetY - box.h;
    const newY = Math.max(0, Math.min(Math.max(0, canvasH - box.h), Math.round(desiredY)));
    const deltaY = newY - box.y;

    box.y = newY;
    act.alignMetrics = {
        ...act.alignMetrics,
        groundAlign: alignMode,
        groundShiftY: Math.round(prevShiftY + deltaY),
        ...(alignMode === 'ground' ? { groundTargetY: targetY } : {}),
    };
    if (act.alignMetrics.faceLocked !== false && deltaY !== 0) {
        const face = { ...act.faceTransform };
        const y = Number(face.y);
        face.y = Math.round(((Number.isFinite(y) ? y : 0) + deltaY) * 100) / 100;
        if (Math.abs(face.y) < 0.05) delete face.y;
        if (Object.keys(face).length) act.faceTransform = face;
        else delete act.faceTransform;
    }
    return { changed: deltaY !== 0 || prevAlign !== alignMode, shiftDeltaY: deltaY };
}

export function applyGroundAlignToAllActions(manifest) {
    return Object.keys(manifest?.actions || {})
        .filter((actionId) => applyGroundAlignToAction(manifest, actionId).changed);
}

const REQUIRED_EMOTION_PARTS = ['eye_open', 'mouth_open', 'mouth_open2'];

export function isEmotionMissingParts(manifest, emotionId) {
    const emotion = manifest?.emotions?.[emotionId];
    const regions = manifest?.regions;
    return REQUIRED_EMOTION_PARTS.some((part) => {
        const regionKey = emotion?.[part];
        return !regionKey || !regions || !Object.hasOwn(regions, regionKey) || !regions[regionKey];
    });
}

export function getMissingEmotionIds(manifest) {
    const missing = new Set(Object.keys(manifest?.emotions || {})
        .filter((id) => isEmotionMissingParts(manifest, id)));
    const first = ['normal', 'neutral'].filter((id) => missing.delete(id));
    return [...first, ...missing];
}

/** 現在の口パク設定に応じた口画像シーケンスキー配列を返す（標準 2 コマ: open2 ↔ open）。 */
export function getLipSyncFrames(manifest) {
    const includeClose = manifest?.lipSyncDefault?.includeClose === true;
    return includeClose ? ['mouth_close', 'mouth_open2', 'mouth_open'] : ['mouth_open2', 'mouth_open'];
}

/** faceRect ({x, y, width, height} または後方互換 {x, y, w, h}) を正規化して返す。 */
export function normalizeFaceRect(faceRect) {
    if (!faceRect || typeof faceRect !== 'object') return null;
    const x = Number(faceRect.x);
    const y = Number(faceRect.y);
    const width = Number(faceRect.width ?? faceRect.w);
    const height = Number(faceRect.height ?? faceRect.h);
    if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) {
        return null;
    }
    return { x, y, width, height };
}

/** アクションに永続保存されたプロンプト本文（mode: 'pose' | 'motion'）を取得する。 */
export function getActionSavedPrompt(manifest, actionId, mode = 'motion') {
    const act = manifest?.actions && Object.hasOwn(manifest.actions, actionId) ? manifest.actions[actionId] : null;
    if (!act || typeof act !== 'object') return '';
    const key = mode === 'pose' || mode === 'poseFinal' ? mode : 'motion';
    const raw = act.prompts && typeof act.prompts === 'object' ? act.prompts[key] : '';
    return typeof raw === 'string' ? raw : '';
}

/** アクションにプロンプト本文（mode: 'pose' | 'motion'）を保存する。 */
export function setActionSavedPrompt(manifest, actionId, mode, value) {
    if (!manifest?.actions || !Object.hasOwn(manifest.actions, actionId)) return;
    const act = manifest.actions[actionId];
    if (!act || typeof act !== 'object') return;
    const key = mode === 'pose' || mode === 'poseFinal' ? mode : 'motion';
    const text = typeof value === 'string' ? value : '';
    const nextPrompts = { ...(act.prompts && typeof act.prompts === 'object' ? act.prompts : {}) };
    if (text.trim()) {
        nextPrompts[key] = text;
    } else {
        delete nextPrompts[key];
    }
    if (Object.keys(nextPrompts).length > 0) {
        act.prompts = nextPrompts;
    } else {
        delete act.prompts;
    }
}

/** アクションに永続保存された動きイメージ／相談メモ（mode: 'pose' | 'motion'）を取得する。 */
export function getActionSavedIdea(manifest, actionId, mode = 'motion') {
    const act = manifest?.actions && Object.hasOwn(manifest.actions, actionId) ? manifest.actions[actionId] : null;
    if (!act || typeof act !== 'object') return '';
    const key = mode === 'pose' ? 'poseIdea' : 'motionIdea';
    const raw = act.prompts && typeof act.prompts === 'object' ? act.prompts[key] : '';
    return typeof raw === 'string' ? raw : '';
}

/** アクションに動きイメージ／相談メモ（mode: 'pose' | 'motion'）を保存する。 */
export function setActionSavedIdea(manifest, actionId, mode, value) {
    if (!manifest?.actions || !Object.hasOwn(manifest.actions, actionId)) return;
    const act = manifest.actions[actionId];
    if (!act || typeof act !== 'object') return;
    const key = mode === 'pose' ? 'poseIdea' : 'motionIdea';
    const text = typeof value === 'string' ? value : '';
    const nextPrompts = { ...(act.prompts && typeof act.prompts === 'object' ? act.prompts : {}) };
    if (text.trim()) {
        nextPrompts[key] = text;
    } else {
        delete nextPrompts[key];
    }
    if (Object.keys(nextPrompts).length > 0) {
        act.prompts = nextPrompts;
    } else {
        delete act.prompts;
    }
}

/** アクションに保存された I2V/FL2V 始点・終点ポーズ設定を取得する。 */
export function getActionMotionConfig(manifest, actionId) {
    const act = manifest?.actions && Object.hasOwn(manifest.actions, actionId) ? manifest.actions[actionId] : null;
    const cfg = act?.motionConfig && typeof act.motionConfig === 'object' ? act.motionConfig : {};
    return {
        startActionId: typeof cfg.startActionId === 'string' && cfg.startActionId.trim() ? cfg.startActionId.trim() : 'idle',
        endActionId: typeof cfg.endActionId === 'string' ? cfg.endActionId.trim() : '',
    };
}

/** アクションの I2V/FL2V 始点・終点ポーズ設定を保存する。 */
export function setActionMotionConfig(manifest, actionId, patch) {
    if (!manifest?.actions || !Object.hasOwn(manifest.actions, actionId)) return;
    const act = manifest.actions[actionId];
    if (!act || typeof act !== 'object') return;
    const prev = getActionMotionConfig(manifest, actionId);
    const next = {
        startActionId: typeof patch?.startActionId === 'string' && patch.startActionId.trim()
            ? patch.startActionId.trim()
            : prev.startActionId,
        endActionId: typeof patch?.endActionId === 'string' ? patch.endActionId.trim() : prev.endActionId,
    };
    act.motionConfig = next;
}

/** エディタ全体の状態オブジェクトと購読機構を生成する。 */
export function createEditorState() {
    const state = {
        step: 1,
        mascots: [],
        mascotsLoaded: false,
        selectedMascotId: '',
        mascotName: '',
        authRequired: false,

        // Step 1 立ち絵切り抜き状態
        sourceImage: null,
        sourceImageUrl: '',
        crop: null,
        operationId: undefined,
        stageView: 'single',
        stageMode: 'crop', // 'crop' | 'rig'

        // スロットリグ状態
        rigLoaded: false,
        rigSource: null, // 'server' | 'local' | null
        manifest: null,
        sheetImage: null,
        sheetImageUrl: '',
        sheetImages: new Map(),
        sheetUrls: {},
        sheetBlob: null,
        cachedMotionSources: {},

        // Step 2 透過レイヤー状態
        layersManifest: null,
        layerResults: [],
        layerPreviewProvider: '',
        layerAdopting: false,
        layerImages: new Map(),
        selectedLayerId: '',
        soloLayerId: '',
        layerProvider: 'gemini-nanobanana3',
        layerModel: '',
        soloLayerGroupId: '',
        layerPreviewMode: 'flat',
        layer3D: { rotateX: -18, rotateY: 25, zoom: 1, spacing: 16 },

        // 選択中スロット
        selectedEmotion: 'normal',
        checkedEmotionIds: new Set(),
        selectedPartKind: 'eye_open',
        selectedAction: 'idle',
        checkedActionIds: new Set(),
        actionInspectorTab: 'settings', // 'settings' | 'generate'

        // プレビュー再生制御
        zoomPreset: 1.0,
        stageBg: 'checker',
        autoBlink: true,
        autoTalk: true,
        enableBreath: true,
        autoCycle: false,
        showGuides: true,
        onionSkin: false,
        onionOpacity: 0.35,
        forceEyeClose: false,
        forceMouthKey: 'auto', // 'auto' | 'mouth_close' | 'mouth_open2' | 'mouth_open'

        // Milestone 2 AI 生成設定＆非同期ジョブ状態
        aiProvider: 'gemini',
        poseProvider: null,
        motionProvider: 'gemini-omni',
        motionVideoAspectRatio: '9:16',
        motionVideoResolution: '720p',
        motionVideoDuration: '',
        motionVideoFrames: 12,
        motionVideoExtractMode: 'auto',
        motionStartSec: '',
        motionEndSec: '',
        motionStartActionId: 'idle',
        motionEndActionId: '',
        promptLlmProvider: 'gemini',
        promptLlmModel: '',
        promptLlmBaseUrl: '',
        characterStyle: 'auto',
        emotionPromptDraft: '',
        actionPromptDrafts: new Map(),
        activeJob: null,
        batchQueue: null,
        retryPollJobId: null,

        // 全体状態
        dirty: false,
        busy: false,
        statusMessage: '初期化中…',
        statusError: false,
    };

    const listeners = new Set();
    return {
        state,
        subscribe(fn) {
            listeners.add(fn);
            return () => listeners.delete(fn);
        },
        notify(reason = 'update') {
            for (const fn of listeners) {
                fn(state, reason);
            }
        },
    };
}
