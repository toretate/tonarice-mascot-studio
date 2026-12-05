/** ブラウザ版 Mascot Studio エディタの中央状態管理とリグ解決ヘルパー。 */

export const DEFAULT_EMOTION_SLOTS = [
    { key: 'eye_open', label: '目 (開)' },
    { key: 'eye_close', label: '目 (閉)' },
    { key: 'mouth_close', label: '口 (閉)' },
    { key: 'mouth_open2', label: '口 (中)' },
    { key: 'mouth_open', label: '口 (大)' },
];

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

/** 選択中アクションと感情設定から、実際に使用する口画像セットの感情 ID を解決する。 */
export function resolveActionMouthEmotion(manifest, actionId, currentEmotion) {
    const actions = manifest?.actions || {};
    const action = actions[actionId];
    const requested = action?.mouthSet || 'auto';
    if (requested !== 'auto' && manifest?.emotions?.[requested]) {
        return requested;
    }
    if (manifest?.emotions?.[currentEmotion]) {
        return currentEmotion;
    }
    const keys = Object.keys(manifest?.emotions || {});
    return keys[0] || 'normal';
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
        sheetBlob: null,

        // 選択中スロット
        selectedEmotion: 'normal',
        checkedEmotionIds: new Set(),
        selectedPartKind: 'eye_open',
        selectedAction: 'idle',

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
        characterStyle: 'auto',
        emotionPromptDraft: '',
        actionPromptDraft: '',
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
