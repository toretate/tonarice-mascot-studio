import { getActionMotionConfig } from './state.js';

const protectedEmotions = new Set(['normal', 'neutral']);

export function canRemoveSlot(state, kind, id) {
    if (kind === 'emotion') {
        return !protectedEmotions.has(id) && Object.hasOwn(state.manifest?.emotions || {}, id);
    }
    return kind === 'action' && id !== 'idle' && Object.hasOwn(state.manifest?.actions || {}, id);
}

export function isSlotRemovalBlocked(state) {
    return state.busy || Boolean(state.retryPollJobId) || ['queued', 'running'].includes(state.activeJob?.status);
}

function collectEmotionRegions(emotions) {
    return Object.values(emotions || {}).flatMap((emotion) =>
        Object.entries(emotion || {})
            .filter(([key, region]) => key !== 'label' && typeof region === 'string')
            .map(([, region]) => region),
    );
}

function pruneSlotAssets(state, removedRegions, removedSheetId) {
    const manifest = state.manifest;
    const actions = Object.entries(manifest.actions || {});
    const usedRegions = new Set([
        'base',
        ...collectEmotionRegions(manifest.emotions),
        ...actions.flatMap(([, action]) => [action?.baseRegion, ...collectEmotionRegions(action?.emotions)]),
    ]);
    const candidateSheets = new Set(removedSheetId ? [removedSheetId] : []);
    for (const region of removedRegions) {
        if (usedRegions.has(region) || !Object.hasOwn(manifest.regions || {}, region)) continue;
        candidateSheets.add(manifest.regions[region]?.sheetId || 'main');
        delete manifest.regions[region];
    }

    const usedSheets = new Set([
        'main',
        ...Object.values(manifest.regions || {}).map((region) => region?.sheetId || 'main'),
        ...actions.filter(([, action]) => action?.sequence).map(([id, action]) => action.sequence.sheetId || id),
    ]);
    for (const sheetId of candidateSheets) {
        if (usedSheets.has(sheetId)) continue;
        if (manifest.sheets) delete manifest.sheets[sheetId];
        delete state.sheetUrls[sheetId];
        state.sheetImages.delete(sheetId);
    }
}

export function removeSlot(state, kind, id) {
    if (isSlotRemovalBlocked(state) || !canRemoveSlot(state, kind, id)) return false;
    const manifest = state.manifest;
    if (kind === 'emotion') {
        const removed = manifest.emotions[id];
        delete manifest.emotions[id];
        state.checkedEmotionIds.delete(id);
        if (state.selectedEmotion === id) {
            state.selectedEmotion = ['normal', 'neutral', ...Object.keys(manifest.emotions)]
                .find((key) => Object.hasOwn(manifest.emotions, key)) || 'normal';
            state.emotionPromptDraft = '';
        }
        pruneSlotAssets(state, collectEmotionRegions([removed]));
    } else {
        const removed = manifest.actions[id];
        delete manifest.actions[id];
        state.checkedActionIds.delete(id);
        state.actionPromptDrafts.delete(id);
        delete state.cachedMotionSources[id];
        if (state.selectedAction === id) {
            state.selectedAction = Object.hasOwn(manifest.actions, 'idle')
                ? 'idle'
                : Object.keys(manifest.actions)[0] || 'idle';
        }

        for (const [actionId, action] of Object.entries(manifest.actions)) {
            const { startActionId, endActionId } = getActionMotionConfig(manifest, actionId);
            if (startActionId === id) action.motionConfig.startActionId = 'idle';
            if (endActionId === id) action.motionConfig.endActionId = '';
        }
        if (state.motionStartActionId === id) state.motionStartActionId = 'idle';
        if (state.motionEndActionId === id) state.motionEndActionId = '';

        pruneSlotAssets(
            state,
            [removed?.baseRegion, ...collectEmotionRegions(removed?.emotions)].filter(Boolean),
            removed?.sequence && (removed.sequence.sheetId || id),
        );
    }
    state.dirty = true;
    return true;
}

export function getRemovableCheckedSlotIds(state, kind) {
    const checkedIds = kind === 'emotion' ? state.checkedEmotionIds : state.checkedActionIds;
    return [...checkedIds].filter((id) => canRemoveSlot(state, kind, id));
}

export function removeCheckedSlots(state, kind, confirmedIds) {
    const confirmed = new Set(confirmedIds);
    let removedCount = 0;
    for (const id of getRemovableCheckedSlotIds(state, kind)) {
        if (confirmed.has(id) && removeSlot(state, kind, id)) removedCount += 1;
    }
    return removedCount;
}
