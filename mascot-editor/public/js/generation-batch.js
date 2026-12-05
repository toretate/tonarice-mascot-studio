import { getMissingEmotionIds } from './state.js';

const waitBetweenJobs = () => new Promise((resolve) => setTimeout(resolve, 600));

export function runEmotionGenerationBatch(stateManager, { provider, emotionIds, prompt }, dependencies) {
    return runGenerationBatch(stateManager, {
        kind: 'generate-emotion',
        emptyMessage: emotionIds === undefined ? '未作成の感情はありません。' : '選択中の感情はありません。',
        getRequests(manifest) {
            const emotions = manifest?.emotions || {};
            const ids = emotionIds === undefined
                ? getMissingEmotionIds(manifest)
                : [...new Set(emotionIds)].filter((id) => Object.hasOwn(emotions, id));
            return ids.map((emotionId) => ({
                kind: 'generate-emotion', emotionId, label: emotions[emotionId]?.label || emotionId, provider, prompt,
            }));
        },
    }, dependencies);
}

export function runActionGenerationBatch(stateManager, { provider, actionIds }, dependencies) {
    return runGenerationBatch(stateManager, {
        kind: 'generate-action',
        emptyMessage: '選択中のアクションはありません。',
        getRequests(manifest) {
            const actions = manifest?.actions || {};
            return [...new Set(actionIds)]
                .filter((id) => id !== 'idle' && Object.hasOwn(actions, id))
                .map((actionId) => ({
                    kind: 'generate-action',
                    actionId,
                    label: actions[actionId]?.label || actionId,
                    provider,
                    mouthSet: 'auto',
                    prompt: stateManager.state.actionPromptDrafts.get(actionId) || '',
                }));
        },
    }, dependencies);
}

async function runGenerationBatch(stateManager, { kind, getRequests, emptyMessage }, {
    announce, saveRig, startJob, pollJob, cancelJob,
}) {
    const { state, notify } = stateManager;
    if (state.busy || !state.selectedMascotId || state.rigSource !== 'server') return;

    state.busy = true;
    state.activeJob = null;
    state.retryPollJobId = null;
    notify('batch-started');

    let queue;
    let errorMessage = '';
    let firstFailure = '';
    try {
        if (state.dirty) {
            await saveRig();
            state.dirty = false;
        }
        const requests = getRequests(state.manifest);
        if (requests.length === 0) {
            announce(emptyMessage);
            return;
        }
        queue = { kind, total: requests.length, completed: 0, failedIds: [], currentId: null, currentLabel: '', cancelled: false };
        state.batchQueue = queue;
        for (const [index, request] of requests.entries()) {
            if (queue.cancelled) break;

            const id = request.emotionId ?? request.actionId;
            queue.currentId = id;
            queue.currentLabel = request.label;
            announce(`一括生成 (${index + 1}/${queue.total}): ${request.label} (${id}) を生成中…`);
            notify('batch-progress');

            try {
                await startJob(request);
                if (queue.cancelled) await cancelJob();
                if (await pollJob() === 'succeeded') queue.completed++;
                else if (!queue.cancelled) {
                    queue.failedIds.push(id);
                    firstFailure ||= state.activeJob?.error || '';
                }
            } catch (err) {
                if (!queue.cancelled) {
                    queue.failedIds.push(id);
                    firstFailure ||= err?.message || '';
                }
                if (err.status === 401) {
                    errorMessage = '認証が必要なため中断しました。';
                    break;
                }
            } finally {
                queue.currentId = null;
                queue.currentLabel = '';
                if (!state.retryPollJobId) state.activeJob = null;
                notify('batch-progress');
            }
            if (state.retryPollJobId) {
                errorMessage = 'ジョブの状態を確認できなかったため中断しました。';
                break;
            }
            if (!queue.cancelled && index + 1 < requests.length) await waitBetweenJobs();
        }
    } catch (err) {
        errorMessage = `一括生成の準備に失敗しました。 ${err.message}`;
    } finally {
        state.batchQueue = null;
        state.busy = false;
        notify('batch-finished');
        if (queue) {
            const failureList = queue.failedIds.length ? `（${queue.failedIds.join('、')}）` : '';
            const result = queue.cancelled ? '一括生成をキャンセルしました。' : errorMessage || '一括生成が終了しました。';
            announce(`${result} 完了 ${queue.completed}/${queue.total} 件、失敗 ${queue.failedIds.length} 件${failureList}。${firstFailure ? ` 理由: ${firstFailure}` : ''}`, Boolean(errorMessage || queue.failedIds.length));
        } else if (errorMessage) {
            announce(errorMessage, true);
        }
    }
}
