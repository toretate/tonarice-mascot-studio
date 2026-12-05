import { getMissingEmotionIds } from './state.js';

const waitBetweenJobs = () => new Promise((resolve) => setTimeout(resolve, 600));

export async function runEmotionGenerationBatch(stateManager, { provider, emotionIds, prompt }, {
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
    try {
        if (state.dirty) {
            await saveRig();
            state.dirty = false;
        }
        const ids = emotionIds === undefined
            ? getMissingEmotionIds(state.manifest)
            : [...new Set(emotionIds)].filter((id) => Object.hasOwn(state.manifest.emotions, id));
        if (ids.length === 0) {
            announce(emotionIds === undefined ? '未作成の感情はありません。' : '選択中の感情はありません。');
            return;
        }
        queue = { total: ids.length, completed: 0, failedIds: [], currentEmotionId: null, cancelled: false };
        state.batchQueue = queue;
        for (const [index, id] of ids.entries()) {
            if (queue.cancelled) break;

            const label = state.manifest.emotions[id]?.label || id;
            queue.currentEmotionId = id;
            announce(`一括生成 (${index + 1}/${queue.total}): ${label} (${id}) を生成中…`);
            notify('batch-progress');

            try {
                await startJob({ kind: 'generate-emotion', emotionId: id, label, provider, prompt });
                if (queue.cancelled) await cancelJob();
                if (await pollJob() === 'succeeded') queue.completed++;
                else if (!queue.cancelled) queue.failedIds.push(id);
            } catch (err) {
                if (!queue.cancelled) queue.failedIds.push(id);
                if (err.status === 401) {
                    errorMessage = '認証が必要なため中断しました。';
                    break;
                }
            } finally {
                queue.currentEmotionId = null;
                if (!state.retryPollJobId) state.activeJob = null;
                notify('batch-progress');
            }
            if (state.retryPollJobId) {
                errorMessage = 'ジョブの状態を確認できなかったため中断しました。';
                break;
            }
            if (!queue.cancelled && index + 1 < ids.length) await waitBetweenJobs();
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
            announce(`${result} 完了 ${queue.completed}/${queue.total} 件、失敗 ${queue.failedIds.length} 件${failureList}。`, Boolean(errorMessage || queue.failedIds.length));
        } else if (errorMessage) {
            announce(errorMessage, true);
        }
    }
}
