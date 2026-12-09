/** tonarice サーバー API 通信およびローカルバンドル読込クライアント。 */

/** 共通 fetch JSON ラッパー。401 時は onAuthRequired を通知する。 */
async function requestJson(url, options = {}, onAuthRequired = null) {
    const response = await fetch(url, { credentials: 'same-origin', ...options });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.success !== true) {
        if (response.status === 401 && typeof onAuthRequired === 'function') {
            onAuthRequired();
        }
        const err = new Error(data.message || data.statusMessage || `通信エラー (HTTP ${response.status})`);
        err.status = response.status;
        throw err;
    }
    return data;
}

export function fetchMascots(onAuthRequired) {
    return requestJson('/api/mascots', { method: 'GET' }, onAuthRequired);
}

export function saveBrowserOutfit(formData, onAuthRequired) {
    return requestJson('/api/mascots/browser-outfit', { method: 'POST', body: formData }, onAuthRequired);
}

export function fetchSlotRig(mascotId, onAuthRequired) {
    const q = new URLSearchParams({ mascotId });
    return requestJson(`/api/mascot-studio/slot-rig?${q.toString()}`, { method: 'GET' }, onAuthRequired);
}

export function saveSlotRig(mascotId, manifest, onAuthRequired) {
    return requestJson(
        '/api/mascot-studio/slot-rig',
        {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mascotId, manifest }),
        },
        onAuthRequired,
    );
}

export function uploadSlotPart(formData, onAuthRequired) {
    return requestJson('/api/mascot-studio/slot-part', { method: 'POST', body: formData }, onAuthRequired);
}

export function resynthesizeMouth(mascotId, emotionId, includeClose = true, onAuthRequired = null) {
    return requestJson(
        '/api/mascot-studio/resynthesize-mouth',
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mascotId, emotionId, includeClose }),
        },
        onAuthRequired,
    );
}

export function initSlotRigFromMascot(mascotId, sourceImagePath = '', onAuthRequired = null) {
    return requestJson(
        '/api/mascot-studio/init-rig',
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mascotId, sourceImagePath }),
        },
        onAuthRequired,
    );
}

export function importSlotRigBundle(mascotId, { manifest, sheetBlob }, onAuthRequired = null) {
    const body = new FormData();
    body.set('mascotId', mascotId);
    body.set('manifest', JSON.stringify(manifest));
    body.set('sheetImage', sheetBlob, 'character_sheet.png');
    return requestJson('/api/mascot-studio/init-rig', { method: 'POST', body }, onAuthRequired);
}

export function importSlotRigZip(mascotId, zipFile, onAuthRequired = null) {
    const body = new FormData();
    body.set('mascotId', mascotId);
    body.set('zip', zipFile, zipFile.name || 'slot_rig.zip');
    return requestJson('/api/mascot-studio/import-zip', { method: 'POST', body }, onAuthRequired);
}

export function getExportSlotRigZipUrl(mascotId) {
    const q = new URLSearchParams({ mascotId });
    return `/api/mascot-studio/export-zip?${q.toString()}`;
}

export function getExportVideoKitUrl(mascotId, actions = ['walk', 'spin', 'jump'], aspectRatio = '9:16') {
    const q = new URLSearchParams({
        mascotId,
        actions: Array.isArray(actions) ? actions.join(',') : String(actions || 'walk,spin,jump'),
        aspectRatio,
    });
    return `/api/mascot-studio/export-video-kit?${q.toString()}`;
}

export function importMotionVideo(formData, onAuthRequired = null) {
    return requestJson('/api/mascot-studio/import-motion-video', { method: 'POST', body: formData }, onAuthRequired);
}

export function startStudioJob(payload, onAuthRequired = null) {
    return requestJson(
        '/api/mascot-studio/jobs',
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        },
        onAuthRequired,
    );
}

export function fetchStudioJob(jobId, onAuthRequired = null) {
    return requestJson(
        `/api/mascot-studio/jobs/${encodeURIComponent(jobId)}`,
        { method: 'GET', signal: AbortSignal.timeout(15_000) },
        onAuthRequired,
    );
}

export function cancelStudioJob(jobId, onAuthRequired = null) {
    return requestJson(`/api/mascot-studio/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' }, onAuthRequired);
}

/** ポーズ生成用に組み立てた既定の最終プロンプトを取得する。 */
export function previewPosePrompt(payload, onAuthRequired = null) {
    return requestJson('/api/mascot-studio/preview-pose-prompt', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    }, onAuthRequired);
}

/** AI にアクション・動的モーション用プロンプトの作成・改善を相談する。 */
export function assistActionPrompt(payload, onAuthRequired = null) {
    return requestJson(
        '/api/mascot-studio/assist-prompt',
        {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        },
        onAuthRequired,
    );
}

/** URL または Blob から Image をデコードして返す。 */
export async function decodeImageFromUrl(url) {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
}

/** 選択された複数ファイル（slot_rig.json + character_sheet.png）を読み込む。 */
export async function readLocalBundleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) {
        throw new Error('ファイルが選択されていません。');
    }
    const jsonFile = files.find((f) => f.name.toLowerCase().endsWith('.json'));
    const pngFile = files.find((f) => f.name.toLowerCase().endsWith('.png') || f.type === 'image/png');

    if (!jsonFile || !pngFile) {
        throw new Error('slot_rig.json と character_sheet.png の両方を同時に選択してください。');
    }

    const manifest = JSON.parse(await jsonFile.text());
    if (!manifest?.canvas || !manifest?.regions) {
        throw new Error('有効な slot_rig.json 形式ではありません。');
    }
    const objectUrl = URL.createObjectURL(pngFile);
    try {
        const sheetImage = await decodeImageFromUrl(objectUrl);
        return { manifest, sheetImage, sheetBlob: pngFile };
    } finally {
        URL.revokeObjectURL(objectUrl);
    }
}
