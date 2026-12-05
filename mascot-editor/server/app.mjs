/**
 * スタンドアロン mascot-editor HTTP アプリケーション（Node 標準モジュールのみ、ログイン不要）。
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {
    ALLOWED_EMOTION_SLOT_KINDS,
    DEFAULT_WORKSPACE_DIR,
    HttpError,
    MAX_JSON_BYTES,
    MAX_UPLOAD_BYTES,
    MODEL_NAME_PATTERN,
    PUBLIC_DIR,
    PYTHON_SERVICES_DIR,
    hasGeminiApiKey,
    isPngBuffer,
    isValidMascotId,
    isValidRegionName,
    isValidSlotId,
    resolveContainedPath,
    resolveEnvFilePath,
    sanitizeSecretText,
} from './config.mjs';
import { createJobManager } from './jobs.mjs';
import { createLocalMascotStorage } from './storage.mjs';

const MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.svg': 'image/svg+xml; charset=utf-8',
    '.ico': 'image/x-icon',
};

const ALLOWED_JOB_KINDS = new Set(['generate-base', 'generate-emotion', 'generate-action', 'reextract-emotions', 'reextract-actions']);
const ALLOWED_PROVIDERS = new Set(['gemini', 'local']);
const ALLOWED_STYLES = new Set(['auto', 'humanoid', 'nonhuman_crt']);

/** JSON レスポンスを返す。 */
function sendJson(res, statusCode, payload) {
    const body = JSON.stringify(payload);
    res.writeHead(statusCode, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
    });
    res.end(body);
}

/** 静的ファイルまたはローカル画像ファイルを送信する。 */
function sendFile(res, filePath, cacheControl = 'no-cache') {
    if (!filePath || !fs.existsSync(filePath)) {
        sendJson(res, 404, { success: false, message: 'ファイルが見つかりません。' });
        return;
    }
    const stat = fs.statSync(filePath);
    if (!stat.isFile()) {
        sendJson(res, 404, { success: false, message: 'ファイルが見つかりません。' });
        return;
    }
    const ext = path.extname(filePath).toLowerCase();
    const contentType = MIME_TYPES[ext] || 'application/octet-stream';
    res.writeHead(200, {
        'Content-Type': contentType,
        'Content-Length': stat.size,
        'Cache-Control': cacheControl,
        'X-Content-Type-Options': 'nosniff',
    });
    fs.createReadStream(filePath).pipe(res);
}

/** リクエストボディを上限サイズ付きで読み込む。 */
async function readRequestBuffer(req, maxBytes) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        let totalBytes = 0;
        let settled = false;

        req.on('data', (chunk) => {
            if (settled) {
                return;
            }
            totalBytes += chunk.length;
            if (totalBytes > maxBytes) {
                settled = true;
                req.destroy();
                reject(new HttpError(413, 'リクエストサイズが上限を超えています。'));
                return;
            }
            chunks.push(chunk);
        });

        req.on('end', () => {
            if (!settled) {
                settled = true;
                resolve(Buffer.concat(chunks));
            }
        });

        req.on('error', (err) => {
            if (!settled) {
                settled = true;
                reject(err);
            }
        });
    });
}

/** JSON ボディを解析して返す。 */
async function readJsonBody(req) {
    const buffer = await readRequestBuffer(req, MAX_JSON_BYTES);
    if (buffer.length === 0) {
        return {};
    }
    try {
        return JSON.parse(buffer.toString('utf8'));
    } catch {
        throw new HttpError(400, 'JSON の形式が不正です。');
    }
}

/** multipart/form-data ボディを Fetch Standard FormData として解析する。 */
async function readMultipartFormData(req, urlObj) {
    const maxMultipartBytes = MAX_UPLOAD_BYTES + 2 * 1024 * 1024;
    const buffer = await readRequestBuffer(req, maxMultipartBytes);
    const contentType = String(req.headers['content-type'] || '');
    try {
        const request = new Request(urlObj.toString(), {
            method: req.method || 'POST',
            headers: { 'content-type': contentType },
            body: buffer,
        });
        return await request.formData();
    } catch {
        throw new HttpError(400, 'multipart/form-data の解析に失敗しました。');
    }
}

/** FormData から文字列フィールドを取り出す。 */
function getFormFieldString(formData, name) {
    const value = formData.get(name);
    return typeof value === 'string' ? value.trim() : '';
}

/** FormData からバイナリファイル（Blob/File）を取り出す。 */
async function getFormFieldBuffer(formData, name) {
    const value = formData.get(name);
    if (!value || typeof value === 'string' || typeof value.arrayBuffer !== 'function') {
        return null;
    }
    const arrayBuffer = await value.arrayBuffer();
    return Buffer.from(arrayBuffer);
}

/** URL 文字列内にトラバーサル相当の危険セグメントがないか検査する。 */
function hasUnsafePathSegment(rawUrlPath) {
    const pathOnly = String(rawUrlPath || '').split(/[?#]/, 1)[0];
    if (/%(?:2e|%2e)/i.test(pathOnly) || pathOnly.includes('\\') || pathOnly.includes('\0')) {
        return true;
    }
    const segments = pathOnly.split('/');
    return segments.some((seg) => seg === '..' || seg === '.');
}

/** ループバック向けの Host ヘッダのみ許可し、DNS リバインディングを防ぐ。 */
function isLoopbackHostHeader(hostHeader) {
    return /^(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$/i.test(String(hostHeader || '').trim());
}

/** 変更系リクエストの Origin / Sec-Fetch-Site を検証し、他オリジンからの CSRF 書込を拒否する。 */
function validateMutationRequestOrigin(req, hostHeader) {
    const origin = req.headers.origin;
    if (origin !== undefined) {
        let parsedOrigin;
        try {
            parsedOrigin = new URL(String(origin));
        } catch {
            return false;
        }
        if (parsedOrigin.protocol !== 'http:' && parsedOrigin.protocol !== 'https:') {
            return false;
        }
        if (parsedOrigin.host.toLowerCase() !== String(hostHeader).toLowerCase()) {
            return false;
        }
    }
    const secFetchSite = req.headers['sec-fetch-site'];
    if (secFetchSite !== undefined) {
        const cleanSite = String(secFetchSite).trim().toLowerCase();
        if (cleanSite !== 'same-origin' && cleanSite !== 'none') {
            return false;
        }
    }
    return true;
}

/**
 * スタンドアロン mascot-editor HTTP サーバーを生成する。
 * @param {{
 *   workspaceDir?: string,
 *   publicDir?: string,
 *   pythonBin?: string,
 *   pythonDir?: string,
 *   envFile?: string,
 *   jobRunner?: Function,
 * }} [options]
 */
export function createStandaloneServer(options = {}) {
    const publicDir = path.resolve(options.publicDir || PUBLIC_DIR);
    const storage = createLocalMascotStorage(options.workspaceDir || DEFAULT_WORKSPACE_DIR);
    const jobs = createJobManager({
        storage,
        pythonBin: options.pythonBin,
        pythonDir: options.pythonDir || PYTHON_SERVICES_DIR,
        jobRunner: options.jobRunner,
    });
    const envFilePath = resolveEnvFilePath(options.envFile);

    const server = http.createServer(async (req, res) => {
        const method = String(req.method || 'GET').toUpperCase();
        const rawUrl = String(req.url || '/');

        try {
            if (hasUnsafePathSegment(rawUrl)) {
                sendJson(res, 403, { success: false, message: '不正なパスが指定されました。' });
                return;
            }

            const hostHeader = String(req.headers.host || '').trim();
            if (!isLoopbackHostHeader(hostHeader)) {
                sendJson(res, 403, { success: false, message: '許可されていない Host ヘッダです。' });
                return;
            }
            if ((method === 'POST' || method === 'PUT' || method === 'PATCH' || method === 'DELETE') && !validateMutationRequestOrigin(req, hostHeader)) {
                sendJson(res, 403, { success: false, message: '別オリジンからの変更リクエストは許可されていません。' });
                return;
            }
            const urlObj = new URL(rawUrl, `http://${hostHeader}`);
            const pathname = urlObj.pathname;

            // API ルート
            if (pathname === '/api/health' && method === 'GET') {
                sendJson(res, 200, {
                    success: true,
                    mode: 'standalone',
                    geminiConfigured: hasGeminiApiKey(envFilePath),
                    envFileConfigured: Boolean(envFilePath),
                });
                return;
            }

            if (pathname === '/api/mascots' && method === 'GET') {
                sendJson(res, 200, {
                    success: true,
                    mascots: storage.listMascots(),
                });
                return;
            }

            if (pathname === '/api/mascots/browser-outfit' && method === 'POST') {
                const formData = await readMultipartFormData(req, urlObj);
                const result = storage.saveBrowserOutfit({
                    operationId: getFormFieldString(formData, 'operationId'),
                    mascotId: getFormFieldString(formData, 'mascotId'),
                    name: getFormFieldString(formData, 'name'),
                    expectedOutfitId: getFormFieldString(formData, 'expectedOutfitId'),
                    expectedOutfitPath: getFormFieldString(formData, 'expectedOutfitPath'),
                    imageBuffer: await getFormFieldBuffer(formData, 'image'),
                });
                sendJson(res, 200, result);
                return;
            }

            if (pathname === '/api/mascot-studio/slot-rig' && method === 'GET') {
                const mascotId = String(urlObj.searchParams.get('mascotId') || '').trim();
                if (!isValidMascotId(mascotId)) {
                    throw new HttpError(400, 'マスコット ID が無効です。');
                }
                sendJson(res, 200, storage.readSlotRigPayload(mascotId));
                return;
            }

            if (pathname === '/api/mascot-studio/slot-rig' && method === 'PUT') {
                const body = await readJsonBody(req);
                const mascotId = typeof body?.mascotId === 'string' ? body.mascotId.trim() : '';
                if (!isValidMascotId(mascotId)) {
                    throw new HttpError(400, 'マスコット ID が無効です。');
                }
                sendJson(res, 200, storage.saveSlotRigManifest(mascotId, body?.manifest));
                return;
            }

            if (pathname === '/api/mascot-studio/slot-part' && method === 'POST') {
                const formData = await readMultipartFormData(req, urlObj);
                const mascotId = getFormFieldString(formData, 'mascotId');
                const regionName = getFormFieldString(formData, 'regionName');
                const emotionId = getFormFieldString(formData, 'emotionId');
                const slotKind = getFormFieldString(formData, 'slotKind');
                const actionId = getFormFieldString(formData, 'actionId');
                const actionLabel = getFormFieldString(formData, 'actionLabel');
                const canvasPosRaw = getFormFieldString(formData, 'canvasPos');
                const resynthesizeRaw = getFormFieldString(formData, 'resynthesizeMouth');
                const resynthesizeMouth = resynthesizeRaw === 'true' || resynthesizeRaw === '1';
                const imageBuffer = await getFormFieldBuffer(formData, 'image');

                if (!isValidMascotId(mascotId)) {
                    throw new HttpError(400, 'マスコット ID が無効です。');
                }
                if (!isValidRegionName(regionName)) {
                    throw new HttpError(400, 'リージョン名が無効です。');
                }
                if (emotionId && !isValidSlotId(emotionId)) {
                    throw new HttpError(400, '感情 ID が無効です。');
                }
                if (slotKind && !ALLOWED_EMOTION_SLOT_KINDS.has(slotKind)) {
                    throw new HttpError(400, 'スロット種別が無効です。');
                }
                if (actionId && !isValidSlotId(actionId)) {
                    throw new HttpError(400, 'アクション ID が無効です。');
                }
                if (!imageBuffer || !isPngBuffer(imageBuffer)) {
                    throw new HttpError(400, 'PNG 画像を指定してください。');
                }
                if (imageBuffer.length > MAX_UPLOAD_BYTES) {
                    throw new HttpError(413, '画像は 25 MiB 以下にしてください。');
                }

                const paths = storage.resolveMascotPaths(mascotId);
                if (!fs.existsSync(paths.manifestPath)) {
                    throw new HttpError(404, 'スロットリグがまだ作成されていません。');
                }

                const cliArgs = ['update-part', '--rig-dir', paths.rigDir, '--region', regionName];
                if (emotionId) cliArgs.push('--emotion', emotionId);
                if (slotKind) cliArgs.push('--slot-kind', slotKind);
                if (actionId) cliArgs.push('--action', actionId);
                if (actionLabel) cliArgs.push('--action-label', actionLabel);
                if (canvasPosRaw) {
                    let parsedPos;
                    try {
                        parsedPos = JSON.parse(canvasPosRaw);
                    } catch {
                        throw new HttpError(400, 'canvasPos JSON の形式が不正です。');
                    }
                    const rectStr = [parsedPos.x, parsedPos.y, parsedPos.w, parsedPos.h]
                        .map((v) => Math.round(Number(v)))
                        .join(',');
                    cliArgs.push('--canvas-pos', rectStr);
                }
                if (resynthesizeMouth) cliArgs.push('--resynthesize-mouth');

                const tempPngPath = path.join(os.tmpdir(), `tonarice-slot-part-${crypto.randomUUID()}.png`);
                try {
                    fs.writeFileSync(tempPngPath, imageBuffer);
                    cliArgs.push('--image', tempPngPath);
                    const cliResult = await jobs.runSlotCli(cliArgs);
                    const payload = storage.readSlotRigPayload(mascotId);
                    if (payload.manifest) {
                        storage.syncMascotConfigSlotRig(mascotId, payload.manifest);
                    }
                    sendJson(res, 200, {
                        ...payload,
                        updatedRegions: Array.isArray(cliResult.updatedRegions) ? cliResult.updatedRegions : [regionName],
                    });
                } finally {
                    fs.rmSync(tempPngPath, { force: true });
                }
                return;
            }

            if (pathname === '/api/mascot-studio/resynthesize-mouth' && method === 'POST') {
                const body = await readJsonBody(req);
                const mascotId = typeof body?.mascotId === 'string' ? body.mascotId.trim() : '';
                const emotionId = typeof body?.emotionId === 'string' ? body.emotionId.trim() : '';
                const includeClose = body?.includeClose !== false;

                if (!isValidMascotId(mascotId) || !isValidSlotId(emotionId)) {
                    throw new HttpError(400, 'マスコット ID または感情 ID が無効です。');
                }
                const paths = storage.resolveMascotPaths(mascotId);
                if (!fs.existsSync(paths.manifestPath)) {
                    throw new HttpError(404, 'スロットリグがまだ作成されていません。');
                }
                const cliArgs = ['resynthesize-mouth', '--rig-dir', paths.rigDir, '--emotion', emotionId];
                if (!includeClose) {
                    cliArgs.push('--no-include-close');
                }
                const cliResult = await jobs.runSlotCli(cliArgs);
                const payload = storage.readSlotRigPayload(mascotId);
                if (payload.manifest) {
                    storage.syncMascotConfigSlotRig(mascotId, payload.manifest);
                }
                sendJson(res, 200, {
                    ...payload,
                    updatedRegions: Array.isArray(cliResult.updatedRegions) ? cliResult.updatedRegions : [],
                });
                return;
            }

            if (pathname === '/api/mascot-studio/init-rig' && method === 'POST') {
                const contentType = String(req.headers['content-type'] || '').toLowerCase();
                if (contentType.includes('multipart/form-data')) {
                    const formData = await readMultipartFormData(req, urlObj);
                    const mascotId = getFormFieldString(formData, 'mascotId');
                    if (!isValidMascotId(mascotId)) {
                        throw new HttpError(400, 'マスコット ID が無効です。');
                    }
                    let parsedManifest;
                    try {
                        parsedManifest = JSON.parse(getFormFieldString(formData, 'manifest'));
                    } catch {
                        throw new HttpError(400, 'manifest JSON の構文が不正です。');
                    }
                    const sheetImageBuffer = await getFormFieldBuffer(formData, 'sheetImage');
                    sendJson(res, 200, storage.importSlotRigBundle(mascotId, parsedManifest, sheetImageBuffer));
                    return;
                }

                const body = await readJsonBody(req);
                const mascotId = typeof body?.mascotId === 'string' ? body.mascotId.trim() : '';
                const requestedSourcePath = typeof body?.sourceImagePath === 'string' ? body.sourceImagePath.trim() : '';
                if (!isValidMascotId(mascotId)) {
                    throw new HttpError(400, 'マスコット ID が無効です。');
                }
                const { paths, config, standingImagePath } = storage.resolveStandingImageForBase(mascotId, requestedSourcePath);
                if (!standingImagePath) {
                    throw new HttpError(404, '元の立ち絵 PNG ファイルが見つかりません。');
                }
                await jobs.runSlotCli([
                    'init',
                    '--rig-dir',
                    paths.rigDir,
                    '--base-image',
                    standingImagePath,
                    '--name',
                    String(config.name || mascotId),
                ]);
                const payload = storage.readSlotRigPayload(mascotId);
                if (payload.manifest) {
                    storage.syncMascotConfigSlotRig(mascotId, payload.manifest);
                }
                sendJson(res, 200, payload);
                return;
            }

            if (pathname === '/api/mascot-studio/jobs' && method === 'POST') {
                const body = await readJsonBody(req);
                const mascotId = typeof body?.mascotId === 'string' ? body.mascotId.trim() : '';
                const kind = typeof body?.kind === 'string' ? body.kind.trim() : '';
                const provider = typeof body?.provider === 'string' && body.provider.trim()
                    ? body.provider.trim()
                    : (kind === 'generate-base' ? 'local' : 'gemini');
                const style = typeof body?.style === 'string' && body.style.trim() ? body.style.trim() : 'auto';
                const label = typeof body?.label === 'string' ? body.label.trim().slice(0, 60) : '';
                const prompt = typeof body?.prompt === 'string' ? body.prompt.trim().slice(0, 600) : '';
                const model = typeof body?.model === 'string' && body.model.trim() ? body.model.trim() : '';

                if (!isValidMascotId(mascotId)) {
                    throw new HttpError(400, 'マスコット ID が無効です。');
                }
                if (!ALLOWED_JOB_KINDS.has(kind)) {
                    throw new HttpError(400, '未対応のジョブ種別です。');
                }
                if (!ALLOWED_PROVIDERS.has(provider)) {
                    throw new HttpError(400, '未対応の生成エンジンです。');
                }
                if (!ALLOWED_STYLES.has(style)) {
                    throw new HttpError(400, 'キャラクター種別が不正です。');
                }
                if (model && !MODEL_NAME_PATTERN.test(model)) {
                    throw new HttpError(400, 'モデル名指定が不正です。');
                }

                const paths = storage.resolveMascotPaths(mascotId);
                storage.readMascotConfig(mascotId);

                let cliArgs = [];
                let initialProgress = 'AI 生成ジョブを開始しました…';

                if (kind === 'generate-base') {
                    const sourcePath = typeof body?.sourceImagePath === 'string' ? body.sourceImagePath.trim() : '';
                    const { standingImagePath } = storage.resolveStandingImageForBase(mascotId, sourcePath);
                    cliArgs = ['generate-base', '--rig-dir', paths.rigDir, '--style', style, '--provider', provider];
                    if (standingImagePath) {
                        cliArgs.push('--base-image', standingImagePath);
                    } else if (!fs.existsSync(paths.manifestPath)) {
                        throw new HttpError(404, '立ち絵または既存スロットリグが見つかりません。');
                    }
                    initialProgress = 'のっぺらぼうベースと初期スロットを生成しています…';
                } else if (kind === 'reextract-emotions') {
                    const { emotionId, emotionIds } = body || {};
                    if (emotionIds !== undefined && (!Array.isArray(emotionIds) || emotionIds.length === 0 || emotionId !== undefined)) {
                        throw new HttpError(400, '再抽出する感情 ID が不正です。');
                    }
                    const targets = emotionIds ?? (emotionId === undefined ? [] : [emotionId]);
                    const ids = new Set();
                    for (const id of targets) {
                        if (typeof id !== 'string' || !isValidSlotId(id.trim())) {
                            throw new HttpError(400, '再抽出する感情 ID が不正です。');
                        }
                        ids.add(id.trim());
                    }
                    if (!fs.existsSync(paths.manifestPath)) {
                        throw new HttpError(404, '先に Step 1 でスロットリグを初期化してください。');
                    }
                    cliArgs = ['reextract-emotions', '--rig-dir', paths.rigDir];
                    for (const id of ids) cliArgs.push('--emotion', id);
                    initialProgress = '保存済み AI 画像からパーツを再抽出しています…';
                } else if (kind === 'reextract-actions') {
                    const { actionId, actionIds } = body || {};
                    if (actionIds !== undefined && (!Array.isArray(actionIds) || actionIds.length === 0 || actionId !== undefined)) {
                        throw new HttpError(400, '再登録するアクション ID が不正です。');
                    }
                    const targets = actionIds ?? (actionId === undefined ? [] : [actionId]);
                    const ids = new Set();
                    for (const id of targets) {
                        if (typeof id !== 'string' || !isValidSlotId(id.trim())) {
                            throw new HttpError(400, '再登録するアクション ID が不正です。');
                        }
                        ids.add(id.trim());
                    }
                    if (!fs.existsSync(paths.manifestPath)) {
                        throw new HttpError(404, '先に Step 1 でスロットリグを初期化してください。');
                    }
                    cliArgs = ['reextract-actions', '--rig-dir', paths.rigDir];
                    for (const id of ids) cliArgs.push('--action', id);
                    initialProgress = '保存済みアクション画像から再登録しています…';
                } else if (kind === 'generate-emotion') {
                    if (!fs.existsSync(paths.manifestPath)) {
                        throw new HttpError(404, '先に Step 1 でスロットリグを初期化してください。');
                    }
                    const emotionId = typeof body?.emotionId === 'string' ? body.emotionId.trim() : '';
                    if (!isValidSlotId(emotionId)) {
                        throw new HttpError(400, '感情 ID が不正です。');
                    }
                    cliArgs = ['generate-emotion', '--rig-dir', paths.rigDir, '--emotion', emotionId, '--provider', provider];
                    if (label) cliArgs.push('--label', label);
                    if (prompt) cliArgs.push('--prompt', prompt);
                    initialProgress = `感情 '${emotionId}' の 5 パーツを生成しています…`;
                } else {
                    if (!fs.existsSync(paths.manifestPath)) {
                        throw new HttpError(404, '先に Step 1 でスロットリグを初期化してください。');
                    }
                    const actionId = typeof body?.actionId === 'string' ? body.actionId.trim() : '';
                    const mouthSet = typeof body?.mouthSet === 'string' && body.mouthSet.trim() ? body.mouthSet.trim() : 'auto';
                    if (!isValidSlotId(actionId)) {
                        throw new HttpError(400, 'アクション ID が不正です。');
                    }
                    if (mouthSet !== 'auto' && !isValidSlotId(mouthSet)) {
                        throw new HttpError(400, 'mouthSet 指定が不正です。');
                    }
                    cliArgs = [
                        'generate-action',
                        '--rig-dir',
                        paths.rigDir,
                        '--action',
                        actionId,
                        '--mouth-set',
                        mouthSet,
                        '--provider',
                        provider,
                    ];
                    if (label) cliArgs.push('--label', label);
                    if (prompt) cliArgs.push('--prompt', prompt);
                    initialProgress = `アクション '${actionId}' を生成・顔ロック整列しています…`;
                }

                const skipModelAndEnv = kind === 'reextract-emotions' || kind === 'reextract-actions';
                if (!skipModelAndEnv && model) cliArgs.push('--model', model);
                if (!skipModelAndEnv && provider === 'gemini' && envFilePath) {
                    cliArgs.push('--env-file', envFilePath);
                }

                const job = jobs.startJob({
                    mascotId,
                    kind,
                    cliArgs,
                    initialProgress,
                });
                sendJson(res, 202, { success: true, job });
                return;
            }

            if (pathname.startsWith('/api/mascot-studio/jobs/')) {
                const jobId = decodeURIComponent(pathname.slice('/api/mascot-studio/jobs/'.length)).trim();
                if (method === 'GET') {
                    sendJson(res, 200, { success: true, job: jobs.getJob(jobId) });
                    return;
                }
                if (method === 'DELETE') {
                    sendJson(res, 200, { success: true, job: jobs.cancelJob(jobId) });
                    return;
                }
            }

            if (pathname.startsWith('/api/')) {
                sendJson(res, 404, { success: false, message: '未定義の API エンドポイントです。' });
                return;
            }

            // ローカルワークスペースアセット配信 (/mascots/local/<mascotId>/...)
            if (pathname.startsWith('/mascots/local/') && (method === 'GET' || method === 'HEAD')) {
                const assetPath = storage.resolvePublicAssetPath(pathname);
                if (!assetPath) {
                    sendJson(res, 403, { success: false, message: '許可されていないアセットパスです。' });
                    return;
                }
                sendFile(res, assetPath, 'no-store');
                return;
            }

            // 静的 UI 配信 (/ および /mascot-editor/)
            if (method === 'GET' || method === 'HEAD') {
                if (pathname === '/mascot-editor') {
                    res.writeHead(302, { Location: `/mascot-editor/${urlObj.search || ''}` });
                    res.end();
                    return;
                }
                let relativePublic = 'index.html';
                if (pathname === '/' || pathname === '/mascot-editor/') {
                    relativePublic = 'index.html';
                } else if (pathname.startsWith('/mascot-editor/')) {
                    relativePublic = decodeURIComponent(pathname.slice('/mascot-editor/'.length)) || 'index.html';
                } else {
                    relativePublic = decodeURIComponent(pathname.slice(1));
                }
                const targetFile = resolveContainedPath(publicDir, relativePublic);
                if (!targetFile) {
                    sendJson(res, 403, { success: false, message: '不正なパスが指定されました。' });
                    return;
                }
                sendFile(res, targetFile, 'no-cache');
                return;
            }

            sendJson(res, 405, { success: false, message: '許可されていない HTTP メソッドです。' });
        } catch (error) {
            if (error instanceof HttpError) {
                sendJson(res, error.statusCode, { success: false, message: error.message });
                return;
            }
            console.error('[mascot-editor] unexpected error:', sanitizeSecretText(error?.stack || error?.message || error));
            sendJson(res, 500, { success: false, message: 'サーバー内部エラーが発生しました。' });
        }
    });

    server.on('close', () => {
        jobs.dispose();
    });

    return { server, storage, jobs, envFilePath };
}
