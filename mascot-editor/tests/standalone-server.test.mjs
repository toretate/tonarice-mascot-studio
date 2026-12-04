/**
 * mascot-editor スタンドアロンローカルサーバーの統合テスト（node:test）。
 */
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import zlib from 'node:zlib';
import { createStandaloneServer } from '../server/app.mjs';

/** CRC32 テーブルを生成する（外部依存なし PNG 生成用）。 */
const CRC_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        }
        table[n] = c >>> 0;
    }
    return table;
})();

/** PNG チャンクを作成する。 */
function makePngChunk(type, data) {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length, 0);
    const typeBuf = Buffer.from(type, 'ascii');
    const body = Buffer.concat([typeBuf, data]);
    let crc = 0xffffffff;
    for (let i = 0; i < body.length; i++) {
        crc = CRC_TABLE[(crc ^ body[i]) & 0xff] ^ (crc >>> 8);
    }
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE((crc ^ 0xffffffff) >>> 0, 0);
    return Buffer.concat([len, body, crcBuf]);
}

/** 指定サイズの有効な RGBA PNG バッファ（背景透過・中央キャラクター風シルエット付き）を生成する。 */
function createTestCharacterPng(width = 128, height = 160) {
    const rawRows = [];
    const cx = Math.floor(width / 2);
    const cy = Math.floor(height / 2);
    for (let y = 0; y < height; y++) {
        const row = Buffer.alloc(1 + width * 4);
        row[0] = 0; // filter None
        for (let x = 0; x < width; x++) {
            const idx = 1 + x * 4;
            const inBody = Math.abs(x - cx) < width * 0.25 && y > height * 0.2 && y < height * 0.85;
            if (inBody) {
                const isEye = y > height * 0.34 && y < height * 0.40 && (Math.abs(x - (cx - 14)) < 5 || Math.abs(x - (cx + 14)) < 5);
                if (isEye) {
                    row[idx] = 20;
                    row[idx + 1] = 25;
                    row[idx + 2] = 35;
                    row[idx + 3] = 255;
                } else {
                    row[idx] = 180;
                    row[idx + 1] = 210;
                    row[idx + 2] = 240;
                    row[idx + 3] = 255;
                }
            }
        }
        rawRows.push(row);
    }
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(width, 0);
    ihdr.writeUInt32BE(height, 4);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    const idat = zlib.deflateSync(Buffer.concat(rawRows));
    return Buffer.concat([
        Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
        makePngChunk('IHDR', ihdr),
        makePngChunk('IDAT', idat),
        makePngChunk('IEND', Buffer.alloc(0)),
    ]);
}

/** 一時ディレクトリ上でテスト用スタンドアロンサーバーを起動する。 */
async function startTestServer(t, extraOptions = {}) {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mascot-editor-test-'));
    const workspaceDir = path.join(tmpRoot, 'workspace');
    const instance = createStandaloneServer({ workspaceDir, ...extraOptions });
    await new Promise((resolve) => instance.server.listen(0, '127.0.0.1', resolve));
    const address = instance.server.address();
    const baseUrl = `http://127.0.0.1:${address.port}`;

    t.after(async () => {
        await new Promise((resolve) => instance.server.close(resolve));
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    });

    return { baseUrl, workspaceDir, ...instance };
}

test('createStandaloneServer_静的UIとヘルスチェックで秘密情報を漏洩しない', async (t) => {
    const prevKey = process.env.GEMINI_API_KEY;
    const dummySecret = 'AIzaDummyTestKey1234567890abcdef';
    process.env.GEMINI_API_KEY = dummySecret;

    try {
        const { baseUrl } = await startTestServer(t);

        const rootRes = await fetch(`${baseUrl}/`);
        assert.equal(rootRes.status, 200);
        const rootHtml = await rootRes.text();
        assert.match(rootHtml, /data-tonarice-mascot-editor/);

        const subRes = await fetch(`${baseUrl}/mascot-editor/`);
        assert.equal(subRes.status, 200);

        const jsRes = await fetch(`${baseUrl}/editor.js`);
        assert.equal(jsRes.status, 200);
        assert.match(jsRes.headers.get('content-type') || '', /javascript/);

        const healthRes = await fetch(`${baseUrl}/api/health`);
        assert.equal(healthRes.status, 200);
        const healthText = await healthRes.text();
        assert.ok(!healthText.includes(dummySecret), 'ヘルスチェック応答に API キー値を含めないこと');
        const health = JSON.parse(healthText);
        assert.equal(health.success, true);
        assert.equal(health.mode, 'standalone');
        assert.equal(health.geminiConfigured, true);

        // fetch() は送信前に dot セグメントを正規化するため raw HTTP リクエストでトラバーサル拒否を検証する
        const traversalStatus = await new Promise((resolve, reject) => {
            const target = new URL(baseUrl);
            const req = http.request({
                hostname: target.hostname,
                port: target.port,
                path: '/mascots/local/%2e%2e/package.json',
                method: 'GET',
            }, (res) => {
                res.resume();
                resolve(res.statusCode);
            });
            req.on('error', reject);
            req.end();
        });
        assert.equal(traversalStatus, 403);

        // 別オリジンからの CSRF 変更リクエストおよび不正 Host ヘッダを 403 で拒否すること
        const targetUrl = new URL(baseUrl);
        const csrfStatus = await new Promise((resolve, reject) => {
            const req = http.request({
                hostname: targetUrl.hostname,
                port: targetUrl.port,
                path: '/api/mascot-studio/jobs',
                method: 'POST',
                headers: {
                    Origin: 'https://evil.example',
                    'Sec-Fetch-Site': 'cross-site',
                    'Content-Type': 'application/json',
                },
            }, (res) => {
                res.resume();
                resolve(res.statusCode);
            });
            req.on('error', reject);
            req.end('{}');
        });
        assert.equal(csrfStatus, 403);

        const badHostStatus = await new Promise((resolve, reject) => {
            const req = http.request({
                hostname: targetUrl.hostname,
                port: targetUrl.port,
                path: '/api/health',
                method: 'GET',
                headers: { Host: 'evil.example:4173' },
            }, (res) => {
                res.resume();
                resolve(res.statusCode);
            });
            req.on('error', reject);
            req.end();
        });
        assert.equal(badHostStatus, 403);
    } finally {
        if (prevKey === undefined) {
            delete process.env.GEMINI_API_KEY;
        } else {
            process.env.GEMINI_API_KEY = prevKey;
        }
    }
});

test('saveBrowserOutfit_立ち絵保存とマスコット一覧取得と楽観ロック409およびアセット配信', async (t) => {
    const { baseUrl } = await startTestServer(t);

    const emptyList = await (await fetch(`${baseUrl}/api/mascots`)).json();
    assert.equal(emptyList.success, true);
    assert.deepEqual(emptyList.mascots, []);

    const pngBytes = createTestCharacterPng();
    const opId = crypto.randomUUID();
    const form = new FormData();
    form.append('operationId', opId);
    form.append('name', 'ねこロボット');
    form.append('image', new Blob([pngBytes], { type: 'image/png' }), 'standing.png');

    const saveRes = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: form });
    assert.equal(saveRes.status, 200);
    const saved = await saveRes.json();
    assert.equal(saved.success, true);
    assert.equal(saved.mascotId, `mascot_${opId}`);
    assert.equal(saved.outfitId, `outfit_${opId}`);
    assert.ok(saved.path.startsWith(`/mascots/local/${saved.mascotId}/outfits/`));

    // 同じ operationId の再送は冪等に応答すること
    const replayForm = new FormData();
    replayForm.append('operationId', opId);
    replayForm.append('name', 'ねこロボット');
    replayForm.append('image', new Blob([pngBytes], { type: 'image/png' }), 'standing.png');
    const replayRes = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: replayForm });
    assert.equal(replayRes.status, 200);
    assert.deepEqual(await replayRes.json(), saved);

    // 保存した立ち絵画像が取得できること
    const imgRes = await fetch(`${baseUrl}${saved.path}`);
    assert.equal(imgRes.status, 200);
    const fetchedBuf = Buffer.from(await imgRes.arrayBuffer());
    assert.equal(fetchedBuf.equals(pngBytes), true);

    // 同じ立ち絵を開いた 2 画面同時編集で片方が更新した後は ?v= 不一致でも 409 楽観ロックエラーになること
    const updateFormA = new FormData();
    updateFormA.append('operationId', crypto.randomUUID());
    updateFormA.append('mascotId', saved.mascotId);
    updateFormA.append('name', 'ねこロボット');
    updateFormA.append('expectedOutfitId', saved.outfitId);
    updateFormA.append('expectedOutfitPath', saved.path);
    updateFormA.append('image', new Blob([pngBytes], { type: 'image/png' }), 'standing2.png');
    const updateResA = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: updateFormA });
    assert.equal(updateResA.status, 200);

    const conflictForm = new FormData();
    conflictForm.append('operationId', crypto.randomUUID());
    conflictForm.append('mascotId', saved.mascotId);
    conflictForm.append('name', 'ねこロボット改');
    conflictForm.append('expectedOutfitId', saved.outfitId);
    conflictForm.append('expectedOutfitPath', saved.path);
    conflictForm.append('image', new Blob([pngBytes], { type: 'image/png' }), 'standing3.png');
    const conflictRes = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: conflictForm });
    assert.equal(conflictRes.status, 409);

    // サーバー再起動をまたいで同じ workspaceDir から同じ operationId を再送しても同一マスコットとして冪等応答すること
    const workspaceRoot = path.join(os.tmpdir(), `mascot-editor-restart-${crypto.randomUUID()}`);
    const restartOpId = crypto.randomUUID();
    try {
        const srv1 = createStandaloneServer({ workspaceDir: path.join(workspaceRoot, 'workspace') });
        await new Promise((r) => srv1.server.listen(0, '127.0.0.1', r));
        const url1 = `http://127.0.0.1:${srv1.server.address().port}`;
        const f1 = new FormData();
        f1.append('operationId', restartOpId);
        f1.append('name', '再起動テスト');
        f1.append('image', new Blob([pngBytes], { type: 'image/png' }), 's.png');
        const firstSaved = await (await fetch(`${url1}/api/mascots/browser-outfit`, { method: 'POST', body: f1 })).json();
        await new Promise((r) => srv1.server.close(r));

        const srv2 = createStandaloneServer({ workspaceDir: path.join(workspaceRoot, 'workspace') });
        await new Promise((r) => srv2.server.listen(0, '127.0.0.1', r));
        const url2 = `http://127.0.0.1:${srv2.server.address().port}`;
        const f2 = new FormData();
        f2.append('operationId', restartOpId);
        f2.append('name', '再起動テスト');
        f2.append('image', new Blob([pngBytes], { type: 'image/png' }), 's.png');
        const secondRes = await fetch(`${url2}/api/mascots/browser-outfit`, { method: 'POST', body: f2 });
        assert.equal(secondRes.status, 200);
        assert.deepEqual(await secondRes.json(), firstSaved);
        await new Promise((r) => srv2.server.close(r));
    } finally {
        fs.rmSync(workspaceRoot, { recursive: true, force: true });
    }

    // 非 PNG アップロードは 400 で拒否すること
    const badForm = new FormData();
    badForm.append('operationId', crypto.randomUUID());
    badForm.append('name', '不正画像');
    badForm.append('image', new Blob([Buffer.from('not-a-png')], { type: 'image/png' }), 'bad.png');
    const badRes = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: badForm });
    assert.equal(badRes.status, 400);
});

test('slotRig_initRigとGETとPUTと実PythonのgenerateBaseをlocalプロバイダで非同期実行できる', async (t) => {
    const { baseUrl } = await startTestServer(t);
    const pngBytes = createTestCharacterPng(192, 224);

    // 1. 立ち絵保存
    const saveForm = new FormData();
    saveForm.append('operationId', crypto.randomUUID());
    saveForm.append('name', 'スタンドアロンロボ');
    saveForm.append('image', new Blob([pngBytes], { type: 'image/png' }), 'robot.png');
    const saved = await (await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: saveForm })).json();
    const mascotId = saved.mascotId;

    // 2. 初期状態では slot_rig 未存在
    const beforeRig = await (await fetch(`${baseUrl}/api/mascot-studio/slot-rig?mascotId=${encodeURIComponent(mascotId)}`)).json();
    assert.equal(beforeRig.success, true);
    assert.equal(beforeRig.exists, false);

    // 3. init-rig (JSON) で Python slot_cli init を実行
    const initRes = await fetch(`${baseUrl}/api/mascot-studio/init-rig`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId }),
    });
    assert.equal(initRes.status, 200);
    const initPayload = await initRes.json();
    assert.equal(initPayload.success, true);
    assert.equal(initPayload.exists, true);
    assert.equal(initPayload.manifest.format, 'tonarice_slot_rig_v1');

    // 4. PUT /api/mascot-studio/slot-rig でマニフェスト保存
    const updatedManifest = { ...initPayload.manifest, version: 1 };
    const putRes = await fetch(`${baseUrl}/api/mascot-studio/slot-rig`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId, manifest: updatedManifest }),
    });
    assert.equal(putRes.status, 200);
    const putPayload = await putRes.json();
    assert.equal(putPayload.success, true);

    // 5. POST /api/mascot-studio/jobs (generate-base, provider=local) を実行して完了までポーリング
    const jobStartRes = await fetch(`${baseUrl}/api/mascot-studio/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            mascotId,
            kind: 'generate-base',
            provider: 'local',
            style: 'auto',
        }),
    });
    assert.equal(jobStartRes.status, 202);
    const { job: startedJob } = await jobStartRes.json();
    assert.ok(startedJob.id);

    let finalJob = startedJob;
    const deadline = Date.now() + 45_000;
    while ((finalJob.status === 'queued' || finalJob.status === 'running') && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 250));
        const pollRes = await fetch(`${baseUrl}/api/mascot-studio/jobs/${encodeURIComponent(startedJob.id)}`);
        assert.equal(pollRes.status, 200);
        const pollData = await pollRes.json();
        finalJob = pollData.job;
    }

    assert.equal(finalJob.status, 'succeeded', `ジョブ失敗: ${finalJob.error || ''}`);
    assert.equal(finalJob.result.exists, true);
    assert.equal(finalJob.result.manifest.format, 'tonarice_slot_rig_v1');
    assert.ok(finalJob.result.sheetImageUrl.startsWith(`/mascots/local/${mascotId}/slot_rig/character_sheet.png`));

    const sheetRes = await fetch(`${baseUrl}${finalJob.result.sheetImageUrl}`);
    assert.equal(sheetRes.status, 200);
    assert.match(sheetRes.headers.get('content-type') || '', /image\/png/);

    // 存在しないジョブ ID の取得・キャンセルは 404
    const missingDel = await fetch(`${baseUrl}/api/mascot-studio/jobs/${crypto.randomUUID()}`, { method: 'DELETE' });
    assert.equal(missingDel.status, 404);
});

test('jobs_キャンセル要求後も子プロセス終了までは409排他を維持し終了後に解除する', async (t) => {
    let activeCallbacks = null;
    const { baseUrl } = await startTestServer(t, {
        jobRunner: (_args, cb) => {
            activeCallbacks = cb;
            return { cancel: () => {} };
        },
    });
    const pngBytes = createTestCharacterPng();
    const form = new FormData();
    form.append('operationId', crypto.randomUUID());
    form.append('name', 'キャンセル排他確認');
    form.append('image', new Blob([pngBytes], { type: 'image/png' }), 's.png');
    const saved = await (await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: form })).json();

    const startRes = await fetch(`${baseUrl}/api/mascot-studio/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId: saved.mascotId, kind: 'generate-base', provider: 'local' }),
    });
    assert.equal(startRes.status, 202);
    const { job } = await startRes.json();

    const cancelRes = await fetch(`${baseUrl}/api/mascot-studio/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
    assert.equal(cancelRes.status, 200);
    assert.equal((await cancelRes.json()).job.status, 'cancelled');

    // 子プロセスがまだ終了していない間は同一マスコットの次ジョブを 409 で抑止する
    const blockedRes = await fetch(`${baseUrl}/api/mascot-studio/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId: saved.mascotId, kind: 'generate-base', provider: 'local' }),
    });
    assert.equal(blockedRes.status, 409);

    // 子プロセス終了コールバック後に排他が解除され起動できる
    activeCallbacks.onComplete(1, '', '');
    const nextRes = await fetch(`${baseUrl}/api/mascot-studio/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId: saved.mascotId, kind: 'generate-base', provider: 'local' }),
    });
    assert.equal(nextRes.status, 202);
});
