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
import { ACTION_PRESET_GROUPS, createActionSlot } from '../public/js/action-presets.js';
import { runActionGenerationBatch, runEmotionGenerationBatch } from '../public/js/generation-batch.js';
import { createEditorState, getMissingEmotionIds, isEmotionMissingParts } from '../public/js/state.js';
import { EMOTION_PRESETS } from '../public/js/emotion-presets.js';
import { StageRenderer } from '../public/js/stage-renderer.js';
import { createStandaloneServer } from '../server/app.mjs';

test('renderEmotionPreview 赤面を目と口の背面に描画し旧リグも表示する', (t) => {
    const canvas = { getContext: () => ({}), addEventListener: () => {} };
    globalThis.document = { createElement: () => canvas };
    t.after(() => { delete globalThis.document; });
    const manager = createEditorState();
    const { state } = manager;
    state.sheetImage = {};
    state.forceEyeClose = true;
    state.forceMouthKey = 'mouth_open';
    const emotion = { face_tint: 'tint', eye_close: 'eye', mouth_open: 'mouth' };
    state.manifest = {
        emotions: { embarrassment: emotion },
        regions: Object.fromEntries(['base', 'tint', 'eye', 'mouth'].map((id, x) => [
            id, { sheet: { x, y: 0, w: 1, h: 1 }, canvasPos: { x, y: 0, w: 1, h: 1 } },
        ])),
    };
    const draws = [];
    const ctx = {
        canvas: { width: 180, height: 180 },
        clearRect() {}, save() {}, restore() {}, setTransform() {},
        drawImage(_sheet, x) { draws.push(x); },
    };
    const renderer = new StageRenderer(canvas, manager, () => {});
    renderer.renderEmotionPreview(ctx, 'embarrassment', performance.now());
    assert.deepEqual(draws.splice(0), [0, 1, 2, 3]);
    delete emotion.face_tint;
    renderer.renderEmotionPreview(ctx, 'embarrassment', performance.now());
    assert.deepEqual(draws, [0, 2, 3]);
});

test('StageRenderer アクションの旧口セット指定よりプレビュー感情の目と口を使う', (t) => {
    const drawn = [];
    const canvas = {
        width: 800, height: 600,
        getContext: () => ({ clearRect() {}, drawImage() {} }),
        getBoundingClientRect: () => ({ width: 0, height: 0 }),
        addEventListener() {},
    };
    const offscreen = {
        getContext: () => ({
            clearRect() {}, save() {}, restore() {},
            drawImage(_sheet, x) { drawn.push(x); },
            transform(...matrix) { drawn.push(matrix); },
        }),
    };
    globalThis.document = { createElement: () => offscreen };
    t.after(() => { delete globalThis.document; });
    const manager = createEditorState();
    const { state } = manager;
    Object.assign(state, {
        rigLoaded: true,
        stageMode: 'rig',
        sheetImage: {},
        showGuides: false,
        selectedAction: 'wave',
        selectedEmotion: 'joy',
        forceMouthKey: 'mouth_open',
    });
    state.manifest = {
        actions: { wave: { baseRegion: 'wave', mouthSet: 'normal' } },
        emotions: {
            normal: { eye_open: 'normalEye', mouth_open: 'normalMouth' },
            joy: { eye_open: 'joyEye', mouth_open: 'joyMouth' },
        },
        regions: Object.fromEntries(['wave', 'normalEye', 'normalMouth', 'joyEye', 'joyMouth'].map((id, x) => [
            id, { sheet: { x, y: 0, w: 1, h: 1 }, canvasPos: { x, y: 0, w: 1, h: 1 } },
        ])),
    };
    const renderer = new StageRenderer(canvas, manager, () => {});
    renderer.render(renderer.startTime);
    assert.deepEqual(drawn.splice(0), [0, 3, 4]);
    state.selectedEmotion = 'normal';
    renderer.render(renderer.startTime);
    assert.deepEqual(drawn.splice(0), [0, 1, 2]);

    // 基準の顔中心を起点に、顔レイヤーだけを移動・拡縮する。
    state.manifest.faceRect = { x: 300, y: 160, width: 200, height: 180 };
    state.manifest.actions.wave.faceTransform = { x: 12, y: -5, scale: 1.25 };
    renderer.render(renderer.startTime);
    assert.deepEqual(drawn, [0, [1.25, 0, 0, 1.25, -88, -67.5], 1, 2]);

    // 回転指定時も顔中心を基準に時計回りで顔レイヤーだけを回す。
    drawn.length = 0;
    state.manifest.actions.wave.faceTransform = { x: 10, y: -20, scale: 1, rotation: 90 };
    renderer.render(renderer.startTime);
    assert.equal(drawn[0], 0);
    assert.equal(drawn[2], 1);
    assert.equal(drawn[3], 2);
    const mat = drawn[1];
    assert.ok(Math.abs(mat[0]) < 1e-9 && Math.abs(mat[1] - 1) < 1e-9);
    assert.ok(Math.abs(mat[2] + 1) < 1e-9 && Math.abs(mat[3]) < 1e-9);
    assert.ok(Math.abs(mat[4] - 660) < 1e-9 && Math.abs(mat[5] + 170) < 1e-9);
});

test('StageRenderer プレビューのドラッグは表示位置だけを移動する', (t) => {
    const listeners = {};
    const canvas = {
        width: 800, height: 600,
        getContext: () => ({}),
        getBoundingClientRect: () => ({ left: 0, top: 0, width: 400, height: 300 }),
        addEventListener: (name, callback) => { listeners[name] = callback; },
        setPointerCapture() {},
    };
    globalThis.document = { createElement: () => ({ getContext: () => ({}) }) };
    t.after(() => { delete globalThis.document; });
    const manager = createEditorState();
    manager.state.step = 4;
    manager.state.manifest = { regions: {} };
    const renderer = new StageRenderer(canvas, manager, () => assert.fail('リグが変更されました'));
    renderer.lastViewMetrics = { mode: 'rig', ox: 0, oy: 0, scale: 1 };
    listeners.pointerdown({ pointerId: 1, button: 0, clientX: 20, clientY: 30 });
    listeners.pointermove({ pointerId: 1, clientX: 120, clientY: 105 });
    assert.ok(Math.abs(renderer.panX - 0.25) < 1e-9);
    assert.ok(Math.abs(renderer.panY - 0.25) < 1e-9);
    listeners.pointercancel({ pointerId: 1 });
    assert.equal(renderer.dragSession, null);
    assert.equal(manager.state.dirty, false);
    renderer.resetPan();
    assert.equal(renderer.panX, 0);
    assert.equal(renderer.panY, 0);
    renderer.lastViewMetrics = { mode: 'rig', ox: 0, oy: 0, scale: 1, lw: 800, lh: 600 };
    let prevented = false;
    const wheel = { clientX: 120, clientY: 105, deltaY: -120, deltaMode: 0, preventDefault: () => { prevented = true; } };
    listeners.wheel(wheel);
    assert.equal(manager.state.zoomPreset, 1);
    assert.equal(prevented, false);
    listeners.wheel({ ...wheel, ctrlKey: true });
    assert.ok(manager.state.zoomPreset > 1);
    assert.equal(prevented, true);
    const { ox, oy, scale } = renderer.lastViewMetrics;
    assert.ok(Math.abs((240 - ox) / scale - 240) < 1e-9);
    assert.ok(Math.abs((210 - oy) / scale - 210) < 1e-9);
    listeners.wheel({ ...wheel, ctrlKey: true, deltaY: 120 });
    assert.ok(Math.abs(manager.state.zoomPreset - 1) < 1e-9);
});

test('ACTION_PRESET_GROUPS 会話用の12ポーズを口セット自動の独立した枠にする', () => {
    const presets = ACTION_PRESET_GROUPS.flatMap(({ presets: group }) => group);
    const ids = presets.map(({ id }) => id);
    assert.deepEqual(ids, [
        'wave', 'welcome', 'listen', 'acknowledge', 'think', 'wait',
        'explain', 'point', 'thank', 'apologize', 'encourage', 'cheer',
    ]);
    for (const preset of presets) {
        const slot = createActionSlot(preset.label, preset.motion);
        assert.equal(slot.label, preset.label);
        assert.equal(slot.mouthSet, 'auto');
        assert.equal(slot.baseRegion, 'base');
        assert.deepEqual(slot.motion, { breathAmp: 1, ...preset.motion });
        slot.motion.hopAmp = 99;
        assert.notEqual(preset.motion.hopAmp, 99);
    }
});

test('EMOTION_PRESETS の28件のID・日本語ラベル・分類が仕様書と一致する', () => {
    const specUrl = new URL('../../docs/specs/マスコット表情仕様書.md', import.meta.url);
    const section = fs.readFileSync(specUrl, 'utf8').split('### 1.1')[1].split('### 1.2')[0];
    const expected = Array.from(
        section.matchAll(/^\| `([a-z]+)` \| ([^|]+?) \| ([^|]+?) \|$/gm),
        ([, id, label, category]) => ({ id, label, category }),
    );

    assert.equal(EMOTION_PRESETS.length, 28);
    assert.equal(new Set(EMOTION_PRESETS.map(({ id }) => id)).size, 28);
    assert.deepEqual(EMOTION_PRESETS, expected);
});

test('isEmotionMissingParts 開き目・大口・中口の未設定とリージョン欠損を検出する', () => {
    const emotion = { eye_open: 'eye', mouth_open: 'large', mouth_open2: 'medium' };
    const regions = { eye: {}, large: {}, medium: {} };
    assert.equal(isEmotionMissingParts({ emotions: { joy: emotion }, regions }, 'joy'), false);
    assert.equal(isEmotionMissingParts({ emotions: { joy: emotion } }, 'joy'), true);
    assert.equal(isEmotionMissingParts(null, 'joy'), true);
    for (const key of Object.keys(emotion)) {
        assert.equal(isEmotionMissingParts({
            emotions: { joy: { ...emotion, [key]: null } },
            regions,
        }, 'joy'), true);
        assert.equal(isEmotionMissingParts({
            emotions: { joy: emotion },
            regions: { ...regions, [emotion[key]]: undefined },
        }, 'joy'), true);
    }
});

test('getMissingEmotionIds 通常系を優先し作成済みを除いて登録順を保つ', () => {
    const manifest = {
        emotions: {
            joy: {},
            neutral: {},
            surprise: { eye_open: 'eye', mouth_open: 'large', mouth_open2: 'medium' },
            sadness: {},
            normal: {},
        },
        regions: { eye: {}, large: {}, medium: {} },
    };
    assert.deepEqual(getMissingEmotionIds(manifest), ['normal', 'neutral', 'joy', 'sadness']);
    assert.deepEqual(getMissingEmotionIds(undefined), []);
});

test('runActionGenerationBatch 選んだポーズを順に生成し各ポーズのプロンプトと口セット自動を使う', async () => {
    const manager = createEditorState();
    const { state } = manager;
    state.selectedMascotId = 'fixture';
    state.rigSource = 'server';
    state.manifest = { actions: { idle: {}, wave: { label: '手を振る', mouthSet: 'joy' }, think: {} } };
    state.dirty = true;
    state.actionPromptDrafts.set('think', '顔を隠さず考える');
    const calls = [];
    const requests = [];

    await runActionGenerationBatch(manager, { provider: 'local', actionIds: ['idle', 'wave', 'think', 'wave'] }, {
        announce: () => {},
        saveRig: async () => { calls.push('save'); },
        startJob: async (request) => {
            assert.equal(state.batchQueue.kind, 'generate-action');
            assert.equal(state.batchQueue.currentId, request.actionId);
            requests.push(request);
            calls.push(request.actionId);
        },
        pollJob: async () => {
            const id = state.batchQueue.currentId;
            calls.push(`poll:${id}`);
            return id === 'wave' ? 'failed' : 'succeeded';
        },
    });

    assert.deepEqual(calls, ['save', 'wave', 'poll:wave', 'think', 'poll:think']);
    assert.deepEqual(requests, [
        { kind: 'generate-action', actionId: 'wave', label: '手を振る', provider: 'local', mouthSet: 'auto', prompt: '' },
        { kind: 'generate-action', actionId: 'think', label: 'think', provider: 'local', mouthSet: 'auto', prompt: '顔を隠さず考える' },
    ]);
    assert.equal(state.busy, false);
    assert.equal(state.batchQueue, null);
});

function createBatchTestState(emotions) {
    const manager = createEditorState();
    Object.assign(manager.state, {
        manifest: { emotions },
        selectedMascotId: 'test-mascot',
        rigSource: 'server',
        dirty: true,
    });
    return manager;
}

test('runEmotionGenerationBatch 保存後に直列実行し失敗した感情を集計する', async () => {
    const manager = createBatchTestState({ joy: {}, normal: {} });
    const { state } = manager;
    const calls = [];
    let current = null;
    await runEmotionGenerationBatch(manager, { provider: 'local' }, {
        announce: (message) => calls.push(message),
        saveRig: async () => { calls.push('保存'); },
        startJob: async ({ emotionId, provider }) => {
            assert.equal(provider, 'local');
            assert.equal(current, null);
            assert.equal(state.busy, true);
            assert.equal(state.dirty, false);
            current = emotionId;
            calls.push(`開始 ${emotionId}`);
        },
        pollJob: async () => {
            calls.push(`完了 ${current}`);
            const status = current === 'normal' ? 'failed' : 'succeeded';
            if (status === 'failed') state.activeJob = { error: 'パーツシートに収まりませんでした。' };
            current = null;
            return status;
        },
    });
    assert.deepEqual(calls.filter((item) => /^(保存|開始|完了 [a-z])/.test(item)), [
        '保存', '開始 normal', '完了 normal', '開始 joy', '完了 joy',
    ]);
    assert.match(calls.at(-1), /完了 1\/2 件、失敗 1 件（normal）。 理由: パーツシートに収まりませんでした。/);
    assert.equal(state.busy, false);
    assert.equal(state.batchQueue, null);
});

test('runEmotionGenerationBatch チェックした感情だけを作成済みでも再生成する', async () => {
    const manager = createBatchTestState({ joy: {}, normal: {}, surprise: {} });
    manager.state.manifest.emotions.joy = { eye_open: 'eye', mouth_open: 'mouth', mouth_open2: 'mouth2' };
    manager.state.manifest.regions = { eye: {}, mouth: {}, mouth2: {} };
    const requests = [];
    await runEmotionGenerationBatch(manager, { provider: 'local', emotionIds: ['joy'], prompt: '追加指示' }, {
        announce: () => {},
        saveRig: async () => {},
        startJob: async (request) => { requests.push(request); },
        pollJob: async () => 'succeeded',
    });
    assert.deepEqual(requests, [{
        kind: 'generate-emotion', emotionId: 'joy', label: 'joy', provider: 'local', prompt: '追加指示',
    }]);
});

test('runEmotionGenerationBatch 開始要求中にキャンセルすると現在のジョブだけを停止する', async () => {
    const manager = createBatchTestState({ joy: {}, normal: {} });
    const calls = [];
    await runEmotionGenerationBatch(manager, { provider: 'local' }, {
        announce: (message) => calls.push(message),
        saveRig: async () => {},
        startJob: async ({ emotionId }) => {
            calls.push(emotionId);
            manager.state.batchQueue.cancelled = true;
        },
        cancelJob: async () => { calls.push('キャンセル要求'); },
        pollJob: async () => 'cancelled',
    });
    assert.equal(calls.includes('joy'), false);
    assert.ok(calls.includes('キャンセル要求'));
    assert.match(calls.at(-1), /キャンセルしました。 完了 0\/2 件、失敗 0 件/);
    assert.equal(manager.state.busy, false);
    assert.equal(manager.state.batchQueue, null);
});

test('runEmotionGenerationBatch 認証エラーで残りの感情を起動せず終了する', async () => {
    const manager = createBatchTestState({ joy: {}, normal: {} });
    const started = [];
    const messages = [];
    await runEmotionGenerationBatch(manager, { provider: 'local' }, {
        announce: (message) => messages.push(message),
        saveRig: async () => {},
        startJob: async ({ emotionId }) => { started.push(emotionId); },
        pollJob: async () => { throw Object.assign(new Error('認証エラー'), { status: 401 }); },
    });
    assert.deepEqual(started, ['normal']);
    assert.match(messages.at(-1), /認証が必要なため中断しました/);
    assert.equal(manager.state.busy, false);
    assert.equal(manager.state.batchQueue, null);
});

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


test('jobs_保存済み画像の再抽出を受け付け不正な感情IDを拒否する', async (t) => {
    const calls = [];
    const { baseUrl, storage } = await startTestServer(t, {
        jobRunner: (args, callbacks) => {
            calls.push({ args, callbacks });
            return { cancel: () => {} };
        },
    });
    const form = new FormData();
    form.append('operationId', crypto.randomUUID());
    form.append('name', '再抽出の確認');
    const png = createTestCharacterPng();
    form.append('image', new Blob([png], { type: 'image/png' }), 's.png');
    const saveRes = await fetch(`${baseUrl}/api/mascots/browser-outfit`, { method: 'POST', body: form });
    assert.equal(saveRes.status, 200);
    const { mascotId } = await saveRes.json();
    const paths = storage.resolveMascotPaths(mascotId);
    const post = (extra) => fetch(`${baseUrl}/api/mascot-studio/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mascotId, kind: 'reextract-emotions', ...extra }),
    });

    assert.equal((await post({ emotionId: '../bad' })).status, 400);
    assert.equal((await post({ emotionId: null })).status, 400);
    assert.equal((await post({ emotionIds: [] })).status, 400);
    assert.equal((await post({ emotionIds: ['normal', '../bad'] })).status, 400);
    assert.equal((await post({ emotionId: 'normal', emotionIds: ['amusement'] })).status, 400);
    assert.equal((await post({})).status, 404);
    assert.equal(calls.length, 0);

    const aiRaw = path.join(paths.rigDir, 'ai_raw');
    fs.mkdirSync(aiRaw, { recursive: true });
    fs.writeFileSync(path.join(aiRaw, 'base_noface_raw.png'), png);
    fs.writeFileSync(paths.manifestPath, JSON.stringify({ sheetImage: 'character_sheet.png', regions: {} }));
    fs.writeFileSync(path.join(paths.rigDir, 'character_sheet.png'), png);
    const cacheRes = await fetch(`${baseUrl}/mascots/local/${mascotId}/slot_rig/ai_raw/base_noface_raw.png`);
    assert.equal(cacheRes.status, 403);

    for (const [body, ids] of [
        [{}, []],
        [{ emotionId: 'amusement' }, ['amusement']],
        [{ emotionIds: ['normal', 'amusement', 'normal'] }, ['normal', 'amusement']],
    ]) {
        const response = await post(body);
        assert.equal(response.status, 202);
        const { job } = await response.json();
        assert.equal(job.kind, 'reextract-emotions');
        const { args, callbacks } = calls.at(-1);
        const expected = ['reextract-emotions', '--rig-dir', paths.rigDir];
        for (const id of ids) expected.push('--emotion', id);
        assert.deepEqual(args.slice(-expected.length), expected);
        assert.ok(!args.includes('--env-file'));
        callbacks.onComplete(0, JSON.stringify({ success: true }), '');
        const stateRes = await fetch(`${baseUrl}/api/mascot-studio/jobs/${job.id}`);
        assert.equal((await stateRes.json()).job.status, 'succeeded');
    }
});
