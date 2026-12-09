/** 分離ジョブが保持した画像のみを一覧・配信する。 */
import fs from 'node:fs';
import path from 'node:path';
import { resolveContainedPath } from './config.mjs';

const ID = /^[0-9a-f]{32}$/;
const IMAGE = /^\d{2}\.(?:png|jpg|webp)$/;
export const LAYER_PHASES = new Map([
    ['head_outfit', '髪・顔土台・衣装'],
    ['arms', '腕・手'],
    ['legs', '脚・靴'],
    ['torso', '胴体'],
]);
const STATUS = new Map([['running', '処理中または中断'], ['passed', '工程の検品済み'], ['failed', '失敗']]);
const GALLERY_PHASES = new Map([...LAYER_PHASES, ['seethrough', 'ComfyUI SeeThrough']]);

function readJson(filename) {
    try {
        return JSON.parse(fs.readFileSync(filename, 'utf8'));
    } catch (error) {
        if (error.code === 'ENOENT' || error instanceof SyntaxError) return null;
        throw error;
    }
}

function subdirectories(folder) {
    try {
        return fs.readdirSync(folder, { withFileTypes: true }).filter((entry) => (
            entry.isDirectory() && !entry.isSymbolicLink() && ID.test(entry.name)
        )).map((entry) => entry.name);
    } catch (error) {
        if (error.code === 'ENOENT') return [];
        throw error;
    }
}

export function resolveLayerAttemptImage(rigDir, relative) {
    const [session, phase, attempt, filename, extra] = relative.split('/');
    const isSource = phase === 'source.png' && attempt === undefined;
    if (!ID.test(session)) return null;
    if (!isSource && (extra !== undefined || !GALLERY_PHASES.has(phase) || !ID.test(attempt) || !IMAGE.test(filename))) return null;
    const segments = isSource ? [session, 'source.png'] : [session, phase, attempt, filename];
    const root = path.join(rigDir, 'layer_attempts');
    const target = path.join(root, ...segments);
    try {
        const realRoot = fs.realpathSync(rigDir);
        const realFile = fs.realpathSync(target);
        const expected = path.join(realRoot, 'layer_attempts', ...segments);
        if (!resolveContainedPath(realRoot, path.relative(realRoot, realFile)) || realFile !== expected) return null;
        return fs.statSync(realFile).isFile() ? realFile : null;
    } catch (error) {
        if (error.code === 'ENOENT' || error.code === 'ENOTDIR') return null;
        throw error;
    }
}

function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (char) => (
        { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]
    ));
}

function renderAttempt(paths, sessionId, phase, attemptId) {
    const recordPath = path.join(paths.rigDir, 'layer_attempts', sessionId, phase, attemptId, 'attempt.json');
    const record = readJson(recordPath);
    if (!record || typeof record !== 'object') return '';
    const images = Array.isArray(record.images) ? record.images : [];
    const cards = images.map((image, index) => {
        const relative = `${sessionId}/${phase}/${attemptId}/${image?.file}`;
        if (!resolveLayerAttemptImage(paths.rigDir, relative)) return '';
        const url = `${paths.publicPrefix}/slot_rig/layer_attempts/${relative}`;
        const label = escapeHtml(image.label || `ラベルなし ${index + 1}`);
        return `<li><a href="${url}"><img src="${url}" alt="" width="128" height="160" loading="lazy"><span>${label}</span></a></li>`;
    }).filter(Boolean);
    return `<article><h3>${escapeHtml(STATUS.get(record.status) || '状態不明')}</h3>
        <time>${escapeHtml(record.createdAt)}</time>
        ${record.error ? `<p>${escapeHtml(record.error)}</p>` : ''}
        ${cards.length ? `<ul>${cards.join('')}</ul>` : '<p>受信した画像はありません。</p>'}</article>`;
}

function renderReview(folder) {
    const report = readJson(path.join(folder, 'review.json'));
    if (!report?.checks) return '';
    const checks = Object.entries(report.checks).map(([phase, check]) => (
        `<li>${escapeHtml(GALLERY_PHASES.get(phase) || '合成全体')}：${check.passed ? '合格' : '不合格'}${check.message ? ` · ${escapeHtml(check.message)}` : ''}</li>`
    ));
    const coverage = Number.isFinite(report.sourceSilhouetteCoverage) ? `<p>原画のシルエット被覆率 ${(report.sourceSilhouetteCoverage * 100).toFixed(1)}%</p>` : '';
    return `<section><h2>再検品結果</h2>${coverage}<ol>${checks.join('')}</ol></section>`;
}

export function renderLayerAttemptGallery(paths, selectedId = '') {
    const root = path.join(paths.rigDir, 'layer_attempts');
    const sessions = subdirectories(root).map((id) => ({
        id, metadata: readJson(path.join(root, id, 'session.json')) || {},
    })).sort((a, b) => String(b.metadata.createdAt || '').localeCompare(String(a.metadata.createdAt || '')));
    const sections = sessions.map(({ id, metadata }, index) => {
        const source = resolveLayerAttemptImage(paths.rigDir, `${id}/source.png`);
        const sourceUrl = `${paths.publicPrefix}/slot_rig/layer_attempts/${id}/source.png`;
        const recheckUrl = `/api/mascot-studio/layer-attempts?mascotId=${encodeURIComponent(paths.mascotId)}&amp;attemptId=${id}`;
        const phases = Array.from(GALLERY_PHASES, ([phase, label]) => {
            const parent = path.join(root, id, phase);
            const latestId = readJson(path.join(parent, 'latest.json'))?.id;
            const attempts = subdirectories(parent).sort((a, b) => Number(b === latestId) - Number(a === latestId));
            const content = attempts.map((attempt) => renderAttempt(paths, id, phase, attempt)).filter(Boolean);
            return content.length ? `<section><h2>${label}</h2>${content.join('')}</section>` : '';
        });
        const input = source ? `<section><h2>分割前の画像</h2><a href="${sourceUrl}"><img src="${sourceUrl}" alt="" width="128" height="160" loading="lazy"><span>元画像を原寸で開く</span></a>
            <form method="post" action="${recheckUrl}"><button type="submit">保存画像で再検品</button></form></section>`
            : '<p>この履歴には分割前の画像が保存されていません。</p>';
        return `<details id="attempt-${id}"${id === selectedId || (!selectedId && index === 0) ? ' open' : ''}><summary>${escapeHtml(metadata.createdAt)} · ${escapeHtml(metadata.model)}</summary>${input}${renderReview(path.join(root, id))}${phases.join('')}</details>`;
    });
    return `<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>パーツ分けの保存画像</title>
    <style>
        body{font:1rem/1.6 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:70rem;color:#222;background:#faf9f6}
        summary{cursor:pointer;font-weight:bold} details{border:1px solid #bbb;padding:.75rem;margin-block:1rem}
        ul{display:flex;flex-wrap:wrap;gap:1rem;list-style:none;padding:0} a{display:inline-grid;gap:.25rem;max-width:10rem;overflow-wrap:anywhere}
        img{max-width:100%;object-fit:contain;background:#e4e4e4} article{border-top:1px solid #ccc;padding-block:.5rem}
    </style></head><body>
    <main><h1>パーツ分けの保存画像</h1>
    <p>画像を選ぶと元のサイズで開きます。処理中の最新状態は、このページを再読み込みすると確認できます。</p>
    ${sections.length ? sections.join('') : '<p>このマスコットにはまだ保存画像がありません。</p>'}
    </main></body></html>`;
}
