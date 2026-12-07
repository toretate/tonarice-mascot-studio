/**
 * スタンドアロン mascot-editor サーバーの設定・パス解決・バリデーション・サニタイズ基盤。
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const EDITOR_ROOT = path.resolve(__dirname, '..');
export const WORKTREE_ROOT = path.resolve(EDITOR_ROOT, '..');
export const PUBLIC_DIR = path.join(EDITOR_ROOT, 'public');
export const DEFAULT_WORKSPACE_DIR = path.join(EDITOR_ROOT, 'workspace');
export const PYTHON_SERVICES_DIR = path.join(WORKTREE_ROOT, 'python-services');

export const DEFAULT_HOST = '127.0.0.1';
export const DEFAULT_PORT = 4173;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const MAX_JSON_BYTES = 4 * 1024 * 1024;
export const JOB_TIMEOUT_MS = 15 * 60 * 1000;
export const RIG_VERSION = 'tonarice_slot_rig_v1';

export const MASCOT_ID_PATTERN = /^[a-zA-Z0-9_-]{1,64}$/;
export const REGION_NAME_PATTERN = /^[a-zA-Z0-9_-]+(?:\/[a-zA-Z0-9_-]+){0,3}$/;
export const SLOT_ID_PATTERN = /^[a-zA-Z0-9_-]{1,40}$/;
export const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
export const MODEL_NAME_PATTERN = /^[a-zA-Z0-9._:/-]{1,100}$/;

export const ALLOWED_EMOTION_SLOT_KINDS = new Set([
    'eye_open',
    'eye_close',
    'mouth_close',
    'mouth_open2',
    'mouth_open',
]);

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

/** HTTP ステータスコード付きエラー。 */
export class HttpError extends Error {
    /**
     * @param {number} statusCode
     * @param {string} message
     */
    constructor(statusCode, message) {
        super(message);
        this.name = 'HttpError';
        this.statusCode = statusCode;
    }
}

/** マスコット ID を検証する。 */
export function isValidMascotId(value) {
    return typeof value === 'string' && MASCOT_ID_PATTERN.test(value);
}

/** リージョン名（トラバーサル防止含む）を検証する。 */
export function isValidRegionName(value) {
    if (typeof value !== 'string' || !value || value.length > 80 || value.includes('..')) {
        return false;
    }
    return REGION_NAME_PATTERN.test(value);
}

/** 感情 ID / アクション ID 等のスロット識別子を検証する。 */
export function isValidSlotId(value) {
    return typeof value === 'string' && SLOT_ID_PATTERN.test(value);
}

/**
 * PNG シグネチャ（マジックバイト）を検証する。
 * @param {Buffer | Uint8Array} buffer
 * @returns {boolean}
 */
export function isPngBuffer(buffer) {
    if (!buffer || buffer.length < PNG_MAGIC.length) {
        return false;
    }
    return Buffer.from(buffer).subarray(0, PNG_MAGIC.length).equals(PNG_MAGIC);
}

/**
 * 基準ディレクトリ配下に厳密に収まるパスを解決する。
 * ディレクトリトラバーサルやドライブ跨ぎを検知した場合は null を返す。
 * @param {string} baseDir
 * @param {string} relativeTarget
 * @returns {string | null}
 */
export function resolveContainedPath(baseDir, relativeTarget) {
    const resolvedBase = path.resolve(baseDir);
    const cleaned = String(relativeTarget ?? '').replace(/\\/g, '/').replace(/^\/+/, '');
    if (!cleaned || cleaned.includes('\0')) {
        return null;
    }
    const candidate = path.resolve(resolvedBase, cleaned);
    const rel = path.relative(resolvedBase, candidate);
    if (!rel || rel === '..' || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
        return null;
    }
    return candidate;
}

/**
 * 一時ファイル経由で原子的書き込みを行う（Windows の一時ロック対策リトライ付き）。
 * @param {string} targetPath
 * @param {string | Buffer} data
 */
export function atomicWriteFileSync(targetPath, data) {
    const dir = path.dirname(targetPath);
    fs.mkdirSync(dir, { recursive: true });
    const tempPath = path.join(dir, `.tmp-${process.pid}-${crypto.randomUUID()}`);
    const delay = new Int32Array(new SharedArrayBuffer(4));
    try {
        if (typeof data === 'string') {
            fs.writeFileSync(tempPath, data, 'utf8');
        } else {
            fs.writeFileSync(tempPath, data);
        }
        for (let attempt = 1; ; attempt++) {
            try {
                fs.renameSync(tempPath, targetPath);
                return;
            } catch (error) {
                const code = error && typeof error === 'object' ? String(error.code ?? '') : '';
                if (attempt >= 8 || !['EPERM', 'EACCES', 'EBUSY'].includes(code)) {
                    throw error;
                }
                Atomics.wait(delay, 0, 0, 40);
            }
        }
    } finally {
        try {
            if (fs.existsSync(tempPath)) {
                fs.rmSync(tempPath, { force: true });
            }
        } catch {
            // 後始末の失敗は無視
        }
    }
}

/**
 * Python 実行ファイルのパスを解決する。
 * @param {string | undefined} customPythonBin
 * @param {string} pythonDir
 * @returns {string}
 */
export function resolvePythonBin(customPythonBin, pythonDir = PYTHON_SERVICES_DIR) {
    if (customPythonBin && customPythonBin.trim()) {
        return customPythonBin.trim();
    }
    if (process.env.MASCOT_STUDIO_PYTHON && process.env.MASCOT_STUDIO_PYTHON.trim()) {
        return process.env.MASCOT_STUDIO_PYTHON.trim();
    }
    if (process.env.TONARICE_PYTHON_BIN && process.env.TONARICE_PYTHON_BIN.trim()) {
        return process.env.TONARICE_PYTHON_BIN.trim();
    }
    const candidates = [
        path.join(pythonDir, '.venv', 'Scripts', 'python.exe'),
        path.join(pythonDir, '.venv', 'bin', 'python'),
    ];
    for (const candidate of candidates) {
        if (fs.existsSync(candidate)) {
            return candidate;
        }
    }
    return process.platform === 'win32' ? 'python' : 'python3';
}

/**
 * .env / .env.local のパスを解決する（未指定時は探索）。
 * @param {string | undefined} customEnvFile
 * @returns {string | null}
 */
export function resolveEnvFilePath(customEnvFile) {
    const candidates = [
        customEnvFile,
        process.env.TONARICE_ENV_FILE,
        path.join(EDITOR_ROOT, '.env.local'),
        path.join(EDITOR_ROOT, '.env'),
        path.join(WORKTREE_ROOT, 'app', '.env.local'),
        path.join(WORKTREE_ROOT, 'app', '.env'),
        path.join(WORKTREE_ROOT, '.env.local'),
        path.join(WORKTREE_ROOT, '.env'),
    ].filter((value) => typeof value === 'string' && value.trim().length > 0);

    for (const candidate of candidates) {
        const resolved = path.resolve(candidate.trim());
        if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
            return resolved;
        }
    }
    return null;
}

/**
 * .env ファイルからキー一覧だけを安全に読み取る（値は返さない）。
 * @param {string | null} envFilePath
 * @returns {Set<string>}
 */
function readEnvFileKeys(envFilePath) {
    const keys = new Set();
    if (!envFilePath || !fs.existsSync(envFilePath)) {
        return keys;
    }
    try {
        const raw = fs.readFileSync(envFilePath, 'utf8');
        for (const rawLine of raw.split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line || line.startsWith('#')) {
                continue;
            }
            const eqIndex = line.indexOf('=');
            if (eqIndex <= 0) {
                continue;
            }
            const key = line.slice(0, eqIndex).replace(/^export\s+/i, '').trim();
            const val = line.slice(eqIndex + 1).trim();
            if (key && val && val !== '""' && val !== "''") {
                keys.add(key);
            }
        }
    } catch {
        // 読み取り失敗時は未設定扱い
    }
    return keys;
}

/**
 * Gemini API キーが環境変数または .env ファイルに設定されているかを真偽値のみで返す。
 * キーの値そのものは絶対に返さない・ログ出力しない。
 * @param {string | null} envFilePath
 * @returns {boolean}
 */
export function hasGeminiApiKey(envFilePath = null) {
    const keyNames = ['GEMINI_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'];
    for (const name of keyNames) {
        if (typeof process.env[name] === 'string' && process.env[name].trim().length > 0) {
            return true;
        }
    }
    const resolvedEnv = envFilePath ?? resolveEnvFilePath();
    const envKeys = readEnvFileKeys(resolvedEnv);
    return keyNames.some((name) => envKeys.has(name));
}

/**
 * 例外メッセージや stderr から API キーや認証トークン等の秘密情報をマスクする。
 * @param {unknown} input
 * @returns {string}
 */
export function sanitizeSecretText(input) {
    let text = String(input ?? '');
    const secretEnvNames = [
        'GEMINI_API_KEY',
        'GOOGLE_GENERATIVE_AI_API_KEY',
        'OPENAI_API_KEY',
        'ANTHROPIC_API_KEY',
        'AUTH_SECRET',
    ];
    for (const envName of secretEnvNames) {
        const secretValue = process.env[envName];
        if (typeof secretValue === 'string' && secretValue.length >= 8) {
            text = text.split(secretValue).join(`[REDACTED:${envName}]`);
        }
    }
    text = text
        .replace(/AIza[0-9A-Za-z\-_]{10,}/g, '[REDACTED:GOOGLE_API_KEY]')
        .replace(/sk-[0-9A-Za-z\-_]{10,}/g, '[REDACTED:API_KEY]')
        .replace(/(Bearer\s+)[A-Za-z0-9\-._~+/]+=*/gi, '$1[REDACTED]')
        .replace(/([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN)\s*[=:]\s*)[^\s"']+/gi, '$1[REDACTED]');
    return text.trim();
}
