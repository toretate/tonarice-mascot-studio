/**
 * スタンドアロン mascot-editor 用 Python slot_cli 実行・非同期 AI 生成ジョブ管理。
 */
import { execFile, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import { promisify } from 'node:util';
import {
    HttpError,
    JOB_TIMEOUT_MS,
    PYTHON_SERVICES_DIR,
    UUID_PATTERN,
    resolvePythonBin,
    sanitizeSecretText,
} from './config.mjs';

const execFileAsync = promisify(execFile);
const MAX_FINISHED_JOBS = 50;
const FINISHED_JOB_TTL_MS = 60 * 60 * 1000;
const CANCEL_KILL_GRACE_MS = 5_000;

/**
 * mascot_studio.slot_cli の実行と非同期 AI 生成ジョブを管理するマネージャーを生成する。
 * @param {{
 *   storage: ReturnType<import('./storage.mjs').createLocalMascotStorage>,
 *   pythonBin?: string,
 *   pythonDir?: string,
 *   jobRunner?: Function,
 *   jobTimeoutMs?: number,
 * }} options
 */
export function createJobManager({ storage, pythonBin, pythonDir = PYTHON_SERVICES_DIR, jobRunner, jobTimeoutMs = JOB_TIMEOUT_MS } = {}) {
    const resolvedPythonBin = resolvePythonBin(pythonBin, pythonDir);
    const jobStore = new Map();

    /** 終了済みジョブを TTL と上限件数で間引く。 */
    function pruneFinishedJobs() {
        const now = Date.now();
        const finished = [];
        for (const [id, entry] of jobStore.entries()) {
            const status = entry.record.status;
            if (entry.processActive || status === 'queued' || status === 'running') {
                continue;
            }
            const updatedMs = Date.parse(entry.record.updatedAt) || now;
            if (now - updatedMs > FINISHED_JOB_TTL_MS) {
                jobStore.delete(id);
                continue;
            }
            finished.push([id, updatedMs]);
        }
        if (finished.length > MAX_FINISHED_JOBS) {
            finished.sort((a, b) => a[1] - b[1]);
            const removeCount = finished.length - MAX_FINISHED_JOBS;
            for (let i = 0; i < removeCount; i++) {
                jobStore.delete(finished[i][0]);
            }
        }
    }

    /** デフォルトの Python CLI サブプロセスランナー。 */
    function defaultJobRunner(args, callbacks) {
        const child = spawn(resolvedPythonBin, ['-m', 'mascot_studio.slot_cli', ...args], {
            cwd: pythonDir,
            stdio: ['ignore', 'pipe', 'pipe'],
        });

        let stdoutBuf = '';
        let stderrBuf = '';
        let stderrLineBuf = '';
        const watchProgress = args[0] === 'generate-motion-action' || args[0] === 'import-motion-video' || args[0] === 'separate-layers';
        let lastProgress = '';
        let cancelled = false;
        let timedOut = false;
        let settled = false;
        let killEscalationTimer = null;

        const terminateChild = () => {
            if (!child.killed && child.exitCode === null && child.signalCode === null) {
                child.kill();
            }
            if (!killEscalationTimer) {
                killEscalationTimer = setTimeout(() => {
                    if (child.exitCode === null && child.signalCode === null) {
                        try {
                            child.kill('SIGKILL');
                        } catch {
                            // 終了済みプロセスへの例外は無視
                        }
                    }
                }, CANCEL_KILL_GRACE_MS);
            }
        };

        const cleanupTimers = () => {
            clearTimeout(timer);
            if (killEscalationTimer) {
                clearTimeout(killEscalationTimer);
                killEscalationTimer = null;
            }
        };

        const timer = setTimeout(() => {
            timedOut = true;
            terminateChild();
        }, jobTimeoutMs);

        child.stdout?.on('data', (chunk) => {
            stdoutBuf += chunk.toString('utf8');
        });

        child.stderr?.on('data', (chunk) => {
            const text = chunk.toString('utf8');
            stderrBuf += text;
            stderrLineBuf += text;
            const lines = stderrLineBuf.split(/\r?\n/);
            stderrLineBuf = lines.pop() ?? '';
            for (const rawLine of lines) {
                const line = rawLine.trim();
                if (line.startsWith('[progress]')) {
                    const progress = sanitizeSecretText(line.slice('[progress]'.length).trim());
                    // 動画の生成・切り出し・背景除去が進んでいる間はジョブの期限を更新する。
                    if (watchProgress && progress && progress !== lastProgress && !cancelled && !timedOut) {
                        lastProgress = progress;
                        timer.refresh();
                    }
                    callbacks.onProgress(progress);
                }
            }
        });

        child.on('error', (err) => {
            if (settled) return;
            settled = true;
            cleanupTimers();
            callbacks.onError(err);
        });

        child.on('close', (code) => {
            if (settled) return;
            settled = true;
            cleanupTimers();
            if (timedOut) {
                callbacks.onError(new Error(watchProgress
                    ? '進捗が途絶えたため、AI 生成ジョブがタイムアウトしました。'
                    : 'AI 生成ジョブがタイムアウトしました。'));
                return;
            }
            callbacks.onComplete(code ?? 1, stdoutBuf, stderrBuf);
        });

        return {
            cancel() {
                cancelled = true;
                clearTimeout(timer);
                terminateChild();
            },
        };
    }

    /** 同期処理（init / update-part / resynthesize-mouth）向けに slot_cli を実行する。 */
    async function runSlotCli(args, { timeout = 90_000 } = {}) {
        try {
            const { stdout, stderr } = await execFileAsync(
                resolvedPythonBin,
                ['-m', 'mascot_studio.slot_cli', ...args],
                {
                    cwd: pythonDir,
                    timeout,
                    maxBuffer: 10 * 1024 * 1024,
                },
            );
            if (stderr && stderr.trim()) {
                console.warn(`[mascot-editor] slot_cli stderr: ${sanitizeSecretText(stderr.trim())}`);
            }
            const lines = String(stdout || '').trim().split(/\r?\n/).filter(Boolean);
            const lastLine = lines[lines.length - 1] ?? '{}';
            const parsed = JSON.parse(lastLine);
            if (!parsed.success) {
                throw new HttpError(400, sanitizeSecretText(parsed.message || 'スロットリグ処理に失敗しました。'));
            }
            return parsed;
        } catch (error) {
            if (error instanceof HttpError) {
                throw error;
            }
            const stdoutLines = String(error?.stdout || '').trim().split(/\r?\n/).filter(Boolean);
            if (stdoutLines.length > 0) {
                try {
                    const parsed = JSON.parse(stdoutLines[stdoutLines.length - 1]);
                    if (parsed?.message) {
                        throw new HttpError(400, sanitizeSecretText(parsed.message));
                    }
                } catch (parseErr) {
                    if (parseErr instanceof HttpError) {
                        throw parseErr;
                    }
                }
            }
            console.error('[mascot-editor] slot_cli execution failed:', sanitizeSecretText(error?.message || error));
            throw new HttpError(500, 'スロットリグの Python 処理に失敗しました。');
        }
    }

    /** 非同期 AI 生成ジョブを起動する（同一マスコットで実プロセス終了まで 409 排他維持）。 */
    function assertMascotJobIdle(mascotId, kind = '') {
        for (const entry of jobStore.values()) {
            if (entry.record.mascotId === mascotId && entry.processActive && (!kind || entry.record.kind === kind)) {
                throw new HttpError(409, 'このマスコットでは別の AI 生成ジョブが実行中です。完了または終了後に再試行してください。');
            }
        }
    }

    function startJob({ mascotId, kind, cliArgs, initialProgress }) {
        pruneFinishedJobs();
        assertMascotJobIdle(mascotId);

        const nowIso = new Date().toISOString();
        const record = {
            id: crypto.randomUUID(),
            mascotId,
            kind,
            status: 'running',
            progressText: initialProgress || 'AI 生成ジョブを開始しました…',
            createdAt: nowIso,
            updatedAt: nowIso,
        };
        const entry = { record, cancelled: false, processActive: true };
        jobStore.set(record.id, entry);

        const runner = jobRunner ?? defaultJobRunner;
        entry.handle = runner(cliArgs, {
            onProgress: (text) => {
                if (entry.cancelled || record.status !== 'running') {
                    return;
                }
                record.progressText = text || record.progressText;
                record.updatedAt = new Date().toISOString();
            },
            onError: (err) => {
                entry.processActive = false;
                if (entry.cancelled) {
                    return;
                }
                record.status = 'failed';
                record.error = sanitizeSecretText(err?.message || 'サブプロセスの起動に失敗しました。');
                record.updatedAt = new Date().toISOString();
            },
            onComplete: (exitCode, stdout, stderr) => {
                entry.processActive = false;
                if (entry.cancelled) {
                    return;
                }
                if (exitCode === 0) {
                    try {
                        const payload = storage.readSlotRigPayload(mascotId);
                        if (payload.manifest) {
                            storage.syncMascotConfigSlotRig(mascotId, payload.manifest);
                        }
                        record.result = payload;
                        if (kind === 'separate-layers') {
                            const providerFlag = cliArgs.indexOf('--provider');
                            if (providerFlag !== -1) record.result.generatedProvider = cliArgs[providerFlag + 1];
                        }
                        record.status = 'succeeded';
                        record.progressText = '完了しました。';
                        record.updatedAt = new Date().toISOString();
                        return;
                    } catch (err) {
                        record.status = 'failed';
                        record.error = sanitizeSecretText(err?.message || '生成結果の読み込みに失敗しました。');
                        record.updatedAt = new Date().toISOString();
                        return;
                    }
                }

                let errMsg = 'AI 生成処理に失敗しました。';
                const lines = String(stdout || '').trim().split(/\r?\n/).filter(Boolean);
                if (lines.length > 0) {
                    try {
                        const parsed = JSON.parse(lines[lines.length - 1]);
                        if (parsed?.message) {
                            errMsg = String(parsed.message);
                        }
                    } catch {
                        // JSON でなければ stderr の末尾にフォールバック
                    }
                }
                if (errMsg === 'AI 生成処理に失敗しました。' && stderr && stderr.trim()) {
                    const lastErr = stderr.trim().split(/\r?\n/).slice(-1)[0];
                    if (lastErr) {
                        errMsg = lastErr;
                    }
                }
                record.status = 'failed';
                record.error = sanitizeSecretText(errMsg);
                record.updatedAt = new Date().toISOString();
            },
        });

        return { ...record };
    }

    /** ジョブ状態を取得する。 */
    function getJob(jobId) {
        if (!UUID_PATTERN.test(String(jobId || ''))) {
            throw new HttpError(400, 'ジョブ ID の形式が不正です。');
        }
        const entry = jobStore.get(jobId);
        if (!entry) {
            throw new HttpError(404, '指定したジョブが見つかりません。');
        }
        return { ...entry.record };
    }

    /** 実行中のジョブをキャンセルする。 */
    function cancelJob(jobId) {
        if (!UUID_PATTERN.test(String(jobId || ''))) {
            throw new HttpError(400, 'ジョブ ID の形式が不正です。');
        }
        const entry = jobStore.get(jobId);
        if (!entry) {
            throw new HttpError(404, '指定したジョブが見つかりません。');
        }
        if (entry.record.status === 'queued' || entry.record.status === 'running') {
            entry.cancelled = true;
            entry.record.status = 'cancelled';
            entry.record.progressText = 'キャンセルしました。';
            entry.record.updatedAt = new Date().toISOString();
            entry.handle?.cancel();
        }
        return { ...entry.record };
    }

    /** 終了済みも含め保持中の全実行中ジョブを停止する（サーバー終了時用）。 */
    function dispose() {
        for (const entry of jobStore.values()) {
            if (entry.record.status === 'queued' || entry.record.status === 'running') {
                entry.cancelled = true;
                entry.handle?.cancel();
            }
        }
        jobStore.clear();
    }

    return {
        runSlotCli,
        assertMascotJobIdle,
        startJob,
        getJob,
        cancelJob,
        dispose,
    };
}
