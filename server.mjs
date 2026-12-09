/**
 * スタンドアロン mascot-editor 起動エントリポイント（ログイン不要・API キー環境変数駆動）。
 */
import {
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_WORKSPACE_DIR,
    hasGeminiApiKey,
    resolveEnvFilePath,
} from './server/config.mjs';
import { createStandaloneServer } from './server/app.mjs';

const host = process.env.HOST?.trim() || DEFAULT_HOST;
const port = Number(process.env.PORT || process.env.TONARICE_EDITOR_PORT || DEFAULT_PORT);
const workspaceDir = process.env.MASCOT_EDITOR_WORKSPACE_DIR?.trim() || DEFAULT_WORKSPACE_DIR;
const envFile = resolveEnvFilePath();

const { server, storage } = createStandaloneServer({
    workspaceDir,
    envFile: envFile ?? undefined,
});

server.listen(port, host, () => {
    const address = server.address();
    const actualPort = typeof address === 'object' && address ? address.port : port;
    const geminiReady = hasGeminiApiKey(envFile);
    console.log(`[mascot-editor] Standalone server listening on http://${host}:${actualPort}/`);
    console.log(`[mascot-editor] Workspace: ${storage.workspaceDir}`);
    console.log(`[mascot-editor] Gemini API key configured: ${geminiReady ? 'yes' : 'no (local provider available)'}`);
});

function shutdown(signal) {
    console.log(`[mascot-editor] Received ${signal}, shutting down...`);
    server.close(() => {
        process.exit(0);
    });
}

process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
