/** 出力済みのプロバイダ別レイヤーセットを読み込み、採用結果を切り替える。 */
import fs from 'node:fs';
import path from 'node:path';
import { atomicWriteFileSync, HttpError, resolveContainedPath } from './config.mjs';

const PROVIDERS = ['gemini-nanobanana3', 'comfyui-seethrough'];
const LAYER_PNG = /^slot_rig\/layers\/[^/\\]+\.png$/i;

function readManifest(filename) {
    try {
        const value = JSON.parse(fs.readFileSync(filename, 'utf8'));
        return Array.isArray(value?.layers) ? value : null;
    } catch (error) {
        if (error.code === 'ENOENT' || error instanceof SyntaxError) return null;
        throw error;
    }
}

function resultPath(rigDir, provider) {
    return path.join(rigDir, 'layer_results', `${provider}.json`);
}

function candidate(rigDir, provider, active) {
    const manifest = active?.provider === provider ? active : readManifest(resultPath(rigDir, provider));
    if (manifest?.provider !== provider || !manifest.layers.length) return null;
    const hasAllFiles = manifest.layers.every((layer) => {
        if (typeof layer?.path !== 'string' || !LAYER_PNG.test(layer.path)) return false;
        const file = resolveContainedPath(rigDir, layer.path.slice('slot_rig/'.length));
        return file && fs.statSync(file, { throwIfNoEntry: false })?.isFile();
    });
    return hasAllFiles ? manifest : null;
}

export function listLayerResults(rigDir, active) {
    return PROVIDERS.flatMap((provider) => {
        const manifest = candidate(rigDir, provider, active);
        return manifest ? [{
            provider,
            active: active?.provider === provider,
            layerCount: manifest.layers.length,
            createdAt: manifest.createdAt || null,
        }] : [];
    });
}

export function readLayerResult(rigDir, provider, active) {
    if (!PROVIDERS.includes(provider)) throw new HttpError(400, '生成方式が不正です。');
    const chosen = candidate(rigDir, provider, active);
    if (!chosen) throw new HttpError(404, '表示できる生成結果がありません。');
    if (active?.provider === provider) return chosen;
    const rig = readRigCanvas(rigDir);
    if (chosen.canvas?.width !== rig?.width || chosen.canvas?.height !== rig?.height) {
        throw new HttpError(409, '生成結果の寸法が現在のリグと一致しません。');
    }
    return chosen;
}

export function selectLayerResult(rigDir, provider) {
    const activePath = path.join(rigDir, 'layers', 'layers_manifest.json');
    const active = readManifest(activePath);
    const chosen = readLayerResult(rigDir, provider, active);
    if (active?.provider === provider) return;
    if (active && PROVIDERS.includes(active.provider)) {
        fs.mkdirSync(path.dirname(resultPath(rigDir, active.provider)), { recursive: true });
        writeManifest(resultPath(rigDir, active.provider), active);
    }
    writeManifest(activePath, chosen);
}

function readRigCanvas(rigDir) {
    try {
        return JSON.parse(fs.readFileSync(path.join(rigDir, 'slot_rig.json'), 'utf8'))?.canvas;
    } catch (error) {
        if (error.code === 'ENOENT' || error instanceof SyntaxError) {
            throw new HttpError(400, 'スロットリグを読み込めません。');
        }
        throw error;
    }
}

function writeManifest(filename, manifest) {
    atomicWriteFileSync(filename, JSON.stringify(manifest, null, 4).replace(/\n/g, '\r\n'));
}
