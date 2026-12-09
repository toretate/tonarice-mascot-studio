/**
 * ローカルワークスペース用マスコット・立ち絵・スロットリグ永続化ストレージ。
 * ログイン不要で mascot-editor/workspace/<mascotId>/ 配下を管理する。
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { resolveLayerAttemptImage } from './layer-attempts.mjs';
import { listLayerResults, readLayerResult, selectLayerResult } from './layer-results.mjs';
import {
    DEFAULT_WORKSPACE_DIR,
    HttpError,
    MAX_UPLOAD_BYTES,
    RIG_VERSION,
    UUID_PATTERN,
    atomicWriteFileSync,
    isPngBuffer,
    isValidMascotId,
    isValidRegionName,
    resolveContainedPath,
} from './config.mjs';
import {
    buildSlotRigZipBuffer,
    collectManifestSheetPaths,
    parseAndValidateSlotRigZip,
} from './zip-package.mjs';

/**
 * クエリ文字列・フラグメントを取り除いた純粋な URL パス部分を返す。
 * @param {string} rawUrl
 * @returns {string}
 */
function stripUrlQuery(rawUrl) {
    return String(rawUrl || '').split(/[?#]/, 1)[0];
}

/** ローカルワークスペース用ストレージを生成する。 */
export function createLocalMascotStorage(workspaceDir = DEFAULT_WORKSPACE_DIR) {
    const rootDir = path.resolve(workspaceDir);
    fs.mkdirSync(rootDir, { recursive: true });

    /** マスコット配下の各種パスと公開 URL を解決する。 */
    function resolveMascotPaths(mascotId) {
        if (!isValidMascotId(mascotId)) {
            throw new HttpError(400, 'マスコット ID が無効です。');
        }
        const mascotDir = resolveContainedPath(rootDir, mascotId);
        if (!mascotDir) {
            throw new HttpError(400, 'マスコット保存先パスが不正です。');
        }
        const publicPrefix = `/mascots/local/${mascotId}`;
        return {
            mascotId,
            mascotDir,
            mascotConfigPath: path.join(mascotDir, 'mascot_config.json'),
            outfitsDir: path.join(mascotDir, 'outfits'),
            rigDir: path.join(mascotDir, 'slot_rig'),
            manifestPath: path.join(mascotDir, 'slot_rig', 'slot_rig.json'),
            sheetImagePath: path.join(mascotDir, 'slot_rig', 'character_sheet.png'),
            publicPrefix,
            manifestUrl: `${publicPrefix}/slot_rig/slot_rig.json`,
            sheetImageBaseUrl: `${publicPrefix}/slot_rig/character_sheet.png`,
        };
    }

    /** URL /mascots/local/<mascotId>/<relPath> から安全に実ファイルパスを解決する。 */
    function resolvePublicAssetPath(requestPathname) {
        const cleanPath = stripUrlQuery(requestPathname);
        const prefix = '/mascots/local/';
        if (!cleanPath.startsWith(prefix)) {
            return null;
        }
        const rest = cleanPath.slice(prefix.length);
        const slashIdx = rest.indexOf('/');
        if (slashIdx <= 0) {
            return null;
        }
        const mascotId = rest.slice(0, slashIdx);
        const subRel = rest.slice(slashIdx + 1);
        if (!isValidMascotId(mascotId) || !subRel) {
            return null;
        }
        let decodedSub;
        try {
            decodedSub = decodeURIComponent(subRel);
        } catch {
            return null;
        }
        const paths = resolveMascotPaths(mascotId);
        const target = resolveContainedPath(paths.mascotDir, decodedSub);
        if (!target) return null;
        const segments = path.relative(paths.mascotDir, target).toLowerCase().split(path.sep);
        if (segments.includes('ai_raw')) return null;
        if (segments.includes('layer_attempts')) {
            if (segments[0] !== 'slot_rig' || segments[1] !== 'layer_attempts') return null;
            return resolveLayerAttemptImage(paths.rigDir, path.relative(paths.rigDir, target).split(path.sep).slice(1).join('/'));
        }
        return target;
    }

    /** ワークスペース配下のマスコット一覧を読み込む。 */
    function listMascots() {
        if (!fs.existsSync(rootDir)) {
            return [];
        }
        const entries = fs.readdirSync(rootDir, { withFileTypes: true });
        const result = [];
        for (const entry of entries) {
            if (!entry.isDirectory() || !isValidMascotId(entry.name)) {
                continue;
            }
            const paths = resolveMascotPaths(entry.name);
            if (!fs.existsSync(paths.mascotConfigPath)) {
                continue;
            }
            try {
                const raw = JSON.parse(fs.readFileSync(paths.mascotConfigPath, 'utf8'));
                if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
                    continue;
                }
                result.push({
                    id: entry.name,
                    name: String(raw.name || entry.name),
                    avatar: String(raw.avatar || ''),
                    currentOutfitId: String(raw.currentOutfitId || 'default'),
                    assets: raw.assets && typeof raw.assets === 'object' ? raw.assets : { outfits: [] },
                    slotRig: raw.slotRig && typeof raw.slotRig === 'object' ? raw.slotRig : undefined,
                    updatedAt: raw.updatedAt || '',
                });
            } catch {
                // 破損した設定ファイルは一覧からスキップする
            }
        }
        result.sort((a, b) => String(b.updatedAt || '').localeCompare(String(a.updatedAt || '')) || a.name.localeCompare(b.name));
        return result;
    }

    /** マスコット設定 JSON を読み込む。未存在なら 404。 */
    function readMascotConfig(mascotId) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.mascotConfigPath)) {
            throw new HttpError(404, '指定したマスコットが見つかりません。');
        }
        return JSON.parse(fs.readFileSync(paths.mascotConfigPath, 'utf8'));
    }

    /** 立ち絵 PNG を保存し、新規作成または既存マスコットを更新する（operationId による永続冪等・厳密楽観ロック付き）。 */
    function saveBrowserOutfit({
        operationId,
        mascotId,
        name,
        expectedOutfitId = '',
        expectedOutfitPath = '',
        imageBuffer,
    }) {
        if (typeof operationId !== 'string' || !UUID_PATTERN.test(operationId.trim())) {
            throw new HttpError(400, 'operationId は有効な UUID で指定してください。');
        }
        const cleanOpId = operationId.trim();
        const existingId = String(mascotId ?? '').trim();
        const cleanName = String(name ?? '').trim();
        if (!existingId && (!cleanName || cleanName.length > 100)) {
            throw new HttpError(400, 'マスコット名は 1〜100 文字で指定してください。');
        }
        if (cleanName.length > 100) {
            throw new HttpError(400, 'マスコット名は 100 文字以内で指定してください。');
        }
        if (!imageBuffer || !isPngBuffer(imageBuffer)) {
            throw new HttpError(400, '立ち絵画像は PNG 形式で指定してください。');
        }
        if (imageBuffer.length > MAX_UPLOAD_BYTES) {
            throw new HttpError(413, '立ち絵画像は 25 MiB 以下にしてください。');
        }

        const targetMascotId = existingId || `mascot_${cleanOpId}`;
        const outfitId = `outfit_${cleanOpId}`;
        const paths = resolveMascotPaths(targetMascotId);

        let existingConfig = null;
        if (fs.existsSync(paths.mascotConfigPath)) {
            existingConfig = JSON.parse(fs.readFileSync(paths.mascotConfigPath, 'utf8'));
        } else if (existingId) {
            throw new HttpError(404, '指定したマスコットが見つかりません。');
        }

        const outfits = Array.isArray(existingConfig?.assets?.outfits) ? [...existingConfig.assets.outfits] : [];
        const alreadySaved = outfits.find((o) => o && o.id === outfitId);
        if (alreadySaved) {
            return {
                success: true,
                mascotId: targetMascotId,
                outfitId,
                path: String(alreadySaved.path || ''),
            };
        }

        if (existingConfig) {
            const activeOutfit = outfits.find((o) => o && o.id === existingConfig.currentOutfitId) ?? outfits[0];
            if (
                (activeOutfit?.id ?? '') !== String(expectedOutfitId ?? '')
                || (activeOutfit?.path ?? '') !== String(expectedOutfitPath ?? '')
            ) {
                throw new HttpError(409, '立ち絵が変更されています。一覧を更新して保存し直してください。');
            }
        }

        const outfitFilePath = resolveContainedPath(paths.outfitsDir, `${outfitId}.png`);
        if (!outfitFilePath) {
            throw new HttpError(400, '衣装パスが不正です。');
        }

        const versionedPath = `${paths.publicPrefix}/outfits/${outfitId}.png?v=${cleanOpId}`;
        const nowIso = new Date().toISOString();
        const nextOutfits = [
            ...outfits,
            {
                id: outfitId,
                name: '立ち絵',
                path: versionedPath,
            },
        ];
        const nextConfig = {
            ...(existingConfig || {}),
            id: targetMascotId,
            name: existingConfig ? (cleanName || String(existingConfig.name || targetMascotId)) : cleanName,
            avatar: versionedPath,
            currentOutfitId: outfitId,
            assets: {
                ...(existingConfig?.assets || {}),
                outfits: nextOutfits,
            },
            createdAt: existingConfig?.createdAt || nowIso,
            updatedAt: nowIso,
        };

        fs.mkdirSync(paths.outfitsDir, { recursive: true });
        atomicWriteFileSync(outfitFilePath, Buffer.from(imageBuffer));
        try {
            atomicWriteFileSync(paths.mascotConfigPath, JSON.stringify(nextConfig, null, 4));
        } catch (error) {
            try {
                fs.rmSync(outfitFilePath, { force: true });
            } catch {
                // ロールバック時の削除失敗は無視
            }
            throw error;
        }

        return {
            success: true,
            mascotId: targetMascotId,
            outfitId,
            path: versionedPath,
        };
    }

    /** slot_rig マニフェストの基本構造と全リージョン名を検証する。 */
    function validateSlotRigManifest(raw) {
        if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
            throw new HttpError(400, 'slot_rig マニフェストは JSON オブジェクトで指定してください。');
        }
        const canvas = raw.canvas;
        if (!canvas || typeof canvas !== 'object' || Number(canvas.width) <= 0 || Number(canvas.height) <= 0) {
            throw new HttpError(400, 'canvas.width / canvas.height が不正です。');
        }
        if (!raw.regions || typeof raw.regions !== 'object' || Array.isArray(raw.regions)) {
            throw new HttpError(400, 'regions が不正です。');
        }
        if (!raw.emotions || typeof raw.emotions !== 'object' || Array.isArray(raw.emotions)) {
            throw new HttpError(400, 'emotions が不正です。');
        }
        if (!raw.actions || typeof raw.actions !== 'object' || Array.isArray(raw.actions)) {
            throw new HttpError(400, 'actions が不正です。');
        }
        for (const regionKey of Object.keys(raw.regions)) {
            if (!isValidRegionName(regionKey)) {
                throw new HttpError(400, `リージョン名が不正です: ${regionKey}`);
            }
        }
        return raw;
    }

    /** mascot_config.json が存在する場合に slotRig 参照情報を同期する。 */
    function syncMascotConfigSlotRig(mascotId, manifest) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.mascotConfigPath)) {
            return;
        }
        const existing = JSON.parse(fs.readFileSync(paths.mascotConfigPath, 'utf8'));
        const sheetImage = path.basename(String(manifest?.sheetImage || 'character_sheet.png'));
        const versionTag = Date.now();
        const relativeRigRoot = `${paths.publicPrefix}/slot_rig`;

        const updated = {
            ...existing,
            slotRig: {
                format: String(manifest?.format || RIG_VERSION),
                manifestPath: `${relativeRigRoot}/slot_rig.json?v=${versionTag}`,
                sheetImagePath: `${relativeRigRoot}/${sheetImage}?v=${versionTag}`,
                updatedAt: new Date().toISOString(),
            },
            updatedAt: new Date().toISOString(),
        };
        atomicWriteFileSync(paths.mascotConfigPath, JSON.stringify(updated, null, 4));
    }

    /** 現在の slot_rig 状態をクライアント返却用ペイロードへ整形する（複数シート URL マップ＆動画キャッシュ情報含む）。 */
    function readSlotRigPayload(mascotId) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.manifestPath)) {
            return {
                success: true,
                exists: false,
                mascotId,
                manifest: null,
                sheetImageUrl: null,
                sheetUrls: {},
                manifestUrl: null,
                cachedMotionSources: {},
            };
        }
        const manifest = JSON.parse(fs.readFileSync(paths.manifestPath, 'utf8'));
        const version = fs.existsSync(paths.sheetImagePath)
            ? Math.trunc(fs.statSync(paths.sheetImagePath).mtimeMs)
            : Date.now();

        const sheetUrls = {};
        const addSheetUrl = (sheetId, relPath) => {
            if (!sheetId || typeof relPath !== 'string' || !relPath.trim()) return;
            const cleanRel = relPath.trim().replace(/^\/+/, '');
            const abs = resolveContainedPath(paths.rigDir, cleanRel);
            if (!abs || !fs.existsSync(abs)) return;
            const fileVer = Math.trunc(fs.statSync(abs).mtimeMs);
            sheetUrls[sheetId] = `${paths.publicPrefix}/slot_rig/${cleanRel}?v=${fileVer}`;
        };

        addSheetUrl('main', String(manifest?.sheetImage || 'character_sheet.png'));
        if (manifest?.sheets && typeof manifest.sheets === 'object' && !Array.isArray(manifest.sheets)) {
            for (const [sid, info] of Object.entries(manifest.sheets)) {
                if (info && typeof info === 'object') {
                    addSheetUrl(sid, info.image);
                }
            }
        }
        if (manifest?.actions && typeof manifest.actions === 'object' && !Array.isArray(manifest.actions)) {
            for (const [aid, act] of Object.entries(manifest.actions)) {
                if (act && typeof act === 'object' && act.sequence && typeof act.sequence === 'object') {
                    const sid = String(act.sequence.sheetId || aid);
                    addSheetUrl(sid, act.sequence.sheetImage);
                }
            }
        }

        // ローカル保存済みの動的モーション動画／生シート有無を収集（API 再課金なしの再生成 UI 向け）
        const cachedMotionSources = {};
        const motionCacheDir = path.join(paths.rigDir, 'ai_raw', 'motion');
        if (fs.existsSync(motionCacheDir)) {
            for (const entry of fs.readdirSync(motionCacheDir, { withFileTypes: true })) {
                if (!entry.isFile()) continue;
                const videoMatch = entry.name.match(/^([a-zA-Z0-9_-]+)_video\.(mp4|webm|mov|mkv|avi|m4v)$/i);
                if (videoMatch) {
                    const aid = videoMatch[1];
                    cachedMotionSources[aid] = { ...(cachedMotionSources[aid] || {}), hasVideo: true };
                    continue;
                }
                const gridMatch = entry.name.match(/^([a-zA-Z0-9_-]+)_grid_raw\.png$/i);
                if (gridMatch) {
                    const aid = gridMatch[1];
                    cachedMotionSources[aid] = { ...(cachedMotionSources[aid] || {}), hasGrid: true };
                }
            }
        }

        return {
            success: true,
            exists: true,
            mascotId,
            manifest,
            sheetImageUrl: sheetUrls.main || `${paths.sheetImageBaseUrl}?v=${version}`,
            sheetUrls,
            manifestUrl: `${paths.manifestUrl}?v=${version}`,
            cachedMotionSources,
        };
    }

    /** 保存済みレイヤーマニフェストとキャッシュ付き画像 URL を返す。 */
    function readSlotLayersPayload(mascotId, provider = '') {
        const paths = resolveMascotPaths(mascotId);
        const manifestPath = path.join(paths.rigDir, 'layers', 'layers_manifest.json');
        let active = null;
        if (fs.existsSync(manifestPath)) {
            try {
                active = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
            } catch {
                throw new HttpError(500, 'レイヤーマニフェストを読み込めません。');
            }
            if (!Array.isArray(active?.layers)) throw new HttpError(500, 'レイヤーマニフェストの形式が不正です。');
        }
        const results = listLayerResults(paths.rigDir, active);
        const manifest = provider ? readLayerResult(paths.rigDir, provider, active) : active;
        if (!manifest) return { success: true, exists: false, mascotId, manifest: null, results };
        const previewProvider = provider && provider !== active?.provider ? provider : '';
        const version = active ? Math.trunc(fs.statSync(manifestPath).mtimeMs) : 0;
        const layers = manifest.layers.map((layer) => {
            const rel = typeof layer?.path === 'string' ? layer.path.replace(/^slot_rig\//, '') : '';
            const asset = resolveContainedPath(paths.rigDir, rel);
            if (!asset || !fs.existsSync(asset)) return null;
            return { ...layer, url: `${paths.publicPrefix}/slot_rig/${rel}?v=${Math.trunc(fs.statSync(asset).mtimeMs)}-${version}` };
        }).filter(Boolean);
        return { success: true, exists: true, mascotId, manifest: { ...manifest, layers }, results, previewProvider };
    }

    function adoptSlotLayerResult(mascotId, provider) {
        const paths = resolveMascotPaths(mascotId);
        selectLayerResult(paths.rigDir, provider);
        return readSlotLayersPayload(mascotId);
    }

    /** グループ構成とレイヤー表示設定を検証して保存する。 */
    function saveSlotLayersManifest(mascotId, incoming) {
        const paths = resolveMascotPaths(mascotId);
        const manifestPath = path.join(paths.rigDir, 'layers', 'layers_manifest.json');
        if (!fs.existsSync(manifestPath)) throw new HttpError(404, '保存対象のレイヤーが見つかりません。');
        const current = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
        if (!incoming || typeof incoming !== 'object' || !Array.isArray(incoming.groups) || !Array.isArray(incoming.layers)) {
            throw new HttpError(400, 'レイヤーマニフェストの形式が不正です。');
        }
        if ((incoming.provider && incoming.provider !== current.provider)
            || (incoming.quality?.attemptId && incoming.quality.attemptId !== current.quality?.attemptId)) {
            throw new HttpError(409, '採用中のレイヤー結果が変わりました。表示を更新してください。');
        }
        const idPattern = /^[a-zA-Z0-9_-]{1,40}$/;
        const groupIds = new Set();
        const groups = incoming.groups.map((group) => {
            const id = typeof group?.id === 'string' ? group.id.trim() : '';
            const name = typeof group?.name === 'string' ? group.name.trim().slice(0, 80) : '';
            const opacity = Number(group?.opacity ?? 1);
            if (!idPattern.test(id) || groupIds.has(id) || !name || !Number.isFinite(opacity) || opacity < 0 || opacity > 1) {
                throw new HttpError(400, 'レイヤーグループの設定が不正です。');
            }
            groupIds.add(id);
            return { id, name, visible: group.visible !== false, opacity, collapsed: group.collapsed === true };
        });
        if (!groups.length) throw new HttpError(400, 'グループを 1 件以上指定してください。');

        const currentById = new Map((current.layers || []).map((layer) => [layer.id, layer]));
        const seenLayers = new Set();
        const layers = incoming.layers.map((layer, index) => {
            const original = currentById.get(layer?.id);
            const opacity = Number(layer?.opacity ?? 1);
            if (!original || seenLayers.has(layer.id) || !groupIds.has(layer.groupId) || !Number.isFinite(opacity) || opacity < 0 || opacity > 1) {
                throw new HttpError(400, 'レイヤーの所属グループまたは表示設定が不正です。');
            }
            seenLayers.add(layer.id);
            return { ...original, groupId: layer.groupId, visible: layer.visible !== false, opacity, index };
        });
        if (seenLayers.size !== currentById.size) throw new HttpError(400, '保存対象の全レイヤーを指定してください。');
        const updated = { ...current, groups, layers };
        atomicWriteFileSync(manifestPath, JSON.stringify(updated, null, 4).replace(/\n/g, '\r\n'));
        return readSlotLayersPayload(mascotId);
    }

    /** 現在の slot_rig 一式（slot_rig.json と全参照シート PNG）を ZIP バイナリとして Export する。 */
    function exportSlotRigZip(mascotId) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.manifestPath)) {
            throw new HttpError(404, 'エクスポート対象のスロットリグがまだ作成されていません。');
        }
        const manifest = validateSlotRigManifest(JSON.parse(fs.readFileSync(paths.manifestPath, 'utf8')));
        const layersManifestPath = path.join(paths.rigDir, 'layers', 'layers_manifest.json');
        let layersManifest = null;
        if (fs.existsSync(layersManifestPath)) {
            try {
                layersManifest = JSON.parse(fs.readFileSync(layersManifestPath, 'utf8'));
            } catch {
                throw new HttpError(500, 'レイヤーマニフェストを読み込めません。');
            }
        }
        const buffer = buildSlotRigZipBuffer(paths.rigDir, manifest, layersManifest);
        return {
            filename: `${mascotId}_slot_rig.zip`,
            buffer,
            sheetCount: collectManifestSheetPaths(manifest).length,
            layerCount: layersManifest?.layers?.length || 0,
        };
    }

    /** 配布用 ZIP パッケージを検証・ステージング展開し、slot_rig/ へ反映・旧シート掃除する。 */
    function importSlotRigZip(mascotId, zipBuffer) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.mascotConfigPath)) {
            throw new HttpError(404, '指定したマスコットが見つかりません。');
        }
        const { manifest, sheetFiles, layerManifest, layerFiles } = parseAndValidateSlotRigZip(zipBuffer, validateSlotRigManifest);
        const normalizedManifest = {
            ...manifest,
            format: String(manifest.format || RIG_VERSION),
            sheetImage: String(manifest.sheetImage || 'character_sheet.png'),
        };

        fs.mkdirSync(paths.rigDir, { recursive: true });
        const stagingDir = path.join(paths.rigDir, `.import_staging_${crypto.randomUUID()}`);
        try {
            fs.mkdirSync(stagingDir, { recursive: true });
            for (const [relPath, pngBuf] of sheetFiles.entries()) {
                const stagedFile = resolveContainedPath(stagingDir, relPath);
                if (!stagedFile) {
                    throw new HttpError(400, `不正な展開パスです: ${relPath}`);
                }
                fs.mkdirSync(path.dirname(stagedFile), { recursive: true });
                fs.writeFileSync(stagedFile, pngBuf);
            }
            for (const [relPath, pngBuf] of layerFiles.entries()) {
                const stagedFile = resolveContainedPath(stagingDir, relPath);
                if (!stagedFile) throw new HttpError(400, `不正なレイヤー展開パスです: ${relPath}`);
                fs.mkdirSync(path.dirname(stagedFile), { recursive: true });
                fs.writeFileSync(stagedFile, pngBuf);
            }
            if (layerManifest) {
                atomicWriteFileSync(
                    path.join(stagingDir, 'layers', 'layers_manifest.json'),
                    JSON.stringify(layerManifest, null, 4),
                );
            }
            fs.writeFileSync(
                path.join(stagingDir, 'slot_rig.json'),
                JSON.stringify(normalizedManifest, null, 4),
                'utf8',
            );

            // ステージング検証完了後に本番 slot_rig/ へ各シートとマニフェストを反映する
            const keepRelSet = new Set([...sheetFiles.keys(), ...layerFiles.keys()]);
            for (const [relPath, pngBuf] of [...sheetFiles.entries(), ...layerFiles.entries()]) {
                const targetFile = resolveContainedPath(paths.rigDir, relPath);
                if (!targetFile) {
                    throw new HttpError(400, `不正な保存先パスです: ${relPath}`);
                }
                atomicWriteFileSync(targetFile, pngBuf);
            }
            const layersDir = path.join(paths.rigDir, 'layers');
            if (layerManifest) {
                fs.mkdirSync(layersDir, { recursive: true });
                atomicWriteFileSync(path.join(layersDir, 'layers_manifest.json'), JSON.stringify(layerManifest, null, 4));
                for (const entry of fs.readdirSync(layersDir, { withFileTypes: true })) {
                    if (entry.isFile() && entry.name.toLowerCase().endsWith('.png') && !keepRelSet.has(`layers/${entry.name}`)) {
                        fs.rmSync(path.join(layersDir, entry.name), { force: true });
                    }
                }
            } else {
                fs.rmSync(layersDir, { recursive: true, force: true });
            }
            atomicWriteFileSync(paths.manifestPath, JSON.stringify(normalizedManifest, null, 4));

            // 旧構成の未参照シート PNG を掃除する（ai_raw/ はキャッシュとして維持）
            for (const entry of fs.readdirSync(paths.rigDir, { withFileTypes: true })) {
                if (entry.isFile() && entry.name.toLowerCase().endsWith('.png') && !keepRelSet.has(entry.name)) {
                    if (entry.name !== 'orig_standing.png') {
                        fs.rmSync(path.join(paths.rigDir, entry.name), { force: true });
                    }
                }
            }
            const actionsDir = path.join(paths.rigDir, 'actions');
            if (fs.existsSync(actionsDir)) {
                for (const entry of fs.readdirSync(actionsDir, { withFileTypes: true })) {
                    const rel = `actions/${entry.name}`;
                    if (entry.isFile() && entry.name.toLowerCase().endsWith('.png') && !keepRelSet.has(rel)) {
                        fs.rmSync(path.join(actionsDir, entry.name), { force: true });
                    }
                }
            }
            fs.rmSync(path.join(paths.rigDir, 'parts'), { recursive: true, force: true });
            syncMascotConfigSlotRig(mascotId, normalizedManifest);
            return readSlotRigPayload(mascotId);
        } finally {
            fs.rmSync(stagingDir, { recursive: true, force: true });
        }
    }

    /** slot_rig.json を保存し、mascot_config.json を同期する。 */
    function saveSlotRigManifest(mascotId, rawManifest) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.mascotDir)) {
            throw new HttpError(404, '指定したマスコットが見つかりません。');
        }
        const manifest = validateSlotRigManifest(rawManifest);
        atomicWriteFileSync(paths.manifestPath, JSON.stringify(manifest, null, 4));
        syncMascotConfigSlotRig(mascotId, manifest);
        return {
            success: true,
            mascotId,
            manifest,
            savedAt: new Date().toISOString(),
        };
    }

    /** ローカルバンドル (slot_rig.json + character_sheet.png) を保存する。 */
    function importSlotRigBundle(mascotId, rawManifest, sheetImageBuffer) {
        const paths = resolveMascotPaths(mascotId);
        if (!fs.existsSync(paths.mascotConfigPath)) {
            throw new HttpError(404, '指定したマスコットが見つかりません。');
        }
        const manifest = validateSlotRigManifest(rawManifest);
        if (!sheetImageBuffer || !isPngBuffer(sheetImageBuffer)) {
            throw new HttpError(400, 'character_sheet.png (PNG) を指定してください。');
        }
        if (sheetImageBuffer.length > MAX_UPLOAD_BYTES) {
            throw new HttpError(413, 'パーツシート画像は 25 MiB 以下にしてください。');
        }

        const normalizedManifest = {
            ...manifest,
            format: RIG_VERSION,
            sheetImage: 'character_sheet.png',
        };
        fs.mkdirSync(paths.rigDir, { recursive: true });
        atomicWriteFileSync(paths.sheetImagePath, Buffer.from(sheetImageBuffer));
        atomicWriteFileSync(paths.manifestPath, JSON.stringify(normalizedManifest, null, 4));
        fs.rmSync(path.join(paths.rigDir, 'parts'), { recursive: true, force: true });
        syncMascotConfigSlotRig(mascotId, normalizedManifest);

        return readSlotRigPayload(mascotId);
    }

    /** リクエスト指定パスまたは現在衣装から立ち絵 PNG の実ファイルパスを解決する。 */
    function resolveStandingImageForBase(mascotId, requestedSourcePath = '') {
        const paths = resolveMascotPaths(mascotId);
        const config = readMascotConfig(mascotId);
        const outfits = Array.isArray(config?.assets?.outfits) ? config.assets.outfits : [];
        const activeOutfit = outfits.find((o) => o && o.id === config.currentOutfitId) ?? outfits[0];
        const targetRel = String(requestedSourcePath || activeOutfit?.path || config.avatar || '').trim();
        const cleanRel = stripUrlQuery(targetRel);

        if (!cleanRel) {
            return { paths, config, standingImagePath: null };
        }
        const expectedPrefix = `${paths.publicPrefix}/`;
        if (!cleanRel.startsWith(expectedPrefix)) {
            throw new HttpError(400, '立ち絵画像パスがマスコット所有範囲外です。');
        }
        const relInsideMascot = cleanRel.slice(expectedPrefix.length);
        const absImg = resolveContainedPath(paths.mascotDir, relInsideMascot);
        if (!absImg || !fs.existsSync(absImg)) {
            throw new HttpError(404, '元の立ち絵 PNG ファイルが見つかりません。');
        }
        return { paths, config, standingImagePath: absImg };
    }

    return {
        workspaceDir: rootDir,
        resolveMascotPaths,
        resolvePublicAssetPath,
        listMascots,
        readMascotConfig,
        saveBrowserOutfit,
        validateSlotRigManifest,
        syncMascotConfigSlotRig,
        readSlotRigPayload,
        readSlotLayersPayload,
        adoptSlotLayerResult,
        saveSlotLayersManifest,
        saveSlotRigManifest,
        importSlotRigBundle,
        exportSlotRigZip,
        importSlotRigZip,
        resolveStandingImageForBase,
    };
}
