/**
 * Node 標準モジュール（node:zlib）のみで構成した SlotAttachmentRig 用 ZIP 作成・検証・展開ユーティリティ。
 * Zip Slip / Zip Bomb / PNG マジックバイト / マニフェスト参照整合性検証を実施する。
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { HttpError, isPngBuffer, resolveContainedPath } from './config.mjs';

export const MAX_ZIP_UPLOAD_BYTES = 120 * 1024 * 1024;
export const MAX_ZIP_ENTRIES = 128;
export const MAX_ZIP_ENTRY_BYTES = 64 * 1024 * 1024;
export const MAX_ZIP_TOTAL_BYTES = 200 * 1024 * 1024;
export const MAX_ZIP_COMPRESSION_RATIO = 100;

const CRC32_TABLE = (() => {
    const table = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        }
        table[i] = c >>> 0;
    }
    return table;
})();

/** Buffer の CRC-32 チェックサムを算出する。 */
export function computeCrc32(buffer) {
    let crc = 0xffffffff;
    for (let i = 0; i < buffer.length; i++) {
        crc = CRC32_TABLE[(crc ^ buffer[i]) & 0xff] ^ (crc >>> 8);
    }
    return (crc ^ 0xffffffff) >>> 0;
}

/** ZIP 内エントリ相対パスを検証・正規化する（Zip Slip 対策）。 */
export function validateZipRelativePath(rawName) {
    const name = String(rawName || '');
    if (!name || name.length > 180) {
        throw new HttpError(400, `ZIP エントリ名が不正です: ${name}`);
    }
    if (
        name.includes('\0')
        || name.includes('\\')
        || name.startsWith('/')
        || /^[a-zA-Z]:/.test(name)
    ) {
        throw new HttpError(400, `許可されていない ZIP エントリパスです: ${name}`);
    }
    const segments = name.split('/');
    for (const seg of segments) {
        if (!seg || seg === '.' || seg === '..') {
            throw new HttpError(400, `ZIP エントリに危険なパス要素が含まれています: ${name}`);
        }
    }
    return segments.join('/');
}

/**
 * 複数エントリから標準 ZIP バイナリを生成する。
 * @param {Array<{ name: string, data: Buffer, compress?: boolean }>} entries
 * @returns {Buffer}
 */
export function buildZipBuffer(entries) {
    const localParts = [];
    const centralParts = [];
    let offset = 0;

    for (const entry of entries) {
        const cleanName = validateZipRelativePath(entry.name);
        const nameBuf = Buffer.from(cleanName, 'utf8');
        const rawBuf = Buffer.isBuffer(entry.data) ? entry.data : Buffer.from(entry.data);
        const crc = computeCrc32(rawBuf);

        const shouldCompress = entry.compress === true && rawBuf.length > 64;
        const method = shouldCompress ? 8 : 0;
        const payloadBuf = shouldCompress ? zlib.deflateRawSync(rawBuf, { level: 6 }) : rawBuf;

        const localHeader = Buffer.alloc(30);
        localHeader.writeUInt32LE(0x04034b50, 0);
        localHeader.writeUInt16LE(20, 4); // version needed
        localHeader.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
        localHeader.writeUInt16LE(method, 8);
        localHeader.writeUInt16LE(0, 10); // mod time
        localHeader.writeUInt16LE(0, 12); // mod date
        localHeader.writeUInt32LE(crc, 14);
        localHeader.writeUInt32LE(payloadBuf.length, 18);
        localHeader.writeUInt32LE(rawBuf.length, 22);
        localHeader.writeUInt16LE(nameBuf.length, 26);
        localHeader.writeUInt16LE(0, 28);

        localParts.push(localHeader, nameBuf, payloadBuf);

        const centralHeader = Buffer.alloc(46);
        centralHeader.writeUInt32LE(0x02014b50, 0);
        centralHeader.writeUInt16LE(20, 4); // version made by
        centralHeader.writeUInt16LE(20, 6); // version needed
        centralHeader.writeUInt16LE(0x0800, 8); // UTF-8 flag
        centralHeader.writeUInt16LE(method, 10);
        centralHeader.writeUInt16LE(0, 12);
        centralHeader.writeUInt16LE(0, 14);
        centralHeader.writeUInt32LE(crc, 16);
        centralHeader.writeUInt32LE(payloadBuf.length, 20);
        centralHeader.writeUInt32LE(rawBuf.length, 24);
        centralHeader.writeUInt16LE(nameBuf.length, 28);
        centralHeader.writeUInt16LE(0, 30);
        centralHeader.writeUInt16LE(0, 32);
        centralHeader.writeUInt16LE(0, 34);
        centralHeader.writeUInt16LE(0, 36);
        centralHeader.writeUInt32LE(0, 38);
        centralHeader.writeUInt32LE(offset, 42);

        centralParts.push(centralHeader, nameBuf);
        offset += localHeader.length + nameBuf.length + payloadBuf.length;
    }

    const centralDirBuf = Buffer.concat(centralParts);
    const eocd = Buffer.alloc(22);
    eocd.writeUInt32LE(0x06054b50, 0);
    eocd.writeUInt16LE(0, 4);
    eocd.writeUInt16LE(0, 6);
    eocd.writeUInt16LE(entries.length, 8);
    eocd.writeUInt16LE(entries.length, 10);
    eocd.writeUInt32LE(centralDirBuf.length, 12);
    eocd.writeUInt32LE(offset, 16);
    eocd.writeUInt16LE(0, 20);

    return Buffer.concat([...localParts, centralDirBuf, eocd]);
}

/**
 * ZIP バイナリを解析・検証してファイルマップを返す（Zip Slip / Zip Bomb / CRC32 検証付き）。
 * @param {Buffer} zipBuffer
 * @returns {Map<string, Buffer>}
 */
export function parseZipEntries(zipBuffer) {
    if (!Buffer.isBuffer(zipBuffer) || zipBuffer.length < 22) {
        throw new HttpError(400, '有効な ZIP ファイルではありません。');
    }
    if (zipBuffer.length > MAX_ZIP_UPLOAD_BYTES) {
        throw new HttpError(413, 'ZIP ファイルサイズが上限を超えています。');
    }

    // End of Central Directory (EOCD) を末尾から探索（最大 65535B コメント対応）
    const minEocdPos = Math.max(0, zipBuffer.length - 22 - 65535);
    let eocdPos = -1;
    for (let pos = zipBuffer.length - 22; pos >= minEocdPos; pos--) {
        if (zipBuffer.readUInt32LE(pos) === 0x06054b50) {
            eocdPos = pos;
            break;
        }
    }
    if (eocdPos < 0) {
        throw new HttpError(400, 'ZIP ヘッダ（EOCD）が見つかりません。');
    }

    const totalEntries = zipBuffer.readUInt16LE(eocdPos + 10);
    const centralDirSize = zipBuffer.readUInt32LE(eocdPos + 12);
    const centralDirOffset = zipBuffer.readUInt32LE(eocdPos + 16);

    if (totalEntries === 0 || totalEntries > MAX_ZIP_ENTRIES) {
        throw new HttpError(400, `ZIP 内のエントリ数が許可範囲外です (${totalEntries} 件)。`);
    }
    if (centralDirOffset + centralDirSize > eocdPos) {
        throw new HttpError(400, 'ZIP の Central Directory 範囲が不正です。');
    }

    const result = new Map();
    let cursor = centralDirOffset;
    let totalUncompressedBytes = 0;

    for (let i = 0; i < totalEntries; i++) {
        if (cursor + 46 > centralDirOffset + centralDirSize) {
            throw new HttpError(400, 'ZIP の Central Directory が途中で破損しています。');
        }
        if (zipBuffer.readUInt32LE(cursor) !== 0x02014b50) {
            throw new HttpError(400, 'ZIP の Central Directory 署名が不正です。');
        }

        const flags = zipBuffer.readUInt16LE(cursor + 8);
        const method = zipBuffer.readUInt16LE(cursor + 10);
        const expectedCrc = zipBuffer.readUInt32LE(cursor + 16);
        const compressedSize = zipBuffer.readUInt32LE(cursor + 20);
        const uncompressedSize = zipBuffer.readUInt32LE(cursor + 24);
        const nameLen = zipBuffer.readUInt16LE(cursor + 28);
        const extraLen = zipBuffer.readUInt16LE(cursor + 30);
        const commentLen = zipBuffer.readUInt16LE(cursor + 32);
        const localOffset = zipBuffer.readUInt32LE(cursor + 42);

        if ((flags & 0x0001) !== 0) {
            throw new HttpError(400, '暗号化された ZIP ファイルは取り込めません。');
        }

        const rawName = zipBuffer.subarray(cursor + 46, cursor + 46 + nameLen).toString('utf8');
        cursor += 46 + nameLen + extraLen + commentLen;

        // ディレクトリエントリはスキップ（ただしパス安全性は検証）
        if (rawName.endsWith('/')) {
            const trimmedDir = rawName.slice(0, -1);
            if (trimmedDir) validateZipRelativePath(trimmedDir);
            continue;
        }

        const cleanName = validateZipRelativePath(rawName);
        if (result.has(cleanName)) {
            throw new HttpError(400, `ZIP 内に重複するエントリがあります: ${cleanName}`);
        }
        if (uncompressedSize > MAX_ZIP_ENTRY_BYTES) {
            throw new HttpError(413, `ZIP 内ファイルサイズが上限を超えています: ${cleanName}`);
        }
        totalUncompressedBytes += uncompressedSize;
        if (totalUncompressedBytes > MAX_ZIP_TOTAL_BYTES) {
            throw new HttpError(413, 'ZIP 展開後の合計サイズが上限を超えています（Zip Bomb 対策）。');
        }
        if (
            uncompressedSize > 1024 * 1024
            && uncompressedSize / Math.max(1, compressedSize) > MAX_ZIP_COMPRESSION_RATIO
        ) {
            throw new HttpError(400, `ZIP の圧縮率が異常なため拒否しました: ${cleanName}`);
        }

        if (localOffset + 30 > zipBuffer.length || zipBuffer.readUInt32LE(localOffset) !== 0x04034b50) {
            throw new HttpError(400, `ZIP ローカルヘッダが破損しています: ${cleanName}`);
        }
        const localNameLen = zipBuffer.readUInt16LE(localOffset + 26);
        const localExtraLen = zipBuffer.readUInt16LE(localOffset + 28);
        const dataStart = localOffset + 30 + localNameLen + localExtraLen;
        const dataEnd = dataStart + compressedSize;
        if (dataEnd > zipBuffer.length) {
            throw new HttpError(400, `ZIP データ本体が破損しています: ${cleanName}`);
        }

        const compressedSlice = zipBuffer.subarray(dataStart, dataEnd);
        let contentBuf;
        if (method === 0) {
            contentBuf = Buffer.from(compressedSlice);
        } else if (method === 8) {
            try {
                contentBuf = zlib.inflateRawSync(compressedSlice, { maxOutputLength: MAX_ZIP_ENTRY_BYTES });
            } catch {
                throw new HttpError(400, `ZIP エントリの展開に失敗しました: ${cleanName}`);
            }
        } else {
            throw new HttpError(400, `未対応の ZIP 圧縮方式 (${method}) です: ${cleanName}`);
        }

        if (contentBuf.length !== uncompressedSize) {
            throw new HttpError(400, `ZIP 展開サイズが不整合です: ${cleanName}`);
        }
        if (computeCrc32(contentBuf) !== expectedCrc) {
            throw new HttpError(400, `ZIP の CRC-32 検証に失敗しました: ${cleanName}`);
        }
        result.set(cleanName, contentBuf);
    }

    return result;
}

/** マニフェストが参照するすべてのシート画像相対パス（.png）を収集・検証する。 */
export function collectManifestSheetPaths(manifest) {
    const refs = new Set();

    const addRef = (rawPath) => {
        if (typeof rawPath !== 'string' || !rawPath.trim()) return;
        const clean = validateZipRelativePath(rawPath.trim());
        if (!clean.toLowerCase().endsWith('.png')) {
            throw new HttpError(400, `シート画像は PNG 形式で指定してください: ${clean}`);
        }
        refs.add(clean);
    };

    addRef(manifest?.sheetImage || 'character_sheet.png');

    if (manifest?.sheets && typeof manifest.sheets === 'object' && !Array.isArray(manifest.sheets)) {
        for (const entry of Object.values(manifest.sheets)) {
            if (entry && typeof entry === 'object') {
                addRef(entry.image);
            }
        }
    }

    if (manifest?.actions && typeof manifest.actions === 'object' && !Array.isArray(manifest.actions)) {
        for (const act of Object.values(manifest.actions)) {
            if (act && typeof act === 'object' && act.sequence && typeof act.sequence === 'object') {
                addRef(act.sequence.sheetImage);
            }
        }
    }

    return [...refs];
}

/** レイヤーマニフェストが参照する slot_rig/layers 内の PNG を検証して返す。 */
export function collectLayerAssetPaths(layerManifest) {
    if (!layerManifest || typeof layerManifest !== 'object' || !Array.isArray(layerManifest.layers)) {
        throw new HttpError(400, 'レイヤーマニフェストの形式が不正です。');
    }
    const ids = new Set();
    const paths = new Set();
    return layerManifest.layers.map((layer) => {
        const id = typeof layer?.id === 'string' ? layer.id : '';
        const rawPath = typeof layer?.path === 'string' ? layer.path : '';
        if (!/^[a-zA-Z0-9_-]{1,40}$/.test(id) || ids.has(id)) {
            throw new HttpError(400, 'レイヤー ID が不正または重複しています。');
        }
        const rigPath = validateZipRelativePath(rawPath);
        if (!rigPath.startsWith('slot_rig/layers/')) {
            throw new HttpError(400, `レイヤー画像は slot_rig/layers/ 内に指定してください: ${rigPath}`);
        }
        const archivePath = rigPath.slice('slot_rig/'.length);
        if (!/^layers\/[^/]+\.png$/i.test(archivePath) || paths.has(archivePath)) {
            throw new HttpError(400, `レイヤー画像パスが不正または重複しています: ${rigPath}`);
        }
        ids.add(id);
        paths.add(archivePath);
        return { id, rigPath: archivePath, manifestPath: rigPath };
    });
}

/** slot_rig ディレクトリとマニフェストから配布用 ZIP バイナリを構築する。 */
export function buildSlotRigZipBuffer(rigDir, manifest, layerManifest = null) {
    const sheetPaths = collectManifestSheetPaths(manifest);
    const entries = [
        {
            name: 'slot_rig.json',
            data: Buffer.from(JSON.stringify(manifest, null, 4), 'utf8'),
            compress: true,
        },
    ];

    for (const relPath of sheetPaths) {
        const absPath = resolveContainedPath(rigDir, relPath);
        if (!absPath || !fs.existsSync(absPath)) {
            throw new HttpError(404, `参照されているシート画像が見つかりません: ${relPath}`);
        }
        const pngBuf = fs.readFileSync(absPath);
        if (!isPngBuffer(pngBuf)) {
            throw new HttpError(400, `シート画像が有効な PNG ではありません: ${relPath}`);
        }
        entries.push({
            name: relPath,
            data: pngBuf,
            compress: false, // PNG は圧縮済みのため Store で高速・無劣化格納
        });
    }

    if (layerManifest) {
        const layerAssets = collectLayerAssetPaths(layerManifest);
        entries.push({
            name: 'layers/layers_manifest.json',
            data: Buffer.from(JSON.stringify(layerManifest, null, 4), 'utf8'),
            compress: true,
        });
        for (const asset of layerAssets) {
            const absPath = resolveContainedPath(rigDir, asset.rigPath);
            if (!absPath || !fs.existsSync(absPath)) {
                throw new HttpError(404, `レイヤー画像が見つかりません: ${asset.manifestPath}`);
            }
            const pngBuf = fs.readFileSync(absPath);
            if (!isPngBuffer(pngBuf)) {
                throw new HttpError(400, `レイヤー画像が有効な PNG ではありません: ${asset.manifestPath}`);
            }
            entries.push({ name: asset.rigPath, data: pngBuf, compress: false });
        }
    }

    return buildZipBuffer(entries);
}

/**
 * アップロードされた SlotAttachmentRig ZIP を検証・展開し、マニフェストと参照 PNG マップを返す。
 * @param {Buffer} zipBuffer
 * @param {(raw: unknown) => object} validateManifestFn
 * @returns {{ manifest: object, sheetFiles: Map<string, Buffer>, layerManifest: object|null, layerFiles: Map<string, Buffer> }}
 */
export function parseAndValidateSlotRigZip(zipBuffer, validateManifestFn) {
    const rawEntries = parseZipEntries(zipBuffer);
    const manifestBuf = rawEntries.get('slot_rig.json');
    if (!manifestBuf) {
        throw new HttpError(400, 'ZIP ルートに slot_rig.json が見つかりません。');
    }

    let parsedManifest;
    try {
        parsedManifest = JSON.parse(manifestBuf.toString('utf8'));
    } catch {
        throw new HttpError(400, 'ZIP 内の slot_rig.json が有効な JSON ではありません。');
    }
    const manifest = validateManifestFn(parsedManifest);

    const requiredSheets = collectManifestSheetPaths(manifest);
    const sheetFiles = new Map();
    for (const relPath of requiredSheets) {
        const pngBuf = rawEntries.get(relPath);
        if (!pngBuf) {
            throw new HttpError(400, `slot_rig.json が参照するシート画像が ZIP 内に見つかりません: ${relPath}`);
        }
        if (!isPngBuffer(pngBuf)) {
            throw new HttpError(400, `ZIP 内のシート画像が有効な PNG ではありません: ${relPath}`);
        }
        sheetFiles.set(relPath, pngBuf);
    }

    let layerManifest = null;
    let layerFiles = new Map();
    const layerManifestBuffer = rawEntries.get('layers/layers_manifest.json');
    if (layerManifestBuffer) {
        try {
            layerManifest = JSON.parse(layerManifestBuffer.toString('utf8'));
        } catch {
            throw new HttpError(400, 'ZIP 内の layers/layers_manifest.json が有効な JSON ではありません。');
        }
        const requiredLayerAssets = collectLayerAssetPaths(layerManifest);
        layerFiles = new Map();
        for (const asset of requiredLayerAssets) {
            const pngBuf = rawEntries.get(asset.rigPath);
            if (!pngBuf) throw new HttpError(400, `レイヤーマニフェストが参照する PNG が ZIP 内にありません: ${asset.rigPath}`);
            if (!isPngBuffer(pngBuf)) throw new HttpError(400, `ZIP 内のレイヤー画像が有効な PNG ではありません: ${asset.rigPath}`);
            layerFiles.set(asset.rigPath, pngBuf);
        }
    }

    const allowedEntries = new Set([
        'slot_rig.json',
        ...requiredSheets,
        ...(layerManifest ? ['layers/layers_manifest.json'] : []),
        ...layerFiles.keys(),
    ]);
    for (const entryName of rawEntries.keys()) {
        if (!allowedEntries.has(entryName)) throw new HttpError(400, `マニフェストに参照されていない ZIP ファイルです: ${entryName}`);
    }

    return { manifest, sheetFiles, layerManifest, layerFiles };
}
