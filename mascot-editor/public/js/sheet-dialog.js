/** ネイティブ <dialog> を用いたパーツシート＆slot_rig.json 確認ダイアログ制御。 */

export function setupSheetDialog() {
    const dialog = document.getElementById('sheet-dialog');
    const previewCanvas = document.getElementById('sheet-preview-canvas');
    const jsonView = document.getElementById('sheet-json-view');
    const metaLabel = document.getElementById('sheet-dialog-meta');
    const hoverInfo = document.getElementById('sheet-hover-info');

    let currentRegions = [];
    let currentScale = 1;

    // closedby="any" 非対応ブラウザ向けの外側クリックフォールバック
    if (dialog && !('closedBy' in HTMLDialogElement.prototype)) {
        const isOutside = (e) => {
            const r = dialog.getBoundingClientRect();
            return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        };
        let downOutside = false;
        dialog.addEventListener('pointerdown', (e) => { downOutside = isOutside(e); });
        dialog.addEventListener('pointerup', (e) => {
            if (downOutside && isOutside(e)) dialog.close();
        });
    }

    dialog?.addEventListener('close', () => {
        dialog.returnValue = '';
    });

    previewCanvas?.addEventListener('pointermove', (event) => {
        if (!currentRegions.length) return;
        const rect = previewCanvas.getBoundingClientRect();
        const ax = ((event.clientX - rect.left) * previewCanvas.width) / Math.max(1, rect.width) / currentScale;
        const ay = ((event.clientY - rect.top) * previewCanvas.height) / Math.max(1, rect.height) / currentScale;
        const hit = currentRegions.find(
            (r) => ax >= r.x && ax <= r.x + r.w && ay >= r.y && ay <= r.y + r.h,
        );
        if (hit) {
            hoverInfo.textContent = `${hit.name} — sheet: (${hit.x}, ${hit.y}, ${hit.w}×${hit.h})`;
        } else {
            hoverInfo.textContent = 'リージョンにカーソルを合わせると座標を表示します。';
        }
    });

    return {
        open(state) {
            if (!dialog || !state.manifest || !state.sheetImage) return;
            const m = state.manifest;
            const sizeObj = m.sheetSize || m.atlasSize || {};
            const aw = sizeObj.width || state.sheetImage.naturalWidth || 2048;
            const ah = sizeObj.height || state.sheetImage.naturalHeight || 2048;
            const regEntries = Object.entries(m.regions || {});
            const sc = m.sheetScale ?? m.atlasScale ?? 1.0;

            metaLabel.textContent = `サイズ: ${aw}×${ah} / 倍率: ${sc} / リージョン数: ${regEntries.length}`;
            jsonView.textContent = JSON.stringify(m, null, 2);

            const maxDim = 760;
            currentScale = Math.min(maxDim / aw, maxDim / ah);
            previewCanvas.width = Math.max(1, Math.round(aw * currentScale));
            previewCanvas.height = Math.max(1, Math.round(ah * currentScale));
            const ctx = previewCanvas.getContext('2d');
            ctx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
            ctx.drawImage(state.sheetImage, 0, 0, previewCanvas.width, previewCanvas.height);

            currentRegions = [];
            ctx.font = '11px Consolas, monospace';
            for (const [name, data] of regEntries) {
                const a = data?.sheet;
                if (!a) continue;
                currentRegions.push({ name, x: a.x, y: a.y, w: a.w, h: a.h });
                const rx = a.x * currentScale;
                const ry = a.y * currentScale;
                const rw = a.w * currentScale;
                const rh = a.h * currentScale;
                ctx.strokeStyle = 'rgba(147, 197, 253, 0.9)';
                ctx.lineWidth = 1.25;
                ctx.strokeRect(rx, ry, rw, rh);
                if (rw > 24 && rh > 16) {
                    ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
                    ctx.fillRect(rx, ry, Math.min(rw, ctx.measureText(name).width + 6), 14);
                    ctx.fillStyle = '#e2e8f0';
                    ctx.fillText(name, rx + 3, ry + 11, Math.max(16, rw - 4));
                }
            }

            dialog.showModal();
        },
    };
}
