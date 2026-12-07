/** ネイティブ <dialog> を用いた複数パーツシート＆slot_rig.json 確認ダイアログ制御。 */

export function setupSheetDialog() {
    const dialog = document.getElementById('sheet-dialog');
    const previewCanvas = document.getElementById('sheet-preview-canvas');
    const jsonView = document.getElementById('sheet-json-view');
    const metaLabel = document.getElementById('sheet-dialog-meta');
    const hoverInfo = document.getElementById('sheet-hover-info');
    const sheetSelect = document.getElementById('sheet-select');

    let currentRegions = [];
    let currentScale = 1;
    let activeState = null;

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

    function collectSheetChoices(state) {
        const m = state.manifest || {};
        const choices = [];
        const seen = new Set();

        const pushChoice = (sheetId, imagePath, role = '') => {
            if (!sheetId || seen.has(sheetId)) return;
            const img = state.sheetImages instanceof Map
                ? (state.sheetImages.get(sheetId) || (sheetId === 'main' ? state.sheetImage : null))
                : (sheetId === 'main' ? state.sheetImage : null);
            if (!img) return;
            seen.add(sheetId);
            choices.push({ sheetId, imagePath: imagePath || `${sheetId}.png`, role, img });
        };

        pushChoice('main', m.sheetImage || 'character_sheet.png', 'base_emotions');
        if (m.sheets && typeof m.sheets === 'object') {
            for (const [sid, info] of Object.entries(m.sheets)) {
                pushChoice(sid, info?.image, info?.role || '');
            }
        }
        if (m.actions && typeof m.actions === 'object') {
            for (const [aid, act] of Object.entries(m.actions)) {
                if (act?.kind === 'sequence' && act.sequence?.sheetImage) {
                    pushChoice(act.sequence.sheetId || aid, act.sequence.sheetImage, 'sequence');
                }
            }
        }
        return choices;
    }

    function renderSheet(state, sheetId) {
        const m = state.manifest;
        const choices = collectSheetChoices(state);
        const chosen = choices.find((c) => c.sheetId === sheetId) || choices[0];
        if (!chosen) return;

        const sheetMeta = m.sheets?.[chosen.sheetId];
        const aw = sheetMeta?.width || chosen.img.naturalWidth || m.sheetSize?.width || 2048;
        const ah = sheetMeta?.height || chosen.img.naturalHeight || m.sheetSize?.height || 2048;
        const sc = sheetMeta?.scale ?? m.sheetScale ?? 1.0;

        // このシートに属するリージョンまたはシーケンスフレームを収集
        const boxes = [];
        for (const [name, data] of Object.entries(m.regions || {})) {
            const targetSheet = data?.sheetId || 'main';
            if (targetSheet === chosen.sheetId && data?.sheet) {
                boxes.push({ name, ...data.sheet });
            }
        }
        for (const [aid, act] of Object.entries(m.actions || {})) {
            if (act?.kind !== 'sequence' || !act.sequence?.frames) continue;
            const seqSid = act.sequence.sheetId || aid;
            if (seqSid !== chosen.sheetId) continue;
            for (const f of act.sequence.frames) {
                if (f?.sheet) {
                    boxes.push({ name: f.id || aid, ...f.sheet });
                }
            }
        }

        metaLabel.textContent = `シート: ${chosen.sheetId} (${chosen.imagePath}) / ${aw}×${ah} / 倍率: ${sc} / 要素数: ${boxes.length}`;

        const maxDim = 760;
        currentScale = Math.min(maxDim / aw, maxDim / ah);
        previewCanvas.width = Math.max(1, Math.round(aw * currentScale));
        previewCanvas.height = Math.max(1, Math.round(ah * currentScale));
        const ctx = previewCanvas.getContext('2d');
        ctx.clearRect(0, 0, previewCanvas.width, previewCanvas.height);
        ctx.drawImage(chosen.img, 0, 0, previewCanvas.width, previewCanvas.height);

        currentRegions = [];
        ctx.font = '11px Consolas, monospace';
        for (const a of boxes) {
            currentRegions.push({ name: a.name, x: a.x, y: a.y, w: a.w, h: a.h });
            const rx = a.x * currentScale;
            const ry = a.y * currentScale;
            const rw = a.w * currentScale;
            const rh = a.h * currentScale;
            ctx.strokeStyle = 'rgba(147, 197, 253, 0.9)';
            ctx.lineWidth = 1.25;
            ctx.strokeRect(rx, ry, rw, rh);
            if (rw > 24 && rh > 16) {
                ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
                ctx.fillRect(rx, ry, Math.min(rw, ctx.measureText(a.name).width + 6), 14);
                ctx.fillStyle = '#e2e8f0';
                ctx.fillText(a.name, rx + 3, ry + 11, Math.max(16, rw - 4));
            }
        }
    }

    sheetSelect?.addEventListener('change', () => {
        if (activeState) {
            renderSheet(activeState, sheetSelect.value);
        }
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
            activeState = state;
            jsonView.textContent = JSON.stringify(state.manifest, null, 2);

            const choices = collectSheetChoices(state);
            if (sheetSelect) {
                sheetSelect.replaceChildren(
                    ...choices.map((c) => new Option(`${c.sheetId} (${c.imagePath})`, c.sheetId)),
                );
                sheetSelect.hidden = choices.length <= 1;
                sheetSelect.value = choices[0]?.sheetId || 'main';
            }

            renderSheet(state, choices[0]?.sheetId || 'main');
            dialog.showModal();
        },
    };
}
