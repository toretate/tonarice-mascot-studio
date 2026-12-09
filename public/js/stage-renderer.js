import { getLipSyncFrames, normalizeFaceRect } from './state.js';

/** ステージキャンバス描画（Step 1 切り抜き＆ライブ 2D メッシュリグ＋ガイド操作）を担当する。 */
export class StageRenderer {
    constructor(canvas, stateManager, onDirtyChange) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.stateManager = stateManager;
        this.onDirtyChange = onDirtyChange;
        this.layers3dContainer = globalThis.document?.getElementById?.('layers-3d-preview') || null;
        this.layers3dSignature = '';
        this.layers3dPlanes = new Map();
        this.layers3dDrag = null;
        this.rafId = 0;
        this.startTime = performance.now();
        this.dragSession = null;
        this.lastViewMetrics = null;
        this.resetPan();

        this.offscreenCanvas = document.createElement('canvas');
        this.offscreenCanvas.width = 1024;
        this.offscreenCanvas.height = 1280;
        this.offscreenCtx = this.offscreenCanvas.getContext('2d');

        this.#bindPointerEvents();
        this.#bindLayers3dEvents();
    }

    resetPan() {
        this.panX = 0;
        this.panY = 0;
    }

    start() {
        if (this.rafId) return;
        const tick = (now) => {
            this.render(now);
            this.rafId = requestAnimationFrame(tick);
        };
        this.rafId = requestAnimationFrame(tick);
    }

    stop() {
        if (this.rafId) {
            cancelAnimationFrame(this.rafId);
            this.rafId = 0;
        }
    }

    /** Step 1 の切り抜き済み立ち絵 PNG Blob を生成する。 */
    exportCroppedPngBlob() {
        const { sourceImage, crop } = this.stateManager.state;
        if (!sourceImage || !crop) {
            return Promise.reject(new Error('切り抜き対象の画像がありません。'));
        }
        const out = document.createElement('canvas');
        out.width = Math.max(1, Math.round(crop.width));
        out.height = Math.max(1, Math.round(crop.height));
        const octx = out.getContext('2d');
        octx.drawImage(sourceImage, crop.x, crop.y, crop.width, crop.height, 0, 0, out.width, out.height);
        return new Promise((resolve, reject) => {
            out.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('PNG エンコードに失敗しました。'))), 'image/png');
        });
    }

    /** 毎フレーム描画エントリポイント。 */
    render(now = performance.now()) {
        this.#syncCanvasResolution();
        const { state } = this.stateManager;
        const ctx = this.ctx;
        const cw = this.canvas.width;
        const ch = this.canvas.height;
        ctx.clearRect(0, 0, cw, ch);

        if (state.stageMode === 'crop' && state.sourceImage && state.crop) {
            this.#renderCropMode(ctx, cw, ch, state.sourceImage, state.crop);
            return;
        }

        if (state.stageMode === 'layers' && state.layersManifest) {
            this.#renderLayersMode(ctx, cw, ch, state);
            this.#renderLayers3dMode(state);
            return;
        }

        if (state.rigLoaded && state.manifest && state.sheetImage) {
            this.#renderRigMode(ctx, cw, ch, state, (now - this.startTime) / 1000);
            return;
        }

        this.lastViewMetrics = null;
    }

    #syncCanvasResolution() {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const tw = Math.round(rect.width * dpr);
        const th = Math.round(rect.height * dpr);
        if (this.canvas.width !== tw || this.canvas.height !== th) {
            this.canvas.width = tw;
            this.canvas.height = th;
        }
    }

    #renderCropMode(ctx, cw, ch, image, crop) {
        const iw = image.naturalWidth;
        const ih = image.naturalHeight;
        const pad = 24;
        const scale = Math.min((cw - pad * 2) / iw, (ch - pad * 2) / ih);
        const drawW = iw * scale;
        const drawH = ih * scale;
        const ox = (cw - drawW) / 2;
        const oy = (ch - drawH) / 2;
        this.lastViewMetrics = { mode: 'crop', ox, oy, scale, iw, ih };

        ctx.drawImage(image, ox, oy, drawW, drawH);

        const rx = ox + crop.x * scale;
        const ry = oy + crop.y * scale;
        const rw = crop.width * scale;
        const rh = crop.height * scale;

        ctx.save();
        ctx.beginPath();
        ctx.rect(ox, oy, drawW, drawH);
        ctx.rect(rx, ry, rw, rh);
        ctx.fillStyle = 'rgba(29, 23, 45, 0.42)';
        ctx.fill('evenodd');
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#9469ef';
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.restore();
    }

    #resolveSheetImage(state, sheetId = 'main') {
        const sid = sheetId || 'main';
        if (state?.sheetImages instanceof Map) {
            const hit = state.sheetImages.get(sid);
            if (hit) return hit;
            if (sid !== 'main') return null;
        }
        return sid === 'main' ? (state?.sheetImage || null) : null;
    }

    #drawRegionToLogical(tctx, sheetImgOrState, manifest, regionName, alpha = 1.0) {
        if (!regionName) return;
        const reg = manifest.regions?.[regionName];
        if (!reg) return;
        const a = reg.sheet;
        const c = reg.canvasPos;
        if (!a || !c) return;
        const sheetId = reg.sheetId || 'main';
        const sheetImg = sheetImgOrState && typeof sheetImgOrState === 'object' && 'sheetImages' in sheetImgOrState
            ? this.#resolveSheetImage(sheetImgOrState, sheetId)
            : sheetImgOrState;
        if (!sheetImg) return;
        tctx.save();
        tctx.globalAlpha = alpha;
        tctx.drawImage(sheetImg, a.x, a.y, a.w, a.h, c.x, c.y, c.w, c.h);
        tctx.restore();
    }

    #resolveSequenceFrameIndex(seq, sec) {
        const frames = seq?.frames || [];
        const total = frames.length;
        if (total <= 1) return 0;
        const fps = Math.max(1, Number(seq?.fps) || 10);
        const rawIdx = Math.floor(Math.max(0, sec) * fps);
        const loopMode = seq?.loop || 'cycle';
        if (loopMode === 'oneshot') {
            return Math.min(total - 1, rawIdx % (total + Math.max(2, Math.round(fps * 0.4))));
        }
        if (loopMode === 'pingpong') {
            const span = (total - 1) * 2;
            const pos = rawIdx % span;
            return pos < total ? pos : span - pos;
        }
        return rawIdx % total;
    }

    #drawSequenceFrame(tctx, sheetImg, frame, alpha = 1.0) {
        if (!sheetImg || !frame?.sheet || !frame?.canvasPos) return;
        const s = frame.sheet;
        const c = frame.canvasPos;
        tctx.save();
        tctx.globalAlpha = alpha;
        tctx.drawImage(sheetImg, s.x, s.y, s.w, s.h, c.x, c.y, c.w, c.h);
        tctx.restore();
    }

    #resolvePoseFrame(state, sec) {
        const manifest = state.manifest;
        const emotionIds = Object.keys(manifest.emotions || {});
        const actionIds = Object.keys(manifest.actions || {});
        let emoId = state.selectedEmotion;
        let actId = state.selectedAction;

        if (state.autoCycle && emotionIds.length > 0 && actionIds.length > 0) {
            const slot = Math.floor(sec / 2.8);
            actId = actionIds[slot % actionIds.length];
            emoId = emotionIds[slot % emotionIds.length];
        }
        if (!manifest.emotions?.[emoId]) emoId = emotionIds[0] || 'normal';
        if (!manifest.actions?.[actId]) actId = actionIds[0] || 'idle';

        return { emoId, actId, ...this.#resolveFaceFrame(state, sec) };
    }

    #resolveFaceFrame(state, sec) {
        // 瞬き判定
        let eyeClosed = state.forceEyeClose;
        if (!eyeClosed && state.autoBlink) {
            const cycle = sec % 3.8;
            eyeClosed = cycle > 3.56 && cycle < 3.74;
        }

        // 口パク判定
        let mouthKey = 'mouth_close';
        if (state.forceMouthKey && state.forceMouthKey !== 'auto') {
            mouthKey = state.forceMouthKey;
        } else if (state.autoTalk) {
            const frames = getLipSyncFrames(state.manifest);
            const idx = Math.floor(sec * 6.5) % frames.length;
            mouthKey = frames[idx];
        }

        return { eyeClosed, mouthKey };
    }

    #drawFace(ctx, state, emotion, eyeClosed, mouthKey) {
        this.#drawRegionToLogical(ctx, state, state.manifest, emotion.face_tint);
        const eyeReg = eyeClosed ? emotion.eye_close : emotion.eye_open;
        this.#drawRegionToLogical(ctx, state, state.manifest, eyeReg || emotion.eye_open, 1.0);
        const mouthReg = emotion[mouthKey] || emotion.mouth_open || emotion.mouth_close;
        this.#drawRegionToLogical(ctx, state, state.manifest, mouthReg, 1.0);
    }

    renderEmotionPreview(ctx, emotionId, now) {
        const { state } = this.stateManager;
        const { manifest, sheetImage } = state;
        const width = ctx.canvas.width;
        const height = ctx.canvas.height;
        ctx.clearRect(0, 0, width, height);
        if (!manifest || !sheetImage) return;

        const lw = manifest.canvas?.width || 1024;
        const lh = manifest.canvas?.height || 1280;
        const face = normalizeFaceRect(manifest.faceRect);
        const size = face ? Math.max(face.width, face.height) * 1.6 : Math.min(lw, lh) * 0.5;
        const cx = face ? face.x + face.width / 2 : lw / 2;
        const cy = face ? face.y + face.height / 2 : size / 2;
        const scale = width / size;
        const emotion = manifest.emotions?.[emotionId] || {};
        const { eyeClosed, mouthKey } = this.#resolveFaceFrame(state, (now - this.startTime) / 1000);

        ctx.save();
        ctx.setTransform(scale, 0, 0, scale, width / 2 - cx * scale, height / 2 - cy * scale);
        this.#drawRegionToLogical(ctx, state, manifest, 'base');
        this.#drawFace(ctx, state, emotion, eyeClosed, mouthKey);
        ctx.restore();
    }

    #renderRigMode(ctx, cw, ch, state, sec) {
        const manifest = state.manifest;
        const lw = manifest.canvas?.width || 1024;
        const lh = manifest.canvas?.height || 1280;
        if (this.offscreenCanvas.width !== lw || this.offscreenCanvas.height !== lh) {
            this.offscreenCanvas.width = lw;
            this.offscreenCanvas.height = lh;
        }

        const { emoId, actId, eyeClosed, mouthKey } = this.#resolvePoseFrame(state, sec);
        const octx = this.offscreenCtx;
        octx.clearRect(0, 0, lw, lh);

        const actionDef = manifest.actions?.[actId] || { baseRegion: 'base' };
        const emoDef = manifest.emotions?.[emoId] || {};

        const seq = actionDef.kind === 'sequence' ? actionDef.sequence : null;
        const seqFrames = Array.isArray(seq?.frames) ? seq.frames : [];
        const seqSheetId = seq?.sheetId || actId;
        const seqImg = seq ? this.#resolveSheetImage(state, seqSheetId) : null;

        if (seq && seqFrames.length > 0 && seqImg && seqImg !== state.sheetImage) {
            const idx = this.#resolveSequenceFrameIndex(seq, sec);
            if (state.onionSkin && seqFrames.length > 1) {
                const prevIdx = (idx - 1 + seqFrames.length) % seqFrames.length;
                this.#drawSequenceFrame(octx, seqImg, seqFrames[prevIdx], state.onionOpacity);
            }
            this.#drawSequenceFrame(octx, seqImg, seqFrames[idx], 1.0);
        } else {
            // オニオンスキン (Step 4 比較用に待機ポーズを半透明背面描画)
            if (state.onionSkin && actId !== 'idle' && manifest.actions?.idle?.baseRegion) {
                this.#drawRegionToLogical(octx, state, manifest, manifest.actions.idle.baseRegion, state.onionOpacity);
            }

            this.#drawRegionToLogical(octx, state, manifest, actionDef.baseRegion || 'base', 1.0);
            const face = normalizeFaceRect(manifest.faceRect);
            const { x = 0, y = 0, scale: faceScale = 1, rotation: faceRotation = 0 } = actionDef.faceTransform || {};
            const offsetX = Number.isFinite(x) ? x : 0;
            const offsetY = Number.isFinite(y) ? y : 0;
            const factor = face && Number.isFinite(faceScale) && faceScale > 0 ? faceScale : 1;
            const rotationDeg = face && Number.isFinite(faceRotation) ? faceRotation : 0;
            const centerX = face ? face.x + face.width / 2 : 0;
            const centerY = face ? face.y + face.height / 2 : 0;
            if (offsetX || offsetY || factor !== 1 || rotationDeg !== 0) {
                const rad = (rotationDeg * Math.PI) / 180;
                const cos = rotationDeg === 0 ? 1 : Math.cos(rad);
                const sin = rotationDeg === 0 ? 0 : Math.sin(rad);
                const a = factor * cos;
                const b = factor * sin;
                const c = rotationDeg === 0 ? 0 : -factor * sin;
                const d = factor * cos;
                const e = offsetX + centerX - (a * centerX + c * centerY);
                const f = offsetY + centerY - (b * centerX + d * centerY);
                octx.save();
                octx.transform(a, b, c, d, e, f);
                this.#drawFace(octx, state, emoDef, eyeClosed, mouthKey);
                octx.restore();
            } else {
                this.#drawFace(octx, state, emoDef, eyeClosed, mouthKey);
            }
        }

        // 表示倍率とフォーカスの計算（220% は faceRect 中心にフォーカス）
        const baseScale = Math.min((cw * 0.9) / lw, (ch * 0.92) / lh);
        const scale = baseScale * state.zoomPreset;
        const { x: focusX, y: focusY } = this.#zoomFocus(manifest, state.zoomPreset, lw, lh);
        const ox = cw / 2 - focusX * scale + this.panX * cw;
        const oy = ch / 2 - focusY * scale + this.panY * ch;
        this.lastViewMetrics = { mode: 'rig', ox, oy, scale, lw, lh };

        // 2D メッシュ帯状スライス描画（呼吸＋揺れ＋ホップ）
        const motion = actionDef.motion || {};
        const freq = Number(motion.freq ?? (actId === 'idle' ? 0.9 : 1.35));
        const swayAmp = state.enableBreath ? Number(motion.swayAmp ?? (actId === 'idle' ? 0.65 : 1.15)) : 0;
        const hopAmp = state.enableBreath ? Number(motion.hopAmp ?? 0) : 0;
        const breathAmp = state.enableBreath ? Number(motion.breathAmp ?? 1.0) : 0;
        const strips = 24;
        const stripH = lh / strips;

        for (let i = 0; i < strips; i++) {
            const sy = i * stripH;
            const t = i / (strips - 1);
            const flex = Math.max(0, 1.0 - t);
            const dx = Math.sin(sec * Math.PI * freq) * swayAmp * (flex ** 1.35);
            const dy =
                (-Math.abs(Math.sin(sec * Math.PI * freq * 1.1)) * hopAmp
                    - Math.sin(sec * 2.1) * 1.4 * breathAmp)
                * flex;
            ctx.drawImage(
                this.offscreenCanvas,
                0,
                sy,
                lw,
                stripH + 1,
                ox + dx * scale,
                oy + (sy + dy) * scale,
                lw * scale,
                (stripH + 1) * scale,
            );
        }

        if (state.showGuides) {
            this.#drawGuides(ctx, ox, oy, scale, state, emoDef);
        }
    }

    #renderLayersMode(ctx, cw, ch, state) {
        const manifest = state.layersManifest;
        const width = Number(manifest.canvas?.width) || 1024;
        const height = Number(manifest.canvas?.height) || 1280;
        const scale = Math.min((cw * 0.9) / width, (ch * 0.92) / height) * state.zoomPreset;
        const ox = cw / 2 - width * scale / 2 + this.panX * cw;
        const oy = ch / 2 - height * scale / 2 + this.panY * ch;
        this.lastViewMetrics = { mode: 'rig', ox, oy, scale, lw: width, lh: height };
        const groups = new Map((manifest.groups || []).map((group) => [group.id, group]));
        const visibleLayers = (manifest.layers || []).filter((layer) => {
            if (state.soloLayerId) return layer.id === state.soloLayerId;
            if (state.soloLayerGroupId) return layer.groupId === state.soloLayerGroupId;
            const group = groups.get(layer.groupId);
            return layer.visible !== false && group?.visible !== false;
        }).sort((a, b) => Number(a.index) - Number(b.index));
        for (const layer of visibleLayers) {
            const image = state.layerImages.get(layer.id);
            if (!image) continue;
            const group = groups.get(layer.groupId);
            const fitScale = Math.min(width / Math.max(1, image.naturalWidth), height / Math.max(1, image.naturalHeight));
            const drawWidth = image.naturalWidth * fitScale;
            const drawHeight = image.naturalHeight * fitScale;
            const drawX = ox + (width - drawWidth) * scale / 2;
            const drawY = oy + (height - drawHeight) * scale / 2;
            ctx.save();
            ctx.globalAlpha = Math.max(0, Math.min(1, Number(layer.opacity ?? 1) * Number(group?.opacity ?? 1)));
            ctx.drawImage(image, drawX, drawY, drawWidth * scale, drawHeight * scale);
            ctx.restore();
        }
        const selected = manifest.layers?.find((layer) => layer.id === state.selectedLayerId);
        const box = selected?.bbox;
        if (box) {
            ctx.save();
            ctx.lineWidth = 2;
            ctx.strokeStyle = '#2563eb';
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(ox + box.x * scale, oy + box.y * scale, box.w * scale, box.h * scale);
            ctx.restore();
        }
    }

    #renderLayers3dMode(state) {
        const container = this.layers3dContainer;
        const manifest = state.layersManifest;
        if (!container || state.layerPreviewMode !== '3d' || !manifest) return;
        const width = Number(manifest.canvas?.width) || 1024;
        const height = Number(manifest.canvas?.height) || 1280;
        const layers = [...(manifest.layers || [])].sort((a, b) => Number(a.index) - Number(b.index));
        const signature = `${width}x${height}|${layers.map((layer) => `${layer.id}:${layer.url}`).join('|')}`;
        if (signature !== this.layers3dSignature) {
            const scene = document.createElement('div');
            scene.className = 'layers-3d-scene';
            const stack = document.createElement('div');
            stack.className = 'layers-3d-stack';
            stack.style.setProperty('--layer-aspect', `${width} / ${height}`);
            this.layers3dPlanes.clear();
            for (const layer of layers) {
                const plane = document.createElement('div');
                plane.className = 'layers-3d-plane';
                plane.dataset.layerId = layer.id;
                const image = document.createElement('img');
                image.src = layer.url;
                image.alt = '';
                image.draggable = false;
                plane.append(image);
                stack.append(plane);
                this.layers3dPlanes.set(layer.id, plane);
            }
            const selection = document.createElement('div');
            selection.className = 'layers-3d-selection';
            selection.hidden = true;
            stack.append(selection);
            scene.append(stack);
            container.replaceChildren(scene);
            this.layers3dStack = stack;
            this.layers3dSelection = selection;
            this.layers3dSignature = signature;
        }

        const groups = new Map((manifest.groups || []).map((group) => [group.id, group]));
        const settings = state.layer3D;
        this.layers3dStack.style.setProperty('--layer-rotate-x', `${settings.rotateX}deg`);
        this.layers3dStack.style.setProperty('--layer-rotate-y', `${settings.rotateY}deg`);
        this.layers3dStack.style.setProperty('--layer-zoom', String(settings.zoom));
        this.layers3dStack.style.setProperty('--layer-aspect', `${width} / ${height}`);
        for (const layer of layers) {
            const plane = this.layers3dPlanes.get(layer.id);
            const group = groups.get(layer.groupId);
            const solo = state.soloLayerId || state.soloLayerGroupId;
            const visible = solo
                ? (state.soloLayerId ? layer.id === solo : layer.groupId === solo)
                : layer.visible !== false && group?.visible !== false;
            plane.style.visibility = visible ? 'visible' : 'hidden';
            plane.style.opacity = String(Math.max(0, Math.min(1, Number(layer.opacity ?? 1) * Number(group?.opacity ?? 1))));
            plane.style.transform = `translateZ(${Number(layer.index) * Number(settings.spacing)}px)`;
        }
        const selected = layers.find((layer) => layer.id === state.selectedLayerId);
        const box = selected?.bbox;
        const selection = this.layers3dSelection;
        if (box && selected) {
            const depth = Number(selected.index) * Number(settings.spacing) + 1;
            selection.hidden = false;
            selection.style.left = `${(box.x / width) * 100}%`;
            selection.style.top = `${(box.y / height) * 100}%`;
            selection.style.width = `${(box.w / width) * 100}%`;
            selection.style.height = `${(box.h / height) * 100}%`;
            selection.style.transform = `translateZ(${depth}px)`;
        } else {
            selection.hidden = true;
        }
    }

    #bindLayers3dEvents() {
        const container = this.layers3dContainer;
        if (!container) return;
        container.addEventListener('pointerdown', (event) => {
            if (event.button !== 0) return;
            this.layers3dDrag = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
            container.setPointerCapture(event.pointerId);
        });
        container.addEventListener('pointermove', (event) => {
            if (!this.layers3dDrag || this.layers3dDrag.pointerId !== event.pointerId) return;
            const dx = event.clientX - this.layers3dDrag.x;
            const dy = event.clientY - this.layers3dDrag.y;
            this.layers3dDrag.x = event.clientX;
            this.layers3dDrag.y = event.clientY;
            const settings = this.stateManager.state.layer3D;
            settings.rotateY += dx * 0.45;
            settings.rotateX = Math.max(-80, Math.min(80, settings.rotateX - dy * 0.45));
            this.stateManager.notify('layers3d');
        });
        const endDrag = (event) => {
            if (this.layers3dDrag?.pointerId === event.pointerId) this.layers3dDrag = null;
        };
        container.addEventListener('pointerup', endDrag);
        container.addEventListener('pointercancel', endDrag);
        container.addEventListener('lostpointercapture', () => { this.layers3dDrag = null; });
        container.addEventListener('wheel', (event) => {
            event.preventDefault();
            const settings = this.stateManager.state.layer3D;
            settings.zoom = Math.max(0.5, Math.min(2.5, settings.zoom * Math.exp(-event.deltaY * 0.001)));
            this.stateManager.notify('layers3d');
        }, { passive: false });
    }

    #drawGuides(ctx, ox, oy, scale, state, emoDef) {
        const manifest = state.manifest;
        ctx.save();

        // Step 1 / Step 5: faceRect と groundAnchor
        if (state.step === 1 || state.step === 5) {
            const f = normalizeFaceRect(manifest.faceRect);
            if (f) {
                ctx.setLineDash([6, 4]);
                ctx.lineWidth = 2;
                ctx.strokeStyle = '#2563eb';
                ctx.strokeRect(ox + f.x * scale, oy + f.y * scale, f.width * scale, f.height * scale);
                ctx.setLineDash([]);
                ctx.fillStyle = '#2563eb';
                ctx.fillRect(ox + (f.x + f.width) * scale - 6, oy + (f.y + f.height) * scale - 6, 12, 12);
            }
            if (manifest.groundAnchor) {
                const g = manifest.groundAnchor;
                const gx = ox + g.x * scale;
                const gy = oy + g.y * scale;
                ctx.strokeStyle = '#16a34a';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                ctx.moveTo(gx - 12, gy);
                ctx.lineTo(gx + 12, gy);
                ctx.moveTo(gx, gy - 12);
                ctx.lineTo(gx, gy + 12);
                ctx.stroke();
            }
        }

        if (state.step === 4 && manifest.groundAnchor) {
            const g = manifest.groundAnchor;
            const lw = manifest.canvas?.width || 1024;
            const gy = oy + g.y * scale;
            ctx.strokeStyle = '#16a34a';
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 4]);
            ctx.beginPath();
            ctx.moveTo(ox, gy);
            ctx.lineTo(ox + lw * scale, gy);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = '#16a34a';
            ctx.font = '12px sans-serif';
            ctx.textAlign = 'left';
            ctx.textBaseline = 'bottom';
            ctx.fillText(`床 Y=${g.y}`, ox + 6, gy - 4);
        }

        // Step 3: 選択中のパーツ枠
        if (state.step === 3) {
            const regName = emoDef?.[state.selectedPartKind];
            const box = regName ? manifest.regions?.[regName]?.canvasPos : null;
            if (box) {
                ctx.lineWidth = 2;
                ctx.strokeStyle = '#dc2626';
                ctx.strokeRect(ox + box.x * scale, oy + box.y * scale, box.w * scale, box.h * scale);
            }
        }

        ctx.restore();
    }

    #clientToCanvas(event) {
        const rect = this.canvas.getBoundingClientRect();
        return {
            cx: ((event.clientX - rect.left) * this.canvas.width) / Math.max(1, rect.width),
            cy: ((event.clientY - rect.top) * this.canvas.height) / Math.max(1, rect.height),
        };
    }

    #zoomFocus(manifest, zoom, width, height) {
        const face = normalizeFaceRect(manifest.faceRect);
        if (zoom >= 1.8 && face) {
            return { x: face.x + face.width / 2, y: face.y + face.height / 2 };
        }
        return { x: width / 2, y: height / 2 };
    }

    #zoomWithWheel(event) {
        const view = this.lastViewMetrics;
        const { state } = this.stateManager;
        if (!event.ctrlKey || view?.mode !== 'rig' || !state.manifest || this.dragSession) return;
        event.preventDefault();
        const previous = state.zoomPreset;
        // 行単位やページ単位のホイール入力もピクセル相当にそろえる。
        const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 300 : 1;
        const delta = Math.max(-120, Math.min(120, event.deltaY * unit));
        const zoom = Math.max(0.35, Math.min(4, previous * Math.exp(-delta * 0.002)));
        if (zoom === previous) return;

        const { cx, cy } = this.#clientToCanvas(event);
        const { width, height } = this.canvas;
        const scale = view.scale * zoom / previous;
        const focus = this.#zoomFocus(state.manifest, zoom, view.lw, view.lh);
        const ox = cx - (cx - view.ox) * scale / view.scale;
        const oy = cy - (cy - view.oy) * scale / view.scale;
        this.panX = (ox - width / 2 + focus.x * scale) / width;
        this.panY = (oy - height / 2 + focus.y * scale) / height;
        this.lastViewMetrics = { ...view, ox, oy, scale };
        state.zoomPreset = zoom;
        this.stateManager.notify('zoom');
    }

    #bindPointerEvents() {
        this.canvas.addEventListener('wheel', (event) => this.#zoomWithWheel(event), { passive: false });
        this.canvas.addEventListener('pointerdown', (event) => {
            if (event.button !== 0 || !this.lastViewMetrics || this.stateManager.state.busy) return;
            const { cx, cy } = this.#clientToCanvas(event);
            const m = this.lastViewMetrics;
            const { state } = this.stateManager;

            if (m.mode === 'crop' && state.sourceImage) {
                const ix = Math.max(0, Math.min(m.iw, Math.round((cx - m.ox) / m.scale)));
                const iy = Math.max(0, Math.min(m.ih, Math.round((cy - m.oy) / m.scale)));
                this.dragSession = { type: 'crop', pointerId: event.pointerId, startX: ix, startY: iy };
                this.canvas.setPointerCapture(event.pointerId);
                return;
            }

            if (m.mode === 'rig' && state.manifest) {
                const lx = (cx - m.ox) / m.scale;
                const ly = (cy - m.oy) / m.scale;

                if (state.step === 1 && state.showGuides) {
                    const g = state.manifest.groundAnchor;
                    if (g && Math.hypot(lx - g.x, ly - g.y) <= 24 / m.scale) {
                        this.dragSession = { type: 'ground', pointerId: event.pointerId };
                        this.canvas.setPointerCapture(event.pointerId);
                        return;
                    }
                    const f = normalizeFaceRect(state.manifest.faceRect);
                    if (f) {
                        const nearCorner = Math.hypot(lx - (f.x + f.width), ly - (f.y + f.height)) <= 22 / m.scale;
                        if (nearCorner) {
                            this.dragSession = { type: 'face-resize', pointerId: event.pointerId, orig: { ...f } };
                            this.canvas.setPointerCapture(event.pointerId);
                            return;
                        }
                        if (lx >= f.x && lx <= f.x + f.width && ly >= f.y && ly <= f.y + f.height) {
                            this.dragSession = {
                                type: 'face-move',
                                pointerId: event.pointerId,
                                startLx: lx,
                                startLy: ly,
                                orig: { ...f },
                            };
                            this.canvas.setPointerCapture(event.pointerId);
                            return;
                        }
                    }
                }

                if (state.step === 3) {
                    const regName = state.manifest.emotions?.[state.selectedEmotion]?.[state.selectedPartKind];
                    const box = regName ? state.manifest.regions?.[regName]?.canvasPos : null;
                    if (box && lx >= box.x - 16 && lx <= box.x + box.w + 16 && ly >= box.y - 16 && ly <= box.y + box.h + 16) {
                        this.dragSession = {
                            type: 'part-move',
                            pointerId: event.pointerId,
                            regionName: regName,
                            startLx: lx,
                            startLy: ly,
                            origX: box.x,
                            origY: box.y,
                        };
                        this.canvas.setPointerCapture(event.pointerId);
                        return;
                    }
                }
                // 編集対象に当たらないドラッグは表示範囲だけを移動する。
                this.dragSession = {
                    type: 'pan',
                    pointerId: event.pointerId,
                    startX: cx / this.canvas.width,
                    startY: cy / this.canvas.height,
                    origX: this.panX,
                    origY: this.panY,
                };
                this.canvas.setPointerCapture(event.pointerId);
            }
        });

        this.canvas.addEventListener('pointermove', (event) => {
            if (!this.dragSession || this.dragSession.pointerId !== event.pointerId || !this.lastViewMetrics || this.stateManager.state.busy) return;
            const { cx, cy } = this.#clientToCanvas(event);
            const m = this.lastViewMetrics;
            const { state } = this.stateManager;

            if (this.dragSession.type === 'crop' && m.mode === 'crop') {
                const ix = Math.max(0, Math.min(m.iw, Math.round((cx - m.ox) / m.scale)));
                const iy = Math.max(0, Math.min(m.ih, Math.round((cy - m.oy) / m.scale)));
                const w = Math.abs(ix - this.dragSession.startX);
                const h = Math.abs(iy - this.dragSession.startY);
                if (w > 1 && h > 1) {
                    state.crop = {
                        x: Math.min(ix, this.dragSession.startX),
                        y: Math.min(iy, this.dragSession.startY),
                        width: w,
                        height: h,
                    };
                    state.operationId = undefined;
                    this.stateManager.notify('crop');
                }
                return;
            }

            if (m.mode !== 'rig' || !state.manifest) return;
            const lx = (cx - m.ox) / m.scale;
            const ly = (cy - m.oy) / m.scale;

            if (this.dragSession.type === 'pan') {
                const drag = this.dragSession;
                this.panX = drag.origX + cx / this.canvas.width - drag.startX;
                this.panY = drag.origY + cy / this.canvas.height - drag.startY;
                return;
            }
            if (this.dragSession.type === 'ground') {
                state.manifest.groundAnchor = {
                    x: Math.max(0, Math.min(m.lw, Math.round(lx))),
                    y: Math.max(0, Math.min(m.lh, Math.round(ly))),
                };
                this.onDirtyChange(true);
            } else if (this.dragSession.type === 'face-resize') {
                const f = this.dragSession.orig;
                state.manifest.faceRect = {
                    x: f.x,
                    y: f.y,
                    width: Math.max(40, Math.min(m.lw - f.x, Math.round(lx - f.x))),
                    height: Math.max(40, Math.min(m.lh - f.y, Math.round(ly - f.y))),
                };
                this.onDirtyChange(true);
            } else if (this.dragSession.type === 'face-move') {
                const f = this.dragSession.orig;
                state.manifest.faceRect = {
                    x: Math.max(0, Math.min(m.lw - f.width, Math.round(f.x + (lx - this.dragSession.startLx)))),
                    y: Math.max(0, Math.min(m.lh - f.height, Math.round(f.y + (ly - this.dragSession.startLy)))),
                    width: f.width,
                    height: f.height,
                };
                this.onDirtyChange(true);
            } else if (this.dragSession.type === 'part-move') {
                const box = state.manifest.regions?.[this.dragSession.regionName]?.canvasPos;
                if (box) {
                    box.x = Math.max(0, Math.min(m.lw - box.w, Math.round(this.dragSession.origX + (lx - this.dragSession.startLx))));
                    box.y = Math.max(0, Math.min(m.lh - box.h, Math.round(this.dragSession.origY + (ly - this.dragSession.startLy))));
                    this.onDirtyChange(true);
                }
            }
        });

        const endDrag = (event) => {
            if (this.dragSession?.pointerId === event.pointerId) {
                this.dragSession = null;
                this.stateManager.notify('drag-end');
            }
        };
        this.canvas.addEventListener('pointerup', endDrag);
        this.canvas.addEventListener('pointercancel', endDrag);
        this.canvas.addEventListener('lostpointercapture', () => { this.dragSession = null; });
    }
}

/** パーツサムネイルキャンバスへリージョン画像を描画する。 */
export function drawRegionThumbnail(canvas, sheetImg, manifest, regionName) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!sheetImg || !manifest || !regionName) return;
    const reg = manifest.regions?.[regionName];
    const a = reg?.sheet;
    if (!a) return;
    const scale = Math.min((canvas.width - 8) / Math.max(1, a.w), (canvas.height - 8) / Math.max(1, a.h));
    const dw = a.w * scale;
    const dh = a.h * scale;
    ctx.drawImage(
        sheetImg,
        a.x,
        a.y,
        a.w,
        a.h,
        (canvas.width - dw) / 2,
        (canvas.height - dh) / 2,
        dw,
        dh,
    );
}
