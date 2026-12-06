import { ACTION_PRESET_GROUPS, createActionSlot } from './action-presets.js';
import { EMOTION_PRESETS } from './emotion-presets.js';
import { DEFAULT_EMOTION_SLOTS, getLipSyncFrames, normalizeFaceRect } from './state.js';
import { drawRegionThumbnail } from './stage-renderer.js';

const BASIC_EMOTION_IDS = new Set(['joy', 'anger', 'sadness', 'surprise', 'embarrassment']);

function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === 'className') node.className = v;
        else if (k === 'hidden') node.hidden = Boolean(v);
        else if (k === 'disabled') node.disabled = Boolean(v);
        else if (k === 'checked') node.checked = Boolean(v);
        else if (k === 'value') node.value = v;
        else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
        else if (v !== undefined && v !== null) node.setAttribute(k, String(v));
    }
    for (const ch of children) {
        if (ch === null || ch === undefined) continue;
        node.append(typeof ch === 'string' ? document.createTextNode(ch) : ch);
    }
    return node;
}

function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

/** 左ペイン・右ペイン・ステップタブを現在状態に応じて構築し、イベントをハンドラへ委譲する。 */
export function renderStudioPanels(stateManager, actions, stageRenderer, sheetDialog) {
    const leftPane = document.getElementById('left-pane');
    const rightPane = document.getElementById('right-pane');
    const stepTabs = Array.from(document.querySelectorAll('.step-tab'));
    const { state } = stateManager;

    // タブ選択表示更新
    for (const tab of stepTabs) {
        const isSel = Number(tab.dataset.step) === state.step;
        tab.setAttribute('aria-selected', isSel ? 'true' : 'false');
        tab.tabIndex = isSel ? 0 : -1;
    }

    leftPane.replaceChildren();
    rightPane.replaceChildren();

    if (state.step === 1) renderStep1(leftPane, rightPane, stateManager, actions, stageRenderer);
    else if (state.step === 2) renderStep2(leftPane, rightPane, stateManager, actions);
    else if (state.step === 3) renderStep3(leftPane, rightPane, stateManager, actions);
    else renderStep4(leftPane, rightPane, stateManager, actions, sheetDialog);
}

function renderStep1(leftPane, rightPane, stateManager, actions, stageRenderer) {
    const { state } = stateManager;
    const m = state.manifest;

    // 左ペイン: ベース資産概要と初期化操作
    const statusBox = el('div', { className: 'pane-section' },
        el('h2', { className: 'pane-heading' }, 'ベース立ち絵・リグ'),
        el('p', { className: 'sub-note' },
            state.rigLoaded
                ? `読込中 (${state.rigSource === 'local' ? 'ローカルバンドル' : 'サーバー'}): リージョン ${Object.keys(m?.regions || {}).length} 件`
                : '立ち絵 PNG を保存するか、ローカルの slot_rig バンドルを読み込んで開始します。',
        ),
        state.rigLoaded
            ? el('button', {
                type: 'button',
                className: state.stageMode === 'rig' ? 'btn-primary' : 'btn-quiet',
                onClick: () => {
                    state.stageMode = state.stageMode === 'rig' ? (state.sourceImage ? 'crop' : 'rig') : 'rig';
                    stateManager.notify('stage-mode');
                },
            }, state.stageMode === 'rig' && state.sourceImage ? '切り抜き表示へ戻す' : 'リグプレビューを表示')
            : null,
        el('button', {
            type: 'button',
            className: 'btn-quiet',
            disabled: state.busy || !state.selectedMascotId,
            onClick: () => actions.initRigFromMascot(),
        }, '立ち絵から最小リグを初期化'),
        el('button', {
            type: 'button',
            className: 'btn-quiet',
            onClick: () => document.getElementById('bundle-input')?.click(),
        }, 'ローカルバンドルを読込'),
    );
    leftPane.append(statusBox);

    if (m) {
        const normalizedFace = normalizeFaceRect(m.faceRect);
        const list = el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'ベースアンカー'),
            el('p', { className: 'sub-note' }, `canvas: ${m.canvas?.width || 1024}×${m.canvas?.height || 1280}`),
            el('p', { className: 'sub-note' }, `characterStyle: ${m.characterStyle || '未判定'}`),
            el('p', { className: 'sub-note' }, normalizedFace ? `faceRect: (${normalizedFace.x}, ${normalizedFace.y}, ${normalizedFace.width}×${normalizedFace.height})` : 'faceRect: 未設定'),
            el('p', { className: 'sub-note' }, m.groundAnchor ? `groundAnchor: (${m.groundAnchor.x}, ${m.groundAnchor.y})` : 'groundAnchor: 未設定'),
        );
        leftPane.append(list);
    }

    // 右ペイン: 既存 MVP の立ち絵保存＋切り抜き範囲＋faceRect/groundAnchor 微調整
    const fileInput = el('input', {
        id: 'image-file',
        type: 'file',
        accept: 'image/png,image/webp,image/jpeg',
        onChange: (e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) actions.openStandingFile(file);
        },
    });
    const outfitSection = el('div', { className: 'pane-section' },
        el('h2', { className: 'pane-heading' }, '立ち絵の取り込み・保存'),
        !state.selectedMascotId
            ? el('label', { className: 'field-label' }, 'マスコット名',
                el('input', {
                    id: 'mascot-name',
                    type: 'text',
                    maxlength: '100',
                    placeholder: '名前を入力',
                    value: state.mascotName,
                    onInput: (e) => {
                        state.mascotName = e.target.value;
                        state.operationId = undefined;
                        stateManager.notify('name-input');
                    },
                }))
            : null,
        el('label', { className: 'file-btn btn-block' }, fileInput, '立ち絵画像を開く'),
        state.crop
            ? el('div', { className: 'field-grid' },
                ...['x', 'y', 'width', 'height'].map((axis, idx) =>
                    el('label', { className: 'field-label' }, ['左 (X)', '上 (Y)', '幅', '高さ'][idx],
                        el('input', {
                            id: `crop-${axis}`,
                            type: 'number',
                            step: '1',
                            min: axis === 'x' || axis === 'y' ? '0' : '1',
                            value: state.crop[axis],
                            onChange: (e) => actions.updateCropField(axis, e.target.valueAsNumber),
                        })),
                ),
            )
            : null,
        el('div', { className: 'row-inline' },
            el('button', {
                id: 'reset-crop',
                type: 'button',
                className: 'btn-quiet',
                hidden: !state.crop,
                onClick: () => actions.resetCrop(),
            }, '全体に戻す'),
            el('button', {
                id: 'download',
                type: 'button',
                className: 'btn-quiet',
                hidden: !state.sourceImage,
                onClick: async () => {
                    const blob = await stageRenderer.exportCroppedPngBlob();
                    downloadBlob(blob, 'tonarice-outfit.png');
                },
            }, '切り抜き PNG 保存'),
        ),
        el('button', {
            id: 'save',
            type: 'button',
            className: 'btn-primary btn-block',
            disabled: state.busy || !state.mascotsLoaded || !state.sourceImage || (!state.selectedMascotId && !state.mascotName.trim()),
            onClick: () => actions.saveStandingOutfit(),
        }, '立ち絵として保存'),
    );
    rightPane.append(outfitSection);

    const styleSelect = el('select', {
        id: 'ai-style-select',
        onChange: (e) => { state.characterStyle = e.target.value; },
    },
        el('option', { value: 'auto' }, '自動判定 (人間 / 非人間CRT)'),
        el('option', { value: 'humanoid' }, '人間・アニメキャラ'),
        el('option', { value: 'nonhuman_crt' }, '非人間・CRTモニター型'),
    );
    styleSelect.value = state.characterStyle || 'auto';

    const baseProviderSelect = el('select', {
        id: 'ai-base-provider-select',
        onChange: (e) => { state.aiProvider = e.target.value; },
    },
        el('option', { value: 'local' }, 'ローカル補完（高速・CRT LED抽出対応）'),
        el('option', { value: 'gemini' }, 'Gemini 画像編集'),
    );
    baseProviderSelect.value = state.aiProvider === 'gemini' ? 'gemini' : 'local';

    rightPane.append(
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'AI のっぺらぼうベース生成'),
            el('p', { className: 'sub-note' }, 'Step 1 ではのっぺらぼう素体と顔範囲を作成します。口開き・閉じ目の AI 生成は「2. 表情スロット」で行います。'),
            el('label', { className: 'field-label' }, 'キャラクター種別', styleSelect),
            el('label', { className: 'field-label' }, 'ベース生成エンジン', baseProviderSelect),
            el('button', {
                id: 'ai-generate-base-btn',
                type: 'button',
                className: 'btn-quiet btn-block',
                disabled: state.busy || !state.selectedMascotId,
                onClick: () => actions.startAiJob({
                    kind: 'generate-base',
                    style: state.characterStyle,
                    provider: baseProviderSelect.value,
                }),
            }, 'のっぺらぼうベースを自動生成'),
        ),
    );

    if (m) {
        const f = normalizeFaceRect(m.faceRect) || { x: 300, y: 120, width: 320, height: 280 };
        const g = m.groundAnchor || { x: 512, y: 1220 };
        const setAnchor = (patch) => {
            Object.assign(m, patch);
            state.dirty = true;
            stateManager.notify('anchor-edit');
        };
        const guideSection = el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, '顔矩形 & 接地アンカー'),
            el('p', { className: 'sub-note' }, 'ガイド ON 時はステージ上の青枠・緑十字をドラッグでも調整できます。'),
            el('div', { className: 'field-grid' },
                ...['x', 'y', 'width', 'height'].map((k) =>
                    el('label', { className: 'field-label' }, `face.${k}`,
                        el('input', {
                            type: 'number',
                            value: f[k],
                            onChange: (e) => {
                                const next = { ...f, [k]: Math.round(e.target.valueAsNumber || 0) };
                                setAnchor({ faceRect: next });
                            },
                        })),
                ),
                el('label', { className: 'field-label' }, 'ground.x',
                    el('input', {
                        type: 'number',
                        value: g.x,
                        onChange: (e) => setAnchor({ groundAnchor: { ...g, x: Math.round(e.target.valueAsNumber || 0) } }),
                    })),
                el('label', { className: 'field-label' }, 'ground.y',
                    el('input', {
                        type: 'number',
                        value: g.y,
                        onChange: (e) => setAnchor({ groundAnchor: { ...g, y: Math.round(e.target.valueAsNumber || 0) } }),
                    })),
            ),
        );
        rightPane.append(guideSection);
    }
}

function renderStep2(leftPane, rightPane, stateManager, actions) {
    const { state } = stateManager;
    const m = state.manifest;
    if (!m) {
        leftPane.append(el('p', { className: 'sub-note' }, '先に Step 1 でスロットリグを初期化またはバンドル読込してください。'));
        return;
    }

    const emotions = (m.emotions ??= {});
    const emoKeys = Object.keys(emotions);
    const checkedIds = emoKeys.filter((id) => state.checkedEmotionIds.has(id));
    const allChecked = emoKeys.length > 0 && checkedIds.length === emoKeys.length;
    const refreshChecks = (focusId) => {
        stateManager.notify('check-emotions');
        document.getElementById(focusId)?.focus({ preventScroll: true });
    };
    if (!emotions[state.selectedEmotion] && emoKeys.length > 0) {
        state.selectedEmotion = emoKeys[0];
    }

    const hasEmotion = (id) => Object.hasOwn(emotions, id);
    const addEmotions = (presets) => {
        const missing = presets.filter(({ id }) => !hasEmotion(id));
        if (missing.length === 0) {
            if (presets.length === 1) {
                state.selectedEmotion = presets[0].id;
                stateManager.notify('select-emotion');
            }
            return;
        }

        const eyeClose = emotions.normal?.eye_close || emotions.neutral?.eye_close || 'common/eyeClose';
        for (const { id, label } of missing) {
            Object.defineProperty(emotions, id, {
                value: {
                    label,
                    eye_open: null,
                    eye_close: eyeClose,
                    mouth_close: null,
                    mouth_open2: null,
                    mouth_open: null,
                },
                configurable: true,
                enumerable: true,
                writable: true,
            });
        }
        state.selectedEmotion = missing[0].id;
        state.dirty = true;
        stateManager.notify('add-emotion');
        actions.announce(`感情スロットを ${missing.length} 件追加しました。`);
    };

    const presetSelect = el('select', { id: 'emotion-preset-select' });
    const groups = new Map();
    for (const { id, label, category } of EMOTION_PRESETS) {
        if (!groups.has(category)) {
            const group = el('optgroup', { label: category });
            groups.set(category, group);
            presetSelect.append(group);
        }
        const registered = hasEmotion(id) ? '（登録済み）' : '';
        groups.get(category).append(el('option', { value: id }, `${label} (${id})${registered}`));
    }
    presetSelect.value = EMOTION_PRESETS.find(({ id }) => !hasEmotion(id))?.id ?? EMOTION_PRESETS[0].id;

    const newEmoId = el('input', { type: 'text', placeholder: '例: shy (半角英数)', maxlength: '32' });
    const newEmoLabel = el('input', { type: 'text', placeholder: '例: 照れ', maxlength: '40' });

    leftPane.append(
        el('div', { className: 'pane-section' },
            el('div', { className: 'checkable-slot-heading' },
                el('h2', { className: 'pane-heading' }, '感情スロット一覧'),
                el('button', {
                    id: 'emotion-select-all',
                    type: 'button',
                    className: 'btn-quiet',
                    disabled: emoKeys.length === 0,
                    onClick: () => {
                        state.checkedEmotionIds = new Set(allChecked ? [] : emoKeys);
                        refreshChecks('emotion-select-all');
                    },
                }, allChecked ? '全解除' : '全選択'),
            ),
            el('div', { className: 'slot-list' },
                ...emoKeys.map((eid, index) => {
                    const emo = emotions[eid];
                    const slotLabel = `${emo?.label || eid} (${eid})`;
                    const readyCount = DEFAULT_EMOTION_SLOTS.filter((s) => emo?.[s.key]).length;
                    const checkId = `emotion-check-${index}`;
                    return el('div', { className: 'checkable-slot-row' },
                        el('input', {
                            id: checkId,
                            type: 'checkbox',
                            'aria-label': `${slotLabel} を一括処理の対象にする`,
                            checked: state.checkedEmotionIds.has(eid),
                            onChange: (event) => {
                                if (event.target.checked) state.checkedEmotionIds.add(eid);
                                else state.checkedEmotionIds.delete(eid);
                                refreshChecks(checkId);
                            },
                        }),
                        el('button', {
                            type: 'button',
                            className: `slot-item ${state.selectedEmotion === eid ? 'active' : ''}`,
                            onClick: () => {
                                state.selectedEmotion = eid;
                                stateManager.notify('select-emotion');
                            },
                        },
                            el('span', {}, slotLabel),
                            el('span', { className: 'slot-item-meta' }, `${readyCount}/5`),
                        ),
                    );
                }),
            ),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('label', { className: 'pane-heading', for: 'emotion-preset-select' }, 'プリセットから追加'),
            presetSelect,
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                onClick: () => addEmotions(EMOTION_PRESETS.filter(({ id }) => id === presetSelect.value)),
            }, 'プリセットを追加'),
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                disabled: [...BASIC_EMOTION_IDS].every(hasEmotion),
                onClick: () => addEmotions(EMOTION_PRESETS.filter(({ id }) => BASIC_EMOTION_IDS.has(id))),
            }, '基本 5 種を追加'),
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                disabled: EMOTION_PRESETS.every(({ id }) => hasEmotion(id)),
                onClick: () => addEmotions(EMOTION_PRESETS),
            }, '28 種すべて追加'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, '感情スロット追加'),
            newEmoId,
            newEmoLabel,
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                onClick: () => {
                    const id = newEmoId.value.trim();
                    if (!/^[a-zA-Z0-9_-]{1,40}$/.test(id)) {
                        actions.announce('感情 ID は半角英数字・ハイフン・アンダースコアで入力してください。', true);
                        return;
                    }
                    addEmotions([{ id, label: newEmoLabel.value.trim() || id }]);
                },
            }, '感情スロットを追加'),
        ),
    );

    const curEmo = emotions[state.selectedEmotion] || {};
    const partGrid = el('div', { className: 'part-grid' });
    for (const slot of DEFAULT_EMOTION_SLOTS) {
        const regionName = curEmo[slot.key];
        const thumb = el('canvas', { className: 'part-thumb', width: 120, height: 84 });
        if (regionName && state.sheetImage) {
            drawRegionThumbnail(thumb, state.sheetImage, m, regionName);
        }
        partGrid.append(
            el('button', {
                type: 'button',
                className: `part-card ${state.selectedPartKind === slot.key ? 'active' : ''}`,
                onClick: () => {
                    state.selectedPartKind = slot.key;
                    stateManager.notify('select-part');
                },
            },
                thumb,
                el('span', { className: 'part-title' }, slot.label),
                el('span', { className: 'part-region' }, regionName || '未設定'),
            ),
        );
    }

    const activeRegion = curEmo[state.selectedPartKind];
    const activeBox = activeRegion ? m.regions?.[activeRegion]?.canvasPos : null;
    const nudgeBox = (dx, dy) => {
        if (!activeBox) return;
        activeBox.x = Math.max(0, Math.min((m.canvas?.width || 1024) - activeBox.w, activeBox.x + dx));
        activeBox.y = Math.max(0, Math.min((m.canvas?.height || 1280) - activeBox.h, activeBox.y + dy));
        state.dirty = true;
        stateManager.notify('nudge-part');
    };

    const replaceInput = el('input', {
        type: 'file',
        accept: 'image/png',
        onChange: (e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) {
                const targetRegion = activeRegion || `${state.selectedEmotion}/${state.selectedPartKind.replace(/_([a-z0-9])/g, (_, c) => c.toUpperCase())}`;
                actions.uploadPartPng(f, {
                    regionName: targetRegion,
                    emotionId: state.selectedEmotion,
                    slotKind: state.selectedPartKind,
                    resynthesizeMouth: state.selectedPartKind === 'mouth_open',
                });
            }
        },
    });

    rightPane.append(
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, `${curEmo.label || state.selectedEmotion} · 5パーツ`),
            partGrid,
            el('div', { className: 'row-inline' },
                el('button', {
                    type: 'button',
                    className: `chip-btn ${state.forceEyeClose ? 'active' : ''}`,
                    onClick: () => {
                        state.forceEyeClose = !state.forceEyeClose;
                        stateManager.notify('force-eye');
                    },
                }, '閉じ目固定'),
                ...['auto', 'mouth_close', 'mouth_open2', 'mouth_open'].map((mk) =>
                    el('button', {
                        type: 'button',
                        className: `chip-btn ${state.forceMouthKey === mk ? 'active' : ''}`,
                        onClick: () => {
                            state.forceMouthKey = mk;
                            stateManager.notify('force-mouth');
                        },
                    }, { auto: '自動口パク', mouth_close: '閉口', mouth_open2: '中口', mouth_open: '大口' }[mk]),
                ),
            ),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, '選択パーツ調整・差し替え'),
            el('p', { className: 'sub-note' }, `選択リージョン: ${activeRegion || '新規割当'}`),
            activeBox
                ? el('div', { className: 'pane-section' },
                    el('div', { className: 'field-grid' },
                        el('label', { className: 'field-label' }, 'X 位置',
                            el('input', {
                                type: 'number',
                                value: activeBox.x,
                                onChange: (e) => nudgeBox(Math.round(e.target.valueAsNumber || 0) - activeBox.x, 0),
                            })),
                        el('label', { className: 'field-label' }, 'Y 位置',
                            el('input', {
                                type: 'number',
                                value: activeBox.y,
                                onChange: (e) => nudgeBox(0, Math.round(e.target.valueAsNumber || 0) - activeBox.y),
                            })),
                    ),
                    el('div', { className: 'nudge-row' },
                        el('button', { type: 'button', onClick: () => nudgeBox(-4, 0) }, '← 4'),
                        el('button', { type: 'button', onClick: () => nudgeBox(4, 0) }, '→ 4'),
                        el('button', { type: 'button', onClick: () => nudgeBox(0, -4) }, '↑ 4'),
                        el('button', { type: 'button', onClick: () => nudgeBox(0, 4) }, '↓ 4'),
                    ),
                )
                : null,
            el('label', { className: 'file-btn btn-block' }, replaceInput, 'PNG で選択パーツを差し替え'),
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                disabled: state.busy || !curEmo.mouth_open || state.rigSource !== 'server',
                onClick: () => actions.resynthesizeEmotionMouth(state.selectedEmotion),
            }, 'mouthOpen から中口・閉口を再合成'),
        ),
        (() => {
            const emoProv = el('select', {
                id: 'ai-emotion-provider-select',
                onChange: (e) => { state.aiProvider = e.target.value; },
            },
                el('option', { value: 'gemini' }, 'Gemini 画像編集'),
                el('option', { value: 'local' }, 'ローカル合成 (テスト用)'),
            );
            emoProv.value = state.aiProvider || 'gemini';
            const batchCount = checkedIds.length;
            const canGenerateSingle = Object.hasOwn(emotions, state.selectedEmotion);
            const canGenerate = !state.busy && state.rigSource === 'server' && Boolean(state.selectedMascotId);
            return el('div', { className: 'pane-section' },
                el('div', { className: 'divider' }),
                el('h2', { className: 'pane-heading' }, 'AI 表情5パーツ自動生成'),
                el('p', { className: 'sub-note' }, '「通常 (normal)」を Gemini で生成すると、口開き差分に加えてキャラ画風に合った「目（閉）」も自動生成されます。'),
                el('label', { className: 'field-label' }, '生成エンジン', emoProv),
                el('label', { className: 'field-label' }, '追加プロンプト (任意)',
                    el('textarea', {
                        id: 'emotion-prompt-input',
                        rows: '2',
                        placeholder: '例: 星形のハイライトを目に描く、八重歯を見せる等',
                        value: state.emotionPromptDraft || '',
                        onInput: (e) => { state.emotionPromptDraft = e.target.value; },
                    })),
                el('button', {
                    id: 'ai-generate-emotion-btn',
                    type: 'button',
                    className: 'btn-primary btn-block',
                    disabled: !canGenerate || (batchCount === 0 && !canGenerateSingle),
                    onClick: () => {
                        const provider = emoProv.value;
                        const prompt = state.emotionPromptDraft || '';
                        if (batchCount) {
                            actions.startEmotionsBatch({ provider, prompt, emotionIds: checkedIds });
                            return;
                        }
                        actions.startAiJob({
                            kind: 'generate-emotion',
                            emotionId: state.selectedEmotion,
                            label: curEmo.label || state.selectedEmotion,
                            prompt,
                            provider,
                        });
                    },
                }, batchCount
                    ? `選択中の感情（${batchCount}件）を自動生成`
                    : `「${curEmo.label || state.selectedEmotion}」を自動生成`),
                el('button', {
                    id: 'ai-reextract-emotions-btn',
                    type: 'button',
                    className: 'btn-quiet btn-block',
                    disabled: !canGenerate,
                    onClick: () => actions.startAiJob({
                        kind: 'reextract-emotions',
                        ...(batchCount ? { emotionIds: checkedIds } : {}),
                    }),
                }, batchCount ? `保存済み画像から再抽出（${batchCount}件）` : '保存済み画像から再抽出'),
            );
        })(),
    );
}

function renderStep3(leftPane, rightPane, stateManager, actions) {
    const { state } = stateManager;
    const m = state.manifest;
    if (!m) {
        leftPane.append(el('p', { className: 'sub-note' }, '先に Step 1 でスロットリグを読み込んでください。'));
        return;
    }

    const acts = (m.actions ??= {});
    const actKeys = Object.keys(acts);
    const checkableIds = actKeys.filter((id) => id !== 'idle');
    const checkedIds = checkableIds.filter((id) => state.checkedActionIds.has(id));
    const allChecked = checkableIds.length > 0 && checkedIds.length === checkableIds.length;
    const refreshChecks = (focusId) => {
        stateManager.notify('check-actions');
        document.getElementById(focusId)?.focus({ preventScroll: true });
    };
    if (!Object.hasOwn(acts, state.selectedAction) && actKeys.length > 0) {
        state.selectedAction = actKeys[0];
    }

    const allPresets = ACTION_PRESET_GROUPS.flatMap(({ presets }) => presets);
    const presetSelect = el('select', { id: 'action-preset-select' },
        ...ACTION_PRESET_GROUPS.map(({ label, presets }) => el('optgroup', { label },
            ...presets.map(({ id, label: presetLabel }) => {
                const registered = Object.hasOwn(acts, id) ? '（登録済み）' : '';
                return el('option', { value: id }, `${presetLabel} (${id})${registered}`);
            }),
        )),
    );
    presetSelect.value = (allPresets.find(({ id }) => !Object.hasOwn(acts, id)) || allPresets[0]).id;

    const registerAction = (id, label, motion) => {
        Object.defineProperty(acts, id, {
            value: createActionSlot(label, motion),
            configurable: true,
            enumerable: true,
            writable: true,
        });
        state.selectedAction = id;
        state.dirty = true;
        stateManager.notify('add-action');
    };

    const newActId = el('input', { type: 'text', placeholder: '例: point (半角英数)', maxlength: '32' });
    const newActLabel = el('input', { type: 'text', placeholder: '例: 指差し', maxlength: '40' });

    leftPane.append(
        el('div', { className: 'pane-section' },
            el('div', { className: 'checkable-slot-heading' },
                el('h2', { className: 'pane-heading' }, 'アクション一覧'),
                el('button', {
                    id: 'action-select-all',
                    type: 'button',
                    className: 'btn-quiet',
                    disabled: checkableIds.length === 0,
                    onClick: () => {
                        state.checkedActionIds = new Set(allChecked ? [] : checkableIds);
                        refreshChecks('action-select-all');
                    },
                }, allChecked ? '全解除' : '全選択'),
            ),
            el('div', { className: 'slot-list' },
                ...actKeys.map((aid, index) => {
                    const a = acts[aid];
                    const label = `${a?.label || aid} (${aid})`;
                    const checkId = `action-check-${index}`;
                    return el('div', { className: 'checkable-slot-row' },
                        aid === 'idle' ? null : el('input', {
                            id: checkId,
                            type: 'checkbox',
                            'aria-label': `${label} を一括生成の対象にする`,
                            checked: state.checkedActionIds.has(aid),
                            onChange: (event) => {
                                if (event.target.checked) state.checkedActionIds.add(aid);
                                else state.checkedActionIds.delete(aid);
                                refreshChecks(checkId);
                            },
                        }),
                        el('button', {
                            type: 'button',
                            className: `slot-item ${state.selectedAction === aid ? 'active' : ''}`,
                            onClick: () => {
                                state.selectedAction = aid;
                                stateManager.notify('select-action');
                            },
                        },
                            el('span', {}, label),
                            aid !== 'idle' && (!a?.baseRegion || a.baseRegion === 'base')
                                ? el('span', { className: 'slot-item-meta' }, 'ポーズ未作成')
                                : null,
                        ),
                    );
                }),
            ),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('label', { className: 'pane-heading', for: 'action-preset-select' }, '会話ポーズのプリセット'),
            presetSelect,
            el('button', {
                id: 'add-action-preset-btn',
                type: 'button',
                className: 'btn-quiet',
                onClick: () => {
                    const preset = allPresets.find(({ id }) => id === presetSelect.value);
                    if (!preset) return;
                    if (Object.hasOwn(acts, preset.id)) {
                        state.selectedAction = preset.id;
                        stateManager.notify('select-action');
                        return;
                    }
                    registerAction(preset.id, preset.label, preset.motion);
                    actions.announce(`「${preset.label}」を追加しました。右側からポーズを生成できます。`);
                },
            }, 'プリセットを追加'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'アクション追加'),
            newActId,
            newActLabel,
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                onClick: () => {
                    const id = newActId.value.trim();
                    if (!/^[a-zA-Z0-9_-]{1,40}$/.test(id)) {
                        actions.announce('アクション ID は半角英数字・ハイフン・アンダースコアで入力してください。', true);
                        return;
                    }
                    registerAction(id, newActLabel.value.trim() || id);
                },
            }, 'アクション枠を追加'),
        ),
    );

    const actionId = state.selectedAction;
    const curAct = Object.hasOwn(acts, actionId) ? acts[actionId] : {};
    const promptDrafts = state.actionPromptDrafts;
    curAct.motion ??= {
        swayAmp: state.selectedAction === 'idle' ? 0.65 : 1.15,
        hopAmp: state.selectedAction === 'idle' ? 0 : 4.0,
        freq: state.selectedAction === 'idle' ? 0.9 : 1.35,
        breathAmp: 1.0,
    };

    const emotions = Object.entries(m.emotions || {});
    const emotionSelect = el('select', {
        id: 'action-preview-emotion',
        disabled: emotions.length === 0,
        onChange: (e) => {
            state.selectedEmotion = e.target.value;
            state.autoCycle = false;
            state.stageView = 'single';
            stateManager.notify('preview-emotion');
        },
    }, ...(emotions.length > 0
        ? emotions.map(([id, emotion]) => el('option', { value: id }, `${emotion?.label || id} (${id})`))
        : [el('option', { value: '' }, '感情スロットなし')]));
    if (emotions.length > 0) {
        if (!Object.hasOwn(m.emotions, state.selectedEmotion)) state.selectedEmotion = emotions[0][0];
        emotionSelect.value = state.selectedEmotion;
    }

    const lipModeSelect = el('select', {
        id: 'lip-sync-mode',
        onChange: (e) => {
            const includeClose = e.target.value === 'three';
            m.lipSyncDefault = {
                includeClose,
                frames: includeClose ? ['close', 'open2', 'open'] : ['open2', 'open'],
            };
            state.dirty = true;
            stateManager.notify('lip-sync-mode');
        },
    },
        el('option', { value: 'two' }, '2コマ標準 (中口 ↔ 大口 · 閉口戻し無し)'),
        el('option', { value: 'three' }, '3コマ (閉口 ↔ 中口 ↔ 大口)'),
    );
    lipModeSelect.value = m.lipSyncDefault?.includeClose ? 'three' : 'two';

    const uploadActionInput = el('input', {
        type: 'file',
        accept: 'image/png',
        onChange: (e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) {
                const regionName = state.selectedAction === 'idle' ? 'base' : `actions/${state.selectedAction}/base`;
                actions.uploadPartPng(f, {
                    regionName,
                    actionId: state.selectedAction,
                    actionLabel: curAct.label || state.selectedAction,
                });
            }
        },
    });

    const faceField = (label, key, fallback, min, max, step) =>
        el('label', { className: 'field-label' }, label,
            el('input', {
                type: 'number',
                min,
                max,
                step,
                value: curAct.faceTransform?.[key] ?? fallback,
                disabled: state.busy || !Object.hasOwn(acts, actionId),
                onChange: (e) => {
                    const input = e.currentTarget;
                    const value = input.valueAsNumber;
                    if (!Number.isFinite(value) || !input.validity.valid) {
                        input.value = curAct.faceTransform?.[key] ?? fallback;
                        return;
                    }
                    curAct.faceTransform = { ...curAct.faceTransform, [key]: value };
                    state.autoCycle = false;
                    state.stageView = 'single';
                    state.dirty = true;
                    stateManager.notify('action-face-transform');
                },
            }));

    const slider = (label, key, min, max, step) =>
        el('label', { className: 'field-label' }, `${label}: ${Number(curAct.motion[key]).toFixed(2)}`,
            el('input', {
                type: 'range',
                min,
                max,
                step,
                value: curAct.motion[key],
                onInput: (e) => {
                    curAct.motion[key] = Number(e.target.value);
                    state.dirty = true;
                    stateManager.notify('motion-param');
                },
            }));

    rightPane.append(
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, `${curAct.label || state.selectedAction} 設定`),
            el('label', { className: 'field-label' }, 'アクション表示名',
                el('input', {
                    type: 'text',
                    value: curAct.label || state.selectedAction,
                    onChange: (e) => {
                        curAct.label = e.target.value.trim() || state.selectedAction;
                        state.dirty = true;
                        stateManager.notify('action-label');
                    },
                })),
            el('label', { className: 'field-label' }, 'プレビューする感情', emotionSelect),
            el('label', { className: 'field-label' }, '口パクフレーム構成', lipModeSelect),
            el('h3', { className: 'pane-heading' }, '顔の位置・倍率・角度'),
            faceField('左右 (px)', 'x', 0, -1024, 1024, 1),
            faceField('上下 (px)', 'y', 0, -1280, 1280, 1),
            faceField('倍率 (1.00 = 等倍)', 'scale', 1, 0.25, 4, 0.01),
            faceField('角度 (deg)', 'rotation', 0, -45, 45, 0.5),
            el('button', {
                type: 'button',
                className: 'btn-quiet',
                disabled: state.busy || !Object.hasOwn(acts, actionId),
                onClick: () => {
                    if (!curAct.faceTransform) return;
                    delete curAct.faceTransform;
                    state.dirty = true;
                    stateManager.notify('action-face-reset');
                },
            }, '顔の位置・倍率・角度をリセット'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, '2D メッシュ揺れ・オニオン'),
            el('label', { className: 'field-label' }, `オニオン不透明度 (${Math.round(state.onionOpacity * 100)}%)`,
                el('input', {
                    type: 'range',
                    min: '0.1',
                    max: '0.8',
                    step: '0.05',
                    value: state.onionOpacity,
                    onInput: (e) => {
                        state.onionOpacity = Number(e.target.value);
                        stateManager.notify('onion-opacity');
                    },
                })),
            slider('横揺れ振幅 (swayAmp)', 'swayAmp', '0', '3.0', '0.05'),
            slider('ホップ振幅 (hopAmp)', 'hopAmp', '0', '14.0', '0.5'),
            slider('呼吸振幅 (breathAmp)', 'breathAmp', '0', '2.5', '0.05'),
            slider('周期係数 (freq)', 'freq', '0.3', '2.5', '0.05'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'ベース差し替え / AI ポーズ生成'),
            el('label', { className: 'file-btn btn-block' }, uploadActionInput, 'のっぺらぼうアクション PNG を差し替え'),
            (() => {
                const actProv = el('select', {
                    id: 'ai-action-provider-select',
                    onChange: (e) => { state.aiProvider = e.target.value; },
                },
                    el('option', { value: 'gemini' }, 'Gemini 画像編集'),
                    el('option', { value: 'local' }, 'ローカル合成 (テスト用)'),
                );
                actProv.value = state.aiProvider || 'gemini';
                return el('div', { className: 'pane-section' },
                    el('label', { className: 'field-label' }, '生成エンジン', actProv),
                    el('label', { className: 'field-label' }, 'ポーズ生成プロンプト',
                        el('textarea', {
                            id: 'action-prompt-input',
                            rows: '2',
                            placeholder: '例: raise left arm happily to wave at viewer',
                            value: promptDrafts.get(actionId) || '',
                            onInput: (e) => { promptDrafts.set(actionId, e.target.value); },
                        })),
                    el('button', {
                        id: 'ai-generate-action-btn',
                        type: 'button',
                        className: 'btn-primary btn-block',
                        disabled: state.busy || state.rigSource !== 'server' || !state.selectedMascotId,
                        onClick: () => {
                            const provider = actProv.value;
                            if (checkedIds.length) {
                                actions.startActionsBatch({ actionIds: checkedIds, provider });
                                return;
                            }
                            actions.startAiJob({
                                kind: 'generate-action',
                                actionId,
                                label: curAct.label || actionId,
                                prompt: promptDrafts.get(actionId) || '',
                                mouthSet: 'auto',
                                provider,
                            });
                        },
                    }, checkedIds.length
                        ? `選択中のアクション（${checkedIds.length}件）を順に生成`
                        : `「${curAct.label || actionId}」を AI 自動生成（元向き維持）`),
                    el('button', {
                        id: 'ai-reextract-actions-btn',
                        type: 'button',
                        className: 'btn-quiet btn-block',
                        disabled: state.busy || state.rigSource !== 'server' || !state.selectedMascotId,
                        onClick: () => actions.startAiJob({
                            kind: 'reextract-actions',
                            ...(checkedIds.length ? { actionIds: checkedIds } : { actionId }),
                        }),
                    }, checkedIds.length
                        ? `保存済み画像から再登録（${checkedIds.length}件・API 不要）`
                        : `「${curAct.label || actionId}」を保存済み画像から再登録（API 不要）`),
                );
            })(),
        ),
    );
}

function renderStep4(leftPane, rightPane, stateManager, actions, sheetDialog) {
    const { state } = stateManager;
    const m = state.manifest;
    if (!m) {
        leftPane.append(el('p', { className: 'sub-note' }, '先にスロットリグを読み込んでください。'));
        return;
    }

    const emotions = Object.entries(m.emotions || {});
    const actionEntries = Object.entries(m.actions || {});

    leftPane.append(
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, '感情×アクション切替テスト'),
            el('p', { className: 'sub-note' }, '感情'),
            el('div', { className: 'slot-list' },
                ...emotions.map(([eid, emo]) =>
                    el('button', {
                        type: 'button',
                        className: `slot-item ${state.selectedEmotion === eid ? 'active' : ''}`,
                        onClick: () => {
                            state.selectedEmotion = eid;
                            stateManager.notify('test-emotion');
                        },
                    }, `${emo?.label || eid} (${eid})`),
                ),
            ),
            el('p', { className: 'sub-note' }, 'アクション'),
            el('div', { className: 'slot-list' },
                ...actionEntries.map(([aid, act]) =>
                    el('button', {
                        type: 'button',
                        className: `slot-item ${state.selectedAction === aid ? 'active' : ''}`,
                        onClick: () => {
                            state.selectedAction = aid;
                            stateManager.notify('test-action');
                        },
                    }, `${act?.label || aid} (${aid})`),
                ),
            ),
        ),
    );

    const lipFrames = getLipSyncFrames(m).join(' → ');
    const sizeObj = m.sheetSize || m.atlasSize || {};
    const sheetScale = m.sheetScale ?? m.atlasScale ?? 1;
    rightPane.append(
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, 'アセット仕様サマリ'),
            el('p', { className: 'sub-note' }, `パーツシート: ${sizeObj.width || '?'}×${sizeObj.height || '?'} (scale=${sheetScale})`),
            el('p', { className: 'sub-note' }, `リージョン総数: ${Object.keys(m.regions || {}).length}`),
            el('p', { className: 'sub-note' }, `口パク順序: ${lipFrames}`),
            el('button', {
                id: 'open-sheet-dialog-btn',
                type: 'button',
                className: 'btn-quiet btn-block',
                onClick: () => sheetDialog.open(state),
            }, 'パーツシート確認'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'Publish＆ダウンロード'),
            el('button', {
                type: 'button',
                className: 'btn-primary btn-block',
                disabled: state.busy || !state.selectedMascotId,
                onClick: () => actions.publishRig(),
            }, 'サーバーのマスコットへ保存 / Publish'),
            el('button', {
                type: 'button',
                className: 'btn-quiet btn-block',
                onClick: () => downloadBlob(new Blob([JSON.stringify(m, null, 4)], { type: 'application/json' }), 'slot_rig.json'),
            }, 'slot_rig.json をダウンロード'),
            state.sheetBlob
                ? el('button', {
                    type: 'button',
                    className: 'btn-quiet btn-block',
                    onClick: () => downloadBlob(state.sheetBlob, 'character_sheet.png'),
                }, 'character_sheet.png をダウンロード')
                : state.sheetImageUrl
                    ? el('a', {
                        className: 'file-btn btn-block',
                        href: state.sheetImageUrl,
                        download: 'character_sheet.png',
                    }, 'character_sheet.png をダウンロード')
                    : null,
        ),
    );
}
