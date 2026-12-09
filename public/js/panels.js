import { ACTION_PRESET_GROUPS, MOTION_ACTION_PRESET_LIST, createActionSlot } from './action-presets.js';
import { getExportSlotRigZipUrl, getExportVideoKitUrl } from './api.js';
import { EMOTION_PRESETS } from './emotion-presets.js';
import {
    DEFAULT_EMOTION_SLOTS,
    applyGroundAlignToAction,
    applyGroundAlignToAllActions,
    computeIdleGroundAnchor,
    getActionMotionConfig,
    getActionSavedPrompt,
    getLipSyncFrames,
    normalizeFaceRect,
    setActionMotionConfig,
    setActionSavedPrompt,
} from './state.js';
import { drawRegionThumbnail } from './stage-renderer.js';
import { getRemovableCheckedSlotIds, isSlotRemovalBlocked, removeCheckedSlots } from './slot-removal.js';

const BASIC_EMOTION_IDS = new Set(['joy', 'anger', 'sadness', 'surprise', 'embarrassment']);

function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === 'className') node.className = v;
        else if (k === 'hidden') node.hidden = Boolean(v);
        else if (k === 'disabled') node.disabled = Boolean(v);
        else if (k === 'checked') node.checked = Boolean(v);
        else if (k === 'selected') node.selected = Boolean(v);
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
    else if (state.step === 2) renderStepLayers(leftPane, rightPane, stateManager, actions);
    else if (state.step === 3) renderStep2(leftPane, rightPane, stateManager, actions);
    else if (state.step === 4) renderStep3(leftPane, rightPane, stateManager, actions);
    else renderStep4(leftPane, rightPane, stateManager, actions, sheetDialog);
}

function renderStepLayers(leftPane, rightPane, stateManager, actions) {
    const { state } = stateManager;
    const providers = [
        ['gemini-nanobanana3', 'Gemini Nano Banana 3', '画像からパーツを分解'],
        ['comfyui-seethrough', 'ComfyUI SeeThrough', '複数の透過レイヤーを抽出'],
        ['local', 'ローカル簡易', '追加オプションなしで分離'],
    ];
    const isGemini = state.layerProvider === 'gemini-nanobanana3';
    const modelInput = el('input', {
        id: 'layer-model', className: 'input-control', type: 'text', placeholder: 'gemini-nano-banana-3',
        value: state.layerModel || '', oninput: (event) => { state.layerModel = event.target.value; },
    });
    const retrySelect = el('select', { id: 'layer-retry-phase', className: 'input-control' },
        el('option', { value: '' }, '未完了の工程を続ける'),
        el('option', { value: 'head_outfit' }, '髪・顔土台・衣装だけ再生成'),
        el('option', { value: 'arms' }, '腕・手だけ再生成'),
        el('option', { value: 'legs' }, '脚・靴だけ再生成'),
        el('option', { value: 'torso' }, '胴体だけ再生成'),
    );
    const seedInput = el('input', { id: 'layer-seed', className: 'input-control', type: 'number', placeholder: 'シード（任意）' });
    const quantSelect = el('select', { id: 'layer-quant', className: 'input-control' },
        el('option', { value: 'none' }, 'なし'), el('option', { value: 'nf4' }, 'NF4'));
    const providerGroup = el('div', { className: 'layer-provider-cards', role: 'radiogroup', 'aria-label': 'パーツ分けプロバイダ' },
        ...providers.map(([id, name, description]) => el('label', { className: `layer-provider-card${state.layerProvider === id ? ' is-selected' : ''}` },
            el('input', { type: 'radio', name: 'layer-provider', value: id, checked: state.layerProvider === id, onchange: () => { state.layerProvider = id; stateManager.notify('layer-provider'); } }),
            el('span', { className: 'layer-provider-copy' }, el('strong', {}, name), el('small', {}, description)),
        )),
    );
    const runButton = el('button', {
        type: 'button', className: 'btn-primary', disabled: state.busy || state.layerAdopting || !state.selectedMascotId || !state.rigLoaded,
        onclick: () => actions.runSeparateLayers?.({
            provider: state.layerProvider,
            model: state.layerProvider === 'gemini-nanobanana3' ? modelInput.value.trim() : '',
            retryLayerPhase: isGemini ? retrySelect.value : '',
            seed: state.layerProvider === 'comfyui-seethrough' ? seedInput.value : '',
            seethroughQuant: quantSelect.value,
        }),
    }, 'パーツ分けを実行');

    leftPane.appendChild(el('div', { className: 'panel-section' },
        el('h2', { className: 'panel-title' }, '2. レイヤー化（パーツ分け）'),
        el('p', { className: 'sub-note' }, '立ち絵を前髪・頭部ベース・体部などの透過パーツレイヤーに分解します。'),
        providerGroup,
        isGemini ? el('label', { className: 'field-label', htmlFor: 'layer-model' }, 'モデル名') : null,
        isGemini ? modelInput : null,
        isGemini ? el('label', { className: 'field-label', htmlFor: 'layer-retry-phase' }, '再実行する工程') : null,
        isGemini ? retrySelect : null,
        isGemini ? el('p', { className: 'sub-note' }, '中断した分離は、同じ立ち絵とモデルなら続きから実行します。工程を選ぶと、その工程の画像を生成し直します。') : null,
        state.selectedMascotId ? el('p', {},
            el('a', {
                href: `/api/mascot-studio/layer-attempts?mascotId=${encodeURIComponent(state.selectedMascotId)}`,
                target: '_blank', rel: 'noopener',
            }, 'パーツ分けの保存画像を開く（別タブ）'),
        ) : null,
        state.layerProvider === 'comfyui-seethrough' ? el('label', { className: 'field-label', htmlFor: 'layer-quant' }, 'SeeThrough 量子化') : null,
        state.layerProvider === 'comfyui-seethrough' ? quantSelect : null,
        state.layerProvider === 'comfyui-seethrough' ? el('label', { className: 'field-label', htmlFor: 'layer-seed' }, 'シード（任意）') : null,
        state.layerProvider === 'comfyui-seethrough' ? seedInput : null,
        el('div', { className: 'button-row' }, runButton,
            state.activeJob?.kind === 'separate-layers' && ['queued', 'running'].includes(state.activeJob.status)
                ? el('button', { type: 'button', className: 'btn-quiet', onclick: () => actions.cancelActiveJob() }, 'キャンセル') : null),
        state.activeJob?.kind === 'separate-layers' ? el('p', { className: 'sub-note' }, state.activeJob.progressText || 'レイヤー分離ジョブを処理中…') : null,
    ));

    const layers = state.layersManifest?.layers || [];
    const groups = state.layersManifest?.groups || [];
    const selected = layers.find((layer) => layer.id === state.selectedLayerId);
    const previewing = Boolean(state.layerPreviewProvider);
    if (state.layerResults.length) {
        rightPane.appendChild(el('section', { className: 'panel-section' },
            el('h2', { className: 'panel-title' }, '生成結果のプレビューと採用'),
            ...state.layerResults.map((result) => {
                const label = providers.find(([id]) => id === result.provider)?.[1] || result.provider;
                const shown = state.layersManifest?.provider === result.provider && state.stageMode === 'layers';
                return el('div', { className: 'button-row' },
                    el('span', {}, `${label}（${result.layerCount}層）`),
                    el('button', {
                        type: 'button', className: 'btn-quiet', 'aria-pressed': shown,
                        'aria-label': `${label} をプレビュー`, disabled: state.busy || state.layerAdopting,
                        onclick: () => actions.previewLayerResult(result.active ? '' : result.provider),
                    }, 'プレビュー'),
                    result.active ? el('strong', {}, '採用中') : el('button', {
                        type: 'button', className: 'btn-quiet',
                        'aria-label': `${label} の結果を採用する`, disabled: state.busy || state.layerAdopting,
                        onclick: () => actions.adoptLayerResult(result.provider),
                    }, '採用する'),
                );
            }),
            previewing ? el('button', {
                type: 'button', className: 'btn-quiet', disabled: state.busy || state.layerAdopting,
                onclick: () => actions.previewLayerResult(),
            }, '採用中の結果に戻る') : null,
            el('p', { className: 'sub-note' }, previewing
                ? 'プレビュー中です。表示の調整は一時的で、ZIP には採用中の結果が入ります。'
                : '生成結果を個別にプレビューできます。採用した結果を ZIP に使います。'),
        ));
    }
    if (layers.length) {
        rightPane.appendChild(el('div', { className: 'panel-section' },
            el('div', { className: 'button-row' },
                el('button', { type: 'button', className: 'btn-quiet', onclick: () => actions.showAllLayers(true) }, '全表示'),
                el('button', { type: 'button', className: 'btn-quiet', onclick: () => actions.showAllLayers(false) }, '全非表示'),
                el('button', { type: 'button', className: 'btn-quiet', onclick: () => actions.addLayerGroup() }, 'グループ追加')),
            ...groups.map((group, groupIndex) => {
                const groupLayers = layers.filter((layer) => layer.groupId === group.id);
                return el('section', { className: 'layer-group' },
                    el('div', { className: 'layer-group-heading' },
                        el('button', { type: 'button', className: 'btn-quiet layer-group-collapse', 'aria-expanded': group.collapsed !== true, onclick: () => actions.setLayerGroupCollapsed(group.id, group.collapsed !== true) }, group.collapsed ? '▸' : '▾'),
                        el('label', { className: 'layer-control' }, el('input', { type: 'checkbox', checked: group.visible !== false, onchange: (event) => actions.setLayerGroupVisible(group.id, event.target.checked) }), '表示'),
                        el('input', { className: 'input-control layer-group-name', type: 'text', value: group.name, 'aria-label': `${group.name} グループ名`, onchange: (event) => actions.renameLayerGroup(group.id, event.target.value) }),
                        el('div', { className: 'layer-group-actions' },
                            el('button', { type: 'button', className: 'btn-quiet', 'aria-pressed': state.soloLayerGroupId === group.id, onclick: () => actions.setSoloLayerGroup(group.id) }, state.soloLayerGroupId === group.id ? 'ソロ解除' : 'ソロ'),
                            el('div', { className: 'layer-order-actions' },
                                el('button', { type: 'button', className: 'btn-quiet', disabled: groupIndex === 0, 'aria-label': `${group.name} を上へ`, onclick: () => actions.moveLayerGroup(group.id, -1) }, '↑'),
                                el('button', { type: 'button', className: 'btn-quiet', disabled: groupIndex === groups.length - 1, 'aria-label': `${group.name} を下へ`, onclick: () => actions.moveLayerGroup(group.id, 1) }, '↓'),
                            ),
                        ),
                    ),
                    el('label', { className: 'layer-control layer-group-opacity' }, '不透明度', el('input', { type: 'range', min: '0', max: '1', step: '0.05', value: group.opacity ?? 1, oninput: (event) => actions.setLayerGroupOpacity(group.id, event.target.value), onchange: () => actions.persistSlotLayers() })),
                    group.collapsed ? null : el('ul', { className: 'layer-list' }, ...groupLayers.map((layer) => {
                        const layerIndex = layers.indexOf(layer);
                        return el('li', { className: `layer-row${layer.id === state.selectedLayerId ? ' is-selected' : ''}` },
                            state.layerImages.get(layer.id) ? el('img', { className: 'layer-thumbnail', src: layer.url, alt: '' }) : null,
                            el('button', { type: 'button', className: 'layer-main', 'aria-pressed': layer.id === state.selectedLayerId, onclick: () => { state.selectedLayerId = layer.id; stateManager.notify('layer-display'); } },
                                el('span', { className: 'layer-name' }, `${layer.index + 1}. ${layer.name}`),
                                layer.role && layer.role !== layer.name ? el('small', { className: 'layer-role' }, layer.role) : null,
                            ),
                            el('div', { className: 'layer-actions' },
                                el('label', { className: 'layer-visibility', title: `${layer.name} を表示` },
                                    el('input', { type: 'checkbox', checked: layer.visible !== false, 'aria-label': `${layer.name} を表示`, onchange: (event) => actions.setLayerVisible(layer.id, event.target.checked) }),
                                ),
                                el('button', { type: 'button', className: 'btn-quiet', 'aria-pressed': state.soloLayerId === layer.id, 'aria-label': state.soloLayerId === layer.id ? `${layer.name} のソロを解除` : `${layer.name} だけ表示`, onclick: () => actions.setSoloLayer(layer.id) }, state.soloLayerId === layer.id ? '解除' : 'S'),
                                el('div', { className: 'layer-order-actions' },
                                    el('button', { type: 'button', className: 'btn-quiet', disabled: layerIndex === 0, 'aria-label': `${layer.name} を前へ`, onclick: () => actions.moveLayer(layer.id, -1) }, '↑'),
                                    el('button', { type: 'button', className: 'btn-quiet', disabled: layerIndex === layers.length - 1, 'aria-label': `${layer.name} を後ろへ`, onclick: () => actions.moveLayer(layer.id, 1) }, '↓'),
                                ),
                            ),
                        );
                    })),
                );
            }),
            selected ? el('section', { className: 'layer-inspector', 'aria-label': `${selected.name} の設定` },
                el('strong', {}, `選択中: ${selected.name}`),
                el('label', { className: 'layer-inspector-control' }, '所属グループ',
                    el('select', { className: 'input-control', 'aria-label': `${selected.name} の所属グループ`, onchange: (event) => actions.setLayerGroup(selected.id, event.target.value) },
                        ...groups.map((option) => el('option', { value: option.id, selected: option.id === selected.groupId }, option.name)),
                    ),
                ),
                el('label', { className: 'layer-inspector-control' }, '不透明度',
                    el('input', { type: 'range', min: '0', max: '1', step: '0.05', value: selected.opacity ?? 1, oninput: (event) => actions.setLayerOpacity(selected.id, event.target.value), onchange: () => actions.persistSlotLayers() }),
                ),
            ) : null,
            selected?.bbox ? el('p', { className: 'sub-note' }, `BBox: ${selected.bbox.x}, ${selected.bbox.y} · ${selected.bbox.w}×${selected.bbox.h} px`) : null,
            state.layersManifest?.canvas ? el('p', { className: 'sub-note' }, `解像度: ${state.layersManifest.canvas.width}×${state.layersManifest.canvas.height} px`) : null,
        ));
    }

    rightPane.appendChild(el('div', { className: 'panel-section' },
        el('h3', { className: 'panel-subtitle' }, 'レイヤー構成'),
        el('p', { className: 'sub-note' }, layers.length ? `${layers.length} 個の透過 PNG レイヤーを読み込みました。表示切替はステージに反映されます。` : 'パーツ分け後、ここに各レイヤーの一覧とプレビュー操作が表示されます。'),
    ));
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
            el('p', { className: 'sub-note' }, 'Step 1 ではのっぺらぼう素体と顔範囲を作成します。パーツ分けは「2. レイヤー化」、口開き・閉じ目の AI 生成は「3. 表情スロット」で行います。'),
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
        guideSection.append(
            el('button', {
                id: 'recalc-ground-anchor-btn',
                type: 'button',
                className: 'btn-quiet',
                onClick: () => {
                    const anchor = computeIdleGroundAnchor(m);
                    if (!anchor) {
                        actions.announce('待機ポーズのベース領域が見つかりません。');
                        return;
                    }
                    setAnchor({ groundAnchor: anchor });
                    actions.announce(`待機ポーズから床位置 Y=${anchor.y} を算出しました。`);
                },
            }, '待機ポーズから床位置を算出'),
            el('button', {
                id: 'apply-ground-all-actions-btn',
                type: 'button',
                className: 'btn-quiet',
                onClick: () => {
                    const updatedActionIds = applyGroundAlignToAllActions(m);
                    if (updatedActionIds.length) {
                        state.dirty = true;
                        stateManager.notify('ground-align-all');
                    }
                    actions.announce(`${updatedActionIds.length} 件の静止アクションに床位置を適用しました。`);
                },
            }, '全静止アクションへ床位置を適用'),
        );
        rightPane.append(guideSection);
    }
}

function renderActionGroundSettings(stateManager, manifest, actionId, action) {
    const { state } = stateManager;
    const apply = () => {
        applyGroundAlignToAction(manifest, actionId);
        state.autoCycle = false;
        state.stageView = 'single';
        state.dirty = true;
        stateManager.notify('ground-align-action');
    };
    const alignMode = action.groundAlign === 'head' ? 'head' : 'ground';
    const select = el('select', {
        id: 'action-ground-align-select',
        disabled: state.busy,
        onChange: (e) => {
            action.groundAlign = e.currentTarget.value;
            apply();
        },
    },
        el('option', { value: 'ground' }, '待機ポーズの床位置に接地（既定）'),
        el('option', { value: 'head' }, '頭部基準のまま（浮遊・ジャンプ用）'),
    );
    select.value = alignMode;

    return el('div', { className: 'pane-section' },
        el('div', { className: 'divider' }),
        el('h3', { className: 'pane-heading' }, '床接地位置'),
        el('label', { className: 'field-label' }, '整列基準', select),
        el('label', { className: 'field-label' }, '床オフセット Y (px)',
            el('input', {
                id: 'action-ground-offset-y-input',
                type: 'number',
                min: -400,
                max: 400,
                step: 1,
                value: action.groundOffsetY ?? 0,
                disabled: state.busy || alignMode === 'head',
                onChange: (e) => {
                    const input = e.currentTarget;
                    const value = input.valueAsNumber;
                    if (!Number.isFinite(value) || !input.validity.valid) {
                        input.value = action.groundOffsetY ?? 0;
                        return;
                    }
                    if (value === 0) delete action.groundOffsetY;
                    else action.groundOffsetY = value;
                    apply();
                },
            })),
        el('button', {
            id: 'apply-ground-single-action-btn',
            type: 'button',
            className: 'btn-quiet',
            disabled: state.busy,
            onClick: () => {
                action.groundAlign = 'ground';
                apply();
            },
        }, '待機ポーズの床位置に合わせる'),
    );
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
            (() => {
                const removableIds = getRemovableCheckedSlotIds(state, 'emotion');
                return el('button', {
                    type: 'button',
                    className: 'btn-quiet',
                    disabled: removableIds.length === 0 || isSlotRemovalBlocked(state),
                    onClick: () => {
                        if (!window.confirm(`選択した ${removableIds.length} 件の感情を削除しますか？`)) return;
                        if (removeCheckedSlots(state, 'emotion', removableIds) > 0) {
                            stateManager.notify('remove-emotion');
                        }
                    },
                }, `選択した感情を削除 (${removableIds.length})`);
            })(),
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
                            a?.kind === 'sequence'
                                ? el('span', { className: 'slot-item-meta' }, `連番 ${a.sequence?.frames?.length || 0}コマ`)
                                : (aid !== 'idle' && (!a?.baseRegion || a.baseRegion === 'base')
                                    ? el('span', { className: 'slot-item-meta' }, 'ポーズ未作成')
                                    : null),
                        ),
                    );
                }),
            ),
            (() => {
                const removableIds = getRemovableCheckedSlotIds(state, 'action');
                return el('button', {
                    type: 'button',
                    className: 'btn-quiet',
                    disabled: removableIds.length === 0 || isSlotRemovalBlocked(state),
                    onClick: () => {
                        if (!window.confirm(`選択した ${removableIds.length} 件のアクションを削除しますか？`)) return;
                        if (removeCheckedSlots(state, 'action', removableIds) > 0) {
                            stateManager.notify('remove-action');
                        }
                    },
                }, `選択したアクションを削除 (${removableIds.length})`);
            })(),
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
                    state.actionInspectorTab = 'generate';
                    registerAction(preset.id, preset.label, preset.motion);
                    actions.announce(`「${preset.label}」を追加しました。右の「生成・取込」タブからポーズを生成できます。`);
                },
            }, 'プリセットを追加'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('label', { className: 'pane-heading', for: 'motion-preset-select' }, '動的モーションのプリセット'),
            (() => {
                const motionSelect = el('select', { id: 'motion-preset-select' },
                    ...MOTION_ACTION_PRESET_LIST.map(({ id, label: presetLabel }) => {
                        const registered = Object.hasOwn(acts, id) ? '（登録済み）' : '';
                        return el('option', { value: id }, `${presetLabel} (${id})${registered}`);
                    }),
                );
                motionSelect.value = (MOTION_ACTION_PRESET_LIST.find(({ id }) => !Object.hasOwn(acts, id)) || MOTION_ACTION_PRESET_LIST[0]).id;
                return el('div', { className: 'pane-section' },
                    motionSelect,
                    el('button', {
                        id: 'add-motion-preset-btn',
                        type: 'button',
                        className: 'btn-quiet',
                        onClick: () => {
                            const preset = MOTION_ACTION_PRESET_LIST.find(({ id }) => id === motionSelect.value);
                            if (!preset) return;
                            if (Object.hasOwn(acts, preset.id)) {
                                state.selectedAction = preset.id;
                                state.actionInspectorTab = 'generate';
                                stateManager.notify('select-action');
                                return;
                            }
                            state.actionInspectorTab = 'generate';
                            registerAction(preset.id, preset.label, preset.motion);
                            actions.announce(`動的モーション「${preset.label}」を追加しました。右の「生成・取込」タブから生成または動画取込できます。`);
                        },
                    }, '動的モーションを追加'),
                    (() => {
                        const missingMotions = MOTION_ACTION_PRESET_LIST.filter(({ id }) => !Object.hasOwn(acts, id));
                        return el('button', {
                            id: 'select-all-motion-presets-btn',
                            type: 'button',
                            className: 'btn-quiet',
                            onClick: () => {
                                for (const preset of missingMotions) {
                                    Object.defineProperty(acts, preset.id, {
                                        value: createActionSlot(preset.label, preset.motion),
                                        configurable: true,
                                        enumerable: true,
                                        writable: true,
                                    });
                                }
                                if (missingMotions.length > 0) {
                                    state.dirty = true;
                                }
                                state.checkedActionIds = new Set(MOTION_ACTION_PRESET_LIST.map(({ id }) => id));
                                state.selectedAction = MOTION_ACTION_PRESET_LIST[0].id;
                                state.actionInspectorTab = 'generate';
                                stateManager.notify('add-action');
                                actions.announce(
                                    missingMotions.length > 0
                                        ? `動的モーション ${MOTION_ACTION_PRESET_LIST.length} 種を登録・チェック選択しました。右の「生成・取込」タブから順次一括生成できます。`
                                        : `動的モーション ${MOTION_ACTION_PRESET_LIST.length} 種をチェック選択しました。右の「生成・取込」タブから順次一括生成できます。`,
                                );
                            },
                        }, missingMotions.length > 0
                            ? `全 ${MOTION_ACTION_PRESET_LIST.length} 種を追加＆チェック選択`
                            : `動的プリセット ${MOTION_ACTION_PRESET_LIST.length} 種をチェック選択`);
                    })(),
                );
            })(),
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

    const activeInspectorTab = state.actionInspectorTab === 'generate' ? 'generate' : 'settings';
    const switchInspectorTab = (tabKey, focusTab = false) => {
        if (state.actionInspectorTab === tabKey) return;
        state.actionInspectorTab = tabKey;
        stateManager.notify('action-inspector-tab');
        if (focusTab) {
            document.getElementById(`action-tab-${tabKey}`)?.focus({ preventScroll: true });
        }
    };
    const inspectorTabDefs = [
        { key: 'settings', label: '設定' },
        { key: 'generate', label: '生成・取込' },
    ];
    const inspectorTabBar = el('div', {
        className: 'inspector-tabs',
        role: 'tablist',
        'aria-label': 'アクション右ペイン切替',
    }, ...inspectorTabDefs.map(({ key, label }, index) => {
        const selected = activeInspectorTab === key;
        return el('button', {
            id: `action-tab-${key}`,
            type: 'button',
            role: 'tab',
            className: 'inspector-tab',
            'aria-selected': String(selected),
            'aria-controls': `action-panel-${key}`,
            tabindex: selected ? '0' : '-1',
            onClick: () => switchInspectorTab(key),
            onKeydown: (event) => {
                const nextIdx = {
                    ArrowLeft: (index + inspectorTabDefs.length - 1) % inspectorTabDefs.length,
                    ArrowRight: (index + 1) % inspectorTabDefs.length,
                    Home: 0,
                    End: inspectorTabDefs.length - 1,
                }[event.key];
                if (nextIdx === undefined) return;
                event.preventDefault();
                switchInspectorTab(inspectorTabDefs[nextIdx].key, true);
            },
        }, label);
    }));

    const sequenceSettingsSection = curAct.kind === 'sequence' && curAct.sequence
        ? (() => {
            const seqLoopSelect = el('select', {
                id: 'sequence-loop-select',
                onChange: (e) => {
                    curAct.sequence.loop = e.target.value;
                    state.dirty = true;
                    stateManager.notify('sequence-setting');
                },
            },
                el('option', { value: 'cycle' }, '連続ループ (cycle)'),
                el('option', { value: 'oneshot' }, '1 回再生して待機へ戻る (oneshot)'),
                el('option', { value: 'pingpong' }, '往復再生 (pingpong)'),
            );
            seqLoopSelect.value = curAct.sequence.loop || 'cycle';
            return el('div', { className: 'pane-section' },
                el('div', { className: 'divider' }),
                el('h2', { className: 'pane-heading' }, '動的モーション再生設定'),
                el('p', { className: 'sub-note' }, `連番フレーム数: ${curAct.sequence.frames?.length || 0} コマ / シート: ${curAct.sequence.sheetImage || '-'}`),
                el('div', { className: 'field-grid' },
                    el('label', { className: 'field-label' }, '再生 FPS',
                        el('input', {
                            type: 'number',
                            min: '1',
                            max: '30',
                            value: curAct.sequence.fps || 10,
                            onChange: (e) => {
                                const v = Math.max(1, Math.min(30, Math.round(e.target.valueAsNumber || 10)));
                                curAct.sequence.fps = v;
                                state.dirty = true;
                                stateManager.notify('sequence-setting');
                            },
                        })),
                    el('label', { className: 'field-label' }, 'ループ方式', seqLoopSelect),
                ),
            );
        })()
        : null;

    const actionHeader = el('div', { className: 'pane-section inspector-action-header' },
        el('h2', { className: 'pane-heading' }, `${actionId} : 設定`),
        el('label', { className: 'field-label' }, 'アクション表示名',
            el('input', {
                id: 'action-label-input',
                type: 'text',
                value: curAct.label || actionId,
                disabled: !Object.hasOwn(acts, actionId),
                onChange: (e) => {
                    curAct.label = e.target.value.trim() || actionId;
                    state.dirty = true;
                    stateManager.notify('action-label');
                },
            })),
    );

    const groundSettings = actionId !== 'idle' && curAct.kind !== 'sequence' && Object.hasOwn(acts, actionId)
        ? renderActionGroundSettings(stateManager, m, actionId, curAct)
        : null;

    const settingsPanel = el('div', {
        id: 'action-panel-settings',
        className: 'inspector-tabpanel',
        role: 'tabpanel',
        'aria-labelledby': 'action-tab-settings',
    },
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, 'プレビュー・口パク設定'),
            el('label', { className: 'field-label' }, 'プレビューする感情', emotionSelect),
            el('label', { className: 'field-label' }, '口パクフレーム構成', lipModeSelect),
        ),
        sequenceSettingsSection,
        groundSettings,
        curAct.kind === 'sequence'
            ? null
            : el('div', { className: 'pane-section' },
                el('div', { className: 'divider' }),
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
    );

    const generatePanel = el('div', {
        id: 'action-panel-generate',
        className: 'inspector-tabpanel',
        role: 'tabpanel',
        'aria-labelledby': 'action-tab-generate',
    },
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, 'ベース差し替え / AI ポーズ生成'),
            el('label', { className: 'file-btn btn-block' }, uploadActionInput, 'のっぺらぼうアクション PNG を差し替え'),
            (() => {
                const actProv = el('select', {
                    id: 'ai-action-provider-select',
                    onChange: (e) => {
                        state.poseProvider = e.target.value;
                        stateManager.notify('pose-provider');
                    },
                },
                    el('option', { value: 'gemini' }, 'Gemini 画像編集'),
                    el('option', { value: 'local' }, 'ローカル合成 (テスト用)'),
                    el('option', { value: 'qwen-image-21' }, 'ComfyUI (Qwen Image 2.1 i2i)'),
                );
                actProv.value = state.poseProvider || state.aiProvider || 'gemini';
                const savedPosePrompt = getActionSavedPrompt(m, actionId, 'pose') || promptDrafts.get(actionId) || '';
                return el('div', { className: 'pane-section' },
                    el('label', { className: 'field-label' }, '生成エンジン', actProv),
                    el('div', { className: 'field-label-row' },
                        el('label', { className: 'field-label', for: 'action-prompt-input' }, 'ポーズ生成プロンプト（保存対応）'),
                        el('button', {
                            id: 'open-pose-prompt-dialog-btn',
                            type: 'button',
                            className: 'btn-quiet btn-compact',
                            disabled: state.busy || !Object.hasOwn(acts, actionId),
                            onClick: () => actions.openPromptDialog({ mode: 'pose', actionId }),
                        }, '詳細・AI相談'),
                        el('button', {
                            type: 'button',
                            className: 'btn-quiet btn-compact',
                            hidden: actProv.value !== 'qwen-image-21',
                            disabled: state.busy || !Object.hasOwn(acts, actionId),
                            onClick: () => actions.openFinalPosePromptDialog(actionId),
                        }, getActionSavedPrompt(m, actionId, 'poseFinal') ? '最終プロンプト（編集済み）' : '最終プロンプト'),
                    ),
                    el('textarea', {
                        id: 'action-prompt-input',
                        rows: '2',
                        maxlength: '8000',
                        placeholder: '例: raise left arm happily to wave at viewer',
                        value: savedPosePrompt,
                        onInput: (e) => {
                            promptDrafts.set(actionId, e.target.value);
                            setActionSavedPrompt(m, actionId, 'pose', e.target.value);
                            state.dirty = true;
                            stateManager.notify('prompt-input');
                        },
                    }),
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
                                prompt: getActionSavedPrompt(m, actionId, 'pose') || promptDrafts.get(actionId) || '',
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
        (() => {
            const canServerBase = !state.busy && state.rigSource === 'server' && Boolean(state.selectedMascotId);
            const canServer = canServerBase && actionId !== 'idle';
            const canBatchMotion = canServerBase && checkedIds.length > 0;
            const cacheInfo = state.cachedMotionSources?.[actionId] || {};
            const hasCache = Boolean(cacheInfo.hasVideo || cacheInfo.hasGrid);
            const checkedCachedIds = checkedIds.filter((id) => Boolean(
                state.cachedMotionSources?.[id]?.hasVideo || state.cachedMotionSources?.[id]?.hasGrid,
            ));
            const motionProv = el('select', {
                id: 'motion-provider-select',
                onChange: (e) => {
                    state.motionProvider = e.target.value;
                    stateManager.notify('motion-provider');
                },
            },
                el('option', { value: 'comfyui' }, 'ComfyUI (MiniMax H3 R2V・参照動画 / 無料)'),
                el('option', { value: 'comfyui-i2v' }, 'ComfyUI (MiniMax H3 I2V/FL2V・ポーズ間補間 / 無料)'),
                el('option', { value: 'gemini-omni' }, 'Gemini Omni 動画生成（Paid API / 9:16 推奨）'),
                el('option', { value: 'gemini' }, 'Gemini 4×2 シート一括生成（高速試作）'),
                el('option', { value: 'local' }, 'ローカル合成（テスト用・無料）'),
            );
            motionProv.value = state.motionProvider || 'gemini-omni';
            const isComfyR2v = motionProv.value === 'comfyui';
            const isComfyI2v = motionProv.value === 'comfyui-i2v';
            const isComfyMotion = isComfyR2v || isComfyI2v;

            const staticPoseEntries = Object.entries(acts).filter(([, a]) => a?.kind !== 'sequence');
            const mcfg = getActionMotionConfig(m, actionId);
            const startPoseSelect = el('select', {
                id: 'motion-start-pose-select',
                onChange: (e) => {
                    state.motionStartActionId = e.target.value;
                    setActionMotionConfig(m, actionId, { startActionId: e.target.value });
                    state.dirty = true;
                    stateManager.notify('motion-pose-config');
                },
            }, ...staticPoseEntries.map(([id, a]) => el('option', { value: id }, `${a?.label || id} (${id})`)));
            startPoseSelect.value = staticPoseEntries.some(([id]) => id === mcfg.startActionId)
                ? mcfg.startActionId
                : (staticPoseEntries[0]?.[0] || 'idle');

            const endPoseSelect = el('select', {
                id: 'motion-end-pose-select',
                onChange: (e) => {
                    state.motionEndActionId = e.target.value;
                    setActionMotionConfig(m, actionId, { endActionId: e.target.value });
                    state.dirty = true;
                    stateManager.notify('motion-pose-config');
                },
            },
                el('option', { value: '' }, '指定なし（I2V: 始点から自由に発展）'),
                el('option', { value: 'same' }, '始点と同じ（FL2V: 元のポーズへ戻る）'),
                ...staticPoseEntries.map(([id, a]) => el('option', { value: id }, `FL2V 終点: ${a?.label || id} (${id})`)),
            );
            endPoseSelect.value = mcfg.endActionId || '';

            const resSelect = el('select', {
                id: 'motion-resolution-select',
                onChange: (e) => { state.motionVideoResolution = e.target.value; },
            },
                el('option', { value: '720p' }, isComfyMotion ? '標準（WF既定 0.4MP・推奨）' : '720p（推奨・~$0.07/秒）'),
                el('option', { value: '1080p' }, isComfyMotion ? '高精細（0.8MP・VRAM 多）' : '1080p（高精細・~$0.104/秒）'),
                el('option', { value: '360p' }, isComfyMotion ? '軽量（0.25MP・高速試作）' : '360p（軽量ドラフト・~$0.023/秒）'),
            );
            resSelect.value = state.motionVideoResolution || '720p';

            const ratioSelect = el('select', {
                id: 'motion-ratio-select',
                onChange: (e) => { state.motionVideoAspectRatio = e.target.value; },
            },
                el('option', { value: '9:16' }, '9:16 縦長（全身高精細・推奨）'),
                el('option', { value: '16:9' }, '16:9 横長'),
            );
            ratioSelect.value = state.motionVideoAspectRatio || '9:16';

            const extractSelect = el('select', {
                id: 'motion-extract-mode-select',
                onChange: (e) => { state.motionVideoExtractMode = e.target.value; },
            },
                el('option', { value: 'auto' }, '自動判定（walk=ループ / その他・ポーズ遷移=動作区間）'),
                el('option', { value: 'loop' }, '1 周期ループ自動検出'),
                el('option', { value: 'oneshot' }, '動作区間を等間隔抽出'),
            );
            extractSelect.value = state.motionVideoExtractMode || 'auto';

            const videoUploadInput = el('input', {
                type: 'file',
                accept: 'video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov,.mkv',
                onChange: (e) => {
                    const f = e.target.files?.[0];
                    e.target.value = '';
                    if (f) {
                        actions.importMotionVideoFile(f, {
                            actionId,
                            label: curAct.label || actionId,
                            videoFrames: state.motionVideoFrames,
                            videoExtractMode: state.motionVideoExtractMode,
                            startSec: state.motionStartSec,
                            endSec: state.motionEndSec,
                        });
                    }
                },
            });

            return el('div', { className: 'pane-section' },
                el('div', { className: 'divider' }),
                el('h2', { className: 'pane-heading' }, '動的モーション（パラパラアニメ）'),
                el('p', { className: 'sub-note' }, isComfyI2v
                    ? 'ローカル ComfyUI（API_video_minimax_h3_i2v.json）で始点ポーズから発展（I2V）、または始点→終点ポーズ間を滑らかに補間（FL2V・例: 立つ→座る）します。'
                    : isComfyR2v
                        ? 'ローカル ComfyUI（API_video_minimax_h3_r2v.json / <Picture 1> 参照）で無料生成します。生成動画はローカル保存され、コマ数や区間を何度でも再抽出できます。'
                        : '歩く・くるっと回転・ジャンプ等を専用シートへ分離保存します。生成動画はローカル保存され、再調整時は API 再課金なしで再生成できます。'),
                el('label', { className: 'field-label' }, '生成方式', motionProv),
                isComfyI2v
                    ? el('div', { className: 'field-grid' },
                        el('label', { className: 'field-label' }, '始点ポーズ (Picture 1)', startPoseSelect),
                        el('label', { className: 'field-label' }, '終点ポーズ (Picture 2・任意)', endPoseSelect),
                    )
                    : null,
                el('div', { className: 'field-label-row' },
                    el('label', { className: 'field-label', for: 'motion-prompt-input' }, '動的モーション生成プロンプト（保存対応）'),
                    el('button', {
                        id: 'open-motion-prompt-dialog-btn',
                        type: 'button',
                        className: 'btn-quiet btn-compact',
                        disabled: state.busy || !Object.hasOwn(acts, actionId),
                        onClick: () => actions.openPromptDialog({ mode: 'motion', actionId }),
                    }, '詳細・AI相談'),
                ),
                el('textarea', {
                    id: 'motion-prompt-input',
                    rows: '3',
                    maxlength: '8000',
                    placeholder: ['walk', 'spin', 'jump'].includes(actionId)
                        ? '空欄時はプリセット既定プロンプトを使用（右の「詳細・AI相談」で既定文の読込や LLM 相談ができます）'
                        : '例: 杖を振って光の魔法を放つ（右の「詳細・AI相談」で Cloud/ローカル LLM と英語プロンプトを作成できます）',
                    value: getActionSavedPrompt(m, actionId, 'motion'),
                    onInput: (e) => {
                        setActionSavedPrompt(m, actionId, 'motion', e.target.value);
                        state.dirty = true;
                        stateManager.notify('prompt-input');
                    },
                }),
                el('div', { className: 'field-grid' },
                    el('label', { className: 'field-label' }, '比率', ratioSelect),
                    el('label', { className: 'field-label' }, '解像度', resSelect),
                ),
                el('div', { className: 'field-grid' },
                    el('label', { className: 'field-label' }, '抽出コマ数',
                        el('input', {
                            type: 'number',
                            min: '4',
                            max: '24',
                            value: state.motionVideoFrames || 12,
                            onChange: (e) => { state.motionVideoFrames = Math.max(4, Math.min(24, Math.round(e.target.valueAsNumber || 12))); },
                        })),
                    el('label', { className: 'field-label' }, isComfyMotion ? '秒数 (2〜15・空=5s)' : '秒数 (3〜10・空=自動)',
                        el('input', {
                            type: 'number',
                            min: isComfyMotion ? '2' : '3',
                            max: isComfyMotion ? '15' : '10',
                            placeholder: isComfyMotion ? '既定 (5s)' : '自動 (3〜4s)',
                            value: state.motionVideoDuration || '',
                            onChange: (e) => { state.motionVideoDuration = e.target.value.trim(); },
                        })),
                ),
                el('label', { className: 'field-label' }, '動画フレーム抽出方式', extractSelect),
                el('div', { className: 'field-grid' },
                    el('label', { className: 'field-label' }, '開始秒 (任意)',
                        el('input', {
                            type: 'number',
                            min: '0',
                            step: '0.1',
                            placeholder: '0.0',
                            value: state.motionStartSec || '',
                            onChange: (e) => { state.motionStartSec = e.target.value.trim(); },
                        })),
                    el('label', { className: 'field-label' }, '終了秒 (任意)',
                        el('input', {
                            type: 'number',
                            min: '0.1',
                            step: '0.1',
                            placeholder: '末尾',
                            value: state.motionEndSec || '',
                            onChange: (e) => { state.motionEndSec = e.target.value.trim(); },
                        })),
                ),
                el('button', {
                    id: 'ai-generate-motion-btn',
                    type: 'button',
                    className: 'btn-primary btn-block',
                    disabled: !(canBatchMotion || canServer),
                    onClick: () => {
                        const commonParams = {
                            provider: motionProv.value,
                            videoAspectRatio: ratioSelect.value,
                            videoResolution: resSelect.value,
                            videoDuration: state.motionVideoDuration || undefined,
                            videoFrames: state.motionVideoFrames || 12,
                            videoExtractMode: extractSelect.value,
                            startSec: state.motionStartSec || undefined,
                            endSec: state.motionEndSec || undefined,
                            reuseRaw: false,
                        };
                        if (checkedIds.length > 0) {
                            actions.startMotionActionsBatch({
                                actionIds: checkedIds,
                                ...commonParams,
                            });
                            return;
                        }
                        actions.startAiJob({
                            kind: 'generate-motion-action',
                            actionId,
                            label: curAct.label || actionId,
                            prompt: getActionSavedPrompt(m, actionId, 'motion') || '',
                            ...(isComfyI2v
                                ? {
                                    startActionId: startPoseSelect.value || 'idle',
                                    endActionId: endPoseSelect.value || '',
                                }
                                : {}),
                            ...commonParams,
                        });
                    },
                }, checkedIds.length > 0
                    ? `選択中のモーション（${checkedIds.length}件）を順に動的生成`
                    : `「${curAct.label || actionId}」を動的モーション生成`),
                el('button', {
                    id: 'ai-reuse-motion-btn',
                    type: 'button',
                    className: 'btn-quiet btn-block',
                    disabled: checkedIds.length > 0
                        ? (!canServerBase || checkedCachedIds.length === 0)
                        : (!canServer || !hasCache),
                    onClick: () => {
                        if (checkedIds.length > 0) {
                            actions.startMotionActionsBatch({
                                actionIds: checkedCachedIds,
                                provider: motionProv.value,
                                videoFrames: state.motionVideoFrames || 12,
                                videoExtractMode: extractSelect.value,
                                startSec: state.motionStartSec || undefined,
                                endSec: state.motionEndSec || undefined,
                                reuseRaw: true,
                            });
                            return;
                        }
                        actions.startAiJob({
                            kind: 'generate-motion-action',
                            actionId,
                            label: curAct.label || actionId,
                            provider: cacheInfo.hasVideo
                                ? (isComfyMotion ? motionProv.value : 'gemini-omni')
                                : 'gemini',
                            videoFrames: state.motionVideoFrames || 12,
                            videoExtractMode: extractSelect.value,
                            startSec: state.motionStartSec || undefined,
                            endSec: state.motionEndSec || undefined,
                            reuseRaw: true,
                        });
                    },
                }, checkedIds.length > 0
                    ? (checkedCachedIds.length > 0
                        ? `選択中の保存済み動画から順に再生成（${checkedCachedIds.length}件・API 不要）`
                        : '選択中に保存済みローカル動画がありません')
                    : (hasCache
                        ? `保存済み${cacheInfo.hasVideo ? 'ローカル動画' : '生シート'}から再生成（API 不要）`
                        : '保存済みローカル動画から再生成（未保存）')),
                el('label', { className: `file-btn btn-block ${!canServer ? 'disabled' : ''}` }, videoUploadInput, '自作動画 / Google Flow 動画から取り込み (MP4/WebM)'),
                state.selectedMascotId && state.rigSource === 'server'
                    ? el('a', {
                        className: 'file-btn btn-block',
                        href: getExportVideoKitUrl(state.selectedMascotId, ['walk', 'spin', 'jump'], ratioSelect.value),
                        download: `${state.selectedMascotId}_video_kit.zip`,
                    }, '外部ツール用プロンプト＆立ち絵キット (ZIP) を保存')
                    : null,
            );
        })(),
    );

    rightPane.append(
        actionHeader,
        inspectorTabBar,
        activeInspectorTab === 'generate' ? generatePanel : settingsPanel,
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
    const sheetEntries = m.sheets && typeof m.sheets === 'object' ? Object.entries(m.sheets) : [];
    const sequenceActionCount = actionEntries.filter(([, act]) => act?.kind === 'sequence').length;
    rightPane.append(
        el('div', { className: 'pane-section' },
            el('h2', { className: 'pane-heading' }, 'アセット仕様サマリ'),
            el('p', { className: 'sub-note' }, `主シート: ${sizeObj.width || '?'}×${sizeObj.height || '?'} (scale=${sheetScale})`),
            el('p', { className: 'sub-note' }, `シート総数: ${Math.max(1, sheetEntries.length)} 枚 / 動的アクション: ${sequenceActionCount} 件`),
            el('p', { className: 'sub-note' }, `リージョン総数: ${Object.keys(m.regions || {}).length}`),
            el('p', { className: 'sub-note' }, `口パク順序: ${lipFrames}`),
            el('button', {
                id: 'open-sheet-dialog-btn',
                type: 'button',
                className: 'btn-quiet btn-block',
                onClick: () => sheetDialog.open(state),
            }, 'パーツシート確認（複数シート切替）'),
        ),
        el('div', { className: 'pane-section' },
            el('div', { className: 'divider' }),
            el('h2', { className: 'pane-heading' }, 'Publish＆ZIP 配布パッケージ'),
            el('button', {
                type: 'button',
                className: 'btn-primary btn-block',
                disabled: state.busy || !state.selectedMascotId,
                onClick: () => actions.publishRig(),
            }, 'サーバーのマスコットへ保存 / Publish'),
            state.selectedMascotId && state.rigSource === 'server'
                ? el('a', {
                    id: 'export-zip-btn',
                    className: 'file-btn btn-block',
                    href: getExportSlotRigZipUrl(state.selectedMascotId),
                    download: `${state.selectedMascotId}_slot_rig.zip`,
                }, 'ZIP パッケージを Export（全シート一括）')
                : null,
            el('button', {
                type: 'button',
                className: 'btn-quiet btn-block',
                onClick: () => downloadBlob(new Blob([JSON.stringify(m, null, 4)], { type: 'application/json' }), 'slot_rig.json'),
            }, 'slot_rig.json のみダウンロード（互換）'),
            state.sheetBlob
                ? el('button', {
                    type: 'button',
                    className: 'btn-quiet btn-block',
                    onClick: () => downloadBlob(state.sheetBlob, 'character_sheet.png'),
                }, 'character_sheet.png のみダウンロード（互換）')
                : state.sheetImageUrl
                    ? el('a', {
                        className: 'file-btn btn-block',
                        href: state.sheetImageUrl,
                        download: 'character_sheet.png',
                    }, 'character_sheet.png のみダウンロード（互換）')
                    : null,
        ),
    );
}
