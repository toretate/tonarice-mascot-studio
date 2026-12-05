import { isEmotionMissingParts } from './state.js';

function button(label, onClick, className = 'btn-quiet') {
    const element = document.createElement('button');
    element.type = 'button';
    element.className = className;
    element.textContent = label;
    element.addEventListener('click', onClick);
    return element;
}

export function createEmotionGalleryView(containerEl, stateManager, actions) {
    const { state } = stateManager;
    const header = document.createElement('div');
    header.className = 'emotion-gallery-header';
    const summary = document.createElement('span');
    const generateAll = button('未作成をまとめて AI 生成', () => {
        actions.startEmotionsBatch({ provider: state.aiProvider });
    });
    const reextractAll = button('保存済み AI 画像から再抽出（API 不要）', () => {
        actions.startAiJob({ kind: 'reextract-emotions' });
    });
    header.append(summary, generateAll, reextractAll);

    const grid = document.createElement('div');
    grid.className = 'emotion-gallery-grid';
    const empty = document.createElement('p');
    empty.className = 'emotion-gallery-header';
    empty.textContent = 'Step 1 でリグを初期化するか、バンドルを読み込んでください。';
    containerEl.append(empty, header, grid);

    const cards = new Map();
    let timer = null;

    function createCard(id) {
        const element = document.createElement('article');
        element.className = 'emotion-gallery-card';
        const preview = button('', () => {
            state.selectedEmotion = id;
            stateManager.notify('select-emotion');
        }, 'emotion-gallery-preview');
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 180;
        canvas.setAttribute('aria-hidden', 'true');
        const label = document.createElement('span');
        const badge = document.createElement('span');
        badge.className = 'emotion-gallery-badge';
        preview.append(canvas, label, badge);
        const controls = document.createElement('div');
        controls.className = 'toolbar-cluster';
        const edit = button('編集', () => actions.editGalleryEmotion(id));
        const generate = button('生成', () => actions.startAiJob({
            kind: 'generate-emotion',
            emotionId: id,
            label: state.manifest.emotions[id].label || id,
            provider: state.aiProvider,
        }));
        controls.append(edit, generate);
        element.append(preview, controls);
        element.addEventListener('click', (event) => {
            if (!event.target.closest('button')) preview.click();
        });
        element.addEventListener('dblclick', (event) => {
            if (!controls.contains(event.target)) actions.editGalleryEmotion(id);
        });
        return { element, preview, label, badge, generate, ctx: canvas.getContext('2d') };
    }

    function draw() {
        const now = performance.now();
        for (const [id, { ctx }] of cards) {
            actions.drawGalleryEmotion(ctx, id, now);
        }
    }

    function syncTimer() {
        const shouldDraw = state.stageView === 'gallery' && state.rigLoaded && !document.hidden && cards.size > 0;
        if (shouldDraw && timer === null) {
            draw();
            timer = setInterval(draw, 100);
        } else if (!shouldDraw && timer !== null) {
            clearInterval(timer);
            timer = null;
        }
    }

    function update(_state, reason) {
        if (state.stageView !== 'gallery' || !state.rigLoaded) {
            empty.hidden = state.rigLoaded;
            header.hidden = grid.hidden = !state.rigLoaded;
            syncTimer();
            return;
        }

        const emotions = state.manifest?.emotions || {};
        for (const [id, card] of cards) {
            if (!Object.hasOwn(emotions, id)) {
                card.element.remove();
                cards.delete(id);
            }
        }

        empty.hidden = true;
        header.hidden = grid.hidden = false;
        const canGenerate = !state.busy && state.rigSource === 'server' && Boolean(state.selectedMascotId);
        let missing = 0;
        for (const [id, emotion] of Object.entries(emotions)) {
            if (!cards.has(id)) {
                const card = createCard(id);
                cards.set(id, card);
                grid.append(card.element);
            }
            const card = cards.get(id);
            const incomplete = isEmotionMissingParts(state.manifest, id);
            if (incomplete) missing++;
            const generating = state.batchQueue?.kind === 'generate-emotion' && state.batchQueue.currentId === id;
            const selected = state.selectedEmotion === id;
            card.element.classList.toggle('selected', selected);
            card.preview.setAttribute('aria-pressed', String(selected));
            card.label.textContent = `${emotion?.label || id} (${id})`;
            card.badge.dataset.status = generating ? 'generating' : incomplete ? 'missing' : 'ready';
            card.badge.textContent = generating ? '生成中' : incomplete ? '未作成' : '作成済';
            card.generate.disabled = !canGenerate;
        }

        summary.textContent = `作成済 ${cards.size - missing} / 全 ${cards.size} 件（未作成 ${missing} 件）`;
        generateAll.disabled = !canGenerate || missing === 0;
        reextractAll.disabled = !canGenerate;
        if (reason?.startsWith('toggle-') || reason === 'job-finished') {
            if (!document.hidden && timer !== null) draw();
        }
        syncTimer();
    }

    stateManager.subscribe(update);
    document.addEventListener('visibilitychange', syncTimer);
    update();
}
