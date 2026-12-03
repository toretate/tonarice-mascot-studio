const element = (id) => document.getElementById(id);
const mascotSelect = element('mascot');
const nameInput = element('mascot-name');
const imageInput = element('image-file');
const stage = element('image-stage');
const preview = element('preview');
const cropInputs = ['x', 'y', 'width', 'height'].map((key) => element('crop-' + key));
const saveButton = element('save');
const downloadButton = element('download');
const status = element('status');

let mascots = [];
let source;
let crop;
let dragStart;
let imageRequest = 0;
let operationId;
let listReady = false;
let saving = false;
let imageLoading = false;

function announce(message, isError = false) {
    status.textContent = message;
    status.classList.toggle('error', isError);
}

function updateControls() {
    mascotSelect.disabled = !listReady || saving;
    element('reload').disabled = saving;
    nameInput.disabled = saving;
    imageInput.disabled = saving;
    element('crop').disabled = saving || imageLoading;
    saveButton.disabled = !listReady || saving || imageLoading || !source || (!mascotSelect.value && !nameInput.value.trim());
    downloadButton.hidden = !source;
    downloadButton.disabled = saving || imageLoading;
}

async function request(url, options) {
    const response = await fetch(url, { credentials: 'same-origin', ...options });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.success !== true) {
        if (response.status === 401) element('login').hidden = false;
        throw new Error(data.message || data.statusMessage || ('通信に失敗しました（HTTP ' + response.status + '）。'));
    }
    return data;
}

function activeOutfit(mascot) {
    const outfits = mascot?.assets?.outfits ?? [];
    return outfits.find((outfit) => outfit.id === mascot?.currentOutfitId) ?? outfits[0];
}

function selectedMascot() {
    return mascots.find((mascot) => mascot.id === mascotSelect.value);
}

function clearImage() {
    imageRequest++;
    imageLoading = false;
    source = crop = dragStart = operationId = undefined;
    imageInput.value = '';
    preview.hidden = true;
    element('empty-image').hidden = false;
    element('crop').hidden = true;
    updateControls();
}

async function showImage(url, heading) {
    const requestNumber = ++imageRequest;
    imageLoading = true;
    updateControls();
    const image = new Image();
    image.src = url;
    try {
        await image.decode();
        if (requestNumber !== imageRequest) return;
        source = image;
        const scale = Math.min(1, 1200 / Math.max(image.naturalWidth, image.naturalHeight));
        preview.width = Math.max(1, Math.round(image.naturalWidth * scale));
        preview.height = Math.max(1, Math.round(image.naturalHeight * scale));
        preview.hidden = false;
        element('empty-image').hidden = true;
        element('crop').hidden = false;
        resetCrop();
        announce(heading);
    } catch {
        if (requestNumber === imageRequest) announce('画像を開けませんでした。', true);
    } finally {
        if (requestNumber === imageRequest) {
            imageLoading = false;
            updateControls();
        }
    }
}

async function selectMascot() {
    element('new-mascot').hidden = !!mascotSelect.value;
    clearImage();
    const mascot = selectedMascot();
    const storedPath = activeOutfit(mascot)?.path || mascot?.avatar;
    const imagePath = typeof storedPath === 'string' && storedPath.startsWith('mascots/') ? '/' + storedPath : storedPath;
    if (typeof imagePath === 'string' && (imagePath.startsWith('/mascots/') || imagePath.startsWith('data:image/'))) {
        await showImage(imagePath, '現在の立ち絵を開きました。');
    } else {
        announce('画像を開くか、プレビュー欄にドロップしてください。');
    }
}

async function loadMascots(selectId = mascotSelect.value) {
    listReady = false;
    updateControls();
    try {
        const result = await request('/api/mascots');
        mascots = result.mascots;
        const initial = new Option('新規作成', '');
        const choices = mascots.map((mascot) => new Option(mascot.name || mascot.id, mascot.id));
        mascotSelect.replaceChildren(initial, ...choices);
        mascotSelect.value = mascots.some((mascot) => mascot.id === selectId) ? selectId : '';
        listReady = true;
        element('login').hidden = true;
        await selectMascot();
        return true;
    } catch (error) {
        announce(error.message, true);
        return false;
    } finally {
        updateControls();
    }
}

function drawCrop() {
    const scaleX = preview.width / source.naturalWidth;
    const scaleY = preview.height / source.naturalHeight;
    const x = crop.x * scaleX;
    const y = crop.y * scaleY;
    const width = crop.width * scaleX;
    const height = crop.height * scaleY;
    const context = preview.getContext('2d');
    context.clearRect(0, 0, preview.width, preview.height);
    context.drawImage(source, 0, 0, preview.width, preview.height);
    context.beginPath();
    context.rect(0, 0, preview.width, preview.height);
    context.rect(x, y, width, height);
    context.fillStyle = 'rgba(29, 23, 45, 0.42)';
    context.fill('evenodd');
    context.lineWidth = 2;
    context.strokeStyle = '#9469ef';
    context.strokeRect(x, y, width, height);
}

function setCrop(x, y, width, height) {
    crop = { x, y, width, height };
    operationId = undefined;
    cropInputs.forEach((input, index) => { input.value = [x, y, width, height][index]; });
    drawCrop();
    updateControls();
}

function resetCrop() {
    if (source) setCrop(0, 0, source.naturalWidth, source.naturalHeight);
}

function limit(value, min, max) {
    return Math.min(max, Math.max(min, Math.round(value)));
}

function changeCrop() {
    const values = cropInputs.map((input) => input.valueAsNumber);
    if (!source || !values.every(Number.isFinite)) return;
    const x = limit(values[0], 0, source.naturalWidth - 1);
    const y = limit(values[1], 0, source.naturalHeight - 1);
    setCrop(x, y, limit(values[2], 1, source.naturalWidth - x), limit(values[3], 1, source.naturalHeight - y));
}

function point(event) {
    const bounds = preview.getBoundingClientRect();
    return {
        x: limit((event.clientX - bounds.left) * source.naturalWidth / bounds.width, 0, source.naturalWidth),
        y: limit((event.clientY - bounds.top) * source.naturalHeight / bounds.height, 0, source.naturalHeight)
    };
}

function dragCrop(event) {
    if (dragStart?.pointerId !== event.pointerId) return;
    const end = point(event);
    const width = Math.abs(end.x - dragStart.x);
    const height = Math.abs(end.y - dragStart.y);
    if (width && height) setCrop(Math.min(end.x, dragStart.x), Math.min(end.y, dragStart.y), width, height);
}

async function openFile(file) {
    if (!file || saving) return;
    if (!['image/png', 'image/webp', 'image/jpeg'].includes(file.type)) {
        announce('PNG、WebP、JPEG のいずれかを選んでください。', true);
        return;
    }
    const url = URL.createObjectURL(file);
    try {
        await showImage(url, file.name);
    } finally {
        URL.revokeObjectURL(url);
    }
}

function createOutput() {
    const canvas = document.createElement('canvas');
    canvas.width = crop.width;
    canvas.height = crop.height;
    canvas.getContext('2d').drawImage(source, crop.x, crop.y, crop.width, crop.height, 0, 0, crop.width, crop.height);
    return new Promise((resolve, reject) => {
        canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('PNG 画像を作れませんでした。')), 'image/png');
    });
}

async function saveOutfit() {
    if (saveButton.disabled) return;
    saving = true;
    updateControls();
    announce('共有フォルダに保存しています。');
    try {
        const current = activeOutfit(selectedMascot());
        operationId ??= crypto.randomUUID();
        const body = new FormData();
        body.set('operationId', operationId);
        body.set('mascotId', mascotSelect.value);
        body.set('name', nameInput.value);
        body.set('expectedOutfitId', current?.id ?? '');
        body.set('expectedOutfitPath', current?.path ?? '');
        body.set('image', await createOutput(), 'outfit.png');
        const result = await request('/api/mascots/browser-outfit', { method: 'POST', body });
        if (await loadMascots(result.mascotId)) {
            announce('保存しました。tonarice を読み直すと新しい立ち絵が表示されます。');
        } else {
            announce('保存しました。一覧を再読み込みしてください。');
        }
    } catch (error) {
        announce(error.message, true);
    } finally {
        saving = false;
        updateControls();
    }
}

mascotSelect.addEventListener('change', selectMascot);
element('reload').addEventListener('click', () => loadMascots());
nameInput.addEventListener('input', () => {
    operationId = undefined;
    updateControls();
});
imageInput.addEventListener('change', () => {
    const file = imageInput.files[0];
    imageInput.value = '';
    openFile(file);
});
stage.addEventListener('dragover', (event) => {
    event.preventDefault();
    if (!saving) stage.classList.add('dragging');
});
stage.addEventListener('dragleave', () => stage.classList.remove('dragging'));
stage.addEventListener('drop', (event) => {
    event.preventDefault();
    stage.classList.remove('dragging');
    openFile(event.dataTransfer.files[0]);
});
preview.addEventListener('pointerdown', (event) => {
    if (!source || saving || imageLoading || event.button !== 0 || dragStart) return;
    dragStart = { ...point(event), pointerId: event.pointerId };
    preview.setPointerCapture(event.pointerId);
});
preview.addEventListener('pointermove', dragCrop);
preview.addEventListener('pointerup', (event) => {
    dragCrop(event);
    if (dragStart?.pointerId === event.pointerId) dragStart = undefined;
});
preview.addEventListener('lostpointercapture', () => { dragStart = undefined; });
for (const input of cropInputs) input.addEventListener('change', changeCrop);
element('reset-crop').addEventListener('click', resetCrop);
saveButton.addEventListener('click', saveOutfit);
downloadButton.addEventListener('click', async () => {
    if (!source || saving || imageLoading) return;
    try {
        const url = URL.createObjectURL(await createOutput());
        const link = document.createElement('a');
        link.href = url;
        link.download = 'tonarice-outfit.png';
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (error) {
        announce(error.message, true);
    }
});
loadMascots();
