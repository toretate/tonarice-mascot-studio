/** 中央とインスペクタの境界をポインター・キーボードで動かす。 */
export function setupInspectorResize(workspace, handle, inspector) {
    if (!workspace || !handle || !inspector) return;
    const stage = workspace.querySelector('.pane-stage');
    const storageKey = 'mascot-studio.inspector-width';
    const minimum = 240;
    const maximum = 720;
    let preferred = 328;
    let drag;

    try {
        const saved = Number(localStorage.getItem(storageKey));
        if (saved >= minimum && saved <= maximum) preferred = saved;
    } catch {
        // ストレージを利用できない環境でも、現在の画面では調整できる。
    }

    function limit() {
        return Math.max(minimum, Math.min(maximum, stage.offsetWidth + inspector.offsetWidth - 280));
    }

    function apply(width) {
        if (!handle.offsetWidth) return;
        const max = limit();
        const value = Math.round(Math.min(max, Math.max(minimum, width)));
        workspace.style.setProperty('--inspector-width', `${value}px`);
        handle.setAttribute('aria-valuemin', String(minimum));
        handle.setAttribute('aria-valuemax', String(max));
        handle.setAttribute('aria-valuenow', String(value));
        handle.setAttribute('aria-valuetext', `${value} ピクセル`);
        return value;
    }

    function remember() {
        try {
            localStorage.setItem(storageKey, String(preferred));
        } catch {
            // 幅の調整自体は維持する。
        }
    }

    handle.addEventListener('pointerdown', (event) => {
        if (drag || !event.isPrimary || event.button !== 0) return;
        drag = { id: event.pointerId, x: event.clientX, width: inspector.getBoundingClientRect().width };
        handle.setPointerCapture(event.pointerId);
        handle.focus({ preventScroll: true });
        workspace.classList.add('inspector-resizing');
        event.preventDefault();
    });
    handle.addEventListener('pointermove', (event) => {
        if (drag?.id !== event.pointerId) return;
        preferred = apply(drag.width + drag.x - event.clientX) ?? preferred;
    });
    handle.addEventListener('lostpointercapture', (event) => {
        if (drag?.id !== event.pointerId) return;
        drag = null;
        workspace.classList.remove('inspector-resizing');
        remember();
    });
    handle.addEventListener('keydown', (event) => {
        const current = inspector.getBoundingClientRect().width;
        const step = event.shiftKey ? 48 : 16;
        const widths = { ArrowLeft: current + step, ArrowRight: current - step, Home: minimum, End: limit() };
        if (!Object.hasOwn(widths, event.key)) return;
        event.preventDefault();
        preferred = apply(widths[event.key]) ?? preferred;
        remember();
    });

    new ResizeObserver(() => apply(preferred)).observe(workspace);
    apply(preferred);
}
