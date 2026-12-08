import { getActionSavedPrompt, setActionSavedPrompt } from './state.js';

export function setupFinalPosePromptDialog(stateManager, previewPrompt) {
    const dialog = document.getElementById('final-pose-prompt-dialog');
    const title = document.getElementById('final-pose-prompt-title');
    const body = document.getElementById('final-pose-prompt-body');
    const status = document.getElementById('final-pose-prompt-status');
    const reset = document.getElementById('final-pose-prompt-reset');
    const apply = document.getElementById('final-pose-prompt-apply');
    let context;

    function updateApply() {
        apply.disabled = !context?.ready || !body.value.trim();
    }

    body.addEventListener('input', () => {
        context.useDefault = false;
        updateApply();
    });
    reset.addEventListener('click', () => {
        body.value = context.defaultPrompt;
        context.useDefault = true;
        updateApply();
    });
    apply.addEventListener('click', () => {
        if (apply.disabled || stateManager.state.manifest !== context.manifest) return;
        const { manifest, actionId, useDefault } = context;
        setActionSavedPrompt(manifest, actionId, 'poseFinal', useDefault ? '' : body.value);
        stateManager.state.dirty = true;
        dialog.close();
        stateManager.notify('final-pose-prompt-applied');
    });

    return {
        async open(actionId) {
            if (dialog.open) return;
            const { manifest, actionPromptDrafts } = stateManager.state;
            const action = manifest?.actions?.[actionId];
            if (!action) return;

            const opening = { manifest, actionId, ready: false };
            context = opening;
            title.textContent = (action.label || actionId) + ' の最終ポーズプロンプト';
            body.value = '';
            body.disabled = true;
            reset.disabled = true;
            updateApply();
            status.textContent = '最終プロンプトを読み込んでいます…';
            dialog.showModal();

            const pose = getActionSavedPrompt(manifest, actionId, 'pose') || actionPromptDrafts.get(actionId) || '';
            try {
                const { prompt } = await previewPrompt({ actionId, prompt: pose });
                if (context !== opening || !dialog.open) return;
                opening.defaultPrompt = prompt;
                const savedFinalPrompt = getActionSavedPrompt(manifest, actionId, 'poseFinal');
                opening.useDefault = !savedFinalPrompt;
                body.value = savedFinalPrompt || prompt;
                opening.ready = true;
                body.disabled = false;
                reset.disabled = false;
                updateApply();
                status.textContent = '';
                body.focus();
            } catch (error) {
                if (context === opening && dialog.open) status.textContent = error.message;
            }
        },
    };
}
