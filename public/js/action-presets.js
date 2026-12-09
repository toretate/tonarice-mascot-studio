export const ACTION_PRESET_GROUPS = [
    {
        label: 'あいさつ',
        presets: [
            { id: 'wave', label: '手を振る', motion: { swayAmp: 1.15, hopAmp: 0.5, freq: 1.3 } },
            { id: 'welcome', label: '出迎える', motion: { swayAmp: 0.85, hopAmp: 0, freq: 1.0 } },
        ],
    },
    {
        label: '聞く・応答する',
        presets: [
            { id: 'listen', label: '話を聞く', motion: { swayAmp: 0.5, hopAmp: 0, freq: 0.8 } },
            { id: 'acknowledge', label: '了解する', motion: { swayAmp: 0.75, hopAmp: 0.5, freq: 1.05 } },
            { id: 'think', label: '考える', motion: { swayAmp: 0.55, hopAmp: 0, freq: 0.8 } },
            { id: 'wait', label: '少し待ってもらう', motion: { swayAmp: 0.6, hopAmp: 0, freq: 0.9 } },
        ],
    },
    {
        label: '説明・案内',
        presets: [
            { id: 'explain', label: '説明する', motion: { swayAmp: 0.95, hopAmp: 0, freq: 1.15 } },
            { id: 'point', label: '指差し', motion: { swayAmp: 0.7, hopAmp: 0, freq: 1.0 } },
        ],
    },
    {
        label: '気持ちを伝える',
        presets: [
            { id: 'thank', label: 'お礼を言う', motion: { swayAmp: 0.65, hopAmp: 0, freq: 0.9 } },
            { id: 'apologize', label: '謝る', motion: { swayAmp: 0.4, hopAmp: 0, freq: 0.75 } },
            { id: 'encourage', label: '応援する', motion: { swayAmp: 1.05, hopAmp: 1.5, freq: 1.25 } },
            { id: 'cheer', label: '喜びバンザイ', motion: { swayAmp: 1.3, hopAmp: 3.5, freq: 1.4 } },
        ],
    },
];

export const MOTION_ACTION_PRESET_LIST = [
    { id: 'walk', label: '歩く（右向き）', kind: 'sequence', motion: { swayAmp: 0, hopAmp: 0, freq: 1.0, breathAmp: 0 } },
    { id: 'spin', label: '回転する（くるっと1回転）', kind: 'sequence', motion: { swayAmp: 0, hopAmp: 0, freq: 1.0, breathAmp: 0 } },
    { id: 'jump', label: 'ジャンプする', kind: 'sequence', motion: { swayAmp: 0, hopAmp: 0, freq: 1.0, breathAmp: 0 } },
];

export const MOTION_PRESET_PROMPTS = {
    walk: 'The first and last frames show the exact same 2D anime character facing right on a pure flat #FFFFFF white background. Animate the character walking briskly and cheerfully in place facing strictly to the right in side profile, like a smooth looping walk cycle. Keep the character centered in the frame without translating forward; only legs, arms, hair, skirt, and wings move in a steady natural walking rhythm that returns smoothly to the exact final pose. CRITICAL: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, outfit, chest badge, and shoes completely identical. Camera is 100% locked and static (no zoom, no pan, no tilt). Pure solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO text, and NO watermarks. Silent video with no audio or music. Keep the full body from hat to shoes inside the frame at all times.',
    spin: 'The first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background. Animate this character performing ONE true, lively, natural human 360-degree twirl spin in place, like a happy idol or dancer spinning around once (NOT a stiff figurine on a turntable, and NOT turning halfway and reversing back). Use expressive, natural arm choreography rather than keeping the arms stiffly down at her sides, following this exact single continuous counterclockwise rotation (as seen from above):\n1) 0.0s-0.5s: From the front pose, knees soften slightly in a playful wind-up while she draws both hands lightly inward toward her chest and starts turning toward viewer\'s RIGHT (front-right 3/4 view).\n2) 0.5s-1.2s: She passes clearly through a RIGHT-FACING side profile (nose and face pointing strictly toward the RIGHT edge of the image, wings behind her to the left), gracefully opening both arms outward near shoulder/waist height for balance as she pivots into a full pure BACK view facing straight away from the camera with skirt, hair, and wings flaring outward with centrifugal motion.\n3) 1.2s-2.2s: Continuing the EXACT SAME rotational direction without reversing, she keeps her arms gracefully extended for balance as she turns out of the back view into a clear LEFT-FACING side profile (nose and face pointing strictly toward the LEFT edge of the image, wings behind her to the right), then front-left 3/4 view.\n4) 2.2s-3.0s: She steps smoothly back to facing front with arms opening cheerfully before softly lowering to her sides, plants both feet softly, hair and skirt settle, returning cleanly to the exact final standing front pose with a cheerful smile.\nCRITICAL ANTI-REVERSE RULE: The turn MUST show BOTH a clear right-facing side profile (facing the right edge) in the first half AND a clear left-facing side profile (facing the left edge) in the second half. NEVER turn 180 degrees to the back and reverse back through the same side. CRITICAL CONSISTENCY: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, outfit, chest badge, and shoes completely identical throughout. Camera is 100% locked and static (zero zoom, zero pan, zero tilt). Pure flat solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO props, NO text, and NO watermarks. Silent video with no audio or music. Full body from top of hat to bottom of shoes remains completely inside the frame at all times.',
    jump: 'The first and last frames show the exact same standing 2D anime character on a pure flat #FFFFFF white background. Animate this character performing one cheerful vertical jump in place while facing the camera. Start from the standing pose, bend knees into a brief crouch anticipation with arms pulled back, spring joyfully straight upward raising both arms with hair, skirt, and wings fluttering, land softly with a cushioned knee bend, and return cleanly to the exact final standing pose. CRITICAL: Keep the exact 2D anime illustration style, crisp line art, face, hairstyle, hat, wings, outfit, chest badge, and shoes completely identical. Camera is 100% locked and static (no zoom, no pan, no tilt). Pure solid #FFFFFF white background with NO floor, NO shadows, NO reflections, NO stage, NO text, and NO watermarks. Silent video with no audio or music. Full body from top of hat to bottom of shoes remains completely inside the frame even at the highest apex of the jump.',
};

/** プリセット ID と生成方式に応じた既定モーションプロンプトを返す（ComfyUI R2V=6セクション、I2V/FL2V=公式 base ガイド形式）。 */
export function getPresetMotionPrompt(actionId, targetEngine = 'comfyui', { hasLastFrame = true, durationSec = 5 } = {}) {
    const raw = MOTION_PRESET_PROMPTS[actionId] || '';
    if (!raw) return '';
    const prefix = 'The first and last frames show the exact same ';
    const bodyDesc = raw.startsWith(prefix) ? raw.slice(prefix.length) : raw;
    if (targetEngine === 'comfyui-i2v') {
        const durStr = Number(durationSec || 5).toFixed(2);
        const instruction = hasLastFrame
            ? `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the ${durStr}-second mark of the target video.`
            : 'For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.';
        return [
            instruction,
            '',
            `integrated_multimodal_description: [Shot 1] 2D-animated, crisp anime illustration style, the character begins in the exact appearance, outfit, framing, and pure flat solid #FFFFFF white background established by ${hasLastFrame ? 'Picture 1' : '<Picture 1>'}. The camera holds a static shot with zero zoom, zero pan, zero tilt, and zero camera shake, keeping the full body completely inside the frame with no floor, no shadows, no text, and no watermarks. ${bodyDesc}`,
            '',
            'overall_soundscape: N/A',
            '',
            'non_diegetic_music: N/A',
        ].join('\n');
    }
    if (targetEngine === 'comfyui') {
        return [
            'subject_definitions:',
            '<Subject 1> is the 2D anime character in <Picture 1>, preserving her exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, and proportions.',
            '<Picture 1> is the opening and ending reference frame anchor of [Shot 1], showing <Subject 1> in full body centered on a pure flat solid #FFFFFF white background.',
            '',
            'summary:',
            `[keyframe completion + reference generation] The target video shows <Subject 1> performing '${actionId}' in place on a pure flat #FFFFFF white background in a single static shot, beginning from and returning cleanly to the standing pose anchored by <Picture 1>.`,
            '',
            'retention_analysis:',
            '<Subject 1> (appears in [Shot 1]): fully_preserved - <Subject 1>\'s exact 2D anime illustration style, crisp line art, face, hairstyle, outfit, accessories, colors, and proportions from <Picture 1> are fully retained throughout.',
            '<Picture 1> ([Shot 1] first and final frame anchor): fully_preserved - [Shot 1] begins from <Picture 1>\'s standing pose, framing, scale, and pure flat #FFFFFF white background, and settles cleanly back into <Picture 1>\'s pose and composition at the end.',
            '',
            'detailed_description:',
            'The target video is in a crisp 2D-animated anime illustration style on a pure flat solid #FFFFFF white background with completely flat even lighting, zero floor, zero shadows, zero reflections, zero text, and zero watermarks.',
            `[Shot 1] The camera holds a static shot throughout the entire video with zero zoom, zero pan, zero tilt, and zero camera shake. The shot begins from <Picture 1>, framing <Subject 1> in full body from head to shoes centered on the pure flat #FFFFFF white background. ${bodyDesc} Keep <Subject 1>\'s entire body completely inside the frame at all times, settling cleanly back into the exact standing pose, scale, and composition established by <Picture 1> at the end of the shot.`,
            '',
            'overall_soundscape:',
            'N/A',
            '',
            'non_diegetic_music:',
            'N/A',
        ].join('\n');
    }
    return raw;
}

export function createActionSlot(label, motion = { swayAmp: 1.15, hopAmp: 3.5, freq: 1.3 }) {
    return {
        label,
        baseRegion: 'base',
        mouthSet: 'auto',
        motion: { breathAmp: 1.0, ...motion },
        alignMetrics: { ecc: 1.0, inliers: 0 },
    };
}
