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

export function createActionSlot(label, motion = { swayAmp: 1.15, hopAmp: 3.5, freq: 1.3 }) {
    return {
        label,
        baseRegion: 'base',
        mouthSet: 'auto',
        motion: { breathAmp: 1.0, ...motion },
        alignMetrics: { ecc: 1.0, inliers: 0 },
    };
}
