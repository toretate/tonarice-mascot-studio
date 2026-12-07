"""動的モーションアクション（パラパラアニメ型）の仮デモビルダー。"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..body_rig import CANVAS_H, CANVAS_W
from ..errors import InvalidInputError
from ..image_io import load_validated_rgba, save_png_atomic
from ..motion_action import (
    DEFAULT_MOTION_IMAGE_MODEL,
    MOTION_ACTION_PRESETS,
    detect_loop_cycle,
    extract_frames_from_video,
    generate_motion_sheet_gemini,
    generate_motion_sheet_local,
    normalize_sequence_frames,
    pack_motion_action_sequence,
    remove_frame_backgrounds,
    select_active_motion_frames,
    split_sprite_grid,
)
from ..motion_video_provider import (
    DEFAULT_MOTION_VIDEO_MODEL,
    MOTION_VIDEO_PRESETS,
    SUPPORTED_OMNI_ASPECT_RATIOS,
    SUPPORTED_OMNI_RESOLUTIONS,
    export_external_video_prompt_kit,
    generate_motion_video_gemini_omni,
)
from ..slot_ai_pipeline import _norm_face_rect, _restore_canvas_from_base_region
from ..slot_rig_editor import _load_raw_regions, load_rig_manifest


def _png_to_data_uri(png_path: Path) -> str:
    """PNG ファイルを data URI 文字列へ変換する。"""
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _measure_standing_reference(
    orig_1024: np.ndarray,
    manifest: dict[str, Any],
) -> tuple[int, tuple[int, int]]:
    """基準立ち絵から目標身長と接地アンカー座標を算出する。"""
    ys, _ = np.where(orig_1024[:, :, 3] > 20)
    if len(ys) > 0:
        ref_height = int(ys.max() - ys.min() + 1)
    else:
        ref_height = int(round(CANVAS_H * 0.88))

    ga = manifest.get("groundAnchor") or {}
    gx = int(ga.get("x", CANVAS_W // 2))
    gy = int(ga.get("y", CANVAS_H - 23))
    return ref_height, (gx, gy)


def _render_motion_cell_card(
    item: dict[str, Any],
    *,
    canvas_w: int,
    canvas_h: int,
    ground_y: int,
    label: str,
    card_w: int = 160,
    card_h: int = 212,
) -> np.ndarray:
    """正規化済み 1 コマを市松模様・足元ライン・頭頂ライン付きの視覚確認カードへ描画する。"""
    frame = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    box = item["canvasPos"]
    patch = item["patch"]
    ph, pw = patch.shape[:2]
    x1, y1 = max(0, int(box["x"])), max(0, int(box["y"]))
    x2, y2 = min(canvas_w, x1 + pw), min(canvas_h, y1 + ph)
    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = patch[: y2 - y1, : x2 - x1]

    header_h = 22
    draw_h = card_h - header_h
    resized = cv2.resize(frame, (card_w, draw_h), interpolation=cv2.INTER_AREA)

    yy = np.arange(draw_h, dtype=np.int32)[:, None] // 12
    xx = np.arange(card_w, dtype=np.int32)[None, :] // 12
    bg = np.empty((draw_h, card_w, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (246, 243, 245)
    bg[~even] = (232, 227, 231)

    sa = resized[:, :, 3:4].astype(np.float32) / 255.0
    comp = np.clip(
        resized[:, :, :3].astype(np.float32) * sa + bg.astype(np.float32) * (1.0 - sa),
        0,
        255,
    ).astype(np.uint8)

    # 頭頂ライン（青）と基準接地ライン（緑）を描画して整列ズレを一目で確認できるようにする
    sy_scale = draw_h / float(canvas_h)
    top_line_y = max(0, min(draw_h - 1, int(round(item["headTopY"] * sy_scale))))
    ground_line_y = max(0, min(draw_h - 1, int(round(ground_y * sy_scale))))
    cv2.line(comp, (0, top_line_y), (card_w - 1, top_line_y), (235, 130, 55), 1)
    cv2.line(comp, (0, ground_line_y), (card_w - 1, ground_line_y), (60, 175, 85), 1)

    footer = np.full((header_h, card_w, 3), (48, 32, 29), dtype=np.uint8)
    cv2.putText(footer, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([comp, footer])


def build_motion_contact_sheet(
    out_path: Path,
    action_frames_map: dict[str, tuple[str, list[dict[str, Any]]]],
    *,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
    ground_y: int = 1257,
) -> Path:
    """全アクションの連番コマを 1 枚の視覚確認コンタクトシート PNG へ出力する。"""
    if not action_frames_map:
        raise InvalidInputError("コンタクトシート出力対象のアクションがありません。")

    max_cols = max(len(frames) for _, frames in action_frames_map.values())
    card_w, card_h = 160, 212
    gap = 6
    row_blocks: list[np.ndarray] = []

    for aid, (label, frames) in action_frames_map.items():
        row_h = card_h + 28
        row_w = max_cols * card_w + max(0, max_cols - 1) * gap
        row_img = np.full((row_h, row_w, 3), 255, dtype=np.uint8)
        cv2.putText(
            row_img,
            f"{aid} ({len(frames)} frames) - blue: headTopY / green: groundAnchor",
            (4, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (48, 32, 29),
            1,
            cv2.LINE_AA,
        )
        for idx, item in enumerate(frames):
            card = _render_motion_cell_card(
                item,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                ground_y=ground_y,
                label=f"#{idx + 1} top={item['headTopY']}",
                card_w=card_w,
                card_h=card_h,
            )
            x1 = idx * (card_w + gap)
            row_img[28 : 28 + card_h, x1 : x1 + card_w] = card
        row_blocks.append(row_img)

    total_w = max(r.shape[1] for r in row_blocks)
    padded_rows: list[np.ndarray] = []
    for r in row_blocks:
        if r.shape[1] < total_w:
            pad = np.full((r.shape[0], total_w - r.shape[1], 3), 255, dtype=np.uint8)
            r = np.hstack([r, pad])
        padded_rows.append(r)
        padded_rows.append(np.full((10, total_w, 3), 255, dtype=np.uint8))

    header = np.full((46, total_w, 3), 255, dtype=np.uint8)
    cv2.putText(
        header,
        "TONARICE DYNAMIC MOTION ACTION CONTACT SHEET",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (48, 32, 29),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "Per-Action Dedicated Sprite Sheet + Head-Top Bubble Tracking + Ground Anchor Alignment",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (110, 88, 82),
        1,
        cv2.LINE_AA,
    )
    sheet = np.vstack([header, *padded_rows[:-1]])
    save_png_atomic(out_path, sheet)
    return out_path


def _filter_idle_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """仮デモ HTML の待機 SlotRig 表示用に既存の正面リグ情報を整える。"""
    emotions = manifest.get("emotions") or {}
    preferred = ["normal", "neutral", "joy", "amusement", "surprise", "embarrassment", "anger", "sadness"]
    selected_emotions: dict[str, Any] = {}
    for eid in preferred:
        if eid in emotions:
            selected_emotions[eid] = emotions[eid]
    if not selected_emotions:
        for eid, emeta in list(emotions.items())[:6]:
            selected_emotions[eid] = emeta

    needed_regions: set[str] = {"base"}
    for emeta in selected_emotions.values():
        for slot_key in ("eye_open", "eye_close", "mouth_close", "mouth_open2", "mouth_open", "face_tint"):
            rname = emeta.get(slot_key)
            if rname:
                needed_regions.add(rname)

    all_regions = manifest.get("regions") or {}
    filtered_regions = {k: v for k, v in all_regions.items() if k in needed_regions}

    return {
        "name": manifest.get("name", "Mascot"),
        "canvas": manifest.get("canvas", {"width": CANVAS_W, "height": CANVAS_H}),
        "faceRect": _norm_face_rect(manifest.get("faceRect"), CANVAS_W, CANVAS_H),
        "groundAnchor": manifest.get("groundAnchor", {"x": CANVAS_W // 2, "y": CANVAS_H - 23}),
        "lipSyncDefault": manifest.get("lipSyncDefault", {"includeClose": False, "frames": ["open2", "open"]}),
        "sheetSize": manifest.get("sheetSize", {"width": 2048, "height": 2048}),
        "emotions": selected_emotions,
        "regions": filtered_regions,
    }


def build_motion_demo_html(
    out_dir: Path,
    *,
    idle_manifest: dict[str, Any],
    idle_sheet_path: Path,
    motion_manifest: dict[str, Any],
    action_sheet_paths: dict[str, Path],
) -> Path:
    """既存正面 SlotRig と動的パラパラアクションを統合検証できる単体 HTML デモを生成する。"""
    idle_sheet_uri = _png_to_data_uri(idle_sheet_path)
    action_sheet_uris = {aid: _png_to_data_uri(path) for aid, path in action_sheet_paths.items()}
    payload = {
        "idleRig": idle_manifest,
        "idleSheetUri": idle_sheet_uri,
        "motion": motion_manifest,
        "actionSheetUris": action_sheet_uris,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    manifest_pretty = json.dumps(motion_manifest, ensure_ascii=False, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>tonarice — 動的モーションアクション仮デモ</title>
<style>
  :root {{
    --bg: #f5f3f7;
    --panel: #ffffff;
    --ink: #29222d;
    --muted: #6f6477;
    --accent: #7a5af8;
    --accent-soft: #efeafe;
    --border: #e3dce8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif;
    background: var(--bg);
    color: var(--ink);
    display: flex;
    min-height: 100vh;
  }}
  .stage-column {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 18px;
    gap: 12px;
  }}
  .stage-title {{ text-align: center; }}
  .stage-title h1 {{ margin: 0 0 4px; font-size: 19px; }}
  .stage-title p {{ margin: 0; font-size: 12.5px; color: var(--muted); }}
  .stage-frame {{
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 14px 36px rgba(34, 24, 48, 0.14);
    border: 1px solid var(--border);
  }}
  canvas#stage {{
    display: block;
    max-width: 100%;
    height: auto;
  }}
  .status-bar {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    justify-content: center;
  }}
  .badge {{
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
  }}
  .badge.accent {{
    background: var(--accent-soft);
    border-color: #cfc3fc;
    color: #5437c6;
    font-weight: 600;
  }}
  .controls {{
    width: 390px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    padding: 16px;
    overflow-y: auto;
    max-height: 100vh;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .section {{
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    background: #fcfbfd;
  }}
  .section h2 {{
    margin: 0 0 8px;
    font-size: 12px;
    color: var(--muted);
    letter-spacing: 0.03em;
  }}
  .btn-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
  }}
  .btn-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }}
  button.ctrl {{
    padding: 7px 8px;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: #fff;
    color: var(--ink);
    font-size: 12px;
    cursor: pointer;
    transition: 0.12s;
  }}
  button.ctrl:hover {{ border-color: var(--accent); }}
  button.ctrl.active {{
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
    font-weight: 600;
  }}
  button.ctrl:disabled {{
    opacity: 0.45;
    cursor: not-allowed;
  }}
  .slider-row {{
    display: grid;
    grid-template-columns: 108px 1fr 48px;
    align-items: center;
    gap: 8px;
    font-size: 11.5px;
    margin-bottom: 6px;
  }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  label.check-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 5px;
    cursor: pointer;
  }}
  .modal {{
    position: fixed;
    inset: 0;
    background: rgba(24, 18, 32, 0.68);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    z-index: 9999;
  }}
  .modal.open {{ display: flex; }}
  .modal-card {{
    background: #fff;
    border-radius: 14px;
    width: 100%;
    max-width: 1120px;
    max-height: 90vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .modal-head {{
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .modal-body {{
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 12px;
    padding: 14px;
    overflow: auto;
  }}
  pre#manifestPre {{
    margin: 0;
    background: #f7f5fa;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-size: 11px;
    line-height: 1.45;
    overflow: auto;
    max-height: 580px;
  }}
</style>
</head>
<body>
<div class="stage-column">
  <div class="stage-title">
    <h1>動的モーションアクション仮デモ（{motion_manifest.get("name", "Mascot")}）</h1>
    <p>待機時は既存正面 SlotRig（瞬き・口パク・呼吸）、移動／回転／ジャンプは専用パラパラシートを切替再生</p>
  </div>
  <div class="stage-frame">
    <canvas id="stage" width="960" height="560"></canvas>
  </div>
  <div class="status-bar">
    <span class="badge accent" id="statusBadge">読み込み中...</span>
    <span class="badge" id="frameBadge">frame: -</span>
    <span class="badge" id="posBadge">x: 480</span>
  </div>
</div>

<div class="controls">
  <div class="section">
    <h2>1. モード・アクション切替</h2>
    <div class="btn-grid">
      <button class="ctrl active" id="mode_idle" onclick="setMode('idle')">待機（正面 SlotRig）</button>
      <button class="ctrl" id="mode_showcase" onclick="setMode('showcase')">おまかせデモ巡回</button>
      <button class="ctrl" id="mode_walk_right" onclick="setMode('walk_right')">歩く（右へ）</button>
      <button class="ctrl" id="mode_walk_left" onclick="setMode('walk_left')">歩く（左へ反転）</button>
      <button class="ctrl" id="mode_patrol" onclick="setMode('patrol')">往復パトロール</button>
      <button class="ctrl" id="mode_spin" onclick="setMode('spin')">回転する（スピン）</button>
      <button class="ctrl" id="mode_jump" onclick="setMode('jump')">ジャンプする</button>
      <button class="ctrl" onclick="centerMascot()">中央へ戻す</button>
    </div>
  </div>

  <div class="section">
    <h2>2. 待機リグ表情 &amp; アクション設定</h2>
    <div id="emotionRow" class="btn-grid-3" style="margin-bottom:8px;"></div>
    <label class="check-row"><input type="checkbox" id="chkIdleTalk" checked> 待機中に口パク</label>
    <label class="check-row"><input type="checkbox" id="chkSpinReverse"> 回転を反時計回りにする</label>
    <label class="check-row"><input type="checkbox" id="chkJumpLoop"> ジャンプを連続ループする</label>
    <label class="check-row"><input type="checkbox" id="chkShowBubble" checked> 頭上追従吹き出しを表示</label>
  </div>

  <div class="section">
    <h2>3. 再生・速度・コマ検査</h2>
    <div class="btn-grid-3" style="margin-bottom:8px;">
      <button class="ctrl" id="btnPlayPause" onclick="togglePlay()">一時停止</button>
      <button class="ctrl" onclick="stepFrame(-1)">1コマ戻す</button>
      <button class="ctrl" onclick="stepFrame(1)">1コマ進める</button>
    </div>
    <div class="slider-row"><span>再生 FPS</span><input type="range" id="fpsSlider" min="2" max="20" step="1" value="10"><span id="fpsVal">10</span></div>
    <div class="slider-row"><span>歩行速度 (px/s)</span><input type="range" id="speedSlider" min="40" max="320" step="10" value="150"><span id="speedVal">150</span></div>
    <label class="check-row"><input type="checkbox" id="chkOnion"> オニオンスキン（前コマ半透明）</label>
    <label class="check-row"><input type="checkbox" id="chkGuides"> 足元アンカー＆頭頂ライン表示</label>
  </div>

  <div class="section">
    <h2>4. ステージ背景</h2>
    <div class="btn-grid-3">
      <button class="ctrl active" id="bg_dark" onclick="setStageBg('dark')">ダーク</button>
      <button class="ctrl" id="bg_light" onclick="setStageBg('light')">ライト</button>
      <button class="ctrl" id="bg_checker" onclick="setStageBg('checker')">透過市松</button>
    </div>
  </div>

  <div class="section">
    <h2>5. アクション専用シート &amp; JSON 確認</h2>
    <div class="btn-grid" style="margin-bottom:8px;" id="inspectButtons"></div>
    <button class="ctrl" style="width:100%;" onclick="openSheetModal()">シート＆マニフェストを開く</button>
  </div>
</div>

<div class="modal" id="sheetModal" onclick="if(event.target===this)closeSheetModal()">
  <div class="modal-card">
    <div class="modal-head">
      <strong id="modalTitle">アクションシート確認</strong>
      <button class="ctrl" onclick="closeSheetModal()">閉じる</button>
    </div>
    <div class="modal-body">
      <div style="text-align:center;">
        <canvas id="sheetPreviewCanvas" width="560" height="560" style="max-width:100%;border:1px solid var(--border);border-radius:8px;background:#f4f1f8;"></canvas>
      </div>
      <pre id="manifestPre"></pre>
    </div>
  </div>
</div>

<script>
const DEMO = {payload_json};
const IDLE_RIG = DEMO.idleRig;
const MOTION = DEMO.motion;
const CW = (MOTION.canvas && MOTION.canvas.width) || 1024;
const CH = (MOTION.canvas && MOTION.canvas.height) || 1280;
const GROUND_ANCHOR = MOTION.groundAnchor || {{ x: CW / 2, y: CH - 23 }};

const stage = document.getElementById("stage");
const ctx = stage.getContext("2d");

const idleBuf = document.createElement("canvas");
idleBuf.width = CW;
idleBuf.height = CH;
const idleCtx = idleBuf.getContext("2d");

const idleSheetImg = new Image();
let idleSheetLoaded = false;
idleSheetImg.onload = () => {{ idleSheetLoaded = true; }};
idleSheetImg.src = DEMO.idleSheetUri;

const actionImages = {{}};
for (const [aid, uri] of Object.entries(DEMO.actionSheetUris || {{}})) {{
  const img = new Image();
  img.src = uri;
  actionImages[aid] = img;
}}

let currentMode = "idle";
let currentEmotion = IDLE_RIG.emotions && IDLE_RIG.emotions.normal
  ? "normal"
  : Object.keys(IDLE_RIG.emotions || {{}})[0] || "normal";
let stageBg = "dark";
let paused = false;
let manualFrameIdx = 0;
let inspectActionId = Object.keys(MOTION.actions || {{}})[0] || "";
let mascotX = stage.width * 0.5;
let patrolDir = 1;
let animElapsed = 0;
let lastTickMs = performance.now();

// おまかせデモ状態機械
let showcasePhase = 0;
let showcaseTimer = 0;
const SHOWCASE_STEPS = [
  {{ kind: "walk_right", duration: 2.3, bubble: "お散歩にいくよ〜！" }},
  {{ kind: "spin", duration: 1.2, bubble: "くるっとターン！" }},
  {{ kind: "jump", duration: 0.95, bubble: "わーい、ジャンプ！" }},
  {{ kind: "walk_left", duration: 2.3, bubble: "戻ってきたよ！" }},
  {{ kind: "idle", duration: 2.4, bubble: "今日もがんばろうね♪" }},
];

const BUBBLE_TEXTS = {{
  idle: "こんにちは！呼んだ？",
  walk_right: "てくてく散歩中〜",
  walk_left: "左にも行くよ〜",
  patrol: "パトロール中！",
  spin: "ぐるぐる〜！",
  jump: "ぴょーん！",
}};

document.getElementById("manifestPre").textContent = {json.dumps(manifest_pretty, ensure_ascii=False)};

const emotionRow = document.getElementById("emotionRow");
for (const [eid, emeta] of Object.entries(IDLE_RIG.emotions || {{}})) {{
  const btn = document.createElement("button");
  btn.className = "ctrl" + (eid === currentEmotion ? " active" : "");
  btn.id = "emo_" + eid;
  btn.textContent = emeta.label || eid;
  btn.onclick = () => {{
    currentEmotion = eid;
    for (const b of emotionRow.querySelectorAll("button")) b.classList.toggle("active", b.id === "emo_" + eid);
  }};
  emotionRow.appendChild(btn);
}}

const inspectButtons = document.getElementById("inspectButtons");
for (const [aid, ameta] of Object.entries(MOTION.actions || {{}})) {{
  const btn = document.createElement("button");
  btn.className = "ctrl" + (aid === inspectActionId ? " active" : "");
  btn.id = "insp_" + aid;
  btn.textContent = ameta.label || aid;
  btn.onclick = () => {{
    inspectActionId = aid;
    for (const b of inspectButtons.querySelectorAll("button")) b.classList.toggle("active", b.id === "insp_" + aid);
    drawInspectSheet();
  }};
  inspectButtons.appendChild(btn);
}}

const fpsSlider = document.getElementById("fpsSlider");
const speedSlider = document.getElementById("speedSlider");
fpsSlider.addEventListener("input", () => {{
  document.getElementById("fpsVal").textContent = fpsSlider.value;
}});
speedSlider.addEventListener("input", () => {{
  document.getElementById("speedVal").textContent = speedSlider.value;
}});

function hasAction(aid) {{
  return Boolean(MOTION.actions && MOTION.actions[aid] && MOTION.actions[aid].sequence && MOTION.actions[aid].sequence.frames.length);
}}

for (const [btnId, reqAct] of [
  ["mode_walk_right", "walk"],
  ["mode_walk_left", "walk"],
  ["mode_patrol", "walk"],
  ["mode_spin", "spin"],
  ["mode_jump", "jump"],
]) {{
  const b = document.getElementById(btnId);
  if (b && !hasAction(reqAct)) b.disabled = true;
}}

function getActionFps(mode) {{
  const map = {{ walk_right: "walk", walk_left: "walk", patrol: "walk", spin: "spin", jump: "jump" }};
  const aid = map[mode];
  const seqFps = aid && MOTION.actions && MOTION.actions[aid] && MOTION.actions[aid].sequence && MOTION.actions[aid].sequence.fps;
  return Number(seqFps) || (mode === "spin" ? 8 : 10);
}}

function setMode(mode) {{
  currentMode = mode;
  animElapsed = 0;
  manualFrameIdx = 0;
  showcasePhase = 0;
  showcaseTimer = 0;
  if (mode === "walk_left") patrolDir = -1;
  else if (mode === "walk_right") patrolDir = 1;
  for (const b of document.querySelectorAll("[id^='mode_']")) {{
    b.classList.toggle("active", b.id === "mode_" + mode);
  }}
  const presetFps = getActionFps(mode);
  fpsSlider.value = String(presetFps);
  document.getElementById("fpsVal").textContent = String(presetFps);
}}

function centerMascot() {{
  mascotX = stage.width * 0.5;
}}

function togglePlay() {{
  paused = !paused;
  document.getElementById("btnPlayPause").textContent = paused ? "再生" : "一時停止";
}}

function stepFrame(delta) {{
  if (!paused) togglePlay();
  manualFrameIdx += delta;
}}

function setStageBg(bg) {{
  stageBg = bg;
  for (const id of ["dark", "light", "checker"]) {{
    document.getElementById("bg_" + id).classList.toggle("active", id === bg);
  }}
}}

function openSheetModal() {{
  document.getElementById("sheetModal").classList.add("open");
  drawInspectSheet();
}}

function closeSheetModal() {{
  document.getElementById("sheetModal").classList.remove("open");
}}

function drawInspectSheet() {{
  const c = document.getElementById("sheetPreviewCanvas");
  const pctx = c.getContext("2d");
  pctx.clearRect(0, 0, c.width, c.height);
  const act = MOTION.actions && MOTION.actions[inspectActionId];
  const img = actionImages[inspectActionId];
  if (!act || !act.sequence || !img || !img.complete) return;
  const sw = act.sequence.sheetSize.width;
  const sh = act.sequence.sheetSize.height;
  document.getElementById("modalTitle").textContent =
    `${{act.label || inspectActionId}} (${{sw}}x${{sh}}, scale=${{act.sequence.sheetScale}}, ${{act.sequence.frames.length}}コマ)`;
  const scale = Math.min(c.width / sw, c.height / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  const ox = (c.width - dw) * 0.5;
  const oy = (c.height - dh) * 0.5;
  pctx.drawImage(img, 0, 0, sw, sh, ox, oy, dw, dh);
  pctx.strokeStyle = "#7a5af8";
  pctx.lineWidth = 1.5;
  pctx.font = "11px monospace";
  for (let i = 0; i < act.sequence.frames.length; i++) {{
    const r = act.sequence.frames[i].sheet;
    pctx.strokeRect(ox + r.x * scale, oy + r.y * scale, r.w * scale, r.h * scale);
    pctx.fillStyle = "#5437c6";
    pctx.fillText(`#${{i + 1}}`, ox + r.x * scale + 4, oy + r.y * scale + 13);
  }}
}}

function drawIdleSlotRig(nowMs) {{
  if (!idleSheetLoaded) return CW * 0.14;
  idleCtx.clearRect(0, 0, CW, CH);
  const drawReg = (rname) => {{
    if (!rname) return;
    const reg = IDLE_RIG.regions && IDLE_RIG.regions[rname];
    if (!reg) return;
    const s = reg.sheet;
    const c = reg.canvasPos;
    idleCtx.drawImage(idleSheetImg, s.x, s.y, s.w, s.h, c.x, c.y, c.w, c.h);
  }};

  drawReg("base");
  const em = (IDLE_RIG.emotions && (IDLE_RIG.emotions[currentEmotion] || IDLE_RIG.emotions.normal)) || null;
  if (em) {{
    drawReg(em.face_tint);
    const blinkCycle = (nowMs / 1000) % 3.8;
    const eyeClosed = blinkCycle > 3.56 && blinkCycle < 3.74;
    drawReg(eyeClosed ? (em.eye_close || em.eye_open) : em.eye_open);
    let mouthKey = "mouth_close";
    if (document.getElementById("chkIdleTalk").checked) {{
      const frames = (IDLE_RIG.lipSyncDefault && IDLE_RIG.lipSyncDefault.frames) || ["open2", "open"];
      const talkSeq = frames.map((k) => (k === "close" ? "mouth_close" : k === "open2" ? "mouth_open2" : "mouth_open"));
      mouthKey = talkSeq[Math.floor((nowMs / 1000) * 6.5) % talkSeq.length];
    }}
    drawReg(em[mouthKey] || em.mouth_open || em.mouth_close);
  }}

  const baseReg = IDLE_RIG.regions && IDLE_RIG.regions.base;
  return baseReg ? baseReg.canvasPos.y : CW * 0.14;
}}

function drawStageBackground() {{
  ctx.clearRect(0, 0, stage.width, stage.height);
  if (stageBg === "dark") {{
    const grad = ctx.createLinearGradient(0, 0, 0, stage.height);
    grad.addColorStop(0, "#1c1c2e");
    grad.addColorStop(1, "#272740");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, stage.width, stage.height);
    // デスクトップ風タスクバー
    ctx.fillStyle = "rgba(12, 12, 20, 0.72)";
    ctx.fillRect(0, stage.height - 44, stage.width, 44);
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.beginPath();
    ctx.moveTo(0, stage.height - 44);
    ctx.lineTo(stage.width, stage.height - 44);
    ctx.stroke();
  }} else if (stageBg === "light") {{
    const grad = ctx.createLinearGradient(0, 0, 0, stage.height);
    grad.addColorStop(0, "#eef3fb");
    grad.addColorStop(1, "#e2e9f5");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, stage.width, stage.height);
    ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
    ctx.fillRect(0, stage.height - 44, stage.width, 44);
    ctx.strokeStyle = "rgba(40, 50, 70, 0.12)";
    ctx.beginPath();
    ctx.moveTo(0, stage.height - 44);
    ctx.lineTo(stage.width, stage.height - 44);
    ctx.stroke();
  }} else {{
    const cell = 20;
    for (let y = 0; y < stage.height; y += cell) {{
      for (let x = 0; x < stage.width; x += cell) {{
        ctx.fillStyle = ((x / cell + y / cell) % 2 === 0) ? "#f3eff6" : "#e5dfeb";
        ctx.fillRect(x, y, cell, cell);
      }}
    }}
  }}
}}

function drawSpeechBubble(x, y, text) {{
  if (!text) return;
  ctx.save();
  ctx.font = "600 13px 'Segoe UI', 'Yu Gothic UI', sans-serif";
  const padX = 12;
  const textW = ctx.measureText(text).width;
  const bw = Math.max(96, textW + padX * 2);
  const bh = 32;
  const bx = Math.max(12, Math.min(stage.width - bw - 12, x - bw * 0.5));
  const by = Math.max(12, y - bh - 14);

  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#cfc3e6";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.roundRect(bx, by, bw, bh, 10);
  ctx.fill();
  ctx.stroke();

  const tailX = Math.max(bx + 14, Math.min(bx + bw - 14, x));
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.moveTo(tailX - 6, by + bh - 1);
  ctx.lineTo(tailX + 6, by + bh - 1);
  ctx.lineTo(tailX, by + bh + 8);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "#cfc3e6";
  ctx.beginPath();
  ctx.moveTo(tailX - 6, by + bh);
  ctx.lineTo(tailX, by + bh + 8);
  ctx.lineTo(tailX + 6, by + bh);
  ctx.stroke();

  ctx.fillStyle = "#29222d";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, bx + bw * 0.5, by + bh * 0.5 + 0.5);
  ctx.restore();
}}

function renderSequenceFrame(act, img, frameIdx, drawScale, ox, oy, flipX, alpha) {{
  if (!act || !act.sequence || !img || !img.complete) return;
  const f = act.sequence.frames[frameIdx];
  if (!f) return;
  const s = f.sheet;
  const c = f.canvasPos;
  ctx.save();
  ctx.globalAlpha = alpha;
  if (flipX) {{
    const anchorScreenX = ox + GROUND_ANCHOR.x * drawScale;
    ctx.translate(anchorScreenX * 2, 0);
    ctx.scale(-1, 1);
  }}
  ctx.drawImage(
    img,
    s.x, s.y, s.w, s.h,
    ox + c.x * drawScale,
    oy + c.y * drawScale,
    c.w * drawScale,
    c.h * drawScale
  );
  ctx.restore();
}}

function tick(nowMs) {{
  const dt = Math.min(0.05, Math.max(0, (nowMs - lastTickMs) / 1000));
  lastTickMs = nowMs;

  const fps = Number(fpsSlider.value) || 10;
  const speedPx = Number(speedSlider.value) || 150;
  let activeState = currentMode;
  let activeBubble = BUBBLE_TEXTS[currentMode] || "";

  if (currentMode === "showcase") {{
    const step = SHOWCASE_STEPS[showcasePhase % SHOWCASE_STEPS.length];
    activeState = step.kind;
    activeBubble = step.bubble;
    if (!paused) {{
      showcaseTimer += dt;
      if (showcaseTimer >= step.duration) {{
        showcaseTimer = 0;
        showcasePhase = (showcasePhase + 1) % SHOWCASE_STEPS.length;
        animElapsed = 0;
      }}
    }}
  }}

  if (!paused) {{
    animElapsed += dt;
  }}

  // ステージ上の立ち位置計算（1024x1280 -> 360px 相当高さへスケール）
  const stageHeightTarget = stage.height - 96;
  const drawScale = stageHeightTarget / CH;
  const groundScreenY = stage.height - 44;
  const oy = groundScreenY - GROUND_ANCHOR.y * drawScale;
  const marginX = 92;

  let seqActionId = null;
  let flipX = false;
  if (activeState === "walk_right") {{
    seqActionId = "walk";
    if (!paused) {{
      mascotX += speedPx * dt;
      if (mascotX > stage.width + marginX) mascotX = -marginX;
    }}
  }} else if (activeState === "walk_left") {{
    seqActionId = "walk";
    flipX = true;
    if (!paused) {{
      mascotX -= speedPx * dt;
      if (mascotX < -marginX) mascotX = stage.width + marginX;
    }}
  }} else if (activeState === "patrol") {{
    seqActionId = "walk";
    flipX = patrolDir < 0;
    if (!paused) {{
      mascotX += patrolDir * speedPx * dt;
      if (mascotX >= stage.width - marginX) {{
        mascotX = stage.width - marginX;
        patrolDir = -1;
      }} else if (mascotX <= marginX) {{
        mascotX = marginX;
        patrolDir = 1;
      }}
    }}
  }} else if (activeState === "spin") {{
    seqActionId = "spin";
  }} else if (activeState === "jump") {{
    seqActionId = "jump";
  }}

  drawStageBackground();

  const ox = mascotX - GROUND_ANCHOR.x * drawScale;
  let headTopCanvasY = 180;
  let frameText = "idle (SlotRig)";

  if (seqActionId && hasAction(seqActionId)) {{
    const act = MOTION.actions[seqActionId];
    const seq = act.sequence;
    const total = seq.frames.length;
    const effectiveFps = currentMode === "showcase" ? (Number(seq.fps) || fps) : fps;
    let rawIdx = paused ? manualFrameIdx : Math.floor(animElapsed * effectiveFps);

    if (seqActionId === "jump" && !document.getElementById("chkJumpLoop").checked && currentMode === "jump" && !paused) {{
      if (rawIdx >= total) {{
        setMode("idle");
        seqActionId = null;
      }}
    }}

    if (seqActionId) {{
      let idx = ((rawIdx % total) + total) % total;
      if (seqActionId === "spin" && document.getElementById("chkSpinReverse").checked) {{
        idx = (total - idx) % total;
      }}
      const img = actionImages[seqActionId];
      if (document.getElementById("chkOnion").checked && total > 1) {{
        const prevIdx = (idx - 1 + total) % total;
        renderSequenceFrame(act, img, prevIdx, drawScale, ox, oy, flipX, 0.28);
      }}
      renderSequenceFrame(act, img, idx, drawScale, ox, oy, flipX, 1.0);
      const curFrame = seq.frames[idx];
      headTopCanvasY = curFrame.headTopY;
      frameText = `${{seqActionId}} #${{idx + 1}}/${{total}}${{flipX ? " (反転)" : ""}}`;
    }}
  }}

  if (!seqActionId || !hasAction(seqActionId)) {{
    headTopCanvasY = drawIdleSlotRig(nowMs);
    // 24 帯メッシュ呼吸で待機ポーズを描画
    const strips = 24;
    const stripH = CH / strips;
    const sec = nowMs / 1000;
    for (let i = 0; i < strips; i++) {{
      const sy = i * stripH;
      const t = i / (strips - 1);
      const flex = Math.max(0, 1.0 - t);
      const dx = Math.sin(sec * Math.PI * 0.9) * 0.65 * (flex ** 1.35);
      const dy = -Math.sin(sec * 2.1) * 1.4 * flex;
      ctx.drawImage(
        idleBuf,
        0, sy, CW, stripH + 1,
        ox + dx * drawScale,
        oy + (sy + dy) * drawScale,
        CW * drawScale,
        (stripH + 1) * drawScale
      );
    }}
    frameText = `idle SlotRig (${{currentEmotion}})`;
  }}

  const headTopScreenY = oy + headTopCanvasY * drawScale;

  if (document.getElementById("chkGuides").checked) {{
    ctx.save();
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(mascotX - 40, groundScreenY);
    ctx.lineTo(mascotX + 40, groundScreenY);
    ctx.moveTo(mascotX, groundScreenY - 12);
    ctx.lineTo(mascotX, groundScreenY + 12);
    ctx.stroke();

    ctx.strokeStyle = "#3b82f6";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(mascotX - 52, headTopScreenY);
    ctx.lineTo(mascotX + 52, headTopScreenY);
    ctx.stroke();
    ctx.restore();
  }}

  if (document.getElementById("chkShowBubble").checked) {{
    drawSpeechBubble(mascotX, headTopScreenY, activeBubble);
  }}

  document.getElementById("statusBadge").textContent = `モード: ${{currentMode}}`;
  document.getElementById("frameBadge").textContent = frameText;
  document.getElementById("posBadge").textContent = `x: ${{Math.round(mascotX)}}px`;
  requestAnimationFrame(tick);
}}

requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    out_html = out_dir / "motion_action_demo.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _extract_cells_from_video_path(
    aid: str,
    vpath: Path,
    *,
    loop_mode: str,
    base_fps: int,
    video_frames: int,
    start_sec: float | None = None,
    end_sec: float | None = None,
    extract_mode: str = "auto",
) -> tuple[list[np.ndarray], int, dict[str, Any]]:
    """ローカル動画ファイルから ffmpeg 展開とループ／動作区間抽出を行い、セル配列と推奨 FPS を返す。"""
    raw_frames = extract_frames_from_video(
        vpath,
        max_fps=24.0,
        max_frames=240,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    target_cnt = max(4, int(video_frames))
    eff_fps = base_fps
    if target_cnt > 8:
        eff_fps = max(eff_fps, int(round(eff_fps * target_cnt / 8.0)))

    video_preset = MOTION_VIDEO_PRESETS.get(aid, {})
    resolved_mode = extract_mode
    if resolved_mode == "auto":
        resolved_mode = str(video_preset.get("extract_mode") or ("oneshot" if loop_mode == "oneshot" else "loop"))

    if resolved_mode == "oneshot":
        active_info = select_active_motion_frames(raw_frames, target_frames=target_cnt)
        cells = [raw_frames[i] for i in active_info["indices"]]
        print(
            f"[motion_demo] {aid}: video {len(raw_frames)}f -> active [{active_info['start']}..{active_info['end']}] ({len(cells)} frames)",
            flush=True,
        )
        return cells, eff_fps, {"mode": "oneshot", "sourceVideo": str(vpath), **active_info}

    max_p = len(raw_frames) - 1 if aid == "spin" else min(len(raw_frames) - 1, max(48, target_cnt * 4))
    min_p = min(max_p, max(target_cnt, len(raw_frames) // 2) if aid == "spin" else target_cnt)
    loop_info = detect_loop_cycle(
        raw_frames,
        min_period=min_p,
        max_period=max_p,
        target_frames=target_cnt,
    )
    cells = [raw_frames[i] for i in loop_info["indices"]]
    print(
        f"[motion_demo] {aid}: video {len(raw_frames)}f -> loop start={loop_info['start']} period={loop_info['period']} err={loop_info['loopError']}",
        flush=True,
    )
    return cells, eff_fps, {"mode": "loop", "sourceVideo": str(vpath), **loop_info}


def build_motion_action_demo(
    *,
    rig_dir: Path,
    out_dir: Path,
    actions: list[str],
    provider: str = "gemini",
    model: str | None = None,
    env_file: Path | None = None,
    reuse_raw: bool = False,
    video_specs: list[str] | None = None,
    video_frames: int = 12,
    video_aspect_ratio: str = "9:16",
    video_resolution: str = "720p",
    video_duration: int | None = None,
    video_prompt_override: str = "",
    video_extract_mode: str = "auto",
    video_generator: Any = None,
    remover: Any = None,
) -> dict[str, Any]:
    """動的モーションアクションの生成・正規化・専用シートパック・仮デモ HTML を構築する。"""
    manifest = load_rig_manifest(rig_dir)
    raw_regions = _load_raw_regions(rig_dir, manifest)
    orig_1024 = _restore_canvas_from_base_region(rig_dir, manifest, raw_regions)
    ref_height, ground_anchor = _measure_standing_reference(orig_1024, manifest)

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    actions_dir = out_dir / "actions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)

    video_map: dict[str, tuple[Path, float | None, float | None]] = {}
    for spec in video_specs or []:
        if "=" not in spec:
            raise InvalidInputError(f"--video は '<action_id>=<path>[@start:end]' 形式で指定してください: {spec}")
        aid, raw_target = spec.split("=", 1)
        raw_target = raw_target.strip()
        start_sec: float | None = None
        end_sec: float | None = None
        m = re.match(r"^(.+)@(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$", raw_target)
        if m:
            raw_target = m.group(1).strip()
            start_sec = float(m.group(2))
            end_sec = float(m.group(3))
        video_map[aid.strip()] = (Path(raw_target), start_sec, end_sec)

    target_actions = list(dict.fromkeys([*actions, *video_map.keys()]))
    motion_actions_meta: dict[str, Any] = {}
    action_sheet_paths: dict[str, Path] = {}
    contact_frames_map: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    saved_videos: dict[str, Path] = {}

    for aid in target_actions:
        preset = MOTION_ACTION_PRESETS.get(aid, {})
        label = str(preset.get("label", aid))
        fps = int(preset.get("fps", 10))
        loop_mode = str(preset.get("loop", "cycle"))
        anchor_mode = str(preset.get("anchor_mode", "ground"))
        center_mode = str(preset.get("center_mode", "body"))
        locomotion = dict(preset.get("locomotion") or {"vx": 0, "facing": "front", "allowMirror": False})
        cols = int(preset.get("cols", 4))
        rows = int(preset.get("rows", 2))

        if aid in video_map:
            vpath, start_sec, end_sec = video_map[aid]
            cells, fps, _ = _extract_cells_from_video_path(
                aid,
                vpath,
                loop_mode=loop_mode,
                base_fps=fps,
                video_frames=video_frames,
                start_sec=start_sec,
                end_sec=end_sec,
                extract_mode=video_extract_mode,
            )
            saved_videos[aid] = vpath
        elif provider == "gemini-omni":
            raw_video_path = raw_dir / f"{aid}_video.mp4"
            if reuse_raw and raw_video_path.is_file():
                print(f"[motion_demo] {aid}: reusing cached local video {raw_video_path}", flush=True)
            else:
                gen_fn = video_generator or generate_motion_video_gemini_omni
                video_model = model or DEFAULT_MOTION_VIDEO_MODEL
                print(
                    f"[motion_demo] {aid}: generating video via {video_model} ({video_aspect_ratio}, {video_resolution}, dur={video_duration or 'preset'}s)...",
                    flush=True,
                )
                _, vmeta = gen_fn(
                    orig_1024,
                    action_id=aid,
                    out_video_path=raw_video_path,
                    prompt_override=video_prompt_override,
                    model=video_model,
                    aspect_ratio=video_aspect_ratio,
                    resolution=video_resolution,
                    duration_sec=video_duration,
                    env_file=env_file,
                )
                print(
                    f"[motion_demo] {aid}: saved local video {raw_video_path} ({vmeta.get('bytes', 0)} bytes)",
                    flush=True,
                )
            saved_videos[aid] = raw_video_path
            cells, fps, _ = _extract_cells_from_video_path(
                aid,
                raw_video_path,
                loop_mode=loop_mode,
                base_fps=fps,
                video_frames=video_frames,
                extract_mode=video_extract_mode,
            )
        else:
            raw_grid_path = raw_dir / f"{aid}_grid_raw.png"
            if reuse_raw and raw_grid_path.is_file():
                grid_img = load_validated_rgba(raw_grid_path).bgra
            elif provider == "gemini":
                grid_img, used_model = generate_motion_sheet_gemini(
                    orig_1024,
                    action_id=aid,
                    model=model,
                    env_file=env_file,
                )
                print(f"[motion_demo] {aid}: generated via {used_model} ({grid_img.shape[1]}x{grid_img.shape[0]})")
                save_png_atomic(raw_grid_path, grid_img)
            elif provider == "local":
                grid_img = generate_motion_sheet_local(orig_1024, action_id=aid)
                save_png_atomic(raw_grid_path, grid_img)
            else:
                raise InvalidInputError(f"未対応のプロバイダです: {provider}")

            cells = split_sprite_grid(grid_img, cols=cols, rows=rows, trim_border_noise=True)

        print(f"[motion_demo] {aid}: removing backgrounds for {len(cells)} frames...", flush=True)
        clean_frames = remove_frame_backgrounds(cells, remover=remover)
        print(f"[motion_demo] {aid}: normalizing and packing sheet...", flush=True)
        normalized = normalize_sequence_frames(
            clean_frames,
            canvas_w=CANVAS_W,
            canvas_h=CANVAS_H,
            ground_anchor=ground_anchor,
            ref_height=ref_height,
            anchor_mode=anchor_mode,
            center_mode=center_mode,
        )
        sheet_path = actions_dir / f"{aid}_sheet.png"
        action_entry = pack_motion_action_sequence(
            sheet_path,
            aid,
            label,
            normalized,
            fps=fps,
            loop=loop_mode,
            locomotion=locomotion,
        )
        motion_actions_meta[aid] = action_entry
        action_sheet_paths[aid] = sheet_path
        contact_frames_map[aid] = (label, normalized)

    motion_manifest = {
        "schemaVersion": 1,
        "format": "tonarice_motion_action_demo_v1",
        "name": manifest.get("name", "Mascot"),
        "canvas": {"width": CANVAS_W, "height": CANVAS_H},
        "groundAnchor": {"x": ground_anchor[0], "y": ground_anchor[1]},
        "referenceHeight": ref_height,
        "actions": motion_actions_meta,
    }
    manifest_path = out_dir / "motion_manifest.json"
    manifest_path.write_text(json.dumps(motion_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    contact_path = build_motion_contact_sheet(
        out_dir / "motion_contact_sheet.png",
        contact_frames_map,
        canvas_w=CANVAS_W,
        canvas_h=CANVAS_H,
        ground_y=ground_anchor[1],
    )

    idle_manifest = _filter_idle_manifest(manifest)
    idle_sheet_path = rig_dir / str(manifest.get("sheetImage") or "character_sheet.png")
    html_path = build_motion_demo_html(
        out_dir,
        idle_manifest=idle_manifest,
        idle_sheet_path=idle_sheet_path,
        motion_manifest=motion_manifest,
        action_sheet_paths=action_sheet_paths,
    )

    return {
        "htmlPath": html_path,
        "contactPath": contact_path,
        "manifestPath": manifest_path,
        "actionSheets": action_sheet_paths,
        "savedVideos": saved_videos,
        "manifest": motion_manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="動的モーションアクション（パラパラアニメ型）仮デモビルダー")
    parser.add_argument(
        "--rig-dir",
        type=Path,
        default=Path("mascot-editor/workspace/mascot-709e50c5/slot_rig"),
        help="既存 SlotRig ディレクトリ",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("scratch/motion-action-demo"),
        help="出力先ディレクトリ",
    )
    parser.add_argument("--actions", type=str, default="walk,spin,jump", help="生成アクション（カンマ区切り）")
    parser.add_argument(
        "--provider",
        choices=("gemini", "gemini-omni", "local"),
        default="gemini",
        help="生成プロバイダ（gemini: スプライトシート / gemini-omni: 動画生成＋ローカル保存 / local: ローカル合成）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"モデル名（省略時は gemini={DEFAULT_MOTION_IMAGE_MODEL} / gemini-omni={DEFAULT_MOTION_VIDEO_MODEL}）",
    )
    parser.add_argument("--env-file", type=Path, default=Path("mascot-editor/.env.local"), help=".env ファイルパス")
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="保存済み raw/*_grid_raw.png または raw/*_video.mp4 から API 再課金なしで再ビルド",
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="外部動画・ユーザー自作動画から切り出す指定（<action_id>=<video_path>[@start:end]）",
    )
    parser.add_argument(
        "--video-frames",
        type=int,
        default=12,
        help="動画入力時に抽出するフレーム数（既定: 12）",
    )
    parser.add_argument(
        "--video-aspect-ratio",
        choices=SUPPORTED_OMNI_ASPECT_RATIOS,
        default="9:16",
        help="Gemini Omni 動画生成・外部キット書き出し時のアスペクト比（既定: 9:16）",
    )
    parser.add_argument(
        "--video-resolution",
        choices=SUPPORTED_OMNI_RESOLUTIONS,
        default="720p",
        help="Gemini Omni 動画生成時の解像度（既定: 720p）",
    )
    parser.add_argument(
        "--video-duration",
        type=int,
        default=None,
        help="Gemini Omni 動画生成時の秒数（3〜10 秒、省略時はプリセット値 4 秒）",
    )
    parser.add_argument(
        "--video-prompt-override",
        type=str,
        default="",
        help="Gemini Omni 動画生成プロンプトへの追加指示",
    )
    parser.add_argument(
        "--video-extract-mode",
        choices=("auto", "loop", "oneshot"),
        default="auto",
        help="動画フレーム抽出方式（auto: アクション種別から自動選択 / loop: 1周期検出 / oneshot: 動作区間抽出）",
    )
    parser.add_argument(
        "--export-video-kit",
        type=Path,
        default=None,
        help="有料 API 未契約ユーザー向けに Google Flow / Gemini Web 用リファレンス画像とプロンプト集を書き出して終了",
    )
    args = parser.parse_args()

    actions = [a.strip() for a in args.actions.split(",") if a.strip()]

    if args.export_video_kit is not None:
        manifest = load_rig_manifest(args.rig_dir)
        raw_regions = _load_raw_regions(args.rig_dir, manifest)
        orig_1024 = _restore_canvas_from_base_region(args.rig_dir, manifest, raw_regions)
        kit = export_external_video_prompt_kit(
            orig_1024,
            out_dir=args.export_video_kit,
            actions=actions,
            aspect_ratio=args.video_aspect_ratio,
        )
        print("Exported external video prompt kit:", kit["guidePath"], "ref:", kit["frontRefPath"])
        return

    resolved_model = args.model or (
        DEFAULT_MOTION_VIDEO_MODEL if args.provider == "gemini-omni" else DEFAULT_MOTION_IMAGE_MODEL
    )
    result = build_motion_action_demo(
        rig_dir=args.rig_dir,
        out_dir=args.out_dir,
        actions=actions,
        provider=args.provider,
        model=resolved_model,
        env_file=args.env_file if args.env_file.is_file() else None,
        reuse_raw=args.reuse_raw,
        video_specs=args.video,
        video_frames=args.video_frames,
        video_aspect_ratio=args.video_aspect_ratio,
        video_resolution=args.video_resolution,
        video_duration=args.video_duration,
        video_prompt_override=args.video_prompt_override,
        video_extract_mode=args.video_extract_mode,
    )
    print(
        "Built motion action demo:",
        result["htmlPath"],
        "contact:",
        result["contactPath"],
        "manifest:",
        result["manifestPath"],
    )


if __name__ == "__main__":
    main()
