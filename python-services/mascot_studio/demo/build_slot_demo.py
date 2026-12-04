"""Spine 互換スロットアタッチメント・プロトタイプデモビルダー。"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..image_io import load_validated_rgba, save_png_atomic
from ..slot_atlas_rig import build_slot_rig_from_demo, render_slot_rig_frame


def _to_data_uri(png_path: Path) -> str:
    """PNG ファイルをブラウザ埋め込み用 data URI へ変換する。"""
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_card(frame_bgra: np.ndarray, label: str, w: int = 290, h: int = 362) -> np.ndarray:
    """1024x1280 BGRA フレームを市松模様＋ラベル帯付き確認カードへ描画する。"""
    resized = cv2.resize(frame_bgra, (w, h), interpolation=cv2.INTER_AREA)
    yy = np.arange(h, dtype=np.int32)[:, None] // 14
    xx = np.arange(w, dtype=np.int32)[None, :] // 14
    bg = np.empty((h, w, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (249, 244, 245)
    bg[~even] = (238, 232, 236)
    sa = resized[:, :, 3:4].astype(np.float32) / 255.0
    comp = np.clip(resized[:, :, :3].astype(np.float32) * sa + bg.astype(np.float32) * (1.0 - sa), 0, 255).astype(np.uint8)
    cv2.rectangle(comp, (0, h - 28), (w, h), (48, 32, 29), -1)
    cv2.putText(comp, label, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return comp


def build_slot_contact_sheet(
    out_dir: Path,
    atlas_bgra: np.ndarray,
    rig_manifest: dict[str, Any],
) -> Path:
    """8 パネル（待機5感情＋瞬き＋随時アクション2種）の視覚確認シートを出力する。"""
    specs: list[tuple[str, dict[str, str]]] = [
        ("IDLE: NORMAL", {"action": "idle", "emotion": "normal", "eye_state": "open", "mouth_state": "open2"}),
        ("IDLE: JOY", {"action": "idle", "emotion": "joy", "eye_state": "open", "mouth_state": "open"}),
        ("IDLE: ANGER", {"action": "idle", "emotion": "anger", "eye_state": "open", "mouth_state": "open"}),
        ("IDLE: SAD", {"action": "idle", "emotion": "sad", "eye_state": "open", "mouth_state": "open"}),
        ("IDLE: SURPRISED", {"action": "idle", "emotion": "surprised", "eye_state": "open", "mouth_state": "open"}),
        ("IDLE: BLINK CLOSE", {"action": "idle", "emotion": "normal", "eye_state": "close", "mouth_state": "close"}),
        (
            "ACTION: WAVE + JOY",
            {
                "action": "wave" if "wave" in rig_manifest["actions"] else "idle",
                "emotion": "joy",
                "eye_state": "open",
                "mouth_state": "open",
            },
        ),
        (
            "ACTION: CHEER + JOY",
            {
                "action": "cheer" if "cheer" in rig_manifest["actions"] else "idle",
                "emotion": "joy",
                "eye_state": "open",
                "mouth_state": "open",
            },
        ),
    ]

    cards = [
        _render_card(render_slot_rig_frame(atlas_bgra, rig_manifest, **kw), title)
        for title, kw in specs
    ]
    cw, ch = cards[0].shape[1], cards[0].shape[0]
    gx = np.full((ch, 8, 3), 255, dtype=np.uint8)
    row1 = np.hstack([cards[0], gx, cards[1], gx, cards[2], gx, cards[3]])
    row2 = np.hstack([cards[4], gx, cards[5], gx, cards[6], gx, cards[7]])
    gy = np.full((10, row1.shape[1], 3), 255, dtype=np.uint8)
    header = np.full((56, row1.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(
        header,
        "SPINE-STYLE SLOT ATTACHMENT PROTOTYPE (ORIGINAL POSE PRESERVED)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (48, 32, 29),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        header,
        "1 Packed 2048x2048 Atlas + Head-Locked Action Slots + 5 Emotions (Eye/Mouth Independently Tracked)",
        (14, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (110, 85, 80),
        1,
        cv2.LINE_AA,
    )
    sheet = np.vstack([header, row1, gy, row2])
    out_path = out_dir / "slot_rig_contact_sheet.png"
    save_png_atomic(out_path, sheet)
    return out_path


def build_slot_demo_html(
    out_dir: Path,
    rig_manifest: dict[str, Any],
    atlas_png_path: Path,
    atlas_txt_path: Path,
) -> Path:
    """1 枚のパック済みアトラス＋.atlas 確認 UI 付きインタラクティブ HTML を出力する。"""
    atlas_uri = _to_data_uri(atlas_png_path)
    atlas_text = atlas_txt_path.read_text(encoding="utf-8")
    payload_json = json.dumps(
        {
            "rig": rig_manifest,
            "atlasDataUri": atlas_uri,
            "atlasText": atlas_text,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>tonarice — Spine型スロットアタッチメント・プロトタイプデモ</title>
<style>
  :root {{
    --bg: #f6f2f5;
    --panel: #ffffff;
    --ink: #30201d;
    --muted: #76615d;
    --accent: #e45d8b;
    --accent-soft: #fdecf2;
    --border: #e5dce0;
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
  .stage-wrap {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 18px;
    gap: 10px;
  }}
  .stage-header {{ text-align: center; }}
  .stage-header h1 {{ margin: 0 0 4px; font-size: 18px; }}
  .stage-header p {{ margin: 0; font-size: 12px; color: var(--muted); }}
  canvas#stage {{
    background-image:
      linear-gradient(45deg, #eee8ed 25%, transparent 25%),
      linear-gradient(-45deg, #eee8ed 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #eee8ed 75%),
      linear-gradient(-45deg, transparent 75%, #eee8ed 75%);
    background-size: 24px 24px;
    background-position: 0 0, 0 12px, 12px -12px, -12px 0;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(48, 32, 29, 0.08);
    max-width: 100%;
    height: auto;
  }}
  .status-row {{ display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }}
  .badge {{
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
  }}
  .badge.accent {{ background: var(--accent-soft); border-color: #f3c1d3; color: #9c2b56; font-weight: 600; }}
  .controls {{
    width: 392px;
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
    background: #fcfafb;
  }}
  .section h2 {{
    margin: 0 0 8px;
    font-size: 12px;
    color: var(--muted);
    letter-spacing: 0.03em;
  }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  button.ctrl {{
    padding: 7px 6px;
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
  label.check-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    margin-bottom: 5px;
    cursor: pointer;
  }}
  .slider-row {{
    display: grid;
    grid-template-columns: 104px 1fr 44px;
    align-items: center;
    gap: 8px;
    font-size: 11.5px;
    margin-bottom: 5px;
  }}
  input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
  .atlas-modal {{
    position: fixed;
    inset: 0;
    background: rgba(32, 22, 20, 0.65);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 9999;
    padding: 20px;
  }}
  .atlas-modal.open {{ display: flex; }}
  .atlas-card {{
    background: #fff;
    border-radius: 14px;
    max-width: 1100px;
    width: 100%;
    max-height: 92vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
  }}
  .atlas-head {{
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }}
  .atlas-body {{
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 12px;
    padding: 14px;
    overflow: auto;
  }}
  pre#atlasTextPre {{
    margin: 0;
    background: #f8f5f6;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-size: 11px;
    line-height: 1.45;
    overflow: auto;
    max-height: 620px;
  }}
</style>
</head>
<body>
<div class="stage-wrap">
  <div class="stage-header">
    <h1>Spine型スロットアタッチメント・プロトタイプ</h1>
    <p>元ポーズ維持のまま 1 枚のアトラス (`character_atlas.png`) から感情パッチ＆随時生成アクションを切り替えて合成</p>
  </div>
  <canvas id="stage" width="576" height="720"></canvas>
  <div class="status-row">
    <span class="badge accent" id="rigBadge">読み込み中...</span>
    <span class="badge" id="sizeBadge">表示: 100%</span>
  </div>
</div>

<div class="controls">
  <div class="section">
    <h2>1. 随時生成アクションスロット (元向き維持)</h2>
    <div id="actionGrid" class="btn-grid"></div>
  </div>

  <div class="section">
    <h2>2. 感情プリセット (目・口スロット切替)</h2>
    <div id="emotionGrid" class="btn-grid"></div>
  </div>

  <div class="section">
    <h2>3. 目・口トラック手動テスト (Spine 同等構造)</h2>
    <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">目アタッチメント</div>
    <div class="btn-grid" style="grid-template-columns:1fr 1fr;margin-bottom:8px;">
      <button class="ctrl active" id="btnEyeOpen" onclick="setEyeManual('open')">開眼 (eyeOpen)</button>
      <button class="ctrl" id="btnEyeClose" onclick="setEyeManual('close')">閉眼 (eyeClose)</button>
    </div>
    <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">口アタッチメント（手動）</div>
    <div class="btn-grid" style="margin-bottom:8px;">
      <button class="ctrl active" id="btnMouthClose" onclick="setMouthManual('close')">閉口</button>
      <button class="ctrl" id="btnMouthOpen2" onclick="setMouthManual('open2')">中開</button>
      <button class="ctrl" id="btnMouthOpen" onclick="setMouthManual('open')">大開</button>
    </div>
    <div style="display:grid;grid-template-columns:118px 1fr;align-items:center;gap:6px;margin-bottom:6px;font-size:11.5px;">
      <span style="color:var(--muted);font-weight:600;">動作時の口セット</span>
      <select id="mouthSetSelect" onchange="onChangeActionMouthSet(this.value)" style="padding:5px 6px;border:1px solid var(--border);border-radius:7px;background:#fff;font-size:11.5px;">
        <option value="auto">感情に自動連動 (auto)</option>
      </select>
    </div>
    <div style="display:grid;grid-template-columns:118px 1fr;align-items:center;gap:6px;font-size:11.5px;">
      <span style="color:var(--muted);font-weight:600;">口パクコマ構成</span>
      <select id="talkModeSelect" onchange="onChangeTalkMode(this.value)" style="padding:5px 6px;border:1px solid var(--border);border-radius:7px;background:#fff;font-size:11.5px;">
        <option value="no_close" selected>中開 ↔ 大開 (閉口に戻らない・既定)</option>
        <option value="with_close">閉口 ↔ 中開 ↔ 大開 (感情別閉口)</option>
      </select>
    </div>
  </div>

  <div class="section">
    <h2>4. 自動アニメ (2D メッシュ呼吸・瞬き・口パク)</h2>
    <label class="check-row"><input type="checkbox" id="chkSway" checked> 2Dメッシュ呼吸＆体揺れ</label>
    <label class="check-row"><input type="checkbox" id="chkBlink" checked> 自動瞬き (170ms)</label>
    <label class="check-row"><input type="checkbox" id="chkTalk"> 自動口パクテスト</label>
    <label class="check-row"><input type="checkbox" id="chkAutoCycle"> 5感情自動巡回テスト</label>
  </div>

  <div class="section">
    <h2>5. 表示サイズ・拡大率</h2>
    <div class="btn-grid" style="grid-template-columns:repeat(4,1fr);margin-bottom:8px;">
      <button class="ctrl" id="sz_face" onclick="setZoomPreset('face')">顔アップ<br>(220%)</button>
      <button class="ctrl active" id="sz_full" onclick="setZoomPreset('full')">全身<br>(100%)</button>
      <button class="ctrl" id="sz_chat_m" onclick="setZoomPreset('chat_m')">中サイズ<br>(55%)</button>
      <button class="ctrl" id="sz_chat_s" onclick="setZoomPreset('chat_s')">小サイズ<br>(35%)</button>
    </div>
    <div class="slider-row"><span>拡大率 (%)</span><input type="range" id="zoomSlider" min="25" max="260" step="5" value="100"><span id="zoomVal">100%</span></div>
    <div class="slider-row"><span>縦位置調整</span><input type="range" id="panYSlider" min="-220" max="220" step="4" value="0"><span id="panYVal">0px</span></div>
    <label class="check-row"><input type="checkbox" id="chkFaceCenter"> 顔中心フォーカス</label>
  </div>

  <div class="section">
    <h2>6. パック済み Spine アトラス検証</h2>
    <button class="ctrl" id="btnShowAtlas" style="width:100%;font-weight:600;" onclick="toggleAtlasModal(true)">
      character_atlas.png &amp; .atlas を確認
    </button>
  </div>
</div>

<div class="atlas-modal" id="atlasModal" onclick="if(event.target===this)toggleAtlasModal(false)">
  <div class="atlas-card">
    <div class="atlas-head">
      <strong id="atlasTitle">Spine Atlas プレビュー</strong>
      <div style="display:flex;gap:10px;align-items:center;">
        <label style="font-size:12px;cursor:pointer;"><input type="checkbox" id="chkAtlasBoxes" checked onchange="drawAtlasPreview()"> リージョン枠を表示</label>
        <button class="ctrl" onclick="toggleAtlasModal(false)">閉じる</button>
      </div>
    </div>
    <div class="atlas-body">
      <div style="text-align:center;">
        <canvas id="atlasPreviewCanvas" width="600" height="600" style="max-width:100%;border:1px solid var(--border);border-radius:8px;background:#f4f0f2;"></canvas>
      </div>
      <pre id="atlasTextPre"></pre>
    </div>
  </div>
</div>

<script>
const SLOT_DATA = {payload_json};
const RIG = SLOT_DATA.rig;
const CW = RIG.canvas.width;
const CH = RIG.canvas.height;

const stage = document.getElementById("stage");
const ctx = stage.getContext("2d");
const charBuf = document.createElement("canvas");
charBuf.width = CW;
charBuf.height = CH;
const bctx = charBuf.getContext("2d");

const atlasImg = new Image();
let atlasLoaded = false;
atlasImg.onload = () => {{
  atlasLoaded = true;
  drawAtlasPreview();
}};
atlasImg.src = SLOT_DATA.atlasDataUri;

let currentAction = "idle";
let currentEmotion = RIG.emotions.normal ? "normal" : Object.keys(RIG.emotions)[0];
let manualEye = "open";
let manualMouth = "close";
let talkMode = "no_close";
const actionMouthSets = {{}};
for (const [aid, ameta] of Object.entries(RIG.actions)) {{
  actionMouthSets[aid] = ameta.mouthSet || "auto";
}}
let viewZoom = 1.0;
let viewPanY = 0;
let actionStartTs = performance.now();
const mousePos = {{ gx: 0, gy: 0 }};

document.querySelectorAll("input").forEach((el) => {{
  el.setAttribute("autocomplete", "off");
  if (el.type === "checkbox") el.checked = el.defaultChecked;
  else el.value = el.defaultValue;
}});

document.getElementById("atlasTextPre").textContent = SLOT_DATA.atlasText;
document.getElementById("atlasTitle").textContent = `Spine アトラス (${{RIG.atlasSize.width}}×${{RIG.atlasSize.height}}, scale=${{RIG.atlasScale}})`;

// 動的ボタン生成
const actionGrid = document.getElementById("actionGrid");
for (const [aid, ameta] of Object.entries(RIG.actions)) {{
  const btn = document.createElement("button");
  btn.className = "ctrl" + (aid === currentAction ? " active" : "");
  btn.id = "act_" + aid;
  btn.textContent = ameta.label || aid;
  btn.onclick = () => selectAction(aid);
  actionGrid.appendChild(btn);
}}

const emotionGrid = document.getElementById("emotionGrid");
const mouthSetSelect = document.getElementById("mouthSetSelect");
for (const [eid, emeta] of Object.entries(RIG.emotions)) {{
  const btn = document.createElement("button");
  btn.className = "ctrl" + (eid === currentEmotion ? " active" : "");
  btn.id = "emo_" + eid;
  btn.textContent = emeta.label || eid;
  btn.onclick = () => selectEmotion(eid);
  emotionGrid.appendChild(btn);

  const opt = document.createElement("option");
  opt.value = eid;
  opt.textContent = `${{emeta.label || eid}} (${{eid}}) 固定`;
  mouthSetSelect.appendChild(opt);
}}
mouthSetSelect.value = actionMouthSets[currentAction] || "auto";
const nfBtn = document.createElement("button");
nfBtn.className = "ctrl";
nfBtn.id = "emo_noface";
nfBtn.textContent = "のっぺらぼう";
nfBtn.onclick = () => selectEmotion("noface");
emotionGrid.appendChild(nfBtn);

function getActiveMouthSetKey() {{
  const setting = actionMouthSets[currentAction] || "auto";
  if (setting !== "auto" && RIG.emotions[setting]) return setting;
  return RIG.emotions[currentEmotion] ? currentEmotion : "normal";
}}

function updateBadges() {{
  const msKey = getActiveMouthSetKey();
  const talkLbl = talkMode === "no_close" ? "open2↔open" : "close↔open";
  document.getElementById("rigBadge").textContent =
    `Atlas ${{RIG.atlasSize.width}}×${{RIG.atlasSize.height}} | Action: ${{currentAction}} | Eye: ${{currentEmotion}} | MouthSet: ${{msKey}} (${{actionMouthSets[currentAction] || "auto"}}) | Talk: ${{talkLbl}}`;
  const fr = RIG.faceRect || {{ width: 160 }};
  const fw = Math.round((fr.width * 576 / CW) * viewZoom);
  document.getElementById("sizeBadge").textContent =
    `表示: ${{Math.round(viewZoom * 100)}}% | 全身 ${{Math.round(576 * viewZoom)}}×${{Math.round(720 * viewZoom)}} px | 顔幅 ${{fw}} px`;
}}

function selectAction(aid) {{
  currentAction = aid;
  actionStartTs = performance.now();
  for (const b of actionGrid.querySelectorAll("button")) b.classList.toggle("active", b.id === "act_" + aid);
  if (aid === "wave" || aid === "cheer") {{
    if (RIG.emotions.joy) selectEmotion("joy");
  }} else if (aid === "idle") {{
    if (RIG.emotions.normal) selectEmotion("normal");
  }}
  mouthSetSelect.value = actionMouthSets[aid] || "auto";
  updateBadges();
}}

function onChangeActionMouthSet(val) {{
  actionMouthSets[currentAction] = val;
  updateBadges();
}}

function onChangeTalkMode(val) {{
  talkMode = val;
  updateBadges();
}}

function selectEmotion(eid) {{
  currentEmotion = eid;
  for (const b of emotionGrid.querySelectorAll("button")) b.classList.toggle("active", b.id === "emo_" + eid);
  updateBadges();
}}

function setEyeManual(v) {{
  manualEye = v;
  document.getElementById("btnEyeOpen").classList.toggle("active", v === "open");
  document.getElementById("btnEyeClose").classList.toggle("active", v === "close");
}}

function setMouthManual(v) {{
  manualMouth = v;
  document.getElementById("btnMouthClose").classList.toggle("active", v === "close");
  document.getElementById("btnMouthOpen2").classList.toggle("active", v === "open2");
  document.getElementById("btnMouthOpen").classList.toggle("active", v === "open");
}}

function setZoomPreset(mode) {{
  const map = {{ face: 220, full: 100, chat_m: 55, chat_s: 35 }};
  const pct = map[mode] || 100;
  viewZoom = pct / 100;
  document.getElementById("zoomSlider").value = pct;
  document.getElementById("zoomVal").textContent = pct + "%";
  document.getElementById("chkFaceCenter").checked = (mode === "face");
  for (const id of ["face", "full", "chat_m", "chat_s"]) {{
    document.getElementById("sz_" + id).classList.toggle("active", id === mode);
  }}
  updateBadges();
}}

document.getElementById("zoomSlider").addEventListener("input", (e) => {{
  viewZoom = parseFloat(e.target.value) / 100;
  document.getElementById("zoomVal").textContent = e.target.value + "%";
  updateBadges();
}});
document.getElementById("panYSlider").addEventListener("input", (e) => {{
  viewPanY = parseFloat(e.target.value);
  document.getElementById("panYVal").textContent = e.target.value + "px";
}});

stage.addEventListener("mousemove", (ev) => {{
  const r = stage.getBoundingClientRect();
  mousePos.gx = Math.max(-1, Math.min(1, ((ev.clientX - r.left) / r.width - 0.5) * 2));
  mousePos.gy = Math.max(-1, Math.min(1, ((ev.clientY - r.top) / r.height - 0.45) * 2));
}});
stage.addEventListener("mouseleave", () => {{ mousePos.gx = 0; mousePos.gy = 0; }});

function toggleAtlasModal(show) {{
  document.getElementById("atlasModal").classList.toggle("open", show);
  if (show) drawAtlasPreview();
}}

function drawAtlasPreview() {{
  if (!atlasLoaded) return;
  const c = document.getElementById("atlasPreviewCanvas");
  const pctx = c.getContext("2d");
  const aw = RIG.atlasSize.width, ah = RIG.atlasSize.height;
  pctx.clearRect(0, 0, c.width, c.height);
  pctx.drawImage(atlasImg, 0, 0, aw, ah, 0, 0, c.width, c.height);
  if (document.getElementById("chkAtlasBoxes").checked) {{
    const sx = c.width / aw, sy = c.height / ah;
    pctx.lineWidth = 1.2;
    pctx.font = "10px monospace";
    for (const [rname, rmeta] of Object.entries(RIG.regions)) {{
      const ab = rmeta.atlas;
      pctx.strokeStyle = rname.startsWith("actions/") || rname === "base" ? "#e45d8b" : "#1f9d9e";
      pctx.strokeRect(ab.x * sx, ab.y * sy, ab.w * sx, ab.h * sy);
    }}
  }}
}}

function drawSlotRegion(rname) {{
  const r = RIG.regions[rname];
  if (!r) return;
  const ab = r.atlas, cb = r.canvasPos;
  bctx.drawImage(atlasImg, ab.x, ab.y, ab.w, ab.h, cb.x, cb.y, cb.w, cb.h);
}}

let nextBlinkAt = performance.now() + 2200;
let blinkStart = -1;
const cycleStart = performance.now();

function tick(now) {{
  if (atlasLoaded) {{
    const emoKeys = Object.keys(RIG.emotions);
    if (document.getElementById("chkAutoCycle").checked && emoKeys.length > 0) {{
      const idx = Math.floor(((now - cycleStart) / 2100) % emoKeys.length);
      if (emoKeys[idx] !== currentEmotion) selectEmotion(emoKeys[idx]);
    }}

    let eyeState = manualEye;
    if (document.getElementById("chkBlink").checked && currentEmotion !== "noface") {{
      if (blinkStart < 0 && now >= nextBlinkAt) blinkStart = now;
      if (blinkStart >= 0) {{
        const el = now - blinkStart;
        if (el >= 170) {{
          blinkStart = -1;
          nextBlinkAt = now + 2200 + Math.random() * 2000;
        }} else if (el >= 35 && el <= 125) {{
          eyeState = "close";
        }}
      }}
    }}

    let mouthState = manualMouth;
    if (document.getElementById("chkTalk").checked && currentEmotion !== "noface") {{
      const v = 0.5 + 0.5 * Math.sin(now / 110) * Math.sin(now / 260 + 0.4);
      if (talkMode === "no_close") {{
        // 既定: 中開と大開の 2 コマ往復のみ（途中で1コマだけ閉口に戻らない）
        mouthState = v > 0.52 ? "open" : "open2";
      }} else {{
        mouthState = v > 0.65 ? "open" : (v > 0.25 ? "open2" : "close");
      }}
    }}

    // 1. パック済みアトラスから offscreen charBuf へスロット描画
    bctx.clearRect(0, 0, CW, CH);
    const actMeta = RIG.actions[currentAction] || RIG.actions.idle;
    drawSlotRegion(actMeta.baseRegion);
    if (currentEmotion !== "noface") {{
      const em = RIG.emotions[currentEmotion] || RIG.emotions.normal;
      const mouthEm = RIG.emotions[getActiveMouthSetKey()] || em;
      if (em) {{
        drawSlotRegion(em["eye_" + eyeState] || em.eye_open);
        drawSlotRegion(mouthEm["mouth_" + mouthState] || mouthEm.mouth_close);
      }}
    }}

    // 2. ステージ描画: 足元アンカー基準の2Dメッシュ呼吸＆アクション動き付け
    ctx.clearRect(0, 0, stage.width, stage.height);
    ctx.save();
    const fr = RIG.faceRect || {{ x: 400, y: 380, width: 220, height: 150 }};
    const faceCenterY = (fr.y + fr.height * 0.5) * (stage.height / CH);
    const focusY = document.getElementById("chkFaceCenter").checked ? faceCenterY : stage.height * 0.5;
    ctx.translate(stage.width * 0.5, stage.height * 0.5 + viewPanY);
    ctx.scale(viewZoom, viewZoom);
    ctx.translate(-stage.width * 0.5, -focusY);

    const swayOn = document.getElementById("chkSway").checked;
    const scaleSt = stage.width / CW;
    const ga = RIG.groundAnchor || {{ x: CW * 0.5, y: CH - 60 }};
    const anchorY = ga.y;
    const actElapsed = (now - actionStartTs) / 1000;

    let stretchY = 1.0;
    let hopY = 0.0;
    let topSwayX = 0.0;
    let bodyTiltRad = 0.0;

    if (swayOn) {{
      stretchY = 1.0 + 0.012 * Math.sin(now / 650);
      topSwayX = Math.sin(now / 950) * 5.5 + mousePos.gx * 6.0;
      bodyTiltRad = (Math.sin(now / 950) * 0.8 + mousePos.gx * 0.7) * Math.PI / 180;
      if (currentAction === "wave") {{
        hopY = -7.0 * Math.abs(Math.sin(actElapsed * Math.PI * 1.6));
        topSwayX += Math.sin(actElapsed * Math.PI * 3.2) * 8.0;
        bodyTiltRad += Math.sin(actElapsed * Math.PI * 1.6) * (1.8 * Math.PI / 180);
      }} else if (currentAction === "cheer") {{
        hopY = -16.0 * Math.abs(Math.sin(actElapsed * Math.PI * 2.1));
        stretchY = 1.0 + 0.022 * Math.sin(actElapsed * Math.PI * 4.2);
        topSwayX += Math.sin(actElapsed * Math.PI * 2.1) * 10.0;
      }}
    }}

    // 足元固定・上に行くほど滑らかに揺れる2Dメッシュ水平スライス転送
    const slices = 24;
    const sliceH = CH / slices;
    for (let i = 0; i < slices; i++) {{
      const sy = i * sliceH;
      const midY = sy + sliceH * 0.5;
      const hFrac = Math.max(0, (anchorY - midY) / Math.max(1, anchorY - 120));
      const quad = hFrac * hFrac;
      const dyCanvas = (anchorY - (anchorY - sy) * stretchY + hopY) * scaleSt;
      const dxCanvas = (topSwayX * quad + Math.sin(bodyTiltRad) * (midY - anchorY) * 0.35) * scaleSt;
      const wScaleX = 1.0 - (stretchY - 1.0) * 0.55 * (1.0 - Math.abs(hFrac - 0.5));
      const dstW = stage.width * wScaleX;
      const dstX = (stage.width - dstW) * 0.5 + dxCanvas;
      const dstH = sliceH * stretchY * scaleSt + 0.8;
      ctx.drawImage(charBuf, 0, sy, CW, sliceH, dstX, dyCanvas, dstW, dstH);
    }}
    ctx.restore();
  }}
  requestAnimationFrame(tick);
}}

updateBadges();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    out_html = out_dir / "slot_demo.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Spine型スロットアタッチメント・プロトタイプデモ生成")
    parser.add_argument("--source-demo-dir", type=Path, required=True, help="元デモディレクトリ (v2_assets, v2_manifest.json)")
    parser.add_argument("--out-dir", type=Path, required=True, help="出力先スロットデモディレクトリ")
    parser.add_argument("--orig-image", type=Path, default=None, help="原画 PNG パス")
    parser.add_argument("--wave-raw", type=Path, default=None, help="手振りアクション元画像パス")
    parser.add_argument("--cheer-raw", type=Path, default=None, help="喜びバンザイアクション元画像パス")
    args = parser.parse_args()

    action_raws: dict[str, Path] = {}
    if args.wave_raw is not None:
        action_raws["wave"] = args.wave_raw
    if args.cheer_raw is not None:
        action_raws["cheer"] = args.cheer_raw

    rig = build_slot_rig_from_demo(
        args.source_demo_dir,
        args.out_dir,
        action_raw_paths=action_raws,
        orig_image_path=args.orig_image,
    )
    atlas_png = args.out_dir / rig["atlasImage"]
    atlas_txt = args.out_dir / rig["atlasFile"]
    atlas_bgra = load_validated_rgba(atlas_png).bgra

    sheet_path = build_slot_contact_sheet(args.out_dir, atlas_bgra, rig)
    html_path = build_slot_demo_html(args.out_dir, rig, atlas_png, atlas_txt)
    print("Built Spine-style slot prototype:", html_path, "sheet:", sheet_path, "atlas:", atlas_png)


if __name__ == "__main__":
    main()
