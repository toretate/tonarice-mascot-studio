"""Step 4 Lite モード用 独立 2 トラック（瞬き・WAV RMS 口パク）時刻表とプレビュー生成。"""

from __future__ import annotations

import base64
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .errors import InvalidInputError
from .lite_diff import LiteDiffResult, compose_lite_frame

_EYE_STATE_RANK = {"open": 0, "half": 1, "closed": 2}


@dataclass(frozen=True)
class BlinkTimingConfig:
    """160ms 標準瞬きのフェーズ時間設定（ms）。"""

    half_close_ms: int = 40
    closed_ms: int = 60
    half_open_ms: int = 60

    @property
    def total_ms(self) -> int:
        return self.half_close_ms + self.closed_ms + self.half_open_ms


@dataclass(frozen=True)
class LipSyncConfig:
    """音声音量 (RMS) からの 3 段階口パク判定パラメータ（ヒステリシス付き）。"""

    frame_ms: int = 20
    open_small_rms: float = 0.06
    close_small_rms: float = 0.035
    open_wide_rms: float = 0.18
    close_wide_rms: float = 0.12
    min_hold_ms: int = 40


def evaluate_eye_state(
    t_ms: int,
    blink_starts_ms: list[int],
    config: BlinkTimingConfig | None = None,
) -> str:
    """任意時刻 t_ms における目トラックの状態 ('open' | 'half' | 'closed') を返す。"""
    cfg = config or BlinkTimingConfig()
    best_state = "open"
    best_rank = 0
    for start in blink_starts_ms:
        d = t_ms - int(start)
        if d < 0 or d >= cfg.total_ms:
            continue
        if d < cfg.half_close_ms:
            state = "half"
        elif d < cfg.half_close_ms + cfg.closed_ms:
            state = "closed"
        else:
            state = "half"
        rank = _EYE_STATE_RANK[state]
        if rank > best_rank:
            best_rank = rank
            best_state = state
    return best_state


def _next_mouth_state_hysteresis(current: str, rms: float, cfg: LipSyncConfig) -> str:
    """現在状態と正規化 RMS からヒステリシス閾値を用いて次状態を決定する。"""
    if current == "closed":
        if rms >= cfg.open_wide_rms:
            return "wide"
        if rms >= cfg.open_small_rms:
            return "small"
        return "closed"
    if current == "small":
        if rms >= cfg.open_wide_rms:
            return "wide"
        if rms < cfg.close_small_rms:
            return "closed"
        return "small"
    # current == "wide"
    if rms < cfg.close_small_rms:
        return "closed"
    if rms < cfg.close_wide_rms:
        return "small"
    return "wide"


def build_mouth_timeline_from_rms(
    rms_values: list[float],
    config: LipSyncConfig | None = None,
) -> list[dict[str, Any]]:
    """RMS 時系列からヒステリシス＋最小保持時間を適用した口状態区間列を生成する。"""
    cfg = config or LipSyncConfig()
    if not rms_values:
        return []

    segments: list[dict[str, Any]] = []
    current_state = "closed"
    last_change_ms = -cfg.min_hold_ms

    for idx, rms in enumerate(rms_values):
        t_start = idx * cfg.frame_ms
        t_end = t_start + cfg.frame_ms
        candidate = _next_mouth_state_hysteresis(current_state, float(rms), cfg)
        if candidate != current_state and (t_start - last_change_ms) >= cfg.min_hold_ms:
            current_state = candidate
            last_change_ms = t_start

        if segments and segments[-1]["state"] == current_state:
            segments[-1]["endMs"] = t_end
        else:
            segments.append({"startMs": t_start, "endMs": t_end, "state": current_state})
    return segments


def build_mouth_timeline_from_wav(
    wav_path: Path | str,
    config: LipSyncConfig | None = None,
) -> list[dict[str, Any]]:
    """PCM WAV ファイル（8bit/16bit）を読み込み、フレーム RMS ベースの口タイムラインを生成する。"""
    cfg = config or LipSyncConfig()
    target = Path(wav_path)
    if not target.is_file():
        raise InvalidInputError(f"音声 WAV ファイルが見つかりません: {target}")

    try:
        with wave.open(str(target), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise InvalidInputError(f"WAV ファイルの読み込みに失敗しました: {exc}") from exc

    if framerate <= 0 or n_channels <= 0:
        raise InvalidInputError("WAV ファイルのサンプリングレートまたはチャネル数が不正です。")

    if sampwidth == 1:
        arr = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise InvalidInputError(f"未対応の WAV 量子化ビット幅です: {sampwidth * 8}bit（8bit/16bit PCM のみ対応）")

    if n_channels > 1:
        usable = (len(arr) // n_channels) * n_channels
        arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)

    samples_per_frame = max(1, int(round(framerate * (cfg.frame_ms / 1000.0))))
    rms_values: list[float] = []
    for offset in range(0, len(arr), samples_per_frame):
        chunk = arr[offset : offset + samples_per_frame]
        if len(chunk) == 0:
            continue
        rms_values.append(float(np.sqrt(np.mean(chunk**2))))

    return build_mouth_timeline_from_rms(rms_values, config=cfg)


def evaluate_mouth_state(
    segments: list[dict[str, Any]],
    t_ms: int,
    *,
    audio_stop_ms: int | None = None,
) -> str:
    """再生位置 t_ms の口状態を返す（無音・audio_stop_ms 以降は即時 'closed'）。"""
    if t_ms < 0:
        return "closed"
    if audio_stop_ms is not None and t_ms >= int(audio_stop_ms):
        return "closed"
    for seg in segments:
        if int(seg["startMs"]) <= t_ms < int(seg["endMs"]):
            return str(seg["state"])
    return "closed"


def build_section8_verification_schedule() -> dict[str, Any]:
    """検討資料 8 節 工程 4（8 キーフレーム）＋ 完成の判定 3（閉眼中音声停止）検証スケジュールを返す。"""
    blink_starts_ms = [320, 920]
    mouth_segments = [
        {"startMs": 0, "endMs": 200, "state": "closed"},
        {"startMs": 200, "endMs": 380, "state": "small"},
        {"startMs": 380, "endMs": 600, "state": "wide"},
        {"startMs": 600, "endMs": 880, "state": "closed"},
        {"startMs": 880, "endMs": 940, "state": "small"},
        {"startMs": 940, "endMs": 1060, "state": "wide"},
    ]
    audio_stop_ms = 970

    # 8 節 工程 4 の 8 時刻 + 閉眼中に音声停止する検証時刻
    check_times = [
        (0, "通常開眼・閉口（原画一致）"),
        (200, "開眼のまま小開口"),
        (320, "小開口のまま瞬き開始（半目）"),
        (360, "閉眼しても発話継続（小開口）"),
        (380, "閉眼のまま大開口へ移行"),
        (420, "大開口を保って半目へ復帰"),
        (480, "大開口のまま開眼復帰"),
        (600, "音声終了・閉口復帰"),
        (960, "2回目閉眼中に大開口"),
        (970, "閉眼中に音声停止→口だけ即閉口"),
        (1020, "音声停止後も目は半目へ予定通り復帰"),
        (1080, "瞬き完走・通常待機復帰"),
    ]

    keyframes: list[dict[str, Any]] = []
    for t_ms, note in check_times:
        keyframes.append(
            {
                "timeMs": t_ms,
                "eye": evaluate_eye_state(t_ms, blink_starts_ms),
                "mouth": evaluate_mouth_state(mouth_segments, t_ms, audio_stop_ms=audio_stop_ms),
                "note": note,
            }
        )

    return {
        "blinkStartsMs": blink_starts_ms,
        "audioStopMs": audio_stop_ms,
        "mouthSegments": mouth_segments,
        "keyframes": keyframes,
        "durationMs": 1200,
    }


def _select_overlay(lite_result: LiteDiffResult, eye_state: str, mouth_state: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    eye_ov = None
    if eye_state == "half":
        eye_ov = lite_result.eyes_half_bgra
    elif eye_state == "closed":
        eye_ov = lite_result.eyes_closed_bgra

    mouth_ov = None
    if mouth_state == "small":
        mouth_ov = lite_result.mouth_small_bgra
    elif mouth_state == "wide":
        mouth_ov = lite_result.mouth_wide_bgra
    return eye_ov, mouth_ov


def _crop_face_preview(
    frame_bgra: np.ndarray,
    face_rect: dict[str, int],
    badge_text: str,
    size: int = 240,
) -> np.ndarray:
    """face_rect を中心に顔周辺を切り出し、市松模様背景＋状態ラベル付き BGR カードを返す。"""
    h, w = frame_bgra.shape[:2]
    fx = int(face_rect["x"])
    fy = int(face_rect["y"])
    fw = max(16, int(face_rect["width"]))
    fh = max(16, int(face_rect["height"]))
    cx = fx + fw * 0.5
    cy = fy + fh * 0.42
    span = max(fw, fh) * 1.65
    half = span * 0.5

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))
    if x2 <= x1 or y2 <= y1:
        roi = frame_bgra
    else:
        roi = frame_bgra[y1:y2, x1:x2]

    resized = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
    yy = np.arange(size, dtype=np.int32)[:, None] // 14
    xx = np.arange(size, dtype=np.int32)[None, :] // 14
    bg = np.empty((size, size, 3), dtype=np.uint8)
    even = ((yy + xx) % 2) == 0
    bg[even] = (249, 244, 245)
    bg[~even] = (238, 232, 236)
    alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
    comp = (resized[:, :, :3].astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    cv2.rectangle(comp, (0, size - 24), (size, size), (48, 32, 29), -1)
    cv2.putText(comp, badge_text, (8, size - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    return comp


def render_lite_preview_webp(
    base_bgra: np.ndarray,
    lite_result: LiteDiffResult,
    face_rect: dict[str, int],
    output_path: Path | str,
    *,
    schedule: dict[str, Any] | None = None,
    wav_segments: list[dict[str, Any]] | None = None,
    step_ms: int = 40,
) -> dict[str, Any]:
    """2 トラック時刻表に従う連続フレームを描画し、アニメーション WebP を保存する。"""
    sched = schedule or build_section8_verification_schedule()
    blink_starts = list(sched["blinkStartsMs"])
    audio_stop = sched.get("audioStopMs")
    segments = wav_segments if wav_segments is not None else list(sched["mouthSegments"])
    duration_ms = int(sched.get("durationMs", 1200))
    if wav_segments:
        last_end = max(int(s["endMs"]) for s in wav_segments)
        duration_ms = max(duration_ms, last_end + 200)

    pil_frames: list[Image.Image] = []
    step = max(20, int(step_ms))
    for t_ms in range(0, duration_ms, step):
        e_state = evaluate_eye_state(t_ms, blink_starts)
        m_state = evaluate_mouth_state(segments, t_ms, audio_stop_ms=audio_stop if wav_segments is None else None)
        eye_ov, mouth_ov = _select_overlay(lite_result, e_state, m_state)
        frame = compose_lite_frame(base_bgra, eye_ov, mouth_ov)
        card = _crop_face_preview(frame, face_rect, f"{t_ms:4d}ms | E:{e_state} M:{m_state}", size=260)
        pil_frames.append(Image.fromarray(cv2.cvtColor(card, cv2.COLOR_BGR2RGB)))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out,
        save_all=True,
        append_images=pil_frames[1:],
        duration=step,
        loop=0,
        lossless=False,
        quality=90,
    )
    return {"frameCount": len(pil_frames), "durationMs": duration_ms, "stepMs": step}


def _crop_and_encode_part(bgra: np.ndarray, rect: dict[str, int]) -> str:
    x, y, w, h = int(rect["x"]), int(rect["y"]), int(rect["width"]), int(rect["height"])
    if w <= 0 or h <= 0:
        patch = np.zeros((4, 4, 4), dtype=np.uint8)
    else:
        patch = bgra[y : y + h, x : x + w]
    ok, buf = cv2.imencode(".png", patch)
    if not ok:
        raise InvalidInputError("プレビュー HTML 用 PNG エンコードに失敗しました。")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_full_bgra(bgra: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise InvalidInputError("プレビュー HTML 用原画エンコードに失敗しました。")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def build_lite_preview_html(
    base_bgra: np.ndarray,
    lite_result: LiteDiffResult,
    face_rect: dict[str, int],
    qa: dict[str, Any],
    schedule: dict[str, Any],
    output_path: Path | str,
) -> None:
    """file:// で動作する Lite モード検証用プレビュー HTML を生成する（原画→目→口 独立合成）。"""
    h, w = base_bgra.shape[:2]
    eye_box = lite_result.track_bounds["eyes"]
    mouth_box = lite_result.track_bounds["mouth"]

    payload = json.dumps(
        {
            "canvas": {"width": w, "height": h},
            "faceRect": face_rect,
            "bounds": {"eyes": eye_box, "mouth": mouth_box},
            "qa": qa,
            "schedule": schedule,
            "images": {
                "base": _encode_full_bgra(base_bgra),
                "eyes_half": _crop_and_encode_part(lite_result.eyes_half_bgra, eye_box),
                "eyes_closed": _crop_and_encode_part(lite_result.eyes_closed_bgra, eye_box),
                "mouth_small": _crop_and_encode_part(lite_result.mouth_small_bgra, mouth_box),
                "mouth_wide": _crop_and_encode_part(lite_result.mouth_wide_bgra, mouth_box),
            },
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>tonarice — Lite モード 独立 2 トラック検証プレビュー</title>
<style>
  :root {{
    --bg: #f6f2f5; --panel: #ffffff; --ink: #30201d; --muted: #76615d;
    --accent: #e45d8b; --border: #e5dce0;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", "Yu Gothic UI", sans-serif; background: var(--bg); color: var(--ink); display: flex; min-height: 100vh; }}
  .stage-wrap {{ flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 20px; gap: 10px; }}
  canvas {{ background-color: #faf7f9; border: 1px solid var(--border); border-radius: 14px; max-width: 100%; height: auto; }}
  .controls {{ width: 380px; background: var(--panel); border-left: 1px solid var(--border); padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }}
  .sec {{ border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  .sec h2 {{ margin: 0 0 8px; font-size: 13px; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  button {{ border: 1px solid var(--border); background: #fff; color: var(--ink); border-radius: 8px; padding: 7px 8px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  button.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .mono {{ font-family: Consolas, monospace; font-size: 11px; line-height: 1.5; color: var(--muted); white-space: pre-wrap; }}
</style>
</head>
<body>
<div class="stage-wrap">
  <div style="text-align:center;">
    <h1 style="margin:0 0 4px;font-size:18px;">Lite モード 独立 2 トラック再生検証</h1>
    <p style="margin:0;font-size:12px;color:var(--muted);">毎フレーム 原画 → 目差分 → 口差分 を再合成（マスク外差分 0.000）</p>
  </div>
  <canvas id="stage" width="560" height="620"></canvas>
  <div id="statusBadge" class="mono">初期化中...</div>
</div>
<div class="controls">
  <div class="sec">
    <h2>手動テスト（目 × 口 独立切替）</h2>
    <div style="font-size:12px;margin-bottom:4px;">目トラック</div>
    <div class="grid3" style="margin-bottom:8px;">
      <button id="eOpen" class="active" onclick="setManualEye('open')">開眼(原画)</button>
      <button id="eHalf" onclick="setManualEye('half')">半目</button>
      <button id="eClosed" onclick="setManualEye('closed')">閉じ目</button>
    </div>
    <div style="font-size:12px;margin-bottom:4px;">口トラック</div>
    <div class="grid3">
      <button id="mClosed" class="active" onclick="setManualMouth('closed')">閉口(原画)</button>
      <button id="mSmall" onclick="setManualMouth('small')">小開</button>
      <button id="mWide" onclick="setManualMouth('wide')">大開</button>
    </div>
  </div>
  <div class="sec">
    <h2>自動時計 & 検証シナリオ</h2>
    <div style="display:flex;flex-direction:column;gap:6px;font-size:12px;">
      <label><input type="checkbox" id="chkAutoBlink" checked> 自動瞬き（160ms）</label>
      <label><input type="checkbox" id="chkTalk"> ヒステリシス自動口パク</label>
      <label><input type="checkbox" id="chkZoom" checked> 顔アップ表示</label>
      <button onclick="runSection8Scenario()">工程4 + 閉眼中音声停止シナリオ再生</button>
      <button onclick="triggerStopDuringBlink()">テスト: 今すぐ閉眼＋途中で音声停止</button>
    </div>
  </div>
  <div class="sec">
    <h2>3×3 RGBA 独立性検品結果</h2>
    <div id="qaText" class="mono"></div>
  </div>
</div>
<script>
const D = {payload};
const IMGS = {{}};
let ready = 0;
let eyeManual = "open";
let mouthManual = "closed";
let blinkStart = -1;
let nextBlink = performance.now() + 1800;
let scenarioStart = -1;
let forceBlinkUntil = -1;

document.getElementById("qaText").textContent = JSON.stringify(D.qa, null, 2);

function setManualEye(v) {{
  eyeManual = v;
  scenarioStart = -1;
  for (const k of ["Open", "Half", "Closed"]) {{
    document.getElementById("e" + k).classList.toggle("active", k.toLowerCase() === v);
  }}
}}
function setManualMouth(v) {{
  mouthManual = v;
  scenarioStart = -1;
  for (const k of ["Closed", "Small", "Wide"]) {{
    document.getElementById("m" + k).classList.toggle("active", k.toLowerCase() === v);
  }}
}}
function runSection8Scenario() {{
  scenarioStart = performance.now();
}}
function triggerStopDuringBlink() {{
  const now = performance.now();
  document.getElementById("chkTalk").checked = true;
  blinkStart = now;
  forceBlinkUntil = now + 180;
  setTimeout(() => {{
    document.getElementById("chkTalk").checked = false;
  }}, 70);
}}

function evalEye(tMs) {{
  for (const s of D.schedule.blinkStartsMs) {{
    const d = tMs - s;
    if (d >= 0 && d < 160) {{
      if (d < 40) return "half";
      if (d < 100) return "closed";
      return "half";
    }}
  }}
  return "open";
}}

function evalMouth(tMs) {{
  if (tMs >= D.schedule.audioStopMs) return "closed";
  for (const seg of D.schedule.mouthSegments) {{
    if (tMs >= seg.startMs && tMs < seg.endMs) return seg.state;
  }}
  return "closed";
}}

const stage = document.getElementById("stage");
const ctx = stage.getContext("2d");

function tick(now) {{
  let curEye = eyeManual;
  let curMouth = mouthManual;
  let info = "手動モード";

  if (scenarioStart >= 0) {{
    const elapsed = Math.floor(now - scenarioStart);
    if (elapsed > D.schedule.durationMs) {{
      scenarioStart = -1;
    }} else {{
      curEye = evalEye(elapsed);
      curMouth = evalMouth(elapsed);
      info = `工程4シナリオ t=${{elapsed}}ms`;
    }}
  }} else {{
    if (document.getElementById("chkAutoBlink").checked || now < forceBlinkUntil) {{
      if (blinkStart < 0 && now >= nextBlink) blinkStart = now;
      if (blinkStart >= 0) {{
        const d = now - blinkStart;
        if (d >= 160) {{
          blinkStart = -1;
          nextBlink = now + 2200 + Math.random() * 2000;
        }} else if (d < 40 || d >= 100) {{
          curEye = "half";
        }} else {{
          curEye = "closed";
        }}
      }}
    }}
    if (document.getElementById("chkTalk").checked) {{
      const s = Math.sin(now / 70) * Math.sin(now / 210);
      curMouth = s > 0.35 ? "wide" : (s > -0.1 ? "small" : "closed");
    }}
  }}

  if (ready === 5) {{
    ctx.clearRect(0, 0, stage.width, stage.height);
    ctx.save();
    if (document.getElementById("chkZoom").checked) {{
      const f = D.faceRect;
      const cx = f.x + f.width * 0.5;
      const cy = f.y + f.height * 0.42;
      const span = Math.max(f.width, f.height) * 2.1;
      const sc = stage.width / span;
      ctx.scale(sc, sc);
      ctx.translate(-(cx - span * 0.5), -(cy - span * 0.52));
    }} else {{
      const sc = Math.min(stage.width / D.canvas.width, stage.height / D.canvas.height);
      ctx.translate((stage.width - D.canvas.width * sc) * 0.5, 0);
      ctx.scale(sc, sc);
    }}
    ctx.drawImage(IMGS.base, 0, 0);
    if (curEye === "half") {{
      const b = D.bounds.eyes;
      ctx.drawImage(IMGS.eyes_half, b.x, b.y, b.width, b.height);
    }} else if (curEye === "closed") {{
      const b = D.bounds.eyes;
      ctx.drawImage(IMGS.eyes_closed, b.x, b.y, b.width, b.height);
    }}
    if (curMouth === "small") {{
      const b = D.bounds.mouth;
      ctx.drawImage(IMGS.mouth_small, b.x, b.y, b.width, b.height);
    }} else if (curMouth === "wide") {{
      const b = D.bounds.mouth;
      ctx.drawImage(IMGS.mouth_wide, b.x, b.y, b.width, b.height);
    }}
    ctx.restore();
    document.getElementById("statusBadge").textContent = `${{info}} | eye=${{curEye}} | mouth=${{curMouth}}`;
  }}
  requestAnimationFrame(tick);
}}

for (const [k, src] of Object.entries(D.images)) {{
  const im = new Image();
  im.onload = () => {{ ready++; }};
  im.src = src;
  IMGS[k] = im;
}}
requestAnimationFrame(tick);
</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
