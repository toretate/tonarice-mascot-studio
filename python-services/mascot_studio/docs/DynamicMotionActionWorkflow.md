# 動的モーションアクション（パラパラアニメ型）ワークフロー設計書

## 1. 現状の制約と設計方針

現行の `tonarice_slot_rig_v1` におけるアクション（`actions.<actionId>`）は、正面顔を基準に維持した静止ベース 1 枚（`baseRegion`）＋ 24 帯水平スライスの呼吸／揺れ／ホップ変形で表現されている。

この方式は会話中の手振り・お礼・頷き・着席など「上体や腕の変化が中心のポーズ」には非常に高品質に機能する一方、以下の制約がある。

- **向きが変わる・脚が大きく動く動作に弱い**: 「歩く（横向き連続サイクル）」「くるっと回る（8 方向ターン）」「大きく跳ぶ（しゃがみ〜空中〜着地）」では、顔ロックの前提や単一静止画＋揺れ変形が成立しない。
- **単一シートの容量上限**: すでに 29 感情＋14 アクションを持つキャラクター（例: シロ `mascot-709e50c5`）では、`character_sheet.png` が `4096×4096` に達している。全動的アクションの連番フレームを同一シートへ詰め込むと解像度圧迫や GPU メモリ・初期ロード遅延を招く。

### 基本方針

1. **複数シート方式を正式方針として採用する（`SlotAttachmentRig.spec.md` §9 準拠）**:
   - 主シート（`main`: `character_sheet.png`）・静止アクションページ（`actions_0`, ...）・動的モーション専用シート（`actions/<actionId>_sheet.png`）へ分離し、基本は `2048×2048` 単位の等倍（`scale = 1.0`）を保つ（必要時のみ `4096×4096` ページや複数ページ分割を使用）。
   - 配布時は `mascot-editor` 側から `slot_rig.json` と全参照シート PNG をまとめた **ZIP パッケージとして Export** し、Tonarice 本体側で **ZIP から検証・展開してリグデータおよび `mascot_config.json` を整備（Import）** する。
2. **動的アクションは `kind: "sequence"` として表現する**:
   - 従来の静止ポーズ（`kind: "static"` 相当）と共存させ、待機や会話ポーズは従来どおり高解像度な顔パーツ差替え（瞬き・口パク・感情切替）を維持する。
   - 歩く・回転する・ジャンプする等の動的アクションは、連番フレームを再生するパラパラアニメ（スプライトシーケンス）＋移動／放物線パラメータで表現する。
3. **アクション専用シートへ分離保存する**:
   - シーケンス用の連番フレームは `character_sheet.png` に混載せず、`actions/<actionId>_sheet.png` として独立パックし、`slot_rig.json` の `sheets` マップまたは `sequence.sheetId` / `sequence.sheetImage` で参照して遅延ロードする。
4. **1 枚ずつ別々に AI 描画させない**:
   - 1 コマずつ独立した画像生成リクエストを送ると、姿勢や脚の運び・頭身が揃わず「ガコガコ」に破綻する。
   - 入力元として「動画から 1 周期切り出し」または「1 枚の固定グリッドシート一括生成」を採用し、前後の連続性を担保する。

---

## 2. 入力 3 系統 → 共通後処理パイプライン

```text
[経路 A: 動画ベース（ローカル MP4 必須キャッシュ）]
  ├─ A-0: ComfyUI ローカル生成（MiniMax H3 R2V / API_video_minimax_h3_r2v.json・無料）─▶ ローカル MP4 保存 ─┐
  ├─ A-1: Gemini Omni 1.2 Flash API 自動生成（有料 API 利用者向け）─────────────────────▶ ローカル MP4 保存 ─┤
  ├─ A-2: 外部ツール手動生成（Google Flow / Gemini Web / Grok 等・無料/定額枠向け）───────────────────────────┼─▶ ffmpeg 連番展開
  └─ A-3: ユーザー自作動画持ち込み（3D / 手描き / 既存 MP4・WebM・MOV 等）────────────────────────────────────┘     └─▶ ループ or 動作区間抽出 ─┐
                                                                                                                          │
[経路 B: Gemini マルチフレームシート一括生成]                                                                              ├─▶ 共通ローカル後処理
  └─ 4×2 固定グリッド生成（raw/*_grid_raw.png 保存）─▶ 前景投影プロファイル谷スナップ分割 ─────────────────────────────────┤   (ToonOut 背景除去
                                                                                                                          │    → ノイズ片除去
[経路 C: 外部連番 PNG フォルダ取り込み]                                                                                    │    → 基準身長 & 足元正規化
  └─ 連番ファイル読込 ─────────────────────────────────────────────────────────────────────────────────────────────────────┘    → headTopY 算出
                                                                                                                                → 専用シートパック)
```

### 経路 A: 動画ベース（滑らかさ最優先・歩行・人間らしいスピン・ダンス向け）

動画ベースは、**「動画ファイルの取得方法（A-0 / A-1 / A-2 / A-3）」** と **「ローカル動画からの分解・再生成パイプライン」** を明確に分離して運用する。これにより、ローカル GPU（ComfyUI）や有料 API、Web ツール、自作動画のいずれからでも同じ品質で作成でき、生成した動画も再生成なしで何度でも調整できる。

#### ルート A-0: ComfyUI ローカル動画生成（MiniMax H3 R2V・API 課金不要）
- **既定ワークフロー**: `aiservice/image/comfy_workflows/API_video_minimax_h3_r2v.json`（環境変数 `COMFYUI_VIDEO_WORKFLOW` または `--comfy-workflow` で上書き可能）。
- **接続先**: `COMFYUI_BASE_URL` / `COMFYUI_URL`（省略時は `http://127.0.0.1:8188`）。
- **自動差し替え仕様**:
  - 立ち絵から生成した純白背景リファレンス PNG を `/upload/image` でアップロードし、`MiniMaxH3ReferenceToVideo` の `ref_images.ref_image_0` 接続先 `LoadImage`（ノード `137`）へ差し替える。未使用の `ref_images.ref_image_1` 以降および未参照になった `LoadImage`（ノード `139`）は自動除去する。
  - プロンプトは `<Picture 1>` 参照タグ付きへ自動整形して `PrimitiveStringMultiline`（ノード `138`）へ差し替える。
  - `ResolutionSelector`（ノード `115`）の `aspect_ratio` を `9:16 (Portrait Widescreen)` / `16:9 (Widescreen)` へ自動変換し、解像度 `720p` 指定時はワークフロー既定の `megapixels = 0.4` を維持する（`360p = 0.25MP`, `1080p = 0.8MP`）。
  - 秒数未指定時はワークフロー既定値（`5s` = 124 フレーム、MiniMax H3 学習推奨範囲の下限）を維持し、明示指定時のみ `Float (Duration)`（ノード `132`）を上書きする。
  - 出力 `SaveVideo`（ノード `92`）の MP4 は `ai_raw/motion/<actionId>_video.mp4` へローカルキャッシュ保存され、以降の再抽出では ComfyUI を再実行せずに何度でも調整できる。

#### ルート A-1: Gemini Omni 1.2 Flash API（自動生成・Paid Tier API キー利用時）
- **API 仕様**:
  - エンドポイント: `POST https://generativelanguage.googleapis.com/v1beta/interactions`（`x-goog-api-key` ヘッダー対応）
  - モデル: `gemini-omni-1.2-flash`
  - **First & Last Frame Interpolation**: `input` に始点・終点の 2 枚（同じ立ち絵から自動生成した `9:16` 純白背景リファレンス PNG）と英語プロンプトを渡すことで、始点と終点が一致する自然なループ／正面復帰モーションを生成できる（対応秒数 `3s`〜`10s`）。
  - 4MB 超の動画や `1080p` 以上では `response_format.delivery = "uri"`（`store = true`）を利用し、`GET /v1beta/files/<FILE_ID>` が `ACTIVE` になった後にバイナリをダウンロードする。
- **コスト指針と推奨解像度・秒数（公式 Standard Paid Tier 基準・Free Tier 利用不可）**:
  - 動画出力は `$12.00 / 1M output tokens` のトークン従量課金（入力は `$1.50 / 1M tokens`）。ネイティブ生成は `720p` で、`1080p` / `4K` はアップスケール出力となる。

  | 解像度 | トークン消費/秒 | 目安単価/秒 | 4 秒（推奨） | 5 秒 | 10 秒（既定） | マスコット用途での位置づけ |
  | --- | ---: | ---: | ---: | ---: | ---: | --- |
  | `360p` | 1,931 | ~$0.023 | ~$0.09 | ~$0.12 | ~$0.23 | 動き・プロンプト検証用の軽量ドラフト |
  | `720p`（既定） | 5,792 | ~$0.070 | **~$0.28** | **~$0.35** | ~$0.70 | **標準推奨（コスパ最良）**。`9:16` 縦長なら縦 1280px 確保でき、従来の `16:9` 720p より大幅に高精細 |
  | `1080p`（1.5倍） | 8,688 | ~$0.104 | **~$0.42** | ~$0.52 | ~$1.04 | 高精細オプション。`4s〜5s` に絞れば `720p` 10 秒より安く相殺できる |
  | `4k`（3倍） | 17,376 | ~$0.209 | ~$0.84 | ~$1.04 | ~$2.09 | 非推奨（720p 比 3 倍課金かつアップスケールであり、論理身長 ~1100px のマスコットにはオーバースペック） |

  - **基本推奨設定**: `aspect_ratio: "9:16"` / `resolution: "720p"` / `duration: "4s"`（歩行・スピン・ジャンプいずれも 3〜5 秒で十分収まる）。顔ディテールを特に重視するアクションのみ `1080p` + `4s` を選択する。

#### ルート A-2: 外部ツールでの手動生成ワークフロー（有料 API 未契約ユーザー向け）
- `gemini-omni-1.2-flash` は API の Free Tier では利用できないため、Google Flow / Gemini Web（日次無料枠等）/ Grok などの Web ツールでユーザー自身が生成できる導線を標準サポートする。
- **ワークフロー**:
  1. エディタ／CLI が対象マスコットの立ち絵から **最適な比率（`9:16` または `16:9`）の純白背景リファレンス PNG** と **コピー可能な推奨プロンプト** を出力する（例: `--export-video-kit`）。
  2. ユーザーが Google Flow 等で動画を生成し、MP4 をローカルへダウンロードする。
  3. ダウンロードした MP4 を `--video <actionId>=<path.mp4>[@start:end]`（エディタでは動画インポート UI）へ渡すだけで、以降の共通パイプラインを実行する。

#### ルート A-3: ユーザー自作動画の持ち込みワークフロー
- ユーザーがすでに作成・所持している動画ファイル（Blender / MMD / Live2D / After Effects / 手描きアニメ書き出し / 過去生成 MP4・WebM・MOV 等）からそのまま動的アクションを作成できる。
- 単色背景の動画は ToonOut ONNX で自動背景除去し、区間トリミング（`@start:end`）・抽出コマ数（`--video-frames`）・抽出方式（`loop` / `oneshot`）を指定してローカル完結で変換する。

#### ローカル動画キャッシュと再生成ルール（API 再呼び出し防止）
- ルート A-1（Gemini Omni API）で生成した動画は、ダウンロード直後に**必ずローカルへ保存**する（既定: `raw/<actionId>_video.mp4` および生成パラメータ記録 `raw/<actionId>_video.meta.json`）。
- 以降のフレーム数変更（8 / 12 / 16 コマ）、再生 FPS 調整、トリミング区間（`@start:end`）変更、アンカー／重心モード調整、背景除去のやり直しは、**`--reuse-raw`（または `--video` で保存済み MP4 を指定）により API を再呼び出しせずローカル動画ファイルから何度でも再生成できる**。

#### 動画展開・フレーム抽出処理
1. MP4 は OpenCV で最大 24fps・上限 240 コマをスキャンし、64×64 由来の特徴量だけを保持する。動作区間・ループ検出後に採用コマだけをフル解像度で読み直す。未対応コーデック、スキャン不能時、透過を保持する必要があるコンテナは従来の ffmpeg 展開を使う。
2. 連続ループ系（`walk` 等）は `detect_loop_cycle()` が 64×64 特徴ベクトルによる自己類似度行列から開始位置 `s` と周期 `L` を自動検出して等間隔に抽出する。
3. ワンショット／決めポーズ系（`jump`、人間らしい 1 回転 `spin` 等）は `select_active_motion_frames()` が前後の静止フレームを自動除去し、動作開始〜終了区間を等間隔で 8〜16 コマ抽出する。

#### 回転アクション（`spin`）のモーション設計方針
- フィギュアが回転台で固まったまま回る機械的なターンテーブル回転ではなく、**人がその場でくるっと 1 回転する自然なスピン（Human Twirl / Pivot Spin）** を標準とする。
- 具体的には「軽い膝の予備動作 → 片足を軸にした自然なステップ＆ピボット回転 → バランスを取る腕の弧 → 遠心力で少し遅れてふわっとなびく髪・スカート・羽 → 正面で足を揃えて可愛く収束」の動作を動画生成プロンプトへ明記する。

### 経路 B: Gemini マルチフレームシート一括生成（最速・単体完結）

- **想定ワークフロー**:
  1. 元立ち絵（`orig_standing.png`）を純白 `#FFFFFF` 背景へ合成し、`gemini-3.1-flash-image`（フォールバック `gemini-2.5-flash-image`）へ 16:9 の 4 列×2 行（計 8 コマ）スプライトシート生成を 1 リクエストで依頼する。
  2. 8 方向ターンアラウンド（`spin`）やジャンプシーケンス（`jump`）と極めて相性が良く、歩行サイクル（`walk`）も 1 リクエストで即座に試作できる。
  3. `split_sprite_grid()` が背景色（四隅中央値または透過領域）との差分から前景投影プロファイルを求め、理想等分位置の ±14% 範囲で前景画素が最小になる「谷」へ分割線を自動スナップして 8 セルを切り出す。
  4. 切り出し後、セル外周（端 4px 以内）にのみ接する面積比 2% 未満の隣接コマはみ出し片を自動マスク除去する。

### 経路 C: 外部連番 PNG フォルダ取り込み

- 手動修正したコマや他ツール（Blender / ComfyUI / 手描き連番）で作成した PNG 群をそのまま投入する経路。既に透過済みの場合は背景除去をスキップする。

### 共通ローカル後処理（API 不要・`--reuse-raw` で何度でも調整可能）

スタンドアロン版の動的モーション生成・動画取り込みは、新しい進捗が届くたびに15分の待機期限を更新する。背景除去では各コマ開始時に進捗を通知する。

1. **一括背景除去（`remove_frame_backgrounds`）**:
   - 既に透過率 10% 以上の BGRA フレームはそのまま通す。
   - 1アクション内で画素が一致するコマは背景除去結果を再利用し、再生コマ数と順序を保持する。
   - 既定の `auto` は ONNX CUDA を優先する。CUDA が利用できない場合は ComfyUI の `BiRefNetRMBG` / `BiRefNet_toonout` に未処理コマを最大4枚ずつ送る。ComfyUI が未接続・非対応・実行失敗の場合は ONNX CPU を使う。`ImageBatch` を利用できる環境で複数コマをまとめる。
   - 各コマのクリーン化済みアルファを `ai_raw/motion/<アクションID>_backgrounds/` に1ch PNG で最大256件保存する。抽出コマ数や順番を変えても、画素とモデルの識別子が一致するコマを再利用する。
   - 動画の未処理コマでは、64×64 の特徴量が近い隣接コマを候補にする。元の解像度で背景・輪郭に変化がなく、変化がほぼ不透明な前景の内側に限られる場合のみ、1つの推論マスクを最大2コマに再利用する。条件を外れるコマは個別に推論し、近似マスクはディスクへ保存しない。`MASCOT_STUDIO_MOTION_BG_CACHE=0` でディスクキャッシュを無効にしても同じ処理を行う。
   - CLI の `--bg-backend auto|comfyui|onnx` と `--bg-model toonout|isnet-anime` で切り替える。軽量の isnet-anime は ONNX で実行する。ONNX Runtime は利用可能な CUDA、DirectML、CPU を順に選ぶ。 Windows x64 の Python 環境には CUDA 版 ONNX Runtime と CUDA・cuDNN ランタイムをインストールする。CPU 環境では CPU プロバイダーに切り替わる。CPU では最適化済みグラフをモデルの隣に保存し、同じモデルの次回起動で再利用する。`MASCOT_STUDIO_ONNX_PROVIDERS`、`MASCOT_STUDIO_ONNX_THREADS` で上書きできる。`MASCOT_STUDIO_ONNX_LOW_MEM=1` で CPU のメモリアリーナとメモリパターンを無効化し、`MASCOT_STUDIO_ONNX_OPT_CACHE=0` で最適化済みグラフの保存を無効化する。
   - 不透明画像が含まれる場合のみ `ToonOut ONNX`（`birefnet-toonout-fp16.onnx`）を 1 セッションだけ遅延ロードして全コマへ適用する。
   - 最大連結成分の 0.3% 未満かつ本体から離れた微小ゴミ片を自動消去する。
2. **モード別スケール・アンカー正規化（`normalize_sequence_frames`）**:
   - **`anchor_mode = "ground"`（歩く・回転）**:
     - 全コマの縦幅を基準立ち絵身長（`orig_standing.png` の前景高さ）へ揃え、コマ間での頭身ブレを抑える。
     - `center_mode = "head"`（回転向け）では前景上部 35%（頭部帯）の重心 X を、`center_mode = "body"`（歩行向け）では全身の重心 X を `groundAnchor.x` に合わせる。下端は `groundAnchor.y` に接地させる。
   - **`anchor_mode = "jump"`（ジャンプ）**:
     - しゃがみコマを基準身長まで拡大するとキャラが 1.5 倍に膨らむ問題を避けるため、全コマのうち立ち姿に近い上位フレームの高さから **共通スケール** を決定して全 8 コマへ適用する。
     - 先頭・末尾などの接地コマは `groundAnchor.y` へ揃え、空中コマは元セル内の垂直リフト量に応じた跳躍高さを維持する。
3. **頭頂追跡用メタデータ算出**:
   - 正規化後の各フレームについて非透過上端 `headTopY` と下端 `footBottomY` を記録し、ランタイムで吹き出しを頭上に追従させられるようにする。
4. **アクション専用シートパッキング（`pack_motion_action_sequence`）**:
   - `pack_regions_to_atlas` で `actions/<actionId>_sheet.png` へ等倍（`scale = 1.0`）を原則として出力する。標準の `2048×2048` ページに収まらない場合は `4096×4096` ページまたは複数シートページへ分割する方針とする（仮デモ実装では単一アクションファイル簡素化のため `4096×4096` 上限・縮小フォールバックを併用）。

---

## 3. `tonarice_slot_rig_v1` の後方互換 `sequence` 拡張スキーマ案

既存の `actions.<actionId>` 構造を壊さず、以下の任意フィールドで動的アクションを定義する。`kind` 省略時は従来の `"static"` として扱う。また、複数シート方式ではルートの `sheets` マップへ専用シートを登録し、`sequence.sheetId` と `sequence.sheetImage` で紐づける。

```json
{
    "sheets": {
        "main": { "image": "character_sheet.png", "width": 2048, "height": 2048, "scale": 1.0, "role": "base_emotions" },
        "walk": { "image": "actions/walk_sheet.png", "width": 2048, "height": 4096, "scale": 1.0, "role": "sequence" }
    },
    "actions": {
        "walk": {
            "label": "歩く（右向き）",
            "kind": "sequence",
            "mouthSet": "auto",
            "motion": {
                "swayAmp": 0.0,
                "hopAmp": 0.0,
                "freq": 1.0,
                "breathAmp": 0.0
            },
            "sequence": {
                "sheetId": "walk",
                "sheetImage": "actions/walk_sheet.png",
                "sheetSize": { "width": 2048, "height": 4096 },
                "sheetScale": 1.0,
                "fps": 10,
                "loop": "cycle",
                "locomotion": {
                    "vx": 150,
                    "facing": "right",
                    "allowMirror": true
                },
                "frames": [
                    {
                        "id": "walk_00",
                        "sheet": { "x": 2, "y": 2, "w": 640, "h": 1100 },
                        "canvasPos": { "x": 192, "y": 157, "w": 640, "h": 1100 },
                        "durationMs": 100,
                        "headTopY": 157,
                        "footBottomY": 1257,
                        "faceMode": "baked"
                    }
                ]
            }
        }
    }
}
```

### フィールド補足

- `loop`: `"cycle"`（連続ループ） | `"oneshot"`（1 回再生して待機へ戻る） | `"pingpong"`（往復再生）
- `locomotion.vx`: 1 秒あたりの横移動速度（論理 px/sec）。`0` ならその場アクション。
- `locomotion.facing`: 生成元の基準向き（`"right"` | `"left"` | `"front"`）。
- `locomotion.allowMirror`: 逆向き移動時に左右反転フォールバックを許可するか（非対称衣装で厳密品質を求める場合は左向き専用アクションを別途作成し `false` にする）。
- `frames[].faceMode`: `"baked"`（フレーム絵に顔を描き込み済み） | `"slot"`（将来拡張: 正面系フレームで高解像度目口スロットを重畳）。

---

## 4. 品質上の落とし穴と対策

1. **左右反転時の非対称デザイン問題**
   - 胸のバッジ・髪飾り・アシンメトリー衣装・ロゴ文字を持つキャラは、右向きアニメを単純水平反転（`scale(-1, 1)`）すると左右が逆になる。
   - **対策**: 仮デモや軽量プレビューでは `allowMirror` による反転切替を許容しつつ、本番品質では左向き専用の動画／グリッド（例: `walk_left`）を別スロットとして登録できる構造にする。
2. **動画コマの顔解像度不足**
   - 動画生成 AI の出力（例: 448×672 等）は拡大すると顔輪郭や瞳のディテールが甘くなりやすい。
   - **対策**: 正面〜斜め前のコマでは将来的に `faceMode: "slot"` により高解像度の `eye_open` / `mouth_*` スロットを重畳できるようにし、横向き・後ろ向きコマは `faceMode: "baked"` とするハイブリッド運用を想定する。
3. **背景色と衣装色の干渉（靴の透け等）**
   - 青や緑のクロマキー背景を使うと、紺の靴・青い服・緑髪や緑羽（シロちゃん等）で背景抜きが誤爆する。
   - **対策**: Tonarice の既存アクションパイプラインと同じく、純白 `#FFFFFF` 単色背景を指定し、`ToonOut ONNX` で輪郭と半透明エッジを抽出する。
4. **グリッド内でのサイズ不一致・枠線混入**
   - AI がグリッド内に黒い区切り線やコマ番号 `1, 2, ...` を描いたり、しゃがみコマだけ大きく描くことがある。
   - **対策**: プロンプトで「枠線・番号・影・テキスト完全禁止」「全コマ同一頭身」を明示し、さらに `split_sprite_grid()` の谷スナップ＋端ノイズ除去と `normalize_sequence_frames()` の `ground` / `jump` モード別スケーリングで後処理吸収する。

---

## 5. 段階的統合ロードマップ

- **Phase 1（完了: 設計と仮デモ検証）**:
  - `python-services/mascot_studio/motion_action.py`・`motion_video_provider.py`・`demo/build_motion_action_demo.py` を実装。
  - シロちゃん（`mascot-709e50c5`）を使って方式 A（Gemini Web / Gemini Omni 動画分解）および方式 B（4×2 シート一括生成）の実機デモを検証済み。
- **Phase 2（完了: エディタ＆CLI 統合 ＋ 複数シート ZIP Export）**:
  - `slot_rig_editor.py` に複数シート（`sheets` マップ・`actions_0` 等ページ分割・`sequence` シート保持）を組み込み、`slot_motion_pipeline.py` と `slot_cli.py` へ `generate-motion-action` / `import-motion-video` / `export-video-kit` を追加済み。
  - `mascot-editor` Step 3 に Gemini Omni 自動生成（ローカル MP4 キャッシュ・`--reuse-raw` 再生成）、外部ツール用キット ZIP 出力、ユーザー動画インポートを追加し、Step 4 に複数シート確認と ZIP パッケージ Export（および上部・ドロップからの ZIP Import）を実装済み。
- **Phase 3（完了: Tonarice 本体 ZIP Import ＋ ランタイム基盤統合）**:
  - Tonarice 本体に `POST /api/mascot-studio/import-zip`（Zip Slip / Zip Bomb / PNG・参照整合性検証 → ステージング展開 → `slot_rig/` 整備・旧ファイル掃除 → `mascot_config.json` 同期）および衣装管理 UI からの ZIP インポート導線を実装済み。
  - `slot-rig-types.ts`・`slot-rig-resolver.ts`・`SlotRigRenderer.ts`・`MascotViewer.vue` を拡張し、マルチシート（`Map<sheetId, CanvasImageSource>`）の遅延ロード、`sequence` フレーム再生、`oneshot` 完了復帰、`getCurrentHeadTopY()` を実装済み。
- **Phase 4（次ステップ: AI 会話連動・移動・自律アクション）**:
  - AI 会話応答・ツール呼び出しからの動的アクション自動発動。
  - `locomotion.vx` に連動したデスクトップ横移動・左右反転および `headTopY` 連動の吹き出し位置追従。
  - アイドル時の自律散歩・ターンおよびクリック／ドラッグ等のマウスリアクション連携。

