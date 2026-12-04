# スロットアタッチメント・アニメーション設計仕様 (`SlotAttachmentRig.spec.md`)

## 1. 背景と設計原則

従来の「正面 A-pose 立ち絵 → 全身 See-Through パーツ分割 → 2ボーン肘曲げ（方式A）」は、正面立ちのアニメ系キャラクターに対して高い汎用性を持つ一方、次のような制約がある。

- **斜め向き・曲げポーズのイラスト**: 肘や上腕の一部が体や手前腕に隠れてオクルージョン欠けが生じたり、曲げられた腕に2ボーンメッシュを当てると不自然な潰れが生じる。
- **非人間・ロボット／デフォルメキャラクター**: See-Through が人間用の顔・髪・服・翼スキーマを出力せず（例: `topwear` 1枚に頭・CRT画面・胴体が統合される）、そのままでは表情分離が動かない。

この課題に対し、元ポーズを維持した全身パーツへ目・口・アクションを差し替える **Tonarice 独自スロットアタッチメント設計 (`tonarice_slot_rig_v1`)** を標準アーキテクチャの一つとして採用する。

---

## 2. アーキテクチャ概要

1. **元ポーズの向き・シルエットの完全維持 (`base` のっぺらぼう全身)**
   - 元立ち絵の魅力・向き（斜め 3/4、腕を曲げた構図、手持ち小物、ロボット造形など）を崩して正面 A-pose へ矯正することは行わない。
   - 原画の姿勢そのままののっぺらぼうベース (`base`) を 1 枚構築し、待機時は接地アンカー（`groundAnchor`）を基準とした **2D メッシュ呼吸・体揺れ／傾き** で破綻なく命を吹き込む。
2. **感情別 × 開閉ステップの局所表情スロット (`emotions`)**
   - 感情（`normal` / `joy` / `anger` / `sad` / `surprised` 等）ごとに以下の統一スロットへ格納する:
     - `eyeOpen` / `eyeClose`（目・眉の開／閉パッチ）
     - `mouthClose` / `mouthOpen2`（中開） / `mouthOpen`（大開）
   - `normal` / `joy` は原画由来のデフォルト閉口（`common/mouthClose`）を共有し、`anger` / `sad` / `surprised` 等は `synthesize_mouth_close` によりそれぞれの感情雰囲気に合った専用 `<emotion>/mouthClose` を生成して、怒りや悲しみ表現中にデフォルト口へ戻る違和感をなくす。
   - **自動口パクの既定コマ構成**: `lipSyncDefault` として **`open2 ↔ open`（中開 ↔ 大開）の 2 コマ往復を既定** とし、会話アニメーション中に 1 コマだけ閉口へ戻る現象を防止する（任意で感情別閉口を含む `close ↔ open2 ↔ open` も選択可能）。
   - 人間キャラクター（See-Through 分解）でも CRT ロボット（`nonhuman_rig` 発光 LED 抽出）でも、**実行時の描画形式は完全に同一**のパッチ差し替えフォーマットに統一される。
3. **元ポーズ向き維持のまま随時生成・差し替えるアクションスロット (`actions`)**
   - 「手を振る (`wave`)」「喜びバンザイ (`cheer`)」等のアクションが必要になった際、元の `base`（および同じ 3/4 向き・画風）を参照してアクション用ベース画像を生成する。
   - SIFT + ECC により頭部ベゼル／静止領域で `1024×1280` キャンバスへ整列したのち、**顔領域を元の `head_noface` で画素ロック上書き**し、`actions/<action_id>/base` として登録する。これによりどのアクションへ切り替えても全感情の目・口スロットが 1px ズレなくそのまま動作する。
4. **1 枚 RGBA パーツシート パッキング (`character_sheet.png` + `slot_rig.json`)**
   - `base`、各アクションベース、全感情の目・口パッチを `pack_regions_to_atlas` で 2 の累乗サイズ（最大 `2048×2048`、必要に応じて `auto_fit` でスケール最適化）へパッキングし、`character_sheet.png` と座標マニフェスト `slot_rig.json` の 2 ファイルのみを出力する。

---

## 3. ファイル契約・データ構造

- `character_sheet.png`: RGBA パック済みパーツシート画像（最大 `2048×2048`）
- `slot_rig.json`:
  - `format`: `"tonarice_slot_rig_v1"`
  - `sheetImage`: `"character_sheet.png"`
  - `sheetSize`: `{width, height}`
  - `sheetScale`: パッキング時の自動スケール倍率（`0.64〜1.0`）
  - `canvas`: 描画論理キャンバスサイズ（`{width: 1024, height: 1280}`）
  - `faceRect`: `{x, y, width, height}`
  - `groundAnchor`: 接地足元アンカー `{x, y}`
  - `emotions`: `{normal, joy, anger, sad, surprised}` ごとの `eye_open`, `eye_close`, `mouth_close`, `mouth_open2`, `mouth_open` リージョンキー
  - `lipSyncDefault`: `{"includeClose": false, "frames": ["open2", "open"]}`（自動口パク既定設定）
  - `actions`: `{idle, wave, cheer, ...}` ごとの `label`, `baseRegion`, `mouthSet`（`auto` または特定感情キーを動作ごとに選択・保存可能）, `motion`, `alignMetrics`
  - `regions`: 全リージョンごとの `sheet: {x, y, w, h}` と `canvasPos: {x, y, w, h}`

---

## 4. 使い分け指針（既存方式 A / B との統合）

| キャラクター・用途 | 推奨ワークフロー |
| --- | --- |
| 斜め向き・曲げポーズ・小物持ち・非人間（ロボット/獣人等） | **スロットアタッチメント方式（標準）**: 元ポーズ維持の `base` ＋ 感情別 `eye*`/`mouth*` ＋ 随時生成 `actions/<id>/base` |
| 正面 A-pose 立ち絵で関節単体の自由回転を効かせたい場合 | **全身 See-Through 多関節リグ（方式A 2ボーン肘曲げ ＋ 方式B 後付け差し替え腕）** |

---

## 5. ブラウザ版 Mascot Studio エディタ（Milestone 1）

独立フロントエンド（`mascot-editor/public/`、Nuxt Nitro より `/mascot-editor/` として配信）と Nuxt サーバー API（`/api/mascot-studio/*`）＋ Python CLI（`mascot_studio.slot_cli`）で構成する。

### 5.1 画面構成（4 ステップ・トップバー ＋ 3 ペイン）

- **Step 1（ベース準備）**: マスコット選択／新規作成、立ち絵取り込み・切り抜き保存（`/api/mascots/browser-outfit`）、最小スロットリグ初期化（`/api/mascot-studio/init-rig`）、ローカルバンドル読込（`slot_rig.json`＋`character_sheet.png`）、`faceRect`／`groundAnchor` のステージドラッグ＆数値調整。
- **Step 2（表情スロット）**: 感情一覧の選択・追加、顔ズーム（220% 中心表示）、5 パーツサムネイル（`eye_open`, `eye_close`, `mouth_close`, `mouth_open2`, `mouth_open`）、ステージドラッグ／ナッジによる `canvasPos.x/y` 調整、個別 PNG 差し替え、口パク派生（`mouthOpen2`/`mouthClose`）再合成。
- **Step 3（アクション）**: アクション一覧・新規枠追加、アクション別 `mouthSet` 指定（`auto` または特定感情）、口パクフレーム切替（2 コマ標準 `open2 ↔ open` ／ 3 コマ任意）、オニオンスキン比較、2D メッシュ揺れ・ホップ・呼吸・周期パラメータ調整、アクションベース PNG 差し替え。
- **Step 4（テスト＆出力）**: 感情×アクション切替テスト、ズーム／背景／瞬き／口パク／自動巡回、ネイティブ `<dialog>` によるパーツシート画像・JSON 確認、サーバーへの Publish（`mascots/users/<userId>/<mascotId>/slot_rig/`）および個別ファイルダウンロード（`slot_rig.json` / `character_sheet.png`）。

### 5.2 Nuxt Server API（`/api/mascot-studio/*`）

すべてのエンドポイントは `event.context.user?.id` による認証と ID・PNG マジックバイト・パス境界の厳格検証を行う。

- `GET /api/mascot-studio/slot-rig?mascotId=...`: `slot_rig.json` と `character_sheet.png` URL を取得する。
- `PUT /api/mascot-studio/slot-rig`: 編集済み `slot_rig.json` を原子的保存し、`mascot_config.json` の既存設定を保持したまま `slotRig` 参照を同期する。
- `POST /api/mascot-studio/slot-part`: 単一パーツ PNG を一時ファイル経由で `mascot_studio.slot_cli update-part` へ渡し、必要に応じて `mouthOpen2`/`mouthClose` を再合成した上で `2048×2048` パーツシートを再パッキングする。
- `POST /api/mascot-studio/resynthesize-mouth`: 指定感情の `mouth_open` から `mouthOpen2`／専用 `mouthClose` を再合成して再パッキングする。
- `POST /api/mascot-studio/init-rig`: JSON モード時は既存立ち絵 PNG から最小リグを初期化し、`multipart/form-data` モード時は `slot_rig.json`＋`character_sheet.png` バンドルをマスコットストレージへ保存（Publish）する。

### 5.3 Headless CLI (`python -m mascot_studio.slot_cli`)

- `init --rig-dir <dir> --base-image <png> [--name <str>] [--face-rect x,y,w,h]`
- `update-part --rig-dir <dir> --region <name> --image <png> [--canvas-pos x,y,w,h] [--emotion <id>] [--slot-kind <kind>] [--action <id>] [--action-label <str>] [--resynthesize-mouth]`
- `resynthesize-mouth --rig-dir <dir> --emotion <id> [--no-include-close]`
- `repack --rig-dir <dir>`
- `generate-base --rig-dir <dir> [--base-image <png>] [--style auto|humanoid|nonhuman_crt] [--provider local|gemini] [--model <str>] [--env-file <path>]`
- `generate-emotion --rig-dir <dir> --emotion <id> [--label <str>] [--prompt <str>] [--provider gemini|local] [--model <str>] [--env-file <path>]`
- `generate-action --rig-dir <dir> --action <id> [--label <str>] [--prompt <str>] [--mouth-set <str>] [--provider gemini|local] [--model <str>] [--env-file <path>]`

---

## 6. Milestone 2: 非同期 AI 生成ジョブ接続

ブラウザエディタの Step 1（ベース生成）・Step 2（感情 5 パーツ自動生成）・Step 3（元向き維持アクション生成）から、Nuxt サーバー内インメモリジョブマネージャ（[mascot-studio-jobs.ts](../../../app/src/server/utils/mascot-studio-jobs.ts)）経由で `mascot_studio.slot_cli` を非同期実行する。

- `POST /api/mascot-studio/jobs`: `kind`（`generate-base` | `generate-emotion` | `generate-action`）を受け付け、同一マスコット排他ロック（409）付きでジョブを起動し `202 Accepted` で返却。
- `GET /api/mascot-studio/jobs/:jobId`: 進捗状況（stderr `[progress] ...` 行）・完了後 `slot_rig` ペイロード・失敗時メッセージ（秘密情報マスク済み）をポーリング取得。
- `DELETE /api/mascot-studio/jobs/:jobId`: 所有者検証のうえ実行中サブプロセスを停止・キャンセル。

---

## 7. スタンドアロンローカルサーバー（ログイン不要モード）

`mascot-editor/` 単体で完結して起動できるよう、Node.js 標準モジュールのみで構築したスタンドアロン HTTP サーバーを提供する（外部 npm 依存なし・tonarice ログイン不要）。

- エントリポイント: [server.mjs](../../../mascot-editor/server.mjs) / [server/app.mjs](../../../mascot-editor/server/app.mjs)
- 起動コマンド: `npm --prefix mascot-editor run dev`（既定 URL: `http://127.0.0.1:4173/`）
- 環境変数: `GEMINI_API_KEY`（`.env.local` / `.env` またはシェル環境変数から読み込み。`local` プロバイダは API キー未設定でも動作）
- 保存先: `mascot-editor/workspace/<mascotId>/`（`outfits/` および `slot_rig/`、公開 URL `/mascots/local/<mascotId>/...`）
- ヘルスチェック: `GET /api/health` は接続設定の真偽値（`geminiConfigured`, `envFileConfigured`）のみを返し、キー文字列や秘密値は返却・出力しない。
