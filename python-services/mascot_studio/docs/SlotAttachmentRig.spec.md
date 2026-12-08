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
   - `normal`・`neutral` と表情仕様書 §1.1 のポジティブ11感情は、原画由来の閉口（`common/mouthClose`）があれば共有し、`anger` / `sad` / `surprised` 等は `synthesize_mouth_close` によりそれぞれの感情雰囲気に合った専用 `<emotion>/mouthClose` を生成して、怒りや悲しみ表現中にデフォルト口へ戻る違和感をなくす。
   - **自動口パクの既定コマ構成**: `lipSyncDefault` として **`open2 ↔ open`（中開 ↔ 大開）の 2 コマ往復を既定** とし、会話アニメーション中に 1 コマだけ閉口へ戻る現象を防止する（任意で感情別閉口を含む `close ↔ open2 ↔ open` も選択可能）。
   - 人間キャラクター（See-Through 分解）でも CRT ロボット（`nonhuman_rig` 発光 LED 抽出）でも、**実行時の描画形式は完全に同一**のパッチ差し替えフォーマットに統一される。
3. **元ポーズ向き維持のまま随時生成・差し替えるアクションスロット (`actions`)**
   - 「手を振る (`wave`)」「喜びバンザイ (`cheer`)」等のアクションが必要になった際、元の `base`（および同じ 3/4 向き・画風）を参照してアクション用ベース画像を生成する。
   - SIFT + ECC により頭部ベゼル／静止領域で `1024×1280` キャンバスへ整列したのち、**顔領域を元の `head_noface` で画素ロック上書き**し、`actions/<action_id>/base` として登録する。これによりどのアクションへ切り替えても全感情の目・口スロットが 1px ズレなくそのまま動作する。
4. **複数枚 RGBA パーツシート パッキング（マルチページ／役割別シート ＋ 後方互換単一シート）**
   - `base`、各アクションベース、全感情の目・口パッチは、`pack_regions_to_atlas` により標準ページ上限 `2048×2048`（必要時のみ `4096×4096`）へパッキングする。
   - 従来の単一シート構成では `4096×4096` 超過時に `sheetScale` を段階縮小して 1 枚へ押し込んでいたが、画質劣化やテクスチャ上限（モバイル環境での `4096` 超制限）・メモリ増大を防ぐため、**標準ページサイズを超えた場合は縮小ではなく自動で次シートページを追加し、等倍（`scale = 1.0`）を維持する複数シート方式を正式方針**とする。
   - 動的モーションアクション（`walk` / `spin` / `jump` 等の連番フレーム）はアクション専用シート（`actions/<actionId>_sheet.png`）へ分離して遅延ロード可能とする。
   - 従来の単一 `character_sheet.png` 構成（`sheetImage` のみ）も後方互換として引き続き読み込み・描画できる。

---

## 3. ファイル契約・データ構造

- `character_sheet.png`（主シート）および役割別・ページ別シート PNG 群（例: `actions_sheet_0.png`, `actions/<actionId>_sheet.png`。各シート標準最大 `2048×2048`、必要時 `4096×4096`）
- `slot_rig.json`:
  - `format`: `"tonarice_slot_rig_v1"`
  - `sheetImage`: `"character_sheet.png"`（主シート互換フィールド）
  - `sheetSize`: `{width, height}`（主シート互換フィールド）
  - `sheetScale`: 主シートのスケール倍率（複数シート方式の標準は `1.0`）
  - `sheets`: `{ [sheetId]: { image, width, height, scale?, role?, hash? } }`（名前付きシートマップ。省略時は `{ "main": { image: sheetImage, ... } }` として扱う）
  - `canvas`: 描画論理キャンバスサイズ（`{width: 1024, height: 1280}`）
  - `faceRect`: `{x, y, width, height}`
  - `groundAnchor`: 接地足元アンカー `{x, y}`
  - `emotions`: `{normal, joy, anger, sad, surprised}` ごとの `eye_open`, `eye_close`, `mouth_close`, `mouth_open2`, `mouth_open` リージョンキー
  - `lipSyncDefault`: `{"includeClose": false, "frames": ["open2", "open"]}`（自動口パク既定設定）
  - `actions`: `{idle, wave, cheer, ...}` ごとの `label`, `baseRegion`, `mouthSet`（`auto` または特定感情キーを動作ごとに選択・保存可能）, `motion`, `alignMetrics`（および `kind: "sequence"` 時は `sequence` 定義）
  - `regions`: 全リージョンごとの `sheetId?`（省略時は `"main"` / ルート `sheetImage`）、`sheet: {x, y, w, h}`、`canvasPos: {x, y, w, h}`

---

## 4. 使い分け指針（既存方式 A / B との統合）

| キャラクター・用途 | 推奨ワークフロー |
| --- | --- |
| 斜め向き・曲げポーズ・小物持ち・非人間（ロボット/獣人等） | **スロットアタッチメント方式（標準）**: 元ポーズ維持の `base` ＋ 感情別 `eye*`/`mouth*` ＋ 随時生成 `actions/<id>/base` |
| 正面 A-pose 立ち絵で関節単体の自由回転を効かせたい場合 | **全身 See-Through 多関節リグ（方式A 2ボーン肘曲げ ＋ 方式B 後付け差し替え腕）** |

---

## 5. ブラウザ版 Mascot Studio エディタ（Milestone 1）

独立フロントエンド（`mascot-editor/public/`、Nuxt Nitro より `/mascot-editor/` として配信）と Nuxt サーバー API（`/api/mascot-studio/*`）＋ Python CLI（`mascot_studio.slot_cli`）で構成する。

### 静止ポーズの接地と動画のフレーミング

待機以外の静止アクションは、生成・再抽出時に頭部のスケール整列と顔ロックを行い、その後で全身を整数ピクセルで上下に移動する。既定の `groundAlign: "ground"` はトリム領域の下端を `groundAnchor.y` に合わせる。アンカーが未設定または範囲外の場合は、待機ベースの `canvasPos` の下端、立ち絵のトリム領域の下端の順に参照する。前景を取得できない場合はキャンバス下端から 23 px 上を使う。

`groundOffsetY` は床位置への加算値で、正の値は下方向へ移動する。前景がキャンバス内に収まるよう移動量を制限し、実際の値を `alignMetrics.groundShiftY` に記録する。`groundAlign: "head"` では頭部基準の配置を使う。顔ロック時は目・口・赤面の位置を `faceTransform.y` で追従させ、再抽出時は前回の自動シフトとの差分として手動微調整を保持する。

Step 1 の「顔矩形 & 接地アンカー」で「待機ポーズから床位置を算出」を押すと、待機ベースの下辺中央がアンカーになる。「全静止アクションへ床位置を適用」で既存ポーズに各アクションの設定を反映できる。Step 3 の「設定」では静止アクションごとに接地方式と床オフセット（−400〜400 px）を調整でき、変更はプレビューに即時反映される。ガイドを有効にすると Step 3 には基準の床位置を緑色の水平破線で表示し、Step 1 と Step 4 ではアンカーを緑色の十字で表示する。

ComfyUI I2V / FL2V のリファレンス画像では、待機立ち絵のトリム領域から共通の拡大率を求める。開始・終了ポーズは同じ床アンカーを白背景の出力画像の中央 X と共通の床 Y に写す。座りポーズでも立ち姿とのサイズ差を保持する。

### 5.1 画面構成（4 ステップ・トップバー ＋ 3 ペイン）

- **Step 1（ベース準備）**: マスコット選択／新規作成、立ち絵取り込み・切り抜き保存（`/api/mascots/browser-outfit`）、最小スロットリグ初期化（`/api/mascot-studio/init-rig`）、ローカルバンドル読込（`slot_rig.json`＋`character_sheet.png`）、`faceRect`／`groundAnchor` のステージドラッグ＆数値調整。
- **Step 2（表情スロット）**: 感情一覧の選択・追加、顔ズーム（220% 中心表示）、5 パーツサムネイル（`eye_open`, `eye_close`, `mouth_close`, `mouth_open2`, `mouth_open`）、ステージドラッグ／ナッジによる `canvasPos.x/y` 調整、個別 PNG 差し替え、口パク派生（`mouthOpen2`/`mouthClose`）再合成。
- **Step 3（アクション）**: アクション一覧・新規枠追加、選択中のポーズを保ったまま感情を切り替えるプレビュー（目・口とも指定感情に追従）、口パクフレーム切替（2 コマ標準 `open2 ↔ open` ／ 3 コマ任意）、オニオンスキン比較、2D メッシュ揺れ・ホップ・呼吸・周期パラメータ調整、アクションベース PNG 差し替え。
- **Step 4（テスト＆出力）**: 感情×アクション切替テスト、ズーム／背景／瞬き／口パク／自動巡回、ネイティブ `<dialog>` によるパーツシート画像・JSON 確認、サーバーへの Publish（`mascots/users/<userId>/<mascotId>/slot_rig/` または `outfits/<outfitId>/slot_rig/`）、および配布用 **ZIP パッケージ（`slot_rig.json` ＋ 全参照シート PNG 一式）の Export**（個別ファイル確認・単体取得はデバッグ用途として併記）。

Step 2 の表情スロットでは、[マスコット表情仕様書](../../../docs/specs/マスコット表情仕様書.md) §1.1・§4.2 に準拠した28種類のプリセットを、個別・基本5種・全28種で追加できる。登録済みスロットは保持し、任意のIDとラベルも入力できる。

表情生成は28種類と既存の互換ID（`normal`、`sad`、`surprised`、`shy`、`sleepy`）に対応する。Gemini には口パク用に自然で明確な開き口を指示する。`local` では感情グループごとに顔を描き分ける。Gemini の画像を顔枠外の輪郭や髪を基準に整列し、顔枠内へ合成する。人型では通常表情の目・口位置を基準に抽出範囲を制限し、口の本体から離れた成分を除去する。

開き目・中口・大口の参照または対応リージョンが欠けた感情は、Step 2 と「感情一覧」から一括生成できる。未保存のリグを保存した後、選択中の生成エンジンで通常系（`normal`、`neutral`）から1件ずつ生成する。生成に成功した感情は順次反映する。キャンセル時は残りを停止し、反映済みの感情を保持する。

ステージの「感情一覧」は全感情の顔アップと作成状況を表示する。瞬きと口パクは単体ステージと同じ設定に従う。カードから個別生成でき、「編集」またはダブルクリックで対象感情の Step 2 に移動する。

Gemini の生成画像は、表情と共通の閉じ目を `slot_rig/ai_raw/emotions/`、のっぺらぼうを `slot_rig/ai_raw/` に、整列前の PNG として保存する。メタデータには復元用の顔枠と座標、モデル、生成日時、入力立ち絵と保存画像の照合用ハッシュを記録する。表情には ID・ラベル・定型プロンプトを追加する。自由入力の追加プロンプトや API 認証情報は保存しない。立ち絵の差し替えが成功したら、旧立ち絵のキャッシュを取り除く。

Step 2 と感情一覧の「保存済み AI 画像から再抽出（API 不要）」では、現在の立ち絵に対応する保存画像を使い、通常系から順に再抽出してパーツシートを一度だけ更新する。保存済みののっぺらぼうと閉じ目も対象になる。Step 2 の一覧では、チェックを付けた感情だけを直列生成、または保存済み画像から再抽出できる。見出し横の「全選択」で一覧全体を選べる。チェックがない場合は、編集中の感情を単体生成するか、全保存画像を再抽出する。

人型の Gemini 表情生成と保存画像の再抽出では、両頬に赤みが認められる場合だけ任意の `emotions[id].face_tint` リージョンを作る。見えている頬の色差には斜線とハイライトを残し、目・口の下の肌を周囲から補間する。まぶた付近は赤みの少ない影だけを抑える。単体ステージと感情一覧ではベース、赤面、目、口の順に合成する。

単体ステージではリグ表示中に編集対象以外をドラッグして表示範囲を移動できる。倍率ボタンを押すと表示位置を中央へ戻す。Ctrl＋ホイールでポインター位置を基準に35〜400%の間で拡大・縮小できる。

Step 3 の「会話ポーズのプリセット」から、あいさつ（手を振る・出迎える）、聞く・応答する（話を聞く・了解する・考える・少し待ってもらう）、説明・案内（説明する・指差し）、気持ちを伝える（お礼を言う・謝る・応援する・喜びバンザイ）の12種類を追加できる。登録済みの ID を選ぶと既存のスロットへ移動する。ブラウザ版では口セットを `auto` に固定し、ポーズ別の揺れを初期値にする。既存リグの固定口指定にかかわらず、ステージでは現在の感情の口を表示する。ベース画像は右ペインでの AI 生成か PNG 差し替えで作成する。Gemini の既定プロンプトは元の顔向きと顔パーツの表示範囲を保ち、手や腕のポーズを変える。

スタンドアロン版 Step 3 のポーズ生成エンジンでは「ComfyUI (Qwen Image 2.1 i2i)」を選べる。画像生成には基準立ち絵と現在のポーズ指示を渡し、背景除去・頭部整列・顔ロックを適用する。生成時と保存画像からの再抽出時は、画像の外周に透過背景があれば既存マスクを使い、外周が不透明なら ToonOut で背景を除去する。保存済みリグの「詳細・AI相談」では「ComfyUI: Qwen Image 2.1 Prompt Enhancer」を選べる。Qwen 選択時の既定相談先は Enhancer で、専用 API ワークフロー（一画像、llama.cpp、i2i Heretic Q4_K_M）から提案文を取得する。適用した提案文はポーズの指示として保存する。

「最終プロンプト」では、ポーズ指示にアプリ既定の指示を加えた全文を編集できる。適用した最終文はアクションごとの `prompts.poseFinal` に保存し、単体・一括生成で同じ文章を Qwen の画像生成ワークフローへ渡す。「自動生成に戻す」を押して適用すると、ポーズ指示から最終文を組み立てる既定の動作へ戻る。接続先は `COMFYUI_BASE_URL` または `COMFYUI_URL`（既定は `http://127.0.0.1:8188`）。相談には ComfyUI 側で Qwen-Image 2.1 Prompt Enhancer (MTP) ノードが必要。

アクション一覧のチェック欄で対象を選ぶと、生成ボタンは選択件数を表示し、一覧順に1件ずつ生成する。未保存のリグを保存してから開始し、各ポーズに入力した追加プロンプトを使う。生成済みのポーズも選択すれば再生成できる。途中で失敗した項目は終了時に報告し、キャンセル時は完了したポーズまで反映する。共有ベースを更新する待機（`idle`）は単体生成で扱う。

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
- `reextract-emotions --rig-dir <dir> [--emotion <id> ...]`（Gemini への接続なしで保存画像から再抽出）
- `generate-emotion --rig-dir <dir> --emotion <id> [--label <str>] [--prompt <str>] [--provider gemini|local] [--model <str>] [--env-file <path>]`
- `generate-action --rig-dir <dir> --action <id> [--label <str>] [--prompt <str>] [--mouth-set <str>] [--provider gemini|local] [--model <str>] [--env-file <path>]`

---

## 6. Milestone 2: 非同期 AI 生成ジョブ接続

ブラウザエディタの Step 1（ベース生成）・Step 2（感情 5 パーツ自動生成）・Step 3（元向き維持アクション生成）から、Nuxt サーバー内インメモリジョブマネージャ（[mascot-studio-jobs.ts](../../../app/src/server/utils/mascot-studio-jobs.ts)）経由で `mascot_studio.slot_cli` を非同期実行する。

- `POST /api/mascot-studio/jobs`: `kind`（`generate-base` | `generate-emotion` | `generate-action` | `reextract-emotions`）を受け付け、同一マスコット排他ロック（409）付きでジョブを起動し `202 Accepted` で返却。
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

## 保存済みアクションの再抽出

Gemini のアクション生画像は、整列やパーツシートの更新より先に `actions/<action_id>_raw.png` へ保存する。後続処理に失敗した場合も生画像は残る。`reextract-actions` は保存済みの生画像から API を呼ばずに再整列と再パッキングを行う。

### アクションごとの顔の調整

`actions.<id>.faceTransform` に左右・上下の移動量 `x` / `y`（論理キャンバスのピクセル）、倍率 `scale`、回転角 `rotation`（度数・時計回り正）を保存する。省略時は移動なし・等倍・0° とする。顔枠の中心を基準に目・口・赤面を一緒に拡縮・回転し、移動を加える。全身画像は元の座標で描画する。ランドマーク整列時は未編集の `rotation` へ検出した頭の傾き角（`faceRotationDeg`）を自動反映・更新し、ユーザーが手動調整した `rotation` 値はそのまま引き継ぐ。生成時の顔消去は検出した傾きに合わせて回転適用し、描画時に保存済みの調整値を適用する。

## 全身アクションの背景除去

Gemini 生成と保存済み画像からの再登録では、頭部整列前に ToonOut ONNX で白背景の生画像を透過する。既存の透過アルファは保持する（保存済み透過画像のみの再登録では ToonOut モデルを読み込まない）。モデル配置方法と採用時の比較は [アクション背景除去の比較資料](../../../docs/specs/mascot-action-background-removal/README.md) を参照。

アクションの生画像は縦横比を保ってキャンバスに収める。ランドマーク整列時は顔位置・倍率に合わせた回転なし（0°）の全身等比配置とし、頭の傾き角を顔ベース消去の回転と `faceTransform.rotation` に反映する（首や胴体の局所歪みを避け、元ポーズの首かしげを保つ）。非ランドマーク経路（`sift_ecc`）では左右3度以内の回転補正のみを頭部周辺に限定して首の手前で基準配置へ戻す。生成時は横傾きを避け、立ちポーズでは足を接地させるよう指示する。

顔ベースの合成は顔枠の内側で徐々に弱め、顎側では基準顔の輪郭と髪を避ける。頭部整列では同じ参照点への重複対応を排除し、極端な拡縮・せん断・反転は採用しない。

## アニメ顔ランドマーク ONNX による頭部整列と顔ロック

人型の全身アクション整列では、背景除去後に本家 [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector)（v0.1.0, MIT / 一部 OpenMMLab 由来コードは Apache-2.0）の Pure PyTorch モデルを ONNX エクスポートした 2 モデルを CPU の `onnxruntime` で実行し、28 点ランドマークを用いて頭部整列と顔ロック境界を決定する。

- **モデル配置（既定 `~/.u2net/`、自動ダウンロードなし）**:
  - 顔検出 YOLOv3: `anime-face-detector-yolov3.onnx`（環境変数 `MASCOT_STUDIO_ANIME_FACE_DETECTOR_MODEL` で上書き可、SHA-256: `9e81b8bb8d5d779d000110150ef19b85bfa5daed4089ddd89edc24d6dee2bec5`）
  - 28 点ランドマーク HRNetV2-W18: `anime-face-detector-hrnetv2.onnx`（環境変数 `MASCOT_STUDIO_ANIME_FACE_LANDMARK_MODEL` で上書き可、SHA-256: `309f4b7c7613bdc3aac347a415cf654793d6515d30e321da54e96d19c7dcd4d7`）
  - 生成スクリプト: `python-services/scripts/export_anime_face_onnx.py`
- **整列・顔ロック・フォールバック方針**:
  - 眉（`5..10`）と口（`24..27`）を除いた顎・フェイスライン（`0..4`）、両目（`11..22`）、鼻（`23`）から RANSAC 相似変換を推定する（`alignMethod: "anime_face_landmarks"`）。
  - 基準顔の顎ライン（`0..4`）より下を除外して基準画像の顎輪郭線・髪を避けつつ、口ランドマーク（`24..27`）周辺を保護して生成元の口残り（閉口・中開での露出）を防止する。
  - モデル未配置・非人間キャラクター・未検出などでランドマーク整列が使えない場合は従来の頭部静止マスク SIFT + ECC（`alignMethod: "sift_ecc"`）へフォールバックし、それも有効解を得られない場合は未検証の粗合わせ行列を使わずキャンバス等比配置（`alignMethod: "canvas_fallback"`）へ戻す。整列に失敗した `canvas_fallback` 時は誤位置への肌パッチ貼付を防ぐため顔ロックを行わない。

## 8. 複数衣装・アクション専用表情のデータ構成（階層モデル）

将来的に 1 マスコットが複数の衣装を持ち、各衣装ごとに基本表情・アクション（ポーズ／モーション）およびアクション専用表情（例：横向きポーズ専用の表情差分）を管理できるよう、以下の階層モデルを標準仕様とする。

### 8.1 全体階層モデル

```text
マスコット (mascot_config.json)
└── 衣装 (assets.outfits[])
    └── SlotAttachmentRig (assets.outfits[].slotRig -> outfits/<outfitId>/slot_rig/)
        ├── 表情 (emotions: 基準立ち絵に対する基本表情)
        └── アクション (actions: ポーズ／動作)
            └── [アクション専用表情] (actions.<actionId>.emotions: 横向き等の専用表情差分)
```

- 衣装ごとに体型・服装・頭身や正面基準絵が変わるため、SlotAttachmentRig（`character_sheet.png` および `slot_rig.json`）は衣装単位で独立して保持する。
- 従来の `mascot_config.json` ルート直下の `slotRig` およびマスコット直下 `slot_rig/` は「単一衣装・レガシー構成」として後方互換維持し、段階的に衣装配下へ移行する。

### 8.2 ディレクトリ構成と `mascot_config.json` 連携

- **推奨ディレクトリ構成（衣装単位）**:
  - ユーザーマスコット配下: `/mascots/users/<userId>/<mascotId>/outfits/<outfitId>/slot_rig/`
    - `slot_rig.json`
    - `character_sheet.png`（または参照パーツ画像群）
  - 衣装ごとのサムネイルや立ち絵フォールバック画像: `/mascots/users/<userId>/<mascotId>/outfits/<outfitId>.png`
- **`mascot_config.json` の参照先（`assets.outfits[i].slotRig`）**:
  - 各衣装オブジェクト `assets.outfits[i]` に `slotRig` オブジェクトを配置する。

```json
{
    "id": "outfit_1782323954034_g89sy",
    "name": "衣装_1",
    "path": "/mascots/users/usr_91959a9b34752996/mascot_1782323868086/outfits/outfit_1782323954034_g89sy.png",
    "offsetX": 0,
    "offsetY": 0,
    "scale": 1,
    "slotRig": {
        "format": "tonarice_slot_rig_v1",
        "manifestPath": "/mascots/users/usr_91959a9b34752996/mascot_1782323868086/outfits/outfit_1782323954034_g89sy/slot_rig/slot_rig.json?v=...",
        "sheetImagePath": "/mascots/users/usr_91959a9b34752996/mascot_1782323868086/outfits/outfit_1782323954034_g89sy/slot_rig/character_sheet.png?v=...",
        "updatedAt": "2026-01-01T00:00:00.000Z"
    }
}
```

- **読み込み時フォールバック順序**:
  1. 選択中衣装（`currentOutfitId` に対応する `assets.outfits[i]`）の `slotRig`（`outfits/<outfitId>/slot_rig/`）
  2. レガシー単一リグ: `mascot_config.json` ルートの `slotRig`（`/mascots/users/<userId>/<mascotId>/slot_rig/`）
  3. 従来の 2 枚画像モード（衣装画像 `path` + `expressions[]` / `poses[]`）

### 8.3 `slot_rig.json` の後方互換拡張

既存の `slot_rig.json`（`tonarice_slot_rig_v1`）と互換性を保ちながら、以下の任意フィールドを追加できるようにする。

- **ルート属性**:
  - `outfitId?: string` — 紐づく衣装 ID（省略時はフォルダまたは読み込み元衣装と一致とみなす）。
- **アクション定義（`actions.<actionId>`）の拡張**:
  - `faceRect?: { x: number, y: number, width: number, height: number }` — 横向き・俯瞰など、正面基準の `faceTransform` では追従しきれないアクションの顔領域矩形。
  - `emotionMode?: "inherit" | "override_only"`（既定 `"inherit"`）
    - `"inherit"`: `actions.<actionId>.emotions` に定義された表情・パーツだけを上書きし、未定義の表情や不足パーツは衣装の基本 `emotions` へフォールバックする。
    - `"override_only"`: 当該アクション専用の `emotions` のみを使用する（正面と頭向きが大きく異なり、正面表情の合成が不自然な横向きアクション等向け）。
  - `emotions?: Record<string, EmotionEntry>` — アクション専用表情マップ（構造はルートの `emotions` と同一）。
- **リージョンキー命名規則とバリデーション拡張**:
  - アクション専用表情の領域キーは `actions/<actionId>/emotions/<emotionId>/<part>`（スラッシュ 4 つ）とする。
  - 現行の `mascot-editor/server/config.mjs` の `REGION_NAME_PATTERN` はスラッシュ最大 3 つ（`{0,3}`）までに制限されているため、アクション専用表情の保存・編集実装時にスラッシュ 4 つ（`{0,4}`）を許容するようバリデーションを拡張する。

### 8.4 ランタイム表情解決の優先順位

ある衣装においてアクション `A` と目標表情 `E` を描画する際、以下の優先順位で表情スロットを解決する。

1. `actions[A].emotions[E]`（アクション `A` 専用の目標表情 `E`）
2. `actions[A].emotions.normal` または `actions[A].emotions.neutral`（アクション `A` 専用の通常表情）
3. （`emotionMode !== "override_only"` の場合のみ）ルートの `emotions[E]`（衣装の基本表情 `E`）
4. （`emotionMode !== "override_only"` の場合のみ）ルートの `emotions.normal` または `emotions.neutral`（衣装の通常表情）

- **部分上書きのパーツ補完（`emotionMode === "inherit"` 時）**:
  - 例えば `actions[A].emotions[E]` が `mouth` のみ定義し `eyes` / `eyebrows` を持たない場合、同一アクションの通常表情（手順 2）または基本表情（手順 3〜4）から不足パーツを補完して合成する。ただし、正面顔と頭部向きが異なるアクションでは `faceTransform` の整合性に注意し、不整合が起きる場合は `override_only` または全パーツ定義を推奨する。

### 8.5 MIDI シーケンサー型 衣装・表情・アクション管理 UI（将来構想）

DAW / MIDI シーケンサー（ピアノロール）形式でプロンプトタグや属性をマトリクス管理し、1 マスコット配下の複数衣装・基本表情・アクション・アクション専用表情の作成・画像生成・比較を一画面で効率化する制作 UI を想定する。

- **3 ペイン画面構成**:
  1. **左サイドバー**: プロジェクト設定・LoRA・タグライブラリ（よく使う衣装／ポーズ／表情プリセット）の切替タブ。
  2. **中央シーケンサーグリッド（縦軸＝タグ／属性トラック、横軸＝スロット／シーン列）**:
     - **縦軸（トラック一覧）**: 折りたたみ可能なカテゴリグループ（衣装グループ、ポーズ／アクション、表情、カメラアングル／向き、小道具・スタイル等）。各行に有効化チェック、ON/OFF 件数表示、インラインのタグ追加（Enter 連続入力・複数行ペースト対応）を備え、親グループを折りたたんだ状態でもミニカラーバーで各列の割当状況を俯瞰できるようにする。
     - **横軸（スロット／シーン列）**: 各衣装ベース絵・基本表情・アクション・アクション専用表情を列として並べ、上部に代表サムネイル一覧（ホバー拡大・ダブルクリック閲覧・ドラッグ並べ替え・右クリック操作）を配置する。
     - **マトリクスセル操作**: 色分けされた MIDI ノート風ブロックのクリック／ドラッグで各列のタグを高速に ON/OFF し、列間の差分比較や構成の複製を行えるようにする。
     - **生成実行バー**: 選択列の単発生成、「ここから連続生成」、生成枚数指定、進捗・完了枚数・画像生成バックエンド（ComfyUI 等）の稼働状態を表示する。
  3. **右プレビュー＆テイク履歴ペイン**:
     - 選択中列の拡大プレビュー、`生成 x1` 等の追加生成操作、同一列の生成履歴フィルムストリップ（複数候補を比較し、ダブルクリック閲覧やベストテイク採用）を備える。
     - 採用したテイクをそのまま既存の SlotAttachmentRig 抽出パイプライン（背景除去・顔ランドマーク整列・顔ロック・`slot_rig.json` 書き出し）へ接続する。
- **階層モデルとの連携ルール**:
  - 衣装グループ行の割当と列の所属により、複数衣装を横断管理しつつ出力時は該当衣装の `outfits/<outfitId>/slot_rig/` へ振り分ける。
  - カメラアングル／向きトラックで `side view` 等の非正面タグが有効なアクション列は、正面表情の継承が不自然になりやすいため、`emotionMode: "override_only"` 候補およびアクション専用表情（`actions.<actionId>.emotions`）の作成対象として UI 上でガイドする。
  - シーケンサーのタグマトリクス・列定義・生成テイク履歴はランタイム読み込み用の `slot_rig.json` とは分離した制作メタデータ（例: マスコット配下の `slot_rig_sequencer.json` 等）に保存し、ランタイム負荷を増やさずに再生成・差分調整を行えるようにする。

### 8.6 段階的移行計画（API / エディタ / Tonarice 本体）

- **API（`/api/mascot-studio/*` および `mascot-studio-service.ts`）**:
  - 各エンドポイントで任意の `outfitId` パラメータを受け付ける。
  - `outfitId` 指定時は `outfits/<outfitId>/slot_rig/` を読み書きし、`mascot_config.json` 内の該当 `assets.outfits[i].slotRig` を同期する。
  - `outfitId` 省略時は `currentOutfitId` を参照し、衣装別リグが未存在ならレガシーのルート `slot_rig/` / ルート `slotRig` へフォールバックして既存データを壊さない。
- **Mascot Studio / エディタ UI（シーケンサー UI の段階導入）**:
  - 第 1 段階として上部に「対象マスコット / 衣装セレクター」を配置し、選択中の衣装ごとにリグ状態（基準シート・表情数・アクション数）を切り替えられるようにする。あわせてアクション詳細編集内に「表情継承モード（`inherit` / `override_only`）」と「アクション専用表情を追加・抽出」導線を設ける。
  - 第 2 段階として制作スタジオ側の拡張機能として 8.5 節の MIDI シーケンサー型 UI を導入し、複数衣装・表情・アクションをタグマトリクス上で一括生成・テイク選定して既存抽出パイプラインへ流せる構成とする。
- **Tonarice 本体・衣装管理 UI（`MascotOutfitSettngs.vue` 等）**:
  - 衣装一覧のカード表示（サムネイル・衣装名・適用中バッジ・スロットリグ有無バッジ）、ワンクリック切替、衣装の新規追加／複製（既存リグやベース画像の引き継ぎオプション付き）、削除・並び替えを備える設計とする。

---

## 9. 複数シート・ZIP パッケージ配布仕様（正式方針）

単一シート（`slot_rig.json` ＋ `character_sheet.png` 各 1 枚）による初期構成から発展し、画質・GPU メモリ上限・編集速度・動的モーション対応を両立するため、**複数シート方式＋ZIP パッケージによる Export / Import** を正式方針とする。

### 9.1 複数シート構成と読み込み戦略

- **シートの役割分担とページ分割**:
  1. **主シート（`main` -> `character_sheet.png`）**: `base` と全感情の目・口・赤面パッチを格納する。起動・リグ読込時に最優先で即時ロードする。
  2. **静止アクションシート（`actions_0`, `actions_1`, ... -> `actions_sheet_0.png`, ...）**: 会話ポーズ等の `actions/<id>/base` を格納する。1 ページあたり標準 `2048×2048`（必要時 `4096×4096`）を超過したら縮小せず自動で次ページを追加し、等倍（`scale = 1.0`）を保つ。
  3. **動的モーション専用シート（`<actionId>` -> `actions/<actionId>_sheet.png`）**: `kind: "sequence"` の連番フレームを格納し、アクション再生時またはバックグラウンドのプリフェッチで遅延ロードする。
- **レンダラー側の管理とチラつき防止**:
  - レンダラーはシート画像を `Map<sheetId, CanvasImageSource>` として保持し、リージョン描画時は `region.sheetId`（省略時は `"main"`）から対象シートを引く。
  - シーケンスアクション等では `sequence.sheetId` または `sequence.sheetImage` からシートを解決する。
  - 遅延ロード対象のシートが未ロードのあいだに切り替えが要求された場合、非同期ロード完了までは直前の表示ポーズ（または `idle`）を維持し、画面の一時消失やチラつきを防ぐ。

### 9.2 ZIP パッケージ構造（配布フォーマット）

ファイル配布は `mascot-editor` から Export した 1 つの ZIP ファイル（例: `<mascotId>_slot_rig.zip`）を単位とする。

```text
<mascotId>_slot_rig.zip
├── slot_rig.json
├── character_sheet.png
├── actions_sheet_0.png            # 必要時のみ
└── actions/
    ├── walk_sheet.png             # 動的モーション利用時のみ
    └── jump_sheet.png
```

- ZIP ルート直下に `slot_rig.json` を配置し、`sheets` マップ（および `sheetImage` / `actions[id].sequence.sheetImage`）が参照するすべての PNG をマニフェスト記載の相対パス通りに格納する。
- 制作途中の中間キャッシュ（`ai_raw/`, `actions/*_raw.png`, `parts/` 等）は配布 ZIP には含めない。

### 9.3 `mascot-editor` 側 Export 仕様

- Step 4 の配布出力アクションを「ZIP パッケージを Export」とし、`slot_rig.json` と全参照シート PNG（`main`・静止アクションページ・動的アクションシート）をまとめて 1 つの ZIP としてダウンロードできるようにする。
- `mascot-editor` のローカル読込（Step 1）でも ZIP パッケージの直接読み込みを標準サポートし、従来の `slot_rig.json` ＋ `character_sheet.png` 個別読込も後方互換として残す。

### 9.4 Tonarice 本体側 Import 仕様

- マスコット／衣装管理 UI およびサーバー API へ ZIP ファイルをアップロードすることで、リグ一式を取り込めるようにする。
- **必須セキュリティ・整合性検証**:
  1. **パストラバーサル防止（Zip Slip 対策）**: `..`、先頭 `/`、Windows ドライブレター（`C:` 等）、バックスラッシュ `\` を含むエントリ名を即時拒否する。
  2. **Zip Bomb 対策**: ZIP 内のエントリ数上限、展開後合計サイズ上限、および異常な圧縮比を検知して拒否する。
  3. **ファイル種別・参照整合性検証**: ルートの `slot_rig.json` と PNG ファイルのみを許可し、すべての PNG にマジックバイト検証を行う。また `slot_rig.json` の `sheetImage` / `sheets` / `sequence.sheetImage` が指す画像がすべて ZIP 内に実在することを検証する（未参照・余剰な不正ファイルは配置しない）。
- **取り込み後のリグデータ整備**:
  1. 検証済みエントリをマスコットストレージ配下の一時ステージングディレクトリへ展開する。
  2. 対象衣装の `outfits/<outfitId>/slot_rig/`（またはレガシー構成の `slot_rig/`）へ原子的に差し替え反映し、旧構成で残っていた不要シート PNG をクリーンアップする。
  3. `mascot_config.json` 内の該当衣装 `assets.outfits[i].slotRig`（および互換構成時はルート `slotRig`）について、`format`, `manifestPath`, `sheetImagePath`（主シート互換）、`updatedAt` を整備・同期する。
