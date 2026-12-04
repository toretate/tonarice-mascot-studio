# マスコット制作スタジオ CLI & データ契約仕様書 (MascotStudioCli.spec)

このドキュメントは、`tonarice` から切り出される次期マスコットエディタの制作データ（`project.json`）、Headless Python CLI（`mascot_studio`）、AI 検品用診断 PNG、座標系変換、制作 API の信頼境界、および本体への公開（`publish`）契約を定義します。

> **ドキュメントルート**: `mascot_studio` 関連の仕様・方式検討・見本画像は `python-services/mascot_studio/docs/` 配下に集約しています（索引は [README.md](README.md) を参照）。

---

## 1. 既存 MVP の取り込み基準と回帰テスト基準

`codex/browser-mascot-editor` ブランチの基準コミット `1ab885c`（「feat: ブラウザ版マスコットエディタ MVP と立ち絵保存 API・起動設定を追加」）に含まれる資産を既存 MVP ベースラインとして取り込みます。

- **取り込み対象資産**:
    - ブラウザ UI: `mascot-editor/{package.json, public/index.html, public/editor.css, public/editor.js}`
    - サーバー入口・保存 API: `app/src/server/middleware/mascot-editor-entry.ts`, `app/src/server/api/mascots/browser-outfit.post.ts`, `app/nuxt.config.ts`
    - 起動・認証戻り先: `app/scripts/dev-nuxt*.js`, `app/src/server/api/auth/login.*.ts`, `app/src/server/utils/better-auth-login.ts`
- **必須の回帰テスト基準**:
    1. ブラウザログインおよび `?view=mascot-editor` 戻り先判定が正常に機能すること。
    2. 立ち絵の新規・既存保存（`/api/mascots/browser-outfit`）が成功し、同一 `operationId` の再送時は冪等に同一結果を返すこと。
    3. アクティブ衣装が変化していた古い編集画面からの保存は `409 Conflict` で拒否されること。
    4. 他ユーザー所有のマスコットへの保存は拒否（403 / 404）されること。

---

## 2. 4 座標系の定義と変換規則

制作工程と `tonarice` 本体表示では対象サイズが異なるため、座標の基準と変換規則を以下の 4 系統で固定します。すべての座標は左上を原点 `(0, 0)` とし、右が `+X`、下が `+Y` です。

| 座標系 | 寸法 / 基準 | 主な用途 |
|---|---|---|
| **1. 原画座標 (`Original`)** | アップロード画像の `W_orig × H_orig` | `originals/front.png`、`step1_normalize.crop` の矩形 `(x, y, width, height)` |
| **2. 正規化キャンバス (`Normalized`)** | 固定 `1024 × 1280` px | `step1_normalized.png`、顔枠 `faceRect`、首ピボット `neckPivot`、漫符アンカー `effectAnchors`、のっぺらぼう・レタッチストローク座標 |
| **3. アトラス座標 (`Atlas`)** | パッキングシート内矩形 | `atlas.json` の `frame`（切り出し矩形）、`pivot`（パーツ中心）、`offset`（正規化キャンバス基準の配置オフセット） |
| **4. 本体表示座標 (`ViewerStage`)** | `1024 × 768` px（`MascotViewer.vue` 要件） | 表示時の縮尺・オフセット・ピボット・漫符アンカー写像 |

### 変換式
1. **原画 (`Original`) → 正規化キャンバス (`Normalized: 1024×1280`)**
    - 切り抜き領域 `(cx, cy, cw, ch)` を切り出し、`fitMode = "contain"` でアスペクト比を維持したまま中央配置します。
    - 縮尺: `s_norm = min(1024 / cw, 1280 / ch)`
    - 描画サイズ: `w_fit = round(cw * s_norm)`, `h_fit = round(ch * s_norm)`
    - 余白: `padX = floor((1024 - w_fit) / 2)`, `padY = floor((1280 - h_fit) / 2)`
    - 原画座標 `(ox, oy)` から正規化座標 `(nx, ny)` への変換:
        - `nx = round((ox - cx) * s_norm + padX)`
        - `ny = round((oy - cy) * s_norm + padY)`
2. **正規化キャンバス (`Normalized: 1024×1280`) → 本体表示 (`ViewerStage: 1024×768`)**
    - 縮尺: `s_view = min(1024 / 1024, 768 / 1280) = 0.6`
    - ステージ余白: `viewPadX = floor((1024 - round(1024 * s_view)) / 2) = 205`, `viewPadY = 0`
    - 正規化座標 `(nx, ny)` からステージ座標 `(vx, vy)` への変換:
        - `vx = round(nx * s_view + viewPadX)`
        - `vy = round(ny * s_view + viewPadY)`
    - 回転中心（`neckPivot`）はパーツローカル座標に変換して `Pivot` へ設定し、丸め方法は `round` で統一します。

---

## 3. 制作 API および素材取込の信頼境界

### 3.1 実行経路とネットワーク境界
- **HTTP 入口**: ブラウザ GUI からの操作は必ず同一オリジンの Node/Nitro API 経由とし、ローカルバインド（ループバック限定）で提供します。
- **認証・認可・CSRF 対策**: Nitro API はログイン済みセッションから `ownerId` を確定し、対象プロジェクトの所有者一致、`Host` ヘッダ、および更新系（`POST`/`PUT`/`DELETE`）リクエストの `Origin` ヘッダを検証します。
- **子プロセス起動**: Nitro から `mascot_studio` CLI を呼び出す際は、固定された実行ファイルパスと許可済みサブコマンドのみをシェルを介さない引数配列（`execFile`）で実行します。

### 3.2 ファイルパスと識別子検証
- **識別子制約**: `ownerId`, `projectId`, `mascotId`, `outfitId` はすべて `^[a-zA-Z0-9_-]{1,64}$` に一致する文字列のみ許可します。
- **実体パス検証**: Windows 絶対パス、UNC パス（`\\server\share`）、`..` 遡行を拒否し、`os.path.realpath` でシンボリックリンク・ジャンクションを展開した実体パスが許可されたルートディレクトリ配下に収まることを常に検証します。

### 3.3 素材入力・デコード制限
- **画像取込**:
    - 読み込み前ファイルサイズ上限: `25 MiB`（`26,214,400` バイト）
    - 許可フォーマット（実デコード検査）: `PNG`, `WEBP`, `JPEG`
    - 寸法・総画素数上限: 幅・高さともに `8192 px` 以下、総画素数 `33,554,432` ピクセル（32 MP）以下
- **動画取込（Phase 4 以降）**:
    - 許可コンテナ: `WebM (VP9 alpha)` / `WebP`
    - 尺上限: `10 秒` 以下、総フレーム数 `300 フレーム` 以下、デコードタイムアウト上限 `15 秒`

---

## 4. `project.json`・世代管理・CLI 契約

### 4.1 ワークスペース構造と排他・世代管理
```text
work/<owner_id>/<project_id>/
    ├── project.json          # schemaVersion, revision, 各ステップ状態と依存世代
    ├── .lock                 # プロセス間ファイル排他ロック
    ├── originals/            # 取り込んだ原画（読み取り専用・非破壊保持）
    ├── generations/          # gen_<n>/ 単位で画像・診断 PNG を保存
    └── dist/                 # export コマンドが出力する配布パッケージ
```

- **排他ロックと楽観ロック**: すべての更新系 CLI コマンドは `.lock` を取得してから `project.json` を読み込みます。`--expected-revision` が指定された場合は一致を検証し、不一致時は変更を行わず終了コード `3`（`REVISION_CONFLICT`）を返します。
- **原子保存と世代切替**: 画像・設定ファイルは同一ボリューム上の一時ファイルへ書き込み後、`os.replace` で原子的に置換します。上流（Step 1 や Step 2）が更新された場合、下流ステップは自動的に `stale: true` となります。
- **オフライン原則**: 既定処理では外部へのモデル自動ダウンロードや外部通信を行いません。ローカルモデル未配置時はフォールバック推定または手動入力で継続し、`--require-model` 指定時のみ終了コード `4`（`MODEL_MISSING`）で中断します。

### 4.2 CLI サブコマンドと終了コード（Phase 1A 対象）
- 実行コマンド: `python -m mascot_studio --workspace <dir> --owner <id> --project <id> <subcommand> ...`
- **標準出力（stdout）**: 機械判定可能な JSON のみ出力
- **標準エラー（stderr）**: 診断ログ・進捗出力

| 終了コード | 定数名 | 意味 |
|---|---|---|
| `0` | `EXIT_OK` | 正常終了 |
| `1` | `EXIT_ERROR` | 想定外の内部エラー |
| `2` | `EXIT_INVALID_INPUT` | 入力不正・識別子違反・パストラバーサル・画像制限超過 |
| `3` | `EXIT_REVISION_CONFLICT` | `expected_revision` 不一致による競合拒否 |
| `4` | `EXIT_MODEL_MISSING` | `--require-model` 指定時にローカルモデル未配置 |
| `5` | `EXIT_QA_FAILED` | 自動検品スコアが許容閾値未達 |
| `6` | `EXIT_CLOUD_API_ERROR` | 明示選択した外部・ローカル VLM/画像生成 API との通信エラー・タイムアウト |

### 4.3 差し替え可能なプロバイダインタフェース
- **Step 2 (`StructureEstimator`)**: `local`（オフライン既定）、`gemini`、`openai`、`openrouter`、`lmstudio`、`ollama`、`openai-compatible`（`--base-url`, `--api-key-env`, `--coord-space` 指定で任意の GLM / VLM を差し替え可能）。
- **Step 3 (`NofaceGenerator`)**: `local`（オフライン既定）、`gemini`（Gemini 画像編集 API）、`openai`（OpenAI Images Edit API）、`comfyui`（ローカル ComfyUI HTTP API。既定は Qwen Image 2.1 ワークフロー、任意で `--workflow` による API 形式 JSON・`:` 区切りノード ID `--comfy-image-node` / `--comfy-prompt-node` / `--comfy-seed-node`・`--seed` 指定に対応）。外部・ローカル画像編集はいずれも顔枠外ピクセルを 100% 元画像で固定する Pixel-lock 合成により、`outerDiffRgbaScore == 0.0` を保証する。
- **Step 3 最小 2 層分離 (`FrontHairSeparator`)**: `local`（オフライン既定・Lab 色差＋額クラウン連結成分抽出）、`manual`（外部前髪 PNG / マスク PNG）、`comfyui-seethrough`（ComfyUI `SeeThrough` ワークフロー実行または `--psd` 読み込み）。標準 Z 順契約を `body (z=10) < head_noface (z=20) < eyes/mouth (z=30) < [eyebrows behind_front_hair: z=35] < front_hair (z=40) < [eyebrows sandwich_translucent/overlay_translucent: z=50]` として定義し、前髪分離が難しい素材向けに `overlay_translucent`（透け眉重畳）・`face_patch`（顔領域差分パッチ）のフォールバックモードも保持する。
- **Step 4 Lite モード (`build-lite-diff`)**: 原画台紙固定のまま局所 4 枚透過差分（`eyes_half.png`, `eyes_closed.png`, `mouth_small.png`, `mouth_wide.png`）を抽出・管理するモード。`triptych`（横並び 3 コマ画像から SIFT/AKAZE + 固定マスク ECC でサブピクセル位置合わせ＋Lab 色調補正）と `manual`（個別画像指定、半目/大開口は自動合成可）を提供し、目・口マスクの相互排他、通常状態 `open+closed` の原画画素完全一致、3×3 全 9 パターンでのマスク外 RGBA 差分ゼロ (`passed == True`)、および独立 2 トラック時刻表（160ms 瞬き＋WAV RMS ヒステリシス口パク）を検証する。

| サブコマンド | 役割 | 主な生成物・診断 PNG |
|---|---|---|
| `inspect` | 現在の `project.json`・`revision`・`stale` 状態を返却 | なし（参照専用） |
| `init` | 原画を `originals/front.png` に保存し Step 1 規格化を実行 | `step1_normalized.png`, `step1_crop_grid.png` |
| `set-crop` | 切り抜き矩形を更新し Step 1 を再生成、下流を `stale` 化 | `step1_normalized.png`, `step1_crop_grid.png` |
| `detect-structure` | `StructureEstimator` で顔枠・首ピボット・漫符アンカーを推定（`--provider local\|gemini\|openai\|openrouter\|lmstudio\|ollama\|openai-compatible`） | `step2_structure_grid.png` |
| `set-structure` | 顔枠・首ピボット・分割モード・漫符アンカーを数値更新 | `step2_structure_grid.png` |
| `generate-noface` | `NofaceGenerator` で顔枠外画素 100% 固定（Pixel-lock）でのっぺらぼう生成（`--provider local\|gemini\|openai\|comfyui`、`--workflow` / `--comfy-*-node` / `--seed` 対応） | `head_noface.png`, `body.png`（または `full_noface.png`）, `step3_noface_diff.png` |
| `retouch-noface` | 座標＋半径ストローク（`brush` / `eraser`）を手動適用 | 更新後のっぺらぼう画像, `step3_noface_diff.png` |
| `separate-layers` | `FrontHairSeparator` で前髪＋ベース顔の最小 2 層分離と眉 Z 順設定（`--provider local\|manual\|comfyui-seethrough`、`--eyebrow-mode`） | `head_noface.png`, `front_hair.png`, `body.png`, `seethrough_parts/*`, `seethrough_layers/*`, `step3_layers_preview.png` |
| `build-lite-diff` | 原画台紙固定＋局所 4 枚透過差分（目・口独立 2 トラック）生成と 3×3 画素一致検品（`--provider triptych\|manual`、`--wav`、`--strict-qa`） | `lite_parts/{eyes_half,eyes_closed,mouth_small,mouth_wide,eye_mask,mouth_mask}.png`, `lite_parts/lite_manifest.json`, `lite_3x3_matrix.png`, `lite_timeline_strip.png`, `lite_preview.webp`, `lite_preview.html` |

---

## 5. 全身多関節リグ・腕アニメーション構成モジュール（`mascot_studio` 拡張）

全身パーツ分離および 2 ボーン腕・差し替え腕ワークフロー向けに、以下のモジュールを `python-services/mascot_studio/` 配下に配置します。

| モジュール | 主な役割 |
|---|---|
| `body_rig.py` | 全身 ComfyUI See-Through 23 層から 10 体パーツ（`wing_r/l`, `torso`, `leg_r/l`, `arm_r/l`, `bottomwear`, `neck`, `back_hair`）を分離し、腰・首・四肢の階層合成と脚分割境界の孤立ノイズ除去（`_keep_largest_component`）を行う。 |
| `arm_mesh_rig.py` | 方式 A（追加生成なし）用の 2 ボーン（肩＋肘）2D 腕軸整列メッシュスキニング（`ARM_BONE_DEFS`, `build_arm_mesh_grid`, `render_bent_arm_to_canvas`）。 |
| `wave_arm_extractor.py` | 方式 B（アクション別差し替え腕）用に羽根なし上半身参照を作成し、生成画像から SIFT+ECC 整列・白背景抜き・静的シルエット除外・丸襟保護除去によって See-Through なしで `arm_r_wave.png` を抽出する。 |
| `demo/` | `build_demo_v2.py`（5 表情 See-Through＋全身リグ＋方式 A/B 切替比較デモ HTML / コンタクトシート生成）、`run_preset_seethrough_workflow.py`（表情別 See-Through 順次実行）を格納する。 |

---

## 6. `dist/` パッケージと `publish`（本体公開）の分離契約

- **`export`（ローカル出力）**:
    - `dist/manifest.json` には独立した `packageFormatVersion: 1`、`sourceProjectId`、`sourceRevision`、必須アセット一覧と `sha256` ハッシュ、および表示側の必要機能フラグ（`capabilities`: `headTilt`, `mangaSymbols`, `frontHairSandwich`, `webmAlpha`）を含めます。
- **`publish`（本体公開・Phase 5 で実装）**:
    - ローカル `export` とは独立した API 操作とし、認証済みユーザーの所有ディレクトリ（`storage/users/{userId}/mascots/{mascotId}`）へ `operationId` による冪等性・排他ロック付きで反映します。
    - 検証済みアセット群を同一ボリューム上の新世代フォルダへ配置した後、更新対象（`mascot_config.json`, 衣装 `path`/`nofacePath`, 表情定義, 必要に応じ `config.yaml` の表現参照）を原子的に切り替えます。途中失敗時は旧世代を維持し、同一 `operationId`・同一内容の再送には同一結果を返します。
