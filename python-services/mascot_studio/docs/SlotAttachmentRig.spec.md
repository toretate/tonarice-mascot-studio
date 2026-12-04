# Spine 型スロットアタッチメント・アニメーション設計仕様 (`SlotAttachmentRig.spec.md`)

## 1. 背景と設計原則

従来の「正面 A-pose 立ち絵 → 全身 See-Through パーツ分割 → 2ボーン肘曲げ（方式A）」は、正面立ちのアニメ系キャラクターに対して高い汎用性を持つ一方、次のような制約がある。

- **斜め向き・曲げポーズのイラスト**: 肘や上腕の一部が体や手前腕に隠れてオクルージョン欠けが生じたり、曲げられた腕に2ボーンメッシュを当てると不自然な潰れが生じる。
- **非人間・ロボット／デフォルメキャラクター**: See-Through が人間用の顔・髪・服・翼スキーマを出力せず（例: `topwear` 1枚に頭・CRT画面・胴体が統合される）、そのままでは表情分離が動かない。

この課題に対し、市販2Dゲーム（Spine アトラス構成）の実戦的アプローチを取り入れた **Spine 型スロットアタッチメント設計** を標準アーキテクチャの一つとして採用する。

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
4. **1 枚 RGBA8888 アトラスパッキング (`character_atlas.png` + `character.atlas`)**
   - `base`、各アクションベース、全感情の目・口パッチを `pack_regions_to_atlas` で 2 の累乗サイズ（最大 `2048×2048`、必要に応じて `auto_fit` でスケール最適化）へパッキングし、LibGDX / Spine 互換 `.atlas` と座標マップ `slot_rig.json` を出力する。

---

## 3. ファイル契約・データ構造

- `character_atlas.png`: RGBA8888 テクスチャアトラス（最大 `2048×2048`）
- `character.atlas`: LibGDX / Spine テキスト形式（`format: RGBA8888`, `filter: Linear,Linear`, `repeat: none`, 各リージョンの `xy`, `size`, `orig`, `offset`, `index: -1`）
- `slot_rig.json`:
  - `atlasSize`: `{width, height}`
  - `atlasScale`: アトラス収納時の自動スケール倍率（`0.64〜1.0`）
  - `canvas`: 描画論理キャンバスサイズ（`{width: 1024, height: 1280}`）
  - `groundAnchor`: 接地足元アンカー `{x, y}`
  - `emotions`: `{normal, joy, anger, sad, surprised}` ごとの `eye_open`, `eye_close`, `mouth_close`, `mouth_open2`, `mouth_open` リージョンキー
  - `lipSyncDefault`: `{"includeClose": false, "frames": ["open2", "open"]}`（自動口パク既定設定）
  - `actions`: `{idle, wave, cheer, ...}` ごとの `label`, `baseRegion`, `mouthSet`（`auto` または特定感情キーを動作ごとに選択・保存可能）, `alignMetrics`
  - `regions`: 全リージョンごとの `atlas: {x, y, w, h}` と `canvasPos: {x, y, w, h}`

---

## 4. 使い分け指針（既存方式 A / B との統合）

| キャラクター・用途 | 推奨ワークフロー |
| --- | --- |
| 斜め向き・曲げポーズ・小物持ち・非人間（ロボット/獣人等） | **Spine 型スロットアタッチメント（標準）**: 元ポーズ維持の `base` ＋ 感情別 `eye*`/`mouth*` ＋ 随時生成 `actions/<id>/base` |
| 正面 A-pose 立ち絵で関節単体の自由回転を効かせたい場合 | **全身 See-Through 多関節リグ（方式A 2ボーン肘曲げ ＋ 方式B 後付け差し替え腕）** |
