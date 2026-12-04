# mascot_studio パッケージ & ドキュメントルート

このディレクトリ（`python-services/mascot_studio/`）は、次期マスコット制作エンジン `mascot_studio` の実装および仕様・設計ドキュメントのルートです。

## ドキュメント一覧

- [MascotStudioCli.spec.md](MascotStudioCli.spec.md) — `project.json` 契約、座標系、Headless CLI サブコマンド、信頼境界、`export` / `publish` 契約仕様
- [一枚絵からの表情差分・瞬き・口パクの方式検討.md](一枚絵からの表情差分・瞬き・口パクの方式検討.md) — 一枚絵からの表情差分（Lite / 5表情別 See-Through）および全身多関節リグ（方式A / 方式B）の検討と実機検証まとめ

## モジュール構成

```text
python-services/mascot_studio/
├── docs/                           # mascot_studio 関連仕様・方式検討・見本画像ルート
│   ├── README.md
│   ├── MascotStudioCli.spec.md
│   ├── 一枚絵からの表情差分・瞬き・口パクの方式検討.md
│   ├── outfit-base-expression-study.png
│   └── fullbody-rig-method-a-vs-b.png
├── cli.py                          # Headless CLI エントリポイント
├── step1_normalize.py              # Step 1: 原画正規化 (1024x1280)
├── step2_structure.py              # Step 2: 顔枠・首ピボット・構造推定
├── step3_noface.py                 # Step 3: Pixel-lock のっぺらぼう生成
├── step3_layers.py                 # Step 3: 最小 2 層分離・ComfyUI See-Through 連携
├── step4_lite.py                   # Step 4: Lite 4 枚差分統合オーケストレーション
├── lite_diff.py                    # Lite 4 枚透過差分抽出・顎線保護・QA
├── lite_timeline.py                # 独立 2 トラック（瞬き＋口パク）時刻表・WebP 生成
├── arm_mesh_rig.py                 # 方式A: 2ボーン（肩＋肘）腕メッシュスキニング
├── body_rig.py                     # 全身 10 パーツ分離（羽根・脚・腕・胴・後ろ髪）・合成
├── wave_arm_extractor.py           # 方式B: 羽根なし上半身参照作成・See-Through なし差し替え腕抽出
└── demo/                           # 検証用統合デモビルダー・ワークフロー
    ├── build_demo_v2.py
    └── run_preset_seethrough_workflow.py
```

## 確定した制作ワークフロー方針

1. **実行アーキテクチャ（原則エージェントレス）**
   - 本番エディタは固定パイプライン（Python 決定論処理＋画像生成 API / ComfyUI API＋ブラウザ UI 微調整）で構成し、自律エージェントの常駐を前提としません。
   - 外部への画像生成・See-Through 呼び出しや位置合わせ（SIFT + ECC）、シルエット分離、メッシュ描画はすべて自動パイプラインとして実行し、破綻時の差し戻しは UI 上の再生成・ピボット調整（任意で単発 VLM 検品）で完結させます。
2. **表情ワークフロー**
   - 軽量運用では原画固定＋局所 4 枚差分の **Lite モード** を使用します。
   - リッチ運用では表情プリセットごとに「開眼＋開口」画像を生成して ComfyUI See-Through で分解し、共通の原画ロック済みベース顔（`head_noface` + `front_hair`）上へ差し替え・連続変形する方式を採用します。
3. **全身・腕アクションワークフロー（方式A 標準 ＋ 方式B 後付け）**
   - 全身 See-Through（23 層）から 10 体パーツへ分離し、初期構築時は追加生成不要な **方式 A（2ボーン肩＋肘メッシュ変形）** を全キャラクターの標準リグとして生成します（喜び・おこ・しょんぼり・びっくり等は方式 A のみで完結）。
   - 手のひらの向きや指形状が変わる動作（パーで手を振る・ピース等）が必要な場合のみ、後からアクション別に **方式 B（羽根なし上半身参照 → 1 枚生成 → SIFT+ECC 整列＆静的シルエット除外で抽出、See-Through 不要）** を実行し、該当アクションの差し替えスロットへ紐づけます。
