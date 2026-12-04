# mascot_studio パッケージ & ドキュメントルート

このディレクトリ（`python-services/mascot_studio/`）は、次期マスコット制作エンジン `mascot_studio` の実装および仕様・設計ドキュメントのルートです。

## ドキュメント一覧

- [MascotStudioCli.spec.md](MascotStudioCli.spec.md) — `project.json` 契約、座標系、Headless CLI サブコマンド、信頼境界、`export` / `publish` 契約仕様
- [SlotAttachmentRig.spec.md](SlotAttachmentRig.spec.md) — Spine 型スロットアタッチメント設計仕様（元ポーズ維持 `base`・感情別 `eye*`/`mouth*`・随時アクション差し替え・`.atlas` / `slot_rig.json` 契約）
- [一枚絵からの表情差分・瞬き・口パクの方式検討.md](一枚絵からの表情差分・瞬き・口パクの方式検討.md) — 一枚絵からの表情差分（Lite / 5表情別 See-Through）および全身多関節リグ（方式A / 方式B）の検討と実機検証まとめ

## モジュール構成

```text
python-services/mascot_studio/
├── docs/                           # mascot_studio 関連仕様・方式検討・見本画像ルート
│   ├── README.md
│   ├── MascotStudioCli.spec.md
│   ├── SlotAttachmentRig.spec.md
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
├── nonhuman_rig.py                 # 非人間・CRTモニター型向け頭胴分離＆発光LED表情抽出
├── slot_atlas_rig.py               # Spine 型スロットアタッチメント＆2048x2048 アトラス生成
├── wave_arm_extractor.py           # 方式B: 羽根なし上半身参照作成・See-Through なし差し替え腕抽出
└── demo/                           # 検証用統合デモビルダー・ワークフロー
    ├── build_demo_v2.py
    ├── build_slot_demo.py
    └── run_preset_seethrough_workflow.py
```

## 確定した制作ワークフロー方針

1. **実行アーキテクチャ（原則エージェントレス）**
   - 本番エディタは固定パイプライン（Python 決定論処理＋画像生成 API / ComfyUI API＋ブラウザ UI 微調整）で構成し、自律エージェントの常駐を前提としません。
   - 外部への画像生成・See-Through 呼び出しや位置合わせ（SIFT + ECC）、シルエット分離、メッシュ描画はすべて自動パイプラインとして実行し、破綻時の差し戻しは UI 上の再生成・ピボット調整（任意で単発 VLM 検品）で完結させます。
2. **表情ワークフロー**
   - 軽量運用では原画固定＋局所 4 枚差分の **Lite モード** を使用します。
   - リッチ運用では表情プリセットごとに「開眼＋開口」画像を生成して ComfyUI See-Through で分解し、共通の原画ロック済みベース顔（`head_noface` + `front_hair`）上へ差し替え・連続変形する方式を採用します。
3. **全身・腕アクションワークフロー（Spine 型スロット標準 ＋ 方式A/B 拡張）**
   - **Spine 型スロット方式（全ポーズ・非人間・斜め立ち対応）**: 原画の向き・ポーズを崩さずそのまま `base`（のっぺらぼう）を構築し、感情別の `eyeOpen`/`eyeClose`・`mouthClose`/`mouthOpen2`/`mouthOpen` と元ポーズ向き維持のまま随時生成した `actions/<id>/base` を 1 枚の `2048×2048` アトラスへパッキングし、2D メッシュ呼吸・揺れで命を吹き込みます（詳細: [SlotAttachmentRig.spec.md](SlotAttachmentRig.spec.md)）。
   - **多関節リグ（正面 A-pose 向けオプション）**: 正面 A-pose キャラの場合は、全身 See-Through からの **方式 A（2ボーン肩＋肘メッシュ変形）** および後から追加する **方式 B（差し替え腕抽出）** も利用できます。
