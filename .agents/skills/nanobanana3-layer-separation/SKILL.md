---
name: nanobanana3-layer-separation
description: Use Nano Banana 3 to split a mascot illustration into aligned transparent part layers, or refine prompts and quality checks for that workflow.
---

# Nano Banana 3 レイヤー分割

Mascot Studio の立ち絵を、位置合わせを保った部位別レイヤーへ分ける作業で使う。プロバイダ接続や API 実装を変更する依頼では、このスキルだけで API 仕様を推測せず、公式ドキュメントと実装を確認する。

## 作業方針

- はじめに [マスコットレイヤー分割仕様書](../../../docs/specs/マスコットレイヤー分割仕様書.md) を読み、標準 ID、role、座標、透過品質、マニフェスト契約に合わせる。
- モデル ID、Interactions API の入力・出力形式、生成設定は [Gemini 画像生成ガイド](https://ai.google.dev/gemini-api/docs/image-generation) と [Interactions API ガイド](https://ai.google.dev/gemini-api/docs/streaming) で確認する。コードに旧 `generateContent` 呼び出しがあっても、それを現行の推奨形とみなさない。
- API 実装では [Nano Banana 3 開発者ガイド](https://cloud.google.com/blog/topics/developers-practitioners/devs-guide-to-nano-banana-3) を参照する。新規レイヤー分解は Interactions API、`gemini-nano-banana-3`、`image/png`、`background: "transparent"`、`thinking_level: "high"` を基準とする。複数の `model_output` 画像ブロックをすべて読み取る。公式ガイドでは既存 `generateContent` 統合も同じモデル ID で動作するとされている。
- 1パスの要求は3〜6層に抑える。標準6層は `back_hair`, `lower_body_clothing`, `upper_body_clothing`, `head_base`, `face_parts`, `front_hair_headwear`。細分化が必要なら対象レイヤーだけ追加パスで分ける。
- [Nano Banana 3 プロンプトガイド](https://cloud.google.com/blog/products/ai-machine-learning/ultimate-prompting-guide-for-nano-banana?hl=en) に沿い、分解対象、名前付きレイヤー、隠れた領域の復元、元位置・サイズ維持を自然文で明記する。各層を列挙し、最後に構図・キャラクター・衣装など保持する要素の keep clause を置く。
- 元キャンバスの寸法・アスペクト比・配置を維持し、クロップ、ズーム、再構図、平行移動、非等比拡大縮小を禁止する。各画像は対象パーツだけを含む全キャンバス PNG とし、市松模様、枠、画像内ラベルを含めない。透明背景はプロンプト文言だけに頼らず、API の `background: "transparent"` を指定できる場合は設定し、実画像のアルファを検証する。
- 各画像に `LAYER_ID: <id>` を対応付け、テキストと画像の対応を曖昧にしない。未知 ID、重複 ID、欠落ラベルを既知部位へ黙って割り当てない。
- 遮蔽部は差し替えや揺れで穴が見えない範囲で補完し、元絵にないデザイン変更を避ける。
- 画像を確定する前に、元絵との重ね合わせでズレ・欠け・色の縁残りを確認し、アルファチャンネルを検証する。PNG形式だけで透過が保証されたと判断しない。
- 全画像が同じキャンバス寸法・座標系にあること、空レイヤーを除外すること、`bbox` と `zIndex` が仕様どおりであることを確認する。
- API 呼び出し方式を変更する場合は、既存の transport、タイムアウト、API キー保護、外部通信ログ方針を維持する。外部 API を使った動作確認は、明示的に依頼された場合に限る。

## 報告

生成・実装結果、確認できた品質上の問題、手動確認が必要な箇所、公式 API 仕様とリポジトリ実装の差分を短く伝える。未確認のモデル挙動を保証事項として断定しない。
