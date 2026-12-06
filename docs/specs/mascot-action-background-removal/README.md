# マスコット全身アクションの背景除去

全身アクションの背景除去に BiRefNet-ToonOut の ONNX 版を採用する。この判断は白背景で生成した当該マスコットの14アクションに基づく。別キャラクター、複雑な背景、透明素材では再評価する。

## 比較方法

同じ保存済み生画像を現行 OpenCV の白背景除去、ComfyUI の BiRefNet_toonout、RMBG-3.0 で処理し、黒に近い背景へ合成した。頭部整列や表情の合成は比較に含めない。ComfyUI の実行時間はジョブ投入から PNG 取得まで。GPU は RTX 5060 Ti 16 GB。IoU はアルファ 128 以上を前景とした ToonOut と RMBG-3.0 のマスクの重なり。

| アクション | IoU |
| --- | ---: |
| acknowledge | 98.97% |
| apologize | 99.25% |
| cheer | 99.49% |
| encourage | 99.38% |
| explain | 99.10% |
| idle | 99.33% |
| listen | 99.18% |
| point | 99.20% |
| sitting | 99.06% |
| thank | 99.32% |
| think | 99.48% |
| wait | 99.25% |
| wave | 99.38% |
| welcome | 99.19% |

- OpenCV は脚の白い衣装や淡い髪を背景と誤認した。特に encourage、listen、thank のタイツと welcome の前髪に目立つ欠けがあった。
- ToonOut と RMBG-3.0 は全14件で結果が得られ、一覧表示ではどちらもこれらの欠けを解消した。追加実行の時間は ToonOut が2.1〜7.4秒、RMBG-3.0 が12.3〜35.5秒だった。
- 感謝で BiRefNet-HR-matting はタイツに半透明が残った。RMBG-2.0 と BEN2 は目立つ欠けがなく、同じ画像でそれぞれ2.1秒、2.2秒だった。
- ToonOut の直接実行は Windows CPU で感謝12.15秒、お詫び12.08秒。初回セッション読み込みは12.08秒。両画像とも ComfyUI 版と前景の IoU は99.98%だった。Linux実機の速度とメモリ使用量は未計測。

[全身比較1](comparison-1.png)・[全身比較2](comparison-2.png)・[全身比較3](comparison-3.png)・[全身比較4](comparison-4.png)・[ComfyUI版とONNX版の比較](comparison-onnx.png)

## モデルとライセンス

- 使用モデルは [sprited/birefnet-toonout-onnx](https://huggingface.co/sprited/birefnet-toonout-onnx) の [FP16エクスポート](https://huggingface.co/sprited/birefnet-toonout-onnx/resolve/2ded6fe/birefnet-toonout-fp16.onnx)（約492 MB）。変換元の [joelseytre/toonout](https://huggingface.co/joelseytre/toonout) と ONNX 版は公開カードで MIT 表記。モデルを再配布する場合は、対応する著作権表示とライセンス文を同梱する。
- [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) と [RMBG-3.0](https://huggingface.co/briaai/RMBG-3.0) の公開重みは CC BY-NC 4.0。商用利用には BRIA の別契約などが必要。ToonOut は今回の画質と配布方針の両方に適する。

## バックエンドでの利用

モデルをバックエンド実行ユーザーの `~/.u2net/birefnet-toonout-fp16.onnx` に配置するか、環境変数 `MASCOT_STUDIO_TOONOUT_MODEL` でファイルを指定する。検証済みファイルの SHA-256 は `213a8a98ee426ef8f02d247eb5a5a9889359e37c2e1e7e31e282d61034d08a83`。重みはリポジトリに含めず、バックエンドが自動でダウンロードする処理も設けない。

Geminiの全身アクション生成と、保存済み画像からの再登録では、頭部整列の前に ToonOut を CPU で実行する。1024×1024のバイキュービックリサイズと ImageNet 正規化で推論し、マスクを元の解像度に戻してアルファに使う。同じジョブ内で推論セッションを使い回す。透過済み入力のアルファは維持する。モデルが存在しない場合、Gemini の呼び出し前に配置エラーを返す。表情パーツの抽出とローカル合成テスト用のアクション生成は従来の経路を使う。
