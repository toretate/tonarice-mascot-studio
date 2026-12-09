# Tonarice Mascot Studio

Tonarice 向けのマスコットキャラクター（立ち絵・服装・感情表情・アクション）をブラウザ上で作成・編集し、ZIP パッケージとしてエクスポートできるスタンドアロンスタジオです。

Node.js 標準モジュールのみで構築したローカル HTTP サーバーと静的フロントエンド（`public/`）に加え、Python 連携サービス（`python-services/mascot_studio/`）による背景除去・顔パーツ抽出・AI 画像/動画生成を備えています。

## 主な機能

- **スタンドアロン Web エディタ**: 外部 npm 依存なし・ログイン不要でローカル起動（既定 URL: `http://127.0.0.1:4173/`）。
- **立ち絵・服装管理**: マスコットごとの立ち絵・服装の登録、透過切り抜き、キャンバス配置調整。
- **感情表情（28種）の作成・プレビュー**: 目の開閉・口形状・赤面（`face_tint`）を含む表情スロットの編集とリアルタイムプレビュー。
- **アクション（静止ポーズ・動的モーション）**: 会話用ポーズや動的モーションの生成・床位置合わせ（`groundAlign`）・プロンプト相談。
- **AI 生成連携**: Gemini API / ComfyUI / ローカルプロバイダを利用した背景除去・画像生成・動画生成。
- **ZIP パッケージ Export / Import**: `slot_rig.json` と参照シート PNG をまとめた ZIP ファイルでの配布・読み込みに対応。

## プロジェクト構成

```text
tonarice-mascot-studio/
├── public/                     # フロントエンド静的ファイル (HTML / CSS / ES Modules)
├── server/                     # スタンドアロン HTTP サーバーモジュール (app, config, jobs, storage, zip-package)
├── tests/                      # Node.js 統合テスト (standalone-server.test.mjs)
├── workspace/                  # ローカルマスコットデータ保存先 (.gitignore 対象)
├── python-services/            # Python 連携サービス (mascot_studio, 背景除去・AI 生成 CLI)
├── aiservice/                  # ComfyUI ワークフロー定義など AI 生成リソース
├── docs/                       # 仕様書・設計ドキュメント
├── server.mjs                  # サーバー起動エントリポイント
├── .env.example                # 環境変数テンプレート
└── package.json                # npm スクリプト定義
```

## 動作要件

- **Node.js**: 26.13.1 以降の 26 LTS 系（バージョンは `.node-version` を参照）
- **Python**: `python-services/` の実行環境（背景除去・スロットリグ生成 CLI 用）
- **外部 AI サービス**（任意）:
  - **Gemini API**: `.env.local` に `GEMINI_API_KEY` を設定（未設定でもローカルプロバイダで動作可能）
  - **ComfyUI**: ローカル画像/動画生成ワークフロー連携用

## 開発と実行方法

### 1. 環境変数の設定（任意）

必要に応じて `.env.example` をコピーして `.env.local` を作成し、API キー等を設定します。

```bash
cp .env.example .env.local
```

### 2. サーバーの起動

リポジトリ直下で実行します（外部 npm 依存のインストールは不要です）。

```bash
npm run dev
# または
npm start
```

起動後、ブラウザで `http://127.0.0.1:4173/` を開きます。

### 3. テストの実行

```bash
# Node.js 統合テスト
npm test
```

Python 側のテストを実行する場合は `python-services/` 配下で `pytest` を実行します。
