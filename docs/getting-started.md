# ローカル起動ガイド

## 前提条件

| ツール | バージョン | 入手先 |
|--------|-----------|--------|
| Python | 3.12+ | [python.org](https://www.python.org) |
| uv | 最新 | [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/) |
| Ollama | 最新 | [ollama.com](https://ollama.com) |

---

## 初回セットアップ

### 1. LLM モデルを取得（約 2 GB）

```bash
ollama pull qwen2.5:3b
```

### 2. 依存関係をインストール

```bash
uv sync
```

> 初回起動時に埋め込みモデル `intfloat/multilingual-e5-base`（約 500 MB）が自動ダウンロードされます。

### 3. ドキュメントを用意する

**自分のドキュメントを使う場合**

PDF / Word / txt ファイルを `data/documents/` に置きます。このフォルダは `.gitignore` 対象です。

**サンプルで試す場合**

```bash
uv run python data/sample/generate_samples.py
```

### 4. インデックスを構築する

```bash
# 自分のドキュメント（data/documents/）を対象
uv run python -m src.ingest

# サンプルドキュメントを対象
uv run python -m src.ingest --docs data/sample
```

ベクターDBは `vectorstore/` に保存されます（再生成可能なため `.gitignore` 対象）。

---

## 起動

### Web UI

```bash
uv run python main.py
```

ブラウザで `http://localhost:7860` を開きます。

### CLI モード（1問だけ試したい場合）

```bash
uv run python main.py --cli "質問文をここに入力"
```

---

## 2回目以降の起動

Ollama が起動していれば、インデックス再構築は不要です。

```bash
# Ollama がバックグラウンドで動いていることを確認
ollama serve &   # 必要なら

# チャットボット起動
uv run python main.py
```

---

## テスト実行

Ollama・インターネット接続なしで実行できます。

```bash
uv run pytest tests/ -v
```

---

## 設定変更

[config.yaml](../config.yaml) を編集します。変更後は `uv run python main.py` を再起動するだけです（インデックス再構築は不要）。

| 設定項目 | キー | 用途 |
|----------|------|------|
| LLM モデル | `llm.model` | `gemma2:2b` に変えると軽量 |
| チャンクサイズ | `splitter.chunk_size` | 大きくすると文脈が広がる |
| 取得件数 | `retriever.k` | 参照するチャンク数 |

---

## トラブルシューティング

| エラー | 原因 | 対処 |
|--------|------|------|
| `RuntimeError: Ollama is not running` | Ollama が未起動 | `ollama serve` を実行 |
| `model not found` | モデル未取得 | `ollama pull qwen2.5:3b` を実行 |
| `vectorstore/ が空` | インデックス未構築 | `uv run python -m src.ingest` を実行 |
| 回答が遅い | CPU 推論 | GPU 搭載環境推奨。なければ待つ |
