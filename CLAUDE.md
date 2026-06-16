# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 応答言語

ユーザーへの回答は必ず日本語で行うこと。

## プロジェクト概要

ローカルLLM（Ollama + qwen2.5:3b）と RAG（LangChain 1.x LCEL + ChromaDB）を使った、完全オフラインで動作する社内文書Q&Aチャットボット。Python 3.12 / uv 管理。

## コマンド

```bash
# 依存関係インストール
uv sync

# サンプルドキュメント生成
uv run python data/sample/generate_samples.py

# ドキュメント取り込み（インデックス構築、全件再作成方式）
uv run python -m src.ingest --docs data/sample
uv run python -m src.ingest                    # data/documents/ を対象

# 差分取り込み（manifest.json と比較し、変更があったファイルだけ再インデックス）
uv run python -m src.ingest --incremental

# 埋め込みモデルのダウンロードのみ実行（オフライン環境への展開準備。ネット接続必須）
uv run python -m src.ingest --download-model

# Web UI 起動（http://localhost:7860）
uv run python main.py

# CLI で1問だけ質問
uv run python main.py --cli "質問文"

# テスト実行（Ollama 不要）
uv run pytest tests/ -v

# 単一テストファイル
uv run pytest tests/test_chain.py -v
```

## アーキテクチャ

```
main.py
 ├── src/ingest.py   PDF/Word/txt → チャンク分割 → ChromaDB（全件再作成 or --incremental で差分更新）
 ├── src/chain.py    LCEL チェーン: Chroma検索 → プロンプト → Ollama → StrOutputParser
 └── src/ui.py       Gradio チャット UI（会話履歴は list[tuple[str,str]] で管理）
```

## 重要な設計上の注意点

- **LangChain バージョン**: 1.x（LCEL）。`langchain.chains` や `langchain.memory` は削除済み。`langchain_chroma`、`langchain_huggingface`、`langchain_text_splitters` はそれぞれ別パッケージ。
- **会話履歴**: `ConversationalRetrievalChain` は使わず、`chain.py` の `ask()` に `history: list[tuple[str, str]]` を渡す方式。
- **設定の一元管理**: モデル名・チャンクサイズ・パス等はすべて `config.yaml` で変更する。コードに埋め込まない。
- **Ollama は Python 外**: `src/chain.py` の `check_ollama()` で起動確認を行う。未起動時は RuntimeError で明確なメッセージを返す。
- **オフラインモード**: `config.yaml` の `embeddings.offline: true` で `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` を強制し、Hugging Face Hub への通信を完全に止める。本番・社内ネットワーク制限環境向け。有効化前に `uv run python -m src.ingest --download-model` でモデルをキャッシュしておく必要がある。
- **差分取り込み**: `vectorstore/manifest.json` に取り込み済みファイルの SHA-256 ハッシュを記録し、`--incremental` 実行時に追加・変更・削除されたファイルだけを再インデックスする（`src/ingest.py` の `incremental_update_vectorstore()`）。manifest が存在しない場合は自動的に全件取り込みにフォールバックする。

## データの扱い

- `data/documents/` — 実ドキュメント置き場。`.gitignore` 対象（社内文書をコミットしない）
- `data/sample/` — デモ用テキストファイル。Git 管理対象
- `vectorstore/` — ChromaDB の永続化ディレクトリ。`.gitignore` 対象（再生成可能）

## 設計判断の経緯

[docs/design-decisions.md](docs/design-decisions.md) に技術選定理由・トレードオフを記録している。
