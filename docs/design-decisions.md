# Design Decisions / 設計判断ログ

このドキュメントはプロジェクト設計時の判断理由を記録したものです。
コードから読み取れない「なぜそう決めたか」を残すことで、将来の変更判断を助けます。

---

## Project Goal / プロジェクト目的

企業秘密をクラウドに送信せず、ローカルで完結するRAGチャットシステムの学習・構築。
主な用途はヘルプデスクの自動化（社内FAQ・マニュアルへの問い合わせ対応）。

**制約条件:**
- 開発PC: RAM 16GB / GPU なし / Windows 11
- 目的: 学習用ポートフォリオ
- 要件: 外部APIキー不要・完全オフライン動作

---

## Technology Stack / 技術スタック選定

### Why Ollama instead of TensorFlow?
当初プロジェクト名が "tf"（TensorFlow）だったが、LLM推論領域ではPyTorch+HuggingFaceが主流であり、
TensorFlowで実用的なLLMを動かすエコシステムは限定的。
学習目的においても、実務で使われるスタックを選ぶ方が有益と判断。

Ollamaを選んだ理由:
- `ollama pull qwen2.5:3b` の1コマンドでモデル管理が完結
- Pythonフレームワーク不要で推論サーバーとして機能
- 完全ローカル動作、外部APIキー不要
- Windows/Mac/Linuxで動作し、ポートフォリオとして再現性が高い

### Why LangChain instead of raw API calls?
- PDF読み込み〜チャンク分割〜ベクトル検索〜プロンプト構築を統一インターフェースで扱える
- LangChain 1.x の LCEL（LangChain Expression Language）でチェーンを明示的に組み立てる書き方が学習に適している
- 埋め込みモデル・ベクトルDB・LLMを差し替えやすい設計になっている

### Why ChromaDB?
- サーバー不要でローカルディレクトリに永続化できる（SQLiteベース）
- 開発環境への導入が `uv add chromadb` のみで完結
- 学習規模では十分な性能

### Why Gradio?
- 数十行でチャットUIが完成し、実装コストが低い
- `share=False` でローカル限定起動、外部公開しない

---

## Model Selection / モデル選定

### Why qwen2.5:3b instead of llama3.1:7b?
開発PCのスペック（RAM 16GB・GPUなし）で7Bモデルを動かすと:
- 応答速度が実用に耐えない（0.5トークン/秒以下）
- RAM不足でスワップが発生する可能性がある

qwen2.5:3bを選んだ理由:
- RAM使用量 約2GB で16GB環境なら余裕がある
- Qwen2.5シリーズは小型モデルでも日本語性能が高い（日中英マルチリンガル訓練済み）
- RAGで回答範囲を絞ることで、モデルサイズの限界を補える

代替候補として `gemma2:2b`（動作確認用）と `phi3:mini`（英語品質重視）を config.yaml のモデル名変更で切り替え可能にしている。

---

## Environment Setup / 環境構成

### Why no Docker?
Windows + CPU専用環境でDockerを使うデメリット:
- OllamaをDockerコンテナ内で動かすとCPU推論がさらに遅くなる（コンテナのオーバーヘッド）
- Windows上のDocker Desktop + Ollama コンテナの組み合わせは設定が複雑
- 学習目的では直接インストールの方が仕組みを理解しやすい

uv による仮想環境管理で再現性は十分確保できる。

### Why Python 3.12 instead of 3.14?
プロジェクト作成時のPyCharmテンプレートが3.14を設定していたが:
- LangChain・ChromaDB・sentence-transformers は Python 3.14 の正式サポートが未追いつき
- Python 3.12 は全ライブラリが安定サポート済みで、2025〜2026年の実用的な選択肢

### Why an `embeddings.offline` toggle instead of always-offline?
`HuggingFaceEmbeddings` 初期化時、`sentence-transformers`/`transformers` はモデルがローカルキャッシュ済みでも
Hugging Face Hub にメタデータ確認の通信を行う（`HF_HUB_OFFLINE` 等を明示しない限り）。
学習・開発環境ではこれが初回ダウンロードや更新確認として機能するが、
企業の社内サーバーは多くがファイアウォール/プロキシ越しで外部通信が制限・遮断されており、
このHTTP呼び出しが応答なくハングし、起動できなくなる事例があった。

「完全オフライン動作」を要件とする以上、本番運用では起動時に外部通信が一切発生しないことを保証すべきと判断し、
config.yaml に `embeddings.offline` フラグを追加した:
- **学習・開発時 (`offline: false`)**: 初回起動時にそのままモデルをダウンロードできる（README の Quick Start を変更しない）
- **本番運用時 (`offline: true`)**: `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` を強制し、キャッシュ未済みなら起動直後に明確なエラーで失敗する（無応答のハングを防ぐ）

モデルのダウンロード自体は `uv run python -m src.ingest --download-model` として明示的なコマンドに切り出した。
これにより「いつ外部に接続するか」が常に明示的になり、インターネット接続のある環境で一度だけ実行してキャッシュを作成し、
そのキャッシュ（または Docker イメージ等）をオフライン環境にそのまま展開する、という運用が可能になる。

---

## RAG Architecture / RAG設計

### Conversation History
単純なステートレス方式（各質問独立）ではなく、直前5ターンの会話履歴を保持する方式を採用。
理由: 「先ほどの申請について詳しく教えてください」のような継続質問が自然に動くことで、
ヘルプデスクとしての実用性が大きく向上する。

LangChain 1.x では `ConversationalRetrievalChain` が廃止されたため、
LCEL で会話履歴をプロンプトに手動で組み込む方式を採用。
この方が「何が起きているか」が明確で学習目的に適している。

### Chunking Strategy
`RecursiveCharacterTextSplitter`（chunk_size=500, overlap=50）を採用。
日本語の区切り文字（句読点・改行）をセパレータに含め、文脈が途中で切れにくくした。
パラメータは `config.yaml` で変更可能にし、ドキュメントの種類に応じて調整できる。

### Re-indexing Strategy
デフォルトは全件再作成方式（`uv run python -m src.ingest`）。
学習規模のドキュメント数では全件再作成のコストは許容範囲内であり、実装もシンプルなため、これを標準動作として維持している。

加えて `--incremental` フラグで差分更新も選択できる。`vectorstore/manifest.json` にファイルパスごとの SHA-256 ハッシュを記録し、
次回 `--incremental` 実行時に現在のファイル群とハッシュを比較して追加・変更・削除を検知、ChromaDB上では変更があったファイルの
チャンクだけを `delete(where={"source": {"$in": [...]}})` → `add_documents()` で入れ替える。
manifest が存在しない（初回）場合は自動的に全件取り込みにフォールバックするため、運用上は常に安全に使える。

「自動でナレッジが構築される」運用（実運用を見据えた継続的な取り込み）を学習目的で体験するための実装であり、
ファイルウォッチャーやスケジューラとの連携は対象外（手動実行を前提とした最小実装）。

---

## Known Limitations / 既知の制限

| 制限 | 理由 |
|------|------|
| スキャンPDF（画像PDF）は非対応 | OCRにはTesseractが必要で別プロジェクト規模になる |
| マルチユーザー非対応 | 1ユーザーのローカル利用を想定した設計 |
| 埋め込みモデル初回DL約500MB | `intfloat/multilingual-e5-base` のダウンロードが初回起動時に発生 |
| CPU推論は遅い | 応答まで数秒〜数十秒かかる場合がある |

---

## Future Extensions / 今後の拡張案

- **OCR対応**: Tesseract + pytesseract でスキャンPDFに対応
- **GPU対応**: CUDA環境があれば `device: cuda` に変更するだけで高速化
- **モデルのファインチューニング**: 社内用語に特化した追加学習
- **評価フレームワーク**: RAGの回答品質を定量評価（RAGAs等）
