"""
エントリーポイント
--cli モードでコマンドラインから質問、デフォルトで Web UI を起動する。
"""

import argparse
import sys

from src.chain import build_components, load_config


def main():
    parser = argparse.ArgumentParser(
        description="Local RAG Chatbot — ローカルLLMによる社内文書Q&Aシステム"
    )
    parser.add_argument(
        "--cli",
        metavar="QUESTION",
        help="CLIモードで質問を1件投げて終了する",
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    # Ollama の起動確認とコンポーネント構築（エラーがあれば明確に表示して終了）
    try:
        print("RAG コンポーネントを初期化中...")
        vectorstore, llm = build_components(config)
    except RuntimeError as e:
        print(f"\n[エラー] {e}", file=sys.stderr)
        sys.exit(1)

    if args.cli:
        from src.chain import ask

        result = ask(vectorstore, llm, args.cli)
        print(f"\n回答:\n{result['answer']}")
        if result["sources"]:
            print("\n参照ドキュメント:")
            seen = set()
            for s in result["sources"]:
                key = (s["source"], s["page"])
                if key not in seen:
                    seen.add(key)
                    print(f"  - {s['source']} (p.{s['page']})")
    else:
        from src.ui import build_ui

        print(f"Web UI を起動中: http://localhost:{config['ui']['port']}")
        build_ui(vectorstore, llm, port=config["ui"]["port"])


if __name__ == "__main__":
    main()
