"""
RAG チェーンモジュール（LangChain 1.x / LCEL）
Ollama LLM + ChromaDB 検索 + 会話履歴を組み合わせた応答生成。
会話履歴は呼び出し元（ui.py）が list[tuple[str, str]] として管理する。
"""

import os

import httpx
import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


# 日本語ヘルプデスク向けプロンプト（LCEL 用シンプルテンプレート）
_PROMPT = ChatPromptTemplate.from_template(
    """あなたは社内ドキュメントを参照して質問に答えるアシスタントです。
提供されたコンテキストに基づいて、正確かつ簡潔に日本語で回答してください。
コンテキストに情報が含まれていない場合は「提供されたドキュメントには該当する情報がありません」と答えてください。

コンテキスト:
{context}

{chat_history}質問: {question}

回答:"""
)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_ollama(base_url: str, model: str) -> None:
    """Ollama が起動しているか確認する。起動していなければ明確なエラーを出す。"""
    try:
        resp = httpx.get(f"{base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        tags = [m["name"] for m in resp.json().get("models", [])]
        # モデル名の前方一致で確認（"qwen2.5:3b" と "qwen2.5:3b-instruct" など）
        if not any(t.startswith(model.split(":")[0]) for t in tags):
            raise RuntimeError(
                f"モデル '{model}' が見つかりません。\n"
                f"実行してください: ollama pull {model}"
            )
    except httpx.ConnectError:
        raise RuntimeError(
            "Ollama に接続できません。\n"
            "Ollama が起動していることを確認してください: https://ollama.com"
        )


def build_components(config: dict) -> tuple[Chroma, ChatOllama]:
    """ベクトルDB とLLM を構築して返す。"""
    llm_cfg = config["llm"]
    check_ollama(llm_cfg["base_url"], llm_cfg["model"])

    # オフライン設定時は Hugging Face Hub への通信を行わずローカルキャッシュのみを使う
    # （社内ネットワーク制限下でのハングや予期しない外部通信を防ぐ。本番運用向け）
    if config["embeddings"].get("offline", False):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 埋め込みモデル（ingest.py と同じモデルを使う必要がある）
    embeddings = HuggingFaceEmbeddings(
        model_name=config["embeddings"]["model"],
        model_kwargs={"device": "cpu"},
    )

    # ChromaDB から既存のベクトルDBを読み込む
    vectorstore = Chroma(
        persist_directory=config["vectorstore"]["path"],
        embedding_function=embeddings,
        collection_name=config["vectorstore"]["collection"],
    )

    llm = ChatOllama(
        model=llm_cfg["model"],
        base_url=llm_cfg["base_url"],
        temperature=llm_cfg["temperature"],
    )

    return vectorstore, llm


def _format_history(history: list[tuple[str, str]]) -> str:
    """会話履歴を文字列にフォーマットする。"""
    if not history:
        return ""
    lines = ["会話履歴:"]
    for question, answer in history:
        lines.append(f"ユーザー: {question}")
        lines.append(f"アシスタント: {answer}")
    lines.append("")
    return "\n".join(lines) + "\n"


def ask(
    vectorstore: Chroma,
    llm: ChatOllama,
    question: str,
    history: list[tuple[str, str]] | None = None,
) -> dict:
    """
    質問と会話履歴から RAG で回答を生成する。

    Args:
        vectorstore: ChromaDB のベクトルストア
        llm: Ollama LLM
        question: ユーザーの質問
        history: 直前の会話履歴 [(質問, 回答), ...]

    Returns:
        {"answer": str, "sources": [{"source": str, "page": str}]}
    """
    # 関連ドキュメントを検索（上位4件）
    docs = vectorstore.similarity_search(question, k=4)
    context = "\n\n".join(doc.page_content for doc in docs)

    # LCEL チェーン: プロンプト → LLM → 文字列パーサー
    chain = _PROMPT | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context,
        "chat_history": _format_history(history or []),
        "question": question,
    })

    return {
        "answer": answer,
        "sources": [
            {
                "source": doc.metadata.get("source", "不明"),
                "page": doc.metadata.get("page", "-"),
            }
            for doc in docs
        ],
    }
